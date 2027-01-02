//! Persistent spin-waiting worker team for decode steps.
//!
//! A decode step runs about a hundred short parallel loops (projections,
//! attention, the vocabulary screen), each a few tens of microseconds long.
//! Between them, Rayon's idle workers go to sleep and must be woken by the OS
//! for the next loop, which costs more than many of the loops themselves. A
//! `Team` keeps `size - 1` workers spinning on an epoch counter while a decode
//! step is in progress. The calling thread publishes a loop, participates in
//! it, and waits for the workers; tasks are claimed from a shared counter.
//! Workers park after `IDLE_SPIN` without work, so an idle runner costs no CPU.
//! An automatic runner shares one pool across candidate sizes and publishes
//! jobs to a prefix of its workers.
//!
//! Kernels call [`for_each`], which uses the team entered on the current
//! thread (see [`Team::enter`]) and otherwise falls back to Rayon, so prefill
//! and every other caller keep their existing behaviour. Scheduling never
//! changes arithmetic: each task computes the same values either way.
use rayon::prelude::*;
use std::any::Any;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::thread::{JoinHandle, Thread};
use std::time::{Duration, Instant};

/// Spin this long without work before parking (a decode step's serial gaps
/// are microseconds; the gap between requests is much longer).
const IDLE_SPIN: Duration = Duration::from_millis(2);
/// The low half of a job stamp holds its participating worker count.
const WORKER_MASK: u64 = u32::MAX as u64;

/// One published parallel loop; lives on the caller's stack until every
/// worker has finished with it.
struct Job {
    /// Erased pointer to the caller's task closure (`0..tasks`).
    task: *const (dyn Fn(usize) + Sync),
    /// Number of task indices to execute.
    tasks: usize,
    /// When true, each participant owns a fixed contiguous slice (zero atomic fetch-adds
    /// and deterministic L3/CCD weight-row affinity).
    static_split: bool,
    /// Total participating threads (`1 + active_workers`) for static partitioning.
    participants: usize,
}

/// Shared synchronization state between a [`Team`] publisher and its workers.
struct Shared {
    /// Job epoch in the high half and participating worker count in the low half.
    epoch: AtomicU64,
    /// Pointer to the active stack-allocated [`Job`].
    job: AtomicPtr<Job>,
    /// Next unclaimed task index in `0..tasks`.
    next: AtomicUsize,
    /// Number of worker threads still participating in the current epoch.
    pending: AtomicUsize,
    /// Shutdown signal set when [`Team`] drops.
    stop: AtomicBool,
    /// Set if any worker caught a panic during the current epoch.
    panicked: AtomicBool,
    /// First panic payload captured from a worker thread.
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    /// Per-worker parked flag (`true` while parked after [`IDLE_SPIN`]).
    sleeping: Vec<AtomicBool>,
    /// Worker [`Thread`] handles used to unpark sleeping workers.
    threads: OnceLock<Vec<Thread>>,
}

/// Decode-loop executor whose participant count includes the calling thread.
pub(crate) struct Team {
    /// Shared epoch and work-claiming state.
    shared: Arc<Shared>,
    /// Spawned persistent worker join handles (`size - 1` threads).
    workers: Vec<JoinHandle<()>>,
    /// Maximum participant count including the calling thread.
    size: usize,
    /// One caller at a time; a concurrent caller falls back to Rayon.
    busy: Mutex<()>,
}

/// Thread-local entry for an active [`Team::enter`] guard.
#[derive(Clone)]
struct ActiveTeam {
    /// Unique monotonic guard identifier supporting non-LIFO drops.
    id: u64,
    /// Shared team state kept alive even if [`Entered`] is forgotten.
    shared: Arc<Shared>,
    /// Participant count of this team.
    size: usize,
}

/// Monotonic counter assigning unique IDs to [`Entered`] guards.
static NEXT_ENTER_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// Stack of entered teams on this thread; `Arc<Shared>` keeps `Shared`
    /// heap-valid even if a caller forgets `Entered` or drops guards out of LIFO order.
    static ACTIVE: RefCell<Vec<ActiveTeam>> = const { RefCell::new(Vec::new()) };
    /// Cached participant count of the top of `ACTIVE` (`0` when empty) for fast checks.
    static ACTIVE_SIZE: Cell<usize> = const { Cell::new(0) };
    /// Set while this thread executes a task; nested loops then run serially.
    static IN_TASK: Cell<bool> = const { Cell::new(false) };
}

/// Makes the team the current thread's executor until dropped.
pub(crate) struct Entered<'a> {
    /// Unique identifier matching the [`ActiveTeam`] entry on `ACTIVE`.
    id: u64,
    /// Exclusive lock preventing concurrent callers from sharing this [`Team`].
    _busy: MutexGuard<'a, ()>,
}
impl Drop for Entered<'_> {
    fn drop(&mut self) {
        ACTIVE.with(|stack| {
            let mut stack = stack.borrow_mut();
            if let Some(pos) = stack.iter().rposition(|entry| entry.id == self.id) {
                stack.remove(pos);
            }
            ACTIVE_SIZE.with(|sz| sz.set(stack.last().map_or(0, |top| top.size)));
        });
    }
}

impl Team {
    /// A team with room for `size` participants, including the caller.
    pub(crate) fn new(size: usize) -> std::io::Result<Self> {
        let size = size.max(1);
        debug_assert!(u32::try_from(size).is_ok());
        let shared = Arc::new(Shared {
            epoch: AtomicU64::new(0),
            job: AtomicPtr::new(std::ptr::null_mut()),
            next: AtomicUsize::new(0),
            pending: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            panic: Mutex::new(None),
            sleeping: (1..size).map(|_| AtomicBool::new(false)).collect(),
            threads: OnceLock::new(),
        });
        let mut workers = Vec::with_capacity(size - 1);
        for index in 0..size - 1 {
            let shared = shared.clone();
            workers.push(
                std::thread::Builder::new()
                    .name(format!("falcon-decode-{index}"))
                    .spawn(move || worker(&shared, index))?,
            );
        }
        let _ = shared.threads.set(workers.iter().map(|w| w.thread().clone()).collect());
        Ok(Self {
            shared,
            workers,
            size,
            busy: Mutex::new(()),
        })
    }

    /// Maximum number of participants, including the caller.
    pub(crate) fn size(&self) -> usize {
        self.size
    }

    /// Route [`for_each`] on this thread to the first `size` participants until
    /// the guard drops. The caller counts as one of those participants.
    /// Returns `None` (keep using Rayon) if another thread holds the team.
    pub(crate) fn enter(&self, size: usize) -> Option<Entered<'_>> {
        assert!((1..=self.size).contains(&size));
        let busy = self.busy.try_lock().ok()?;
        let id = NEXT_ENTER_ID.fetch_add(1, Ordering::Relaxed);
        ACTIVE.with(|stack| {
            stack.borrow_mut().push(ActiveTeam {
                id,
                shared: Arc::clone(&self.shared),
                size,
            });
        });
        ACTIVE_SIZE.with(|sz| sz.set(size));
        Some(Entered { id, _busy: busy })
    }
}

impl Shared {
    /// Publish `task(0..tasks)` to the spinning workers, participate on the caller, and join.
    fn run(&self, size: usize, tasks: usize, static_split: bool, task: &(dyn Fn(usize) + Sync)) {
        let worker_count = size.saturating_sub(1).min(tasks.saturating_sub(1));
        if worker_count == 0 || tasks <= 1 || self.stop.load(Ordering::Acquire) {
            run_tasks(tasks, task, None);
            return;
        }
        let participants = worker_count + 1;
        let shared = self;
        // SAFETY: only the lifetime is erased; `run` does not return until
        // every worker has finished with `job` (pending == 0).
        let task_static: &'static (dyn Fn(usize) + Sync) =
            unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(task) };
        let job = Job {
            task: task_static as *const (dyn Fn(usize) + Sync),
            tasks,
            static_split,
            participants,
        };
        shared.job.store(&job as *const Job as *mut Job, Ordering::Relaxed);
        shared.next.store(0, Ordering::Relaxed);
        shared.panicked.store(false, Ordering::Relaxed);
        shared.pending.store(worker_count, Ordering::Relaxed);
        // Declared after `job` so it drops before `job`: even if the caller's
        // `run_tasks` unwinds, every worker finishes reading `job` before the
        // stack frame leaves.
        /// Drop guard ensuring all workers release `job` before `run`'s stack frame exits.
        struct WaitWorkers<'a> {
            /// Shared team state being drained.
            shared: &'a Shared,
            /// Total tasks in the published job.
            tasks: usize,
            /// Whether the caller finished `run_tasks` without panicking.
            completed: bool,
        }
        impl Drop for WaitWorkers<'_> {
            fn drop(&mut self) {
                if !self.completed {
                    // Caller panicked: stop workers from claiming more tasks.
                    self.shared.panicked.store(true, Ordering::Relaxed);
                    self.shared.next.fetch_max(self.tasks, Ordering::Relaxed);
                }
                while self.shared.pending.load(Ordering::Acquire) != 0 {
                    std::hint::spin_loop();
                }
                if !self.completed && self.shared.panicked.swap(false, Ordering::AcqRel) {
                    // Caller is already unwinding; discard any worker payload so
                    // the next loop starts clean.
                    let _ = self.shared.panic.lock().unwrap_or_else(|e| e.into_inner()).take();
                }
            }
        }
        // A single publisher holds the team. Publish the participant count
        // in the same atomic update as the epoch, so an idle worker cannot
        // confuse a later job's count with an earlier job's epoch. SeqCst
        // pairs with the workers' sleeping flag protocol.
        let stamp =
            (shared.epoch.load(Ordering::Relaxed) & !WORKER_MASK).wrapping_add(WORKER_MASK + 1) | worker_count as u64;
        shared.epoch.store(stamp, Ordering::SeqCst);
        let mut wait = WaitWorkers {
            shared,
            tasks,
            completed: false,
        };
        if let Some(threads) = shared.threads.get() {
            for (flag, thread) in shared.sleeping.iter().zip(threads).take(worker_count) {
                if flag.load(Ordering::SeqCst) {
                    thread.unpark();
                }
            }
        }
        if static_split {
            run_tasks_static(tasks, participants, 0, task, &shared.panicked);
        } else {
            run_tasks(tasks, task, Some(&shared.next));
        }
        wait.completed = true;
        drop(wait);
        if shared.panicked.swap(false, Ordering::AcqRel)
            && let Some(payload) = shared.panic.lock().unwrap_or_else(|e| e.into_inner()).take()
        {
            std::panic::resume_unwind(payload);
        }
    }
}

impl Drop for Team {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        if let Some(threads) = self.shared.threads.get() {
            for thread in threads {
                thread.unpark();
            }
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

/// Restores `IN_TASK` on both normal return and unwind.
struct ResetInTask(bool);
impl Drop for ResetInTask {
    fn drop(&mut self) {
        IN_TASK.with(|flag| flag.set(self.0));
    }
}

/// Execute tasks claimed from `next` (or all of them in order without one).
fn run_tasks(tasks: usize, task: &(dyn Fn(usize) + Sync), next: Option<&AtomicUsize>) {
    let _reset = ResetInTask(IN_TASK.with(|flag| flag.replace(true)));
    match next {
        Some(next) => loop {
            let index = next.fetch_add(1, Ordering::Relaxed);
            if index >= tasks {
                break;
            }
            task(index);
        },
        None => (0..tasks).for_each(task),
    }
}

/// Execute participant `pid`'s deterministic contiguous slice of `0..tasks`
/// with zero atomic fetch-adds and fixed thread -> L3/CCD affinity.
fn run_tasks_static(
    tasks: usize,
    participants: usize,
    pid: usize,
    task: &(dyn Fn(usize) + Sync),
    panicked: &AtomicBool,
) {
    let _reset = ResetInTask(IN_TASK.with(|flag| flag.replace(true)));
    let start = pid * tasks / participants;
    let end = (pid + 1) * tasks / participants;
    for index in start..end {
        if panicked.load(Ordering::Relaxed) {
            break;
        }
        task(index);
    }
}

/// Persistent spin-with-park loop run by each spawned decode worker thread.
fn worker(shared: &Shared, index: usize) {
    let mut seen = 0_u64;
    loop {
        let mut idle_since = Instant::now();
        let mut spins = 0_u32;
        loop {
            let epoch = shared.epoch.load(Ordering::Acquire);
            if epoch != seen {
                seen = epoch;
                if index < (epoch & WORKER_MASK) as usize {
                    break;
                }
            }
            if shared.stop.load(Ordering::Relaxed) {
                return;
            }
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(1024) && idle_since.elapsed() > IDLE_SPIN {
                shared.sleeping[index].store(true, Ordering::SeqCst);
                if shared.epoch.load(Ordering::SeqCst) == seen && !shared.stop.load(Ordering::SeqCst) {
                    // Timeout is only a safety net; the publisher unparks.
                    std::thread::park_timeout(Duration::from_millis(100));
                }
                shared.sleeping[index].store(false, Ordering::SeqCst);
                idle_since = Instant::now();
            }
        }
        // SAFETY: the acquired stamp includes this worker. The publisher
        // cannot drop the job or publish another until this worker decrements
        // `pending`. Idle workers never dereference the job pointer.
        let job = unsafe { &*shared.job.load(Ordering::Acquire) };
        // SAFETY: `job.task` points to the caller's live `dyn Fn(usize) + Sync` until `pending == 0`.
        let task = unsafe { &*job.task };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if job.static_split {
                run_tasks_static(job.tasks, job.participants, index + 1, task, &shared.panicked);
            } else {
                run_tasks(job.tasks, task, Some(&shared.next));
            }
        }));
        if let Err(payload) = result {
            shared.next.fetch_max(job.tasks, Ordering::Relaxed);
            let mut slot = shared.panic.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(payload);
            }
            drop(slot);
            shared.panicked.store(true, Ordering::Release);
        }
        shared.pending.fetch_sub(1, Ordering::Release);
    }
}

/// Run `task(0..tasks)` in parallel on the entered team (dynamic work stealing), or on Rayon.
/// Inside a task (nested), runs serially on the current thread.
pub(crate) fn for_each(tasks: usize, task: impl Fn(usize) + Sync + Send) {
    run_for_each(tasks, false, task);
}

/// Run `task(0..tasks)` in parallel on the entered team with deterministic static
/// contiguous partitioning (zero atomic fetch-adds; preserves per-thread L3/CCD
/// cache affinity across uniform weight/KV loops). Falls back to Rayon outside a team.
pub(crate) fn for_each_static(tasks: usize, task: impl Fn(usize) + Sync + Send) {
    run_for_each(tasks, true, task);
}

fn run_for_each(tasks: usize, static_split: bool, task: impl Fn(usize) + Sync + Send) {
    if IN_TASK.with(Cell::get) {
        (0..tasks).for_each(task);
        return;
    }
    if ACTIVE_SIZE.with(Cell::get) == 0 {
        (0..tasks).into_par_iter().for_each(task);
        return;
    }
    let active = ACTIVE.with(|stack| stack.borrow().last().cloned());
    match active {
        Some(active) if !active.shared.stop.load(Ordering::Acquire) => {
            active.shared.run(active.size, tasks, static_split, &task);
        }
        _ => (0..tasks).into_par_iter().for_each(task),
    }
}

/// Participants available to [`for_each`] on this thread.
pub(crate) fn threads() -> usize {
    let size = ACTIVE_SIZE.with(Cell::get);
    if size == 0 {
        rayon::current_num_threads().max(1)
    } else {
        size
    }
}

/// Mutable base pointer for tasks that write disjoint parts of one buffer.
#[derive(Clone, Copy)]
pub(crate) struct SharedMut<T>(*mut T);
// SAFETY: users only write disjoint elements from different tasks.
unsafe impl<T: Send> Send for SharedMut<T> {}
unsafe impl<T: Send> Sync for SharedMut<T> {}
impl<T> SharedMut<T> {
    /// Capture a slice's base pointer without extending its lifetime; callers
    /// must keep the buffer alive and coordinate all access through it.
    pub(crate) fn new(slice: &mut [T]) -> Self {
        Self(slice.as_mut_ptr())
    }
    /// A dangling placeholder for unused fixed-size array slots that will never
    /// be dereferenced.
    pub(crate) fn dangling() -> Self {
        Self(std::ptr::NonNull::dangling().as_ptr())
    }
    /// The base pointer, for writers of interleaved (non-contiguous) parts.
    pub(crate) fn ptr(&self) -> *mut T {
        self.0
    }
    /// Borrow `[start..start + len)` mutably from the shared base pointer.
    ///
    /// # Safety
    /// `start + len` must lie inside the original slice and no other task may
    /// access the range concurrently.
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn slice(&self, start: usize, len: usize) -> &mut [T] {
        // SAFETY: caller guarantees `start + len` is in bounds and uniquely borrowed by this task.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), len) }
    }
}

/// Split `items` into about two blocks per participant, each a multiple of
/// `granule` and at least `min_block`.
pub(crate) fn block_size(items: usize, granule: usize, min_block: usize) -> usize {
    let target = 2 * threads();
    items.div_ceil(target).next_multiple_of(granule).max(min_block).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    #[test]
    fn team_runs_every_task_once_and_nests_serially() {
        let team = Team::new(4).unwrap();
        let _entered = team.enter(team.size()).unwrap();
        for tasks in [0, 1, 2, 7, 64, 1000] {
            let counts: Vec<AtomicU32> = (0..tasks).map(|_| AtomicU32::new(0)).collect();
            for_each(tasks, |i| {
                counts[i].fetch_add(1, Ordering::Relaxed);
                // Nested loops run inline on this thread.
                let inner = AtomicU32::new(0);
                for_each(3, |_| {
                    inner.fetch_add(1, Ordering::Relaxed);
                });
                assert_eq!(inner.load(Ordering::Relaxed), 3);
            });
            assert!(counts.iter().all(|c| c.load(Ordering::Relaxed) == 1));
        }
        assert_eq!(threads(), 4);
        // A second caller cannot enter while the team is busy.
        assert!(team.enter(team.size()).is_none());
    }

    #[test]
    fn workers_park_and_wake() {
        let team = Team::new(3).unwrap();
        let _entered = team.enter(team.size()).unwrap();
        std::thread::sleep(IDLE_SPIN * 3);
        let hits = AtomicU32::new(0);
        for_each(10, |_| {
            hits.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(hits.load(Ordering::Relaxed), 10);
    }

    #[test]
    fn one_pool_reuses_workers_for_smaller_and_larger_teams() {
        let team = Team::new(4).unwrap();
        for size in [1, 2, 4, 2, 3, 1, 4] {
            let _entered = team.enter(size).unwrap();
            assert_eq!(threads(), size);
            std::thread::sleep(IDLE_SPIN * 3);
            let counts = [const { AtomicU32::new(0) }; 64];
            for_each(counts.len(), |i| {
                let thread = std::thread::current();
                if let Some(worker) = thread.name().and_then(|name| name.strip_prefix("falcon-decode-")) {
                    assert!(worker.parse::<usize>().unwrap() + 1 < size);
                }
                counts[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(counts.iter().all(|c| c.load(Ordering::Relaxed) == 1));
        }
    }

    #[test]
    fn task_panic_propagates_without_deadlock_or_poisoning() {
        let team = Team::new(4).unwrap();
        let _entered = team.enter(team.size()).unwrap();
        // Panic across many tasks so both caller and worker threads can hit it.
        for target in [0, 1, 7, 15] {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                for_each(32, |i| {
                    if i == target {
                        panic!("boom-{target}");
                    }
                    std::hint::black_box(i * 3);
                });
            }));
            assert!(res.is_err(), "expected panic for target {target}");
        }
        // Team and IN_TASK remain healthy after panics.
        let hits = AtomicU32::new(0);
        for_each(16, |_| {
            hits.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(hits.load(Ordering::Relaxed), 16);
        assert!(!IN_TASK.with(Cell::get));
    }

    #[test]
    fn out_of_order_drop_and_forgotten_guard_never_dangles() {
        let team_a = Team::new(2).unwrap();
        let g_a = team_a.enter(team_a.size()).unwrap();
        {
            let team_b = Team::new(3).unwrap();
            let g_b = team_b.enter(team_b.size()).unwrap();
            assert_eq!(threads(), 3);
            drop(g_a);
            drop(team_a);
            assert_eq!(threads(), 3);
            drop(g_b);
        }
        assert_eq!(ACTIVE_SIZE.with(Cell::get), 0);
        assert!(ACTIVE.with(|s| s.borrow().is_empty()));
        assert_eq!(threads(), rayon::current_num_threads().max(1));

        // Even if a guard is forgotten and its Team is dropped, `for_each` falls
        // back cleanly through the live `Arc<Shared>` (`stop == true`) without UB.
        {
            let team_c = Team::new(2).unwrap();
            let g_c = team_c.enter(team_c.size()).unwrap();
            std::mem::forget(g_c);
        }
        let hits = AtomicU32::new(0);
        for_each(8, |_| {
            hits.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(hits.load(Ordering::Relaxed), 8);
        ACTIVE.with(|s| s.borrow_mut().clear());
        ACTIVE_SIZE.with(|sz| sz.set(0));
    }

    #[test]
    fn for_each_static_runs_every_task_once_and_propagates_panics() {
        let team = Team::new(6).unwrap();
        let _entered = team.enter(team.size()).unwrap();
        for tasks in [0, 1, 2, 5, 6, 7, 13, 64, 500] {
            let counts: Vec<AtomicU32> = (0..tasks).map(|_| AtomicU32::new(0)).collect();
            for_each_static(tasks, |i| {
                counts[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(
                counts.iter().all(|c| c.load(Ordering::Relaxed) == 1),
                "static split missed or duplicated a task for tasks={tasks}"
            );
        }
        for target in [0, 3, 19, 31] {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                for_each_static(32, |i| {
                    if i == target {
                        panic!("static-boom-{target}");
                    }
                    std::hint::black_box(i * 7);
                });
            }));
            assert!(res.is_err(), "expected static panic for target {target}");
        }
        let hits = AtomicU32::new(0);
        for_each_static(24, |_| {
            hits.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(hits.load(Ordering::Relaxed), 24);
    }
}
