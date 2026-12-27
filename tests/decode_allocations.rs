//! One test per binary keeps the process-wide counter isolated from other tests.
//!
//! The gate counts heap allocations in the decode window of single pages,
//! of cohort batches (`recognize_batch`) and of continuous batching on its
//! persistent decode team (`recognize_files_streaming`). It does not
//! measure the step-by-step fallback that `Rows::step_inner` takes when a
//! cache is not split, which no mode's default cache is: that path builds
//! its decode team inside the decode window, so a pool thread's first step
//! there can allocate once.
use falcon_ocr::{
    CacheLayout, GenerationOptions, HeadMode, Model, Progress, Runner, RunnerConfig, WeightLayout, trace::Trace,
};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

struct CountingAllocator;
static ACTIVE: AtomicBool = AtomicBool::new(false);
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn count(bytes: usize) {
    if ACTIVE.load(Ordering::Relaxed) {
        CALLS.fetch_add(1, Ordering::Relaxed);
        BYTES.fetch_add(bytes, Ordering::Relaxed);
    }
}
// SAFETY: All operations delegate to System with exactly the supplied layout
// and pointers; the extra counters do not allocate or access allocation memory.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count(size);
        unsafe { System.realloc(p, layout, size) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) }
    }
}
struct Probe;
impl Trace for Probe {
    fn enabled(&self) -> bool {
        false
    }
    fn tensor(&mut self, _: &str, _: &[usize], _: &[f32]) -> anyhow::Result<()> {
        unreachable!()
    }
    fn decode_start(&mut self) {
        CALLS.store(0, Ordering::SeqCst);
        BYTES.store(0, Ordering::SeqCst);
        ACTIVE.store(true, Ordering::SeqCst);
    }
    fn decode_end(&mut self) {
        ACTIVE.store(false, Ordering::SeqCst);
    }
}

#[test]
#[ignore = "requires pinned model and smoke input PNG"]
fn warm_fp32_decode_has_no_heap_allocations() {
    let model = Arc::new(Model::load("artifacts/model").unwrap());
    let image = image::open("artifacts/reference/smoke-fp32/canonical-rgb.png")
        .unwrap()
        .to_rgb8();
    let options = GenerationOptions {
        max_dimension: 256,
        max_new_tokens: 24,
        ..Default::default()
    };
    for (cache_layout, weight_layout, head) in [
        (CacheLayout::Expanded, WeightLayout::Unpacked, HeadMode::Full),
        (CacheLayout::Expanded, WeightLayout::PhasePacked, HeadMode::Full),
        (CacheLayout::Compact, WeightLayout::Unpacked, HeadMode::Full),
        (CacheLayout::Compact, WeightLayout::PhasePacked, HeadMode::Full),
        (CacheLayout::Compact, WeightLayout::Unpacked, HeadMode::Screened),
        (CacheLayout::Compact, WeightLayout::PhasePacked, HeadMode::Screened),
    ] {
        {
            let mut runner = Runner::new(
                model.clone(),
                "artifacts/model",
                RunnerConfig {
                    threads: 4,
                    cache_layout,
                    weight_layout,
                    ..RunnerConfig::reference()
                },
            )
            .unwrap();
            runner.set_head_mode(head).unwrap();
            // A streaming progress handle must not allocate within its tap.
            runner.set_progress(Some(Arc::new(Progress::streaming())));
            runner.recognize(&image, &options).unwrap();
            let result = runner.recognize_with_trace(&image, &options, &mut Probe);
            ACTIVE.store(false, Ordering::SeqCst);
            let result = result.unwrap();
            assert_eq!(result.output_tokens, 17, "test must exercise all smoke decode steps");
            assert_eq!(
                CALLS.load(Ordering::SeqCst),
                0,
                "{cache_layout:?}: {} bytes allocated during decode",
                BYTES.load(Ordering::SeqCst)
            );
            let mut batch_runner = Runner::new(
                model.clone(),
                "artifacts/model",
                RunnerConfig {
                    threads: 4,
                    batch_size: 4,
                    cache_layout,
                    weight_layout,
                    ..RunnerConfig::reference()
                },
            )
            .unwrap();
            batch_runner.set_head_mode(head).unwrap();
            batch_runner.set_progress(Some(Arc::new(Progress::streaming())));
            let pages = [image.clone(), image.clone(), image.clone(), image.clone()];
            batch_runner.recognize_batch(&pages, &options).unwrap();
            let result = batch_runner.recognize_batch_with_trace(&pages, &options, &mut Probe);
            ACTIVE.store(false, Ordering::SeqCst);
            assert_eq!(result.unwrap().len(), 4);
            assert_eq!(
                CALLS.load(Ordering::SeqCst),
                0,
                "{cache_layout:?}: {} bytes allocated during batch decode",
                BYTES.load(Ordering::SeqCst)
            );
        }
    }

    // Speculative single-page and batched speculative tree decode (`DraftHead`)
    // must perform zero per-step heap allocations across additional decode steps.
    let packed = std::path::Path::new("artifacts/packed");
    if packed.join("falcon-ocr-v1.5-int16-g64.safetensors").is_file() {
        let q_model =
            Arc::new(Model::load_packed(packed.join("falcon-ocr-v1.5-int16-g64.safetensors"), false).unwrap());
        let dir = tempfile::tempdir().unwrap();
        let p0 = dir.path().join("p0.png");
        let p1 = dir.path().join("p1.png");
        image.save(&p0).unwrap();
        image.save(&p1).unwrap();
        // Every runner below has a pool of four threads and a decode team of
        // two. The pool hands a page to any of its threads, so the warm-up
        // page and a measured one may decode on different threads: the
        // runner reserves each thread's scratch before its decode window.
        let make_spec_runner = |draft_confidence: f32, threads: usize| {
            let cfg = falcon_ocr::auto::with_default_draft_head(
                RunnerConfig {
                    threads,
                    batch_size: 2,
                    decode_threads: falcon_ocr::DecodeThreads::Fixed(threads.min(2)),
                    draft_confidence,
                    document_drafts: false,
                    ..RunnerConfig::default()
                },
                packed,
                Some(falcon_ocr::Mode::NearExact),
                false,
            );
            Runner::new(q_model.clone(), packed, cfg).unwrap()
        };
        let spec_runner = make_spec_runner(0.35, 4);
        let short_opts = GenerationOptions {
            max_dimension: 256,
            max_new_tokens: 6,
            ..Default::default()
        };
        // Warm up runner/thread-local pools.
        spec_runner.recognize(&image, &options).unwrap();

        let _ = spec_runner
            .recognize_with_trace(&image, &short_opts, &mut Probe)
            .unwrap();
        ACTIVE.store(false, Ordering::SeqCst);
        let calls_short_single = CALLS.load(Ordering::SeqCst);

        let res_long = spec_runner.recognize_with_trace(&image, &options, &mut Probe).unwrap();
        ACTIVE.store(false, Ordering::SeqCst);
        let calls_long_single = CALLS.load(Ordering::SeqCst);
        assert_eq!(res_long.output_tokens, 17);
        assert_eq!(
            calls_long_single, calls_short_single,
            "single-page speculative decode allocated per step ({calls_short_single} vs {calls_long_single})"
        );

        // Test multi-worker continuous batching (`threads = 4`, 2-worker `DecodeTeam`)
        // directly around `Rows::step()`: `draft_confidence = 0.25` proposes speculative
        // trees (`verifies > 0`), whereas `draft_confidence = 1.0` sets both tree node
        // floors to `1.0` so the head never drafts (`verifies == 0`, 16 one-token steps)
        // while `draft_roots_batch` and `flush_pending_draft_feeds` still run every step.
        #[derive(Default)]
        struct BatchStepProbe {
            steps: usize,
            verifies: usize,
        }
        impl Trace for BatchStepProbe {
            fn enabled(&self) -> bool {
                false
            }
            fn tensor(&mut self, _: &str, _: &[usize], _: &[f32]) -> anyhow::Result<()> {
                unreachable!()
            }
            fn decode_start(&mut self) {
                ACTIVE.store(true, Ordering::SeqCst);
            }
            fn decode_step(&mut self, rows: usize, _: f64, _: usize) {
                self.steps += 1;
                self.verifies += usize::from(rows > 2);
            }
            fn decode_end(&mut self) {
                ACTIVE.store(false, Ordering::SeqCst);
            }
        }

        let fast_batch_runner = make_spec_runner(0.25, 4);
        let strict_batch_runner = make_spec_runner(1.0, 4);
        // Warm up runner/decode-worker thread-local pools on both paths.
        fast_batch_runner
            .recognize_files_streaming(&[&p0, &p1], &options, |_, _| std::ops::ControlFlow::Continue(()))
            .unwrap();
        strict_batch_runner
            .recognize_files_streaming(&[&p0, &p1], &options, |_, _| std::ops::ControlFlow::Continue(()))
            .unwrap();
        let measure_batch_streaming = |runner: &Runner| -> (usize, usize, usize, usize) {
            let mut probe = BatchStepProbe::default();
            CALLS.store(0, Ordering::SeqCst);
            BYTES.store(0, Ordering::SeqCst);
            let r = runner.recognize_files_streaming_step_trace(&[&p0, &p1], &options, &mut probe, |_, res| {
                assert_eq!(res.unwrap().output_tokens, 17);
                std::ops::ControlFlow::Continue(())
            });
            ACTIVE.store(false, Ordering::SeqCst);
            r.unwrap();
            (
                CALLS.load(Ordering::SeqCst),
                BYTES.load(Ordering::SeqCst),
                probe.steps,
                probe.verifies,
            )
        };
        let (calls_fast, bytes_fast, steps_fast, verifies_fast) = measure_batch_streaming(&fast_batch_runner);
        let (calls_strict, bytes_strict, steps_strict, verifies_strict) = measure_batch_streaming(&strict_batch_runner);
        assert!(
            verifies_fast > 0,
            "permissive batch runner must propose speculative trees (steps={steps_fast})"
        );
        assert_eq!(
            (steps_strict, verifies_strict),
            (16, 0),
            "confidence=1.0 batch runner must take 16 plain steps without drafting"
        );
        assert!(
            steps_strict > steps_fast,
            "strict runner must take more decode steps ({steps_strict} vs {steps_fast})"
        );
        assert_eq!(
            calls_fast, 0,
            "multi-worker batched tree decode allocated {bytes_fast} bytes across {calls_fast} calls ({steps_fast} steps)"
        );
        assert_eq!(
            calls_strict, 0,
            "multi-worker batched root-draft + plain decode allocated {bytes_strict} bytes across {calls_strict} calls ({steps_strict} steps)"
        );
    }

    // Probed margin path (`routed-margin-floor` on adaptive small-page decode) must
    // also perform zero warm heap allocations across both `Full` and `Screened` heads.
    let small_image = image::imageops::resize(&image, 256, 256, image::imageops::FilterType::Triangle);
    let adaptive_probed_opts = GenerationOptions {
        route: true,
        route_policy: falcon_ocr::RoutePolicy::Adaptive,
        max_new_tokens: 16,
        ..Default::default()
    };
    for head in [HeadMode::Full, HeadMode::Screened] {
        let mut probed_runner = Runner::new(
            model.clone(),
            "artifacts/model",
            RunnerConfig {
                threads: 4,
                head,
                repetition_stop: true,
                speculation: None,
                tuning: falcon_ocr::config::Tuning::from_pairs(["routed-margin-floor=0.1"]).unwrap(),
                ..RunnerConfig::reference()
            },
        )
        .unwrap();
        probed_runner.set_head_mode(head).unwrap();
        probed_runner.recognize(&small_image, &adaptive_probed_opts).unwrap();
        let res = probed_runner.recognize_with_trace(&small_image, &adaptive_probed_opts, &mut Probe);
        ACTIVE.store(false, Ordering::SeqCst);
        assert!(res.is_ok());
        assert_eq!(
            CALLS.load(Ordering::SeqCst),
            0,
            "probed FP32 {head:?}: {} bytes allocated during margin-probed decode",
            BYTES.load(Ordering::SeqCst)
        );
    }

    // When the packed W4 QAT model (`falcon-ocr-v1.5-int4-qat-g32.safetensors`) is
    // installed in `artifacts/packed`, verify zero warm heap allocations with
    // `strict_digits` + `routed_margin_floor` margin probing enabled across both
    // single-page/cohort decode (Screened + BF16 Full head) and batched speculative
    // `DraftHead` streaming.
    let w4_file = packed.join("falcon-ocr-v1.5-int4-qat-g32.safetensors");
    if w4_file.is_file() {
        let w4_model = Arc::new(Model::load_packed(&w4_file, false).unwrap());
        let w4_tuning =
            falcon_ocr::config::Tuning::from_pairs(["strict-digits=10", "routed-margin-floor=0.1"]).unwrap();
        for head in [HeadMode::Screened, HeadMode::Full] {
            let w4_runner = Runner::new(
                w4_model.clone(),
                packed,
                RunnerConfig {
                    threads: 4,
                    head,
                    repetition_stop: true,
                    speculation: None,
                    tuning: w4_tuning,
                    ..RunnerConfig::reference()
                },
            )
            .unwrap();
            w4_runner.recognize(&image, &options).unwrap();
            let single = w4_runner.recognize_with_trace(&image, &options, &mut Probe);
            ACTIVE.store(false, Ordering::SeqCst);
            assert!(single.unwrap().low_margin_digits.is_some());
            assert_eq!(
                CALLS.load(Ordering::SeqCst),
                0,
                "W4 {head:?} single decode allocated {} bytes with strict_digits probing",
                BYTES.load(Ordering::SeqCst)
            );

            let w4_batch = Runner::new(
                w4_model.clone(),
                packed,
                RunnerConfig {
                    threads: 4,
                    batch_size: 4,
                    head,
                    repetition_stop: true,
                    speculation: None,
                    tuning: w4_tuning,
                    ..RunnerConfig::reference()
                },
            )
            .unwrap();
            let pages = [image.clone(), image.clone(), image.clone(), image.clone()];
            w4_batch.recognize_batch(&pages, &options).unwrap();
            let batch_res = w4_batch.recognize_batch_with_trace(&pages, &options, &mut Probe);
            ACTIVE.store(false, Ordering::SeqCst);
            assert_eq!(batch_res.unwrap().len(), 4);
            assert_eq!(
                CALLS.load(Ordering::SeqCst),
                0,
                "W4 {head:?} batch decode allocated {} bytes with strict_digits probing",
                BYTES.load(Ordering::SeqCst)
            );
        }

        let dir = tempfile::tempdir().unwrap();
        let w0 = dir.path().join("w0.png");
        let w1 = dir.path().join("w1.png");
        image.save(&w0).unwrap();
        image.save(&w1).unwrap();
        let w4_spec_cfg = falcon_ocr::auto::with_default_draft_head(
            RunnerConfig {
                threads: 4,
                batch_size: 2,
                decode_threads: falcon_ocr::DecodeThreads::Fixed(2),
                draft_confidence: 0.45,
                document_drafts: false,
                tuning: w4_tuning,
                ..RunnerConfig::default()
            },
            packed,
            Some(falcon_ocr::Mode::W4),
            false,
        );
        let w4_spec_runner = Runner::new(w4_model, packed, w4_spec_cfg).unwrap();
        w4_spec_runner
            .recognize_files_streaming(&[&w0, &w1], &options, |_, _| std::ops::ControlFlow::Continue(()))
            .unwrap();

        #[derive(Default)]
        struct W4StepProbe;
        impl Trace for W4StepProbe {
            fn enabled(&self) -> bool {
                false
            }
            fn tensor(&mut self, _: &str, _: &[usize], _: &[f32]) -> anyhow::Result<()> {
                unreachable!()
            }
            fn decode_start(&mut self) {
                ACTIVE.store(true, Ordering::SeqCst);
            }
            fn decode_end(&mut self) {
                ACTIVE.store(false, Ordering::SeqCst);
            }
        }
        let mut w4_probe = W4StepProbe;
        CALLS.store(0, Ordering::SeqCst);
        BYTES.store(0, Ordering::SeqCst);
        let stream_res =
            w4_spec_runner.recognize_files_streaming_step_trace(&[&w0, &w1], &options, &mut w4_probe, |_, res| {
                assert!(res.unwrap().low_margin_digits.is_some());
                std::ops::ControlFlow::Continue(())
            });
        ACTIVE.store(false, Ordering::SeqCst);
        stream_res.unwrap();
        assert_eq!(
            CALLS.load(Ordering::SeqCst),
            0,
            "W4 speculative batched decode allocated {} bytes with strict_digits probing",
            BYTES.load(Ordering::SeqCst)
        );
    }
}
