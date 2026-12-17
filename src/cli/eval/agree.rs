//! `focr eval agree`: teacher-forced agreement of a profile with the tokens
//! of a reference `bench` report, and optionally the KL divergence from a
//! reference run's top-K log-probabilities.
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result, bail, ensure};
use clap::Args;

use super::{
    super::{run::check_options, sink},
    Session, check_images, digest, page_id, write_new,
};
use crate::GenerationOptions;

/// The flags of `eval agree`.
#[derive(Args)]
pub(crate) struct AgreeArgs {
    /// Evaluation page images.
    #[arg(required = true)]
    images: Vec<PathBuf>,
    /// `bench` report whose outputs supply the forced tokens.
    #[arg(long, value_name = "FILE")]
    reference: PathBuf,
    /// Forced steps per page (the reference output is truncated to this).
    #[arg(long, value_name = "N", default_value_t = 1024)]
    max_steps: usize,
    /// Maximum longer-side pixel bound.
    #[arg(long, value_name = "PX", default_value_t = 1536)]
    max_dimension: u32,
    /// Minimum shorter-side pixel bound.
    #[arg(long, value_name = "PX", default_value_t = 64)]
    min_dimension: u32,
    /// Where to write the JSON agreement report, which must not exist yet.
    #[arg(long, value_name = "FILE")]
    report: PathBuf,
    /// Write this run's top-K next-token log-probabilities per step
    /// (JSON), to score other profiles against (run it with FP32); the
    /// file must not exist yet.
    #[arg(long, value_name = "FILE")]
    dump_topk: Option<PathBuf>,
    /// Score KL(reference || this profile) per step against a
    /// `--dump-topk` file of the same pages and steps.
    #[arg(long, value_name = "FILE")]
    reference_topk: Option<PathBuf>,
}

/// One page of an `agree` run, as [`AgreeArgs::check`] found it in the
/// reference files before the model loaded.
pub(super) struct Page {
    /// The page's ID: the name of its image's folder.
    id: String,
    /// The reference tokens to force, cut to `--max-steps`.
    teacher: Vec<u32>,
    /// Its reference top-K lists (`--reference-topk`), one per step.
    top: Option<PageTopK>,
}

impl AgreeArgs {
    /// The images and reference files it reads and the files it writes.
    pub(super) fn files(&self) -> Vec<PathBuf> {
        let named = [&self.reference, &self.report];
        let optional = [&self.dump_topk, &self.reference_topk];
        let images = self.images.iter();
        images
            .chain(named)
            .chain(optional.into_iter().flatten())
            .cloned()
            .collect()
    }

    /// The options a page of `steps` forced tokens runs with.
    fn options(&self, steps: usize) -> GenerationOptions {
        GenerationOptions {
            max_new_tokens: steps,
            max_dimension: self.max_dimension,
            min_dimension: self.min_dimension,
            ..GenerationOptions::default()
        }
    }

    /// Refuse before the model loads what would fail once pages have run:
    /// a report or `--dump-topk` file that exists or cannot be made
    /// ([`sink::check_new_output`]), a dump that is the report, a missing
    /// image, options a page cannot run with, two
    /// images that share a page ID (the reference names a page by the
    /// folder of its image), and a reference report or `--reference-topk`
    /// file that is missing, unreadable or lacks a page or steps of it.
    /// The reference files are read here, once, and the pages with what
    /// they hold are returned for [`run`].
    pub(super) fn check(&self) -> Result<Vec<Page>> {
        sink::check_new_output("report", &self.report)?;
        if let Some(dump) = &self.dump_topk {
            sink::check_new_output("top-K dump", dump)?;
            ensure!(
                !sink::same_file(dump, &self.report),
                "the top-K dump and the report are one file"
            );
        }
        ensure!(
            self.reference.is_file(),
            "missing reference report {}",
            self.reference.display()
        );
        if let Some(path) = &self.reference_topk {
            ensure!(path.is_file(), "missing top-K reference {}", path.display());
        }
        check_images(&self.images)?;
        let mut seen = HashMap::new();
        for image in &self.images {
            let id = page_id(image);
            if let Some(first) = seen.insert(id.clone(), image) {
                bail!(
                    "{} and {} are both page {id:?}, the name of their folder, which is how the reference names a \
                     page: give each page a folder of its own",
                    first.display(),
                    image.display()
                );
            }
        }
        let forced = forced_tokens(&self.reference)?;
        let mut tops = self.reference_topk.as_deref().map(top_k_pages).transpose()?;
        let mut pages = Vec::with_capacity(self.images.len());
        for image in &self.images {
            let id = page_id(image);
            let ids = forced.get(&id).with_context(|| {
                format!(
                    "page {id} ({}) missing from the reference report {}",
                    image.display(),
                    self.reference.display()
                )
            })?;
            let teacher = ids[..ids.len().min(self.max_steps)].to_vec();
            ensure!(
                !teacher.is_empty(),
                "page {id} has no reference tokens to force: its reference output is empty, or --max-steps is 0"
            );
            check_options(&self.options(teacher.len())).with_context(|| format!("page {id}"))?;
            let top = match (tops.as_mut(), &self.reference_topk) {
                (Some(tops), Some(path)) => {
                    let top = tops
                        .remove(&id)
                        .with_context(|| format!("page {id} missing from the top-K reference {}", path.display()))?;
                    ensure!(
                        top.len() >= teacher.len(),
                        "top-K reference {} has {} steps of page {id}, fewer than the {} this run scores",
                        path.display(),
                        top.len(),
                        teacher.len()
                    );
                    Some(top)
                }
                _ => None,
            };
            pages.push(Page { id, teacher, top });
        }
        Ok(pages)
    }
}

/// Log-probabilities kept per step by `--dump-topk`.
const TOP_K: usize = 32;
/// One page's per-step top-K `(token id, log-probability)` lists.
type PageTopK = Vec<Vec<(u32, f32)>>;

/// `log softmax(logits)` in f64.
fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
    let sum: f64 = logits.iter().map(|&l| (l as f64 - max).exp()).sum();
    let lse = max + sum.ln();
    logits.iter().map(|&l| l as f64 - lse).collect()
}

/// KL(P || Q) with P given by its top-K `(id, log p)` and Q by full
/// log-probabilities; every other token is pooled into one tail bucket on
/// both sides (a lower bound on the full KL, identical for all candidates).
fn kl_topk(reference: &[(u32, f32)], log_q: &[f64]) -> f64 {
    let (mut kl, mut p_top, mut q_top) = (0.0, 0.0, 0.0);
    for &(id, log_p) in reference {
        let (log_p, log_q) = (log_p as f64, log_q[id as usize]);
        let p = log_p.exp();
        kl += p * (log_p - log_q);
        p_top += p;
        q_top += log_q.exp();
    }
    let (p_tail, q_tail) = ((1.0 - p_top).max(0.0), (1.0 - q_top).max(1e-300));
    if p_tail > 0.0 {
        kl += p_tail * (p_tail.ln() - q_tail.ln());
    }
    kl.max(0.0)
}

/// Collects the teacher-forced greedy choices of one page, and optionally
/// its top-K log-probabilities (dump) or KL against a reference (score).
#[derive(Default)]
struct Agreement {
    /// Teacher-forced steps evaluated on the current page.
    steps: usize,
    /// Steps `(step, forced, predicted)` where the greedy token differed.
    flips: Vec<(usize, u32, u32)>,
    /// Recorded top-K `(token_id, log_prob)` vectors when `--dump-topk` is set.
    dump: Option<Vec<Vec<(u32, f32)>>>,
    /// Reference top-K `(token_id, log_prob)` vectors when `--reference-topk` is set.
    reference: Option<Vec<Vec<(u32, f32)>>>,
    /// Per-step truncated `KL(reference || current)` values.
    kl: Vec<f64>,
}

impl crate::trace::Trace for Agreement {
    fn enabled(&self) -> bool {
        false
    }
    fn scores_teacher(&self) -> bool {
        true
    }
    fn teacher_step(&mut self, step: usize, forced: u32, predicted: u32) {
        self.steps += 1;
        if forced != predicted {
            self.flips.push((step, forced, predicted));
        }
    }
    fn teacher_logits(&mut self, step: usize, logits: &[f32]) {
        if self.dump.is_none() && self.reference.is_none() {
            return;
        }
        let log_q = log_softmax(logits);
        if let Some(dump) = &mut self.dump {
            let mut order: Vec<u32> = (0..log_q.len() as u32).collect();
            if order.len() > TOP_K {
                order.select_nth_unstable_by(TOP_K, |&a, &b| log_q[b as usize].total_cmp(&log_q[a as usize]));
                order.truncate(TOP_K);
            }
            let mut top: Vec<(u32, f32)> = order.iter().map(|&i| (i, log_q[i as usize] as f32)).collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            debug_assert_eq!(dump.len(), step);
            dump.push(top);
        }
        if let Some(reference) = &self.reference
            && let Some(top) = reference.get(step)
        {
            self.kl.push(kl_topk(top, &log_q));
        }
    }
    fn tensor(&mut self, _name: &str, _shape: &[usize], _data: &[f32]) -> Result<()> {
        Ok(())
    }
}

/// The forced tokens of each page of the `bench` report at `path`, by
/// page ID.
fn forced_tokens(report: &Path) -> Result<HashMap<String, Vec<u32>>> {
    let read = || -> Result<_> {
        let reference_report: serde_json::Value = serde_json::from_slice(&std::fs::read(report)?)?;
        let mut forced = HashMap::new();
        let inputs = reference_report["inputs"].as_array().context("reference inputs")?;
        let outputs = reference_report["samples"][0]["outputs"]
            .as_array()
            .context("reference outputs")?;
        ensure!(
            inputs.len() == outputs.len(),
            "reference has {} inputs but {} outputs",
            inputs.len(),
            outputs.len()
        );
        for (input, output) in inputs.iter().zip(outputs) {
            let path = PathBuf::from(input["path"].as_str().context("reference path")?);
            let ids = output["token_ids"]
                .as_array()
                .context("reference token_ids")?
                .iter()
                .map(|v| v.as_u64().map(|x| x as u32).context("token id"))
                .collect::<Result<Vec<u32>>>()?;
            let id = page_id(&path);
            // A page ID names a folder, so a second page of it would
            // silently replace the first one's tokens.
            ensure!(
                forced.insert(id.clone(), ids).is_none(),
                "it names page {id:?} (the folder of {}) twice, so its tokens cannot tell the pages apart",
                path.display()
            );
        }
        Ok(forced)
    };
    read().with_context(|| format!("reference report {}", report.display()))
}

/// The top-K lists of each page of the `--dump-topk` file at `path`, by
/// page ID.
fn top_k_pages(path: &Path) -> Result<HashMap<String, PageTopK>> {
    let read = || -> Result<_> {
        let value: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        Ok(serde_json::from_value(value["pages"].clone())?)
    };
    read().with_context(|| format!("top-K reference {}", path.display()))
}

/// `eval agree`: score every page against its forced tokens, write the
/// report (and the top-K dump) and print the totals.
pub(super) fn run(session: &Session<'_>, agree: &AgreeArgs, checked: Vec<Page>) -> Result<()> {
    let Session {
        model_args,
        opts,
        config,
        runner,
        profile,
        ..
    } = session;
    let AgreeArgs {
        images,
        reference,
        max_steps,
        report,
        dump_topk,
        reference_topk,
        ..
    } = agree;
    let mut dumped = serde_json::Map::new();
    let (mut kl_sum, mut kl_steps) = (0.0_f64, 0_usize);
    let started = Instant::now();
    let (mut total_steps, mut total_flips) = (0usize, 0usize);
    let mut pages = Vec::with_capacity(images.len());
    for (image, Page { id, teacher, top }) in images.iter().zip(checked) {
        let options = agree.options(teacher.len());
        let scored = top.is_some();
        let mut agreement = Agreement {
            dump: dump_topk.as_ref().map(|_| Vec::new()),
            reference: top,
            ..Agreement::default()
        };
        let t = Instant::now();
        runner.score_teacher_file(image, &teacher, &options, &mut agreement)?;
        if scored {
            ensure!(
                agreement.kl.len() == agreement.steps,
                "top-K reference for {id} has fewer steps than this run"
            );
        }
        let page_kl: f64 = agreement.kl.iter().sum();
        kl_sum += page_kl;
        kl_steps += agreement.kl.len();
        if let Some(dump) = agreement.dump.take() {
            dumped.insert(id.clone(), serde_json::to_value(dump)?);
        }
        let wall_ms = t.elapsed().as_secs_f64() * 1000.0;
        total_steps += agreement.steps;
        total_flips += agreement.flips.len();
        note!(
            "{id}: {} flips / {} steps, mean KL {:.3e} in {:.1}s",
            agreement.flips.len(),
            agreement.steps,
            page_kl / agreement.kl.len().max(1) as f64,
            wall_ms / 1000.0
        );
        pages.push(serde_json::json!({"page":id,"path":image,"steps":agreement.steps,
            "flips":agreement.flips.len(),
            "kl_mean":(!agreement.kl.is_empty()).then(|| page_kl / agreement.kl.len() as f64),
            "kl_max":agreement.kl.iter().copied().fold(None, |m: Option<f64>, x| Some(m.map_or(x, |m| m.max(x)))),
            "first_flip":agreement.flips.first().map(|f| f.0),
            "flip_steps":agreement.flips.iter().map(|f| serde_json::json!([f.0,f.1,f.2])).collect::<Vec<_>>(),
            "wall_ms":wall_ms}));
    }
    let per_thousand = 1000.0 * total_flips as f64 / total_steps.max(1) as f64;
    let kl_mean = (kl_steps > 0).then(|| kl_sum / kl_steps as f64);
    if let Some(path) = dump_topk {
        write_new(
            path,
            &serde_json::json!({"k":TOP_K,"profile":profile,"model_file":model_args.model_file,
            "max_steps":max_steps,"pages":dumped}),
        )
        .with_context(|| format!("write {}", path.display()))?;
    }
    let report_value = serde_json::json!({"schema":"falcon-ocr-attempt3-agree-v1","profile":profile,
        "model_file":model_args.model_file,"reference":reference,"w8_artifact":model_args.w8_artifact,"max_steps":max_steps,
        "exp_mode":format!("{:?}", config.exp),"tuning":config.tuning,
        "binary_sha256":digest(&std::env::current_exe()?)?,"threads":config.threads,"backend":config.backend,
        "steps":total_steps,"flips":total_flips,"flips_per_1000":per_thousand,
        "kl_mean":kl_mean,"reference_topk":reference_topk,"keep_fp32":opts.keep_fp32,
        "weights_bf16":opts.weights_bf16,
        "wall_ms":started.elapsed().as_secs_f64() * 1000.0,"pages":pages});
    write_new(report, &report_value).with_context(|| format!("write {}", report.display()))?;
    sink::print(format_args!(
        "{}\n",
        serde_json::json!({"report":report,"profile":profile,"steps":total_steps,
        "flips":total_flips,"flips_per_1000":per_thousand,"kl_mean":kl_mean})
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::args::Usage;

    /// A folder of page images and reference files for [`AgreeArgs`].
    struct Case {
        dir: tempfile::TempDir,
    }

    impl Case {
        fn new() -> Self {
            Self {
                dir: tempfile::tempdir().unwrap(),
            }
        }

        /// A file `name` under `folder` of the case, holding `bytes`.
        fn file(&self, name: &str, bytes: &[u8]) -> PathBuf {
            let path = self.dir.path().join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, bytes).unwrap();
            path
        }

        /// A page image in `folder`.
        fn page(&self, folder: &str) -> PathBuf {
            self.file(&format!("{folder}/p.png"), b"")
        }

        /// A `bench` report whose pages `images` each have `tokens` tokens.
        fn reference(&self, images: &[&PathBuf], tokens: usize) -> PathBuf {
            let inputs: Vec<_> = images.iter().map(|path| serde_json::json!({"path": path})).collect();
            let outputs: Vec<_> = images
                .iter()
                .map(|_| serde_json::json!({"token_ids": (0..tokens).collect::<Vec<_>>()}))
                .collect();
            let report = serde_json::json!({"inputs": inputs, "samples": [{"outputs": outputs}]});
            self.file("reference.json", report.to_string().as_bytes())
        }

        /// A `--dump-topk` file with `(page ID, steps)` pages.
        fn top_k(&self, pages: &[(&str, usize)]) -> PathBuf {
            let pages: serde_json::Map<_, _> = pages
                .iter()
                .map(|(id, steps)| {
                    (
                        (*id).to_owned(),
                        serde_json::json!(vec![vec![(1_u32, -0.5_f32)]; *steps]),
                    )
                })
                .collect();
            self.file(
                "topk.json",
                serde_json::json!({"k": 32, "pages": pages}).to_string().as_bytes(),
            )
        }

        fn args(&self, images: &[&PathBuf], reference: PathBuf) -> AgreeArgs {
            AgreeArgs {
                images: images.iter().map(|&path| path.clone()).collect(),
                reference,
                max_steps: 1024,
                max_dimension: 1536,
                min_dimension: 64,
                report: self.dir.path().join("report.json"),
                dump_topk: None,
                reference_topk: None,
            }
        }
    }

    #[test]
    fn a_top_k_dump_is_a_new_file_that_is_not_the_report() {
        let case = Case::new();
        let page = case.page("d1");
        let reference = case.reference(&[&page], 3);
        let check = |dump: Option<&str>| {
            AgreeArgs {
                dump_topk: dump.map(|dump| case.dir.path().join(dump)),
                ..case.args(&[&page], reference.clone())
            }
            .check()
        };
        check(None).unwrap();
        check(Some("dump.json")).unwrap();
        // Either would fail only after the run, with the report unwritten.
        let error = check(Some("./report.json")).err().unwrap().to_string();
        assert_eq!(error, "the top-K dump and the report are one file");
        case.file("old.json", b"");
        let error = check(Some("old.json")).err().unwrap().to_string();
        assert_eq!(error, "top-K dump already exists");
    }

    /// The pages come back with their reference tokens cut to
    /// `--max-steps`, and their top-K lists when there is a file.
    #[test]
    fn the_reference_files_are_read_once_and_cut_to_the_pages() {
        let case = Case::new();
        let (d1, d2) = (case.page("d1"), case.page("d2"));
        let reference = case.reference(&[&d1, &d2], 5);
        let mut args = AgreeArgs {
            max_steps: 3,
            ..case.args(&[&d2, &d1], reference)
        };
        let pages = args.check().unwrap();
        let ids: Vec<_> = pages
            .iter()
            .map(|page| (page.id.as_str(), page.teacher.len()))
            .collect();
        assert_eq!(ids, [("d2", 3), ("d1", 3)]);
        assert!(pages.iter().all(|page| page.top.is_none()));
        args.reference_topk = Some(case.top_k(&[("d1", 3), ("d2", 9), ("other", 1)]));
        let pages = args.check().unwrap();
        assert_eq!(
            pages
                .iter()
                .map(|page| page.top.as_ref().unwrap().len())
                .collect::<Vec<_>>(),
            [9, 3]
        );
    }

    #[test]
    fn a_reference_has_one_output_for_every_input() {
        let case = Case::new();
        let page = case.page("d1");
        for outputs in [
            serde_json::json!([]),
            serde_json::json!([{"token_ids": [1]}, {"token_ids": [2]}]),
        ] {
            let reference = case.file(
                "reference.json",
                serde_json::json!({
                    "inputs": [{"path": page}],
                    "samples": [{"outputs": outputs}]
                })
                .to_string()
                .as_bytes(),
            );
            let error = format!("{:#}", case.args(&[&page], reference).check().err().unwrap());
            assert!(error.contains("reference has 1 inputs but"), "{error}");
        }
    }

    #[test]
    fn top_k_accepts_vocabularies_no_larger_than_k() {
        use crate::trace::Trace;

        for size in [0, 1, TOP_K, TOP_K + 1] {
            let mut agreement = Agreement {
                steps: 0,
                flips: Vec::new(),
                dump: Some(Vec::new()),
                reference: None,
                kl: Vec::new(),
            };
            let logits: Vec<_> = (0..size).map(|i| i as f32).collect();
            agreement.teacher_logits(0, &logits);
            let top = &agreement.dump.unwrap()[0];
            assert_eq!(top.len(), size.min(TOP_K));
            assert_eq!(top.first().map(|&(id, _)| id), size.checked_sub(1).map(|id| id as u32));
        }
    }

    /// Everything that `run` would find after the load, and after earlier
    /// pages were scored, is refused first, naming the file.
    #[test]
    fn a_reference_that_lacks_a_page_is_refused_before_any_page_runs() {
        let case = Case::new();
        let (d1, d2, d3) = (case.page("d1"), case.page("d2"), case.page("d3"));
        let reference = case.reference(&[&d1, &d2], 4);
        let error = |args: AgreeArgs| format!("{:#}", args.check().err().unwrap());
        let message = error(case.args(&[&d1, &d2, &d3], reference.clone()));
        assert!(message.contains("page d3"), "{message}");
        assert!(message.contains("reference.json"), "{message}");
        let message = error(case.args(&[&d1], case.dir.path().join("none.json")));
        assert!(message.contains("none.json"), "{message}");
        let mut args = case.args(&[&d1, &d2], reference.clone());
        args.reference_topk = Some(case.dir.path().join("absent-topk.json"));
        let message = error(args);
        assert!(message.contains("absent-topk.json"), "{message}");
        let mut args = case.args(&[&d1, &d2], reference.clone());
        args.reference_topk = Some(case.top_k(&[("d1", 4)]));
        let message = error(args);
        assert!(
            message.contains("page d2 missing from the top-K reference"),
            "{message}"
        );
        assert!(message.contains("topk.json"), "{message}");
        let mut args = case.args(&[&d1], reference.clone());
        args.reference_topk = Some(case.top_k(&[("d1", 2)]));
        let message = error(args);
        assert!(message.contains("2 steps of page d1, fewer than the 4"), "{message}");
        let torn = case.file("torn.json", b"{");
        let message = error(case.args(&[&d1], torn));
        assert!(message.contains("torn.json"), "{message}");
    }

    /// A page is named by the folder of its image, so two images that
    /// share it would share one reference entry (and one dump entry).
    #[test]
    fn two_pages_that_share_an_id_are_refused() {
        let case = Case::new();
        let (a, b) = (case.page("a/d1"), case.page("b/d1"));
        let reference = case.reference(&[&a], 4);
        let message = case.args(&[&a, &b], reference).check().err().unwrap().to_string();
        assert!(message.contains("are both page \"d1\""), "{message}");
        let message = case
            .args(&[&a], case.reference(&[&a, &b], 4))
            .check()
            .err()
            .map(|error| format!("{error:#}"))
            .unwrap();
        assert!(message.contains("names page \"d1\""), "{message}");
        assert!(message.contains("twice"), "{message}");
    }

    /// The options of a page are checked like `bench`'s, before the load.
    #[test]
    fn options_no_page_can_run_with_are_refused_before_the_load() {
        let case = Case::new();
        let page = case.page("d1");
        let reference = case.reference(&[&page], 4);
        let refused = |args: AgreeArgs| args.check().err().unwrap();
        let args = AgreeArgs {
            max_dimension: 1000,
            ..case.args(&[&page], reference.clone())
        };
        assert!(format!("{:#}", refused(args)).contains("max_dimension must be a multiple of 16"));
        let args = AgreeArgs {
            max_steps: 0,
            ..case.args(&[&page], reference.clone())
        };
        let message = format!("{:#}", refused(args));
        assert!(
            message.contains("page d1 has no reference tokens to force"),
            "{message}"
        );
        let long = case.reference(&[&page], 17000);
        let args = AgreeArgs {
            max_steps: 20000,
            ..case.args(&[&page], long)
        };
        let message = format!("{:#}", refused(args));
        assert!(
            message.contains("page d1: max_new_tokens must be in 1..=16383"),
            "{message}"
        );
        let args = AgreeArgs {
            min_dimension: 2000,
            ..case.args(&[&page], reference)
        };
        assert!(refused(args).is::<Usage>());
    }
}
