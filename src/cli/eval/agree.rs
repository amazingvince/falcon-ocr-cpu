//! `focr eval agree`: teacher-forced agreement of a profile with the tokens
//! of a reference `bench` report, and optionally the KL divergence from a
//! reference run's top-K log-probabilities.
use std::{collections::HashMap, path::PathBuf, time::Instant};

use anyhow::{Context, Result, ensure};
use clap::Args;

use super::{super::sink, Session, check_images, digest, page_id, write_new};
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

    /// Refuse an existing report, an existing `--dump-topk` file or one that
    /// is the report, a missing reference report and a missing image before
    /// the model loads.
    pub(super) fn check(&self) -> Result<()> {
        ensure!(!self.report.exists(), "report already exists");
        if let Some(dump) = &self.dump_topk {
            ensure!(!dump.exists(), "top-K dump already exists");
            ensure!(
                !sink::same_file(dump, &self.report),
                "the top-K dump and the report are one file"
            );
        }
        ensure!(self.reference.is_file(), "missing reference report");
        check_images(&self.images)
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
            order.select_nth_unstable_by(TOP_K, |&a, &b| log_q[b as usize].total_cmp(&log_q[a as usize]));
            let mut top: Vec<(u32, f32)> = order[..TOP_K].iter().map(|&i| (i, log_q[i as usize] as f32)).collect();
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
fn forced_tokens(path: &std::path::Path) -> Result<HashMap<String, Vec<u32>>> {
    let reference_report: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let mut forced = HashMap::new();
    let inputs = reference_report["inputs"].as_array().context("reference inputs")?;
    let outputs = reference_report["samples"][0]["outputs"]
        .as_array()
        .context("reference outputs")?;
    for (input, output) in inputs.iter().zip(outputs) {
        let path = PathBuf::from(input["path"].as_str().context("reference path")?);
        let ids = output["token_ids"]
            .as_array()
            .context("reference token_ids")?
            .iter()
            .map(|v| v.as_u64().map(|x| x as u32).context("token id"))
            .collect::<Result<Vec<u32>>>()?;
        forced.insert(page_id(&path), ids);
    }
    Ok(forced)
}

/// `eval agree`: score every page against its forced tokens, write the
/// report (and the top-K dump) and print the totals.
pub(super) fn run(session: &Session<'_>, agree: &AgreeArgs) -> Result<()> {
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
        max_dimension,
        min_dimension,
        report,
        dump_topk,
        reference_topk,
    } = agree;
    let reference_top: Option<HashMap<String, PageTopK>> = match reference_topk {
        Some(path) => {
            let value: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
            Some(serde_json::from_value(value["pages"].clone())?)
        }
        None => None,
    };
    let mut dumped = serde_json::Map::new();
    let (mut kl_sum, mut kl_steps) = (0.0_f64, 0_usize);
    let forced = forced_tokens(reference)?;
    let started = Instant::now();
    let (mut total_steps, mut total_flips) = (0usize, 0usize);
    let mut pages = Vec::with_capacity(images.len());
    for image in images {
        let id = page_id(image);
        let ids = forced
            .get(&id)
            .with_context(|| format!("page {id} missing from the reference report"))?;
        let teacher = &ids[..ids.len().min(*max_steps)];
        let options = GenerationOptions {
            max_new_tokens: teacher.len(),
            max_dimension: *max_dimension,
            min_dimension: *min_dimension,
            ..GenerationOptions::default()
        };
        let mut agreement = Agreement {
            dump: dump_topk.as_ref().map(|_| Vec::new()),
            reference: match &reference_top {
                Some(pages) => Some(
                    pages
                        .get(&id)
                        .with_context(|| format!("page {id} missing from the top-K reference"))?
                        .clone(),
                ),
                None => None,
            },
            ..Agreement::default()
        };
        let t = Instant::now();
        runner.score_teacher_file(image, teacher, &options, &mut agreement)?;
        if reference_top.is_some() {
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
    sink::print_line(
        serde_json::json!({"report":report,"profile":profile,"steps":total_steps,
        "flips":total_flips,"flips_per_1000":per_thousand,"kl_mean":kl_mean}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_top_k_dump_is_a_new_file_that_is_not_the_report() {
        let dir = tempfile::tempdir().unwrap();
        let file = |name: &str| {
            let path = dir.path().join(name);
            std::fs::write(&path, b"").unwrap();
            path
        };
        let check = |dump: Option<&str>| {
            AgreeArgs {
                images: vec![file("page.png")],
                reference: file("reference.json"),
                max_steps: 1,
                max_dimension: 1536,
                min_dimension: 64,
                report: dir.path().join("report.json"),
                dump_topk: dump.map(|dump| dir.path().join(dump)),
                reference_topk: None,
            }
            .check()
        };
        check(None).unwrap();
        check(Some("dump.json")).unwrap();
        // Either would fail only after the run, with the report unwritten.
        let error = check(Some("./report.json")).unwrap_err().to_string();
        assert_eq!(error, "the top-K dump and the report are one file");
        // Also through a folder that does not exist.
        let error = check(Some("x/../report.json")).unwrap_err().to_string();
        assert_eq!(error, "the top-K dump and the report are one file");
        file("old.json");
        let error = check(Some("old.json")).unwrap_err().to_string();
        assert_eq!(error, "top-K dump already exists");
    }
}
