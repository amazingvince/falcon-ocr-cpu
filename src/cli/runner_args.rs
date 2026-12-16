//! The runner flags of every `focr` command, `eval` included, and their
//! layering over a base configuration.
use anyhow::Result;
use clap::{ArgAction, Args};

use super::args::number_in;
use crate::{
    auto,
    config::{Backend, BatchSize, DecodeThreads, Drafter, ExpMode, HeadMode, RunnerConfig, Speculation, Tuning},
};

/// Runner flags of every command. Every flag is optional: an unset flag keeps
/// the base configuration's value ([`RunnerConfig::default`] for
/// recognition, [`RunnerConfig::reference`] for traces and `eval`). Help
/// heading: Performance, except `--stop-repetition` under Recognition, as it
/// changes the output; none shows under `-h`.
#[derive(Args, Clone, Debug, Default)]
#[command(next_help_heading = "Performance")]
pub(crate) struct RunnerArgs {
    // Not bounded by the parser: no upper limit is known below what the host
    // lets Rayon create, so a count it cannot create fails when the runner
    // builds its pool. The checks that compare other counts with the pool
    // read its resolved size (`cpu::pool_threads`).
    /// Prefill and pool threads [default: RAYON_NUM_THREADS, else all logical
    /// CPUs; 16 under `eval`].
    #[arg(long, value_name = "N", global = true, hide_short_help = true)]
    pub(crate) threads: Option<usize>,
    /// Kernels: `auto` takes the fastest this CPU runs (AVX-512F / AVX2 decode,
    /// AVX-512 prefill tiles, BF16 prefill attention and VNNI INT16 projections
    /// where present, NEON on aarch64). `avx2` selects 8-lane FP32 attention and
    /// AVX2 panels. `scalar` is for debugging [default: auto].
    #[arg(long, value_enum, global = true, hide_short_help = true)]
    pub(crate) backend: Option<Backend>,
    /// Requests decoded jointly: `1..=12`, or `auto` to size concurrency from
    /// this host's CPU cores, available RAM, and model footprint [default: 1;
    /// `auto` under `run --adaptive`].
    #[arg(long, value_name = "N|auto", global = true, hide_short_help = true)]
    pub(crate) batch_size: Option<BatchSize>,
    /// FP32 greedy head [default: screened for recognition, full for traces
    /// and `eval`]: `screened` selects the same tokens as `full`
    /// through an exact INT8 screen (53 MB extra); traces always record full
    /// logits.
    #[arg(long, value_enum, global = true, hide_short_help = true)]
    pub(crate) head: Option<HeadMode>,
    /// Stop a page once it repeats a cycle of at most 128 tokens for at
    /// least max(256, 4 * cycle) tokens, or a cycle of at most 128 tokens (a
    /// number counting as one) in which only numbers change, each by a fixed
    /// step, 128 times over at least 256 tokens
    /// (finish_reason "repetition"); output up to that step is unchanged
    /// [default: on for recognition, off for traces and `eval`].
    /// `--stop-repetition=false` lets loops run to --max-new-tokens.
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true",
        action = ArgAction::Set,
        global = true,
        help_heading = "Recognition",
        hide_short_help = true
    )]
    pub(crate) stop_repetition: Option<bool>,
    /// Decode threads: a number, `pool` (as many as --threads) or `auto`
    /// [default: auto for recognition, pool for traces and `eval`]. Decode is
    /// memory-bound, so past bandwidth saturation extra threads and SMT
    /// siblings only contend; `auto` times a few team sizes on the first
    /// decode steps and keeps the smallest within 2% of the fastest (tokens
    /// never depend on it). Prefill uses every thread in --threads, except
    /// that `run --pipeline` prefills the next page on a second pool
    /// (--prefill-threads, by default the threads the team leaves).
    #[arg(long, value_name = "N|pool|auto", global = true, hide_short_help = true)]
    pub(crate) decode_threads: Option<DecodeThreads>,
    /// Speculative decoding: verify up to N tokens drafted from earlier output
    /// in one step (0 = off, at most 7) [default: 4 for recognition, off for
    /// traces and `eval`]. Every verified token is the model's own greedy
    /// choice, so outputs are unchanged. Drafting switches itself off while
    /// drafts are rejected too often to pay (normal text) and on for
    /// repetitive output (tables, loops). Pages decoded together share the
    /// 12 rows of each step between their tokens and drafts.
    #[arg(
        long,
        value_name = "N",
        value_parser = number_in(0..=*Speculation::MAX_DRAFTS.end()),
        global = true,
        hide_short_help = true
    )]
    pub(crate) speculate: Option<usize>,
    /// Minimum n-gram match in the earlier output for a draft [default: 2].
    #[arg(
        long,
        value_name = "N",
        value_parser = number_in(Speculation::MIN_MATCHES),
        global = true,
        hide_short_help = true
    )]
    pub(crate) speculate_min_match: Option<usize>,
    /// Treat the images of one run as pages of one document: drafts may also
    /// continue full 4-token matches from earlier pages (running headers,
    /// names, repeated table headers). Outputs are unchanged [default: on for
    /// recognition, off for traces and `eval`].
    #[arg(
        long,
        value_name = "BOOL",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "true",
        action = ArgAction::Set,
        global = true,
        hide_short_help = true
    )]
    pub(crate) document_drafts: Option<bool>,
    /// A trained draft head file for speculative decoding
    /// (`research/draft-head`); selects `--drafter head` unless set.
    #[arg(long, value_name = "FILE", global = true, hide_short_help = true)]
    pub(crate) draft_head: Option<std::path::PathBuf>,
    /// Draft source: `ngram` (matches in earlier output), `head` (the
    /// --draft-head model; without it, the mode's published head beside the
    /// weights, except under `eval`) or `both` (n-gram matches first)
    /// [default: head with --draft-head, otherwise ngram]. Recognition also
    /// drafts from the published head when neither --drafter nor
    /// --draft-head is set and the head is there. Outputs are unchanged.
    #[arg(long, value_enum, global = true, hide_short_help = true)]
    pub(crate) drafter: Option<Drafter>,
    /// The draft head drafts while its top token's probability is at least
    /// this [default: 0.35, the best of 0.25-0.6 on calibration pages; 0.45
    /// in w4 mode].
    #[arg(
        long,
        value_name = "P",
        value_parser = number_in(RunnerConfig::DRAFT_CONFIDENCES),
        global = true,
        hide_short_help = true
    )]
    pub(crate) draft_confidence: Option<f32>,
    /// Online prefill exp on x86: `fast` (polynomial, the recognition
    /// default) or `exact` (platform expf, which traces use). Static softmax
    /// and NEON keep their polynomial exp with either setting.
    #[arg(long, value_enum, hide = true, global = true)]
    pub(crate) exp: Option<ExpMode>,
    /// Experiment knobs as `key=value`, repeatable:
    /// `prefill-bf16=off|attention`, `prefill-projections=fp32|i16`,
    /// `prefill-softmax=online|static`, `prefill-softmax-fp32=online|static`,
    /// `split-chunks=1..4`, `phases=1`, `prefill-profile=1`,
    /// `draft-backoff=N`, `draft-window=N`, `draft-kv=f32|q8`,
    /// `draft-gate=token|path`, `decode-exp=exact|fast`,
    /// `routed-margin-floor=N`, `strict-digits=N` and `kv-layers=0,3` (docs/DEVELOPMENT.md).
    #[arg(
        long = "tune",
        value_name = "KEY=VALUE",
        value_parser = tune,
        hide = true,
        global = true
    )]
    pub(crate) tune: Vec<String>,
}

/// A `--tune` pair that [`Tuning::set`] takes, as given.
fn tune(pair: &str) -> Result<String, String> {
    Tuning::default()
        .set(pair)
        .map(|()| pair.to_owned())
        .map_err(|error| format!("{error:#}"))
}

impl RunnerArgs {
    /// `base` with every set flag layered on top.
    pub(crate) fn apply(&self, base: RunnerConfig) -> Result<RunnerConfig> {
        let min_match = self
            .speculate_min_match
            .or(base.speculation.map(|s| s.min_match))
            .unwrap_or(2);
        let speculation = match self.speculate {
            Some(0) => None,
            Some(max_draft) => Some(Speculation { max_draft, min_match }),
            None => base.speculation.map(|s| Speculation { min_match, ..s }),
        };
        let batch_size = match self.batch_size {
            Some(BatchSize::Fixed(n)) => n,
            Some(BatchSize::Auto) | None => base.batch_size,
        };
        let config = RunnerConfig {
            threads: self.threads.unwrap_or(base.threads),
            backend: self.backend.unwrap_or(base.backend),
            batch_size,
            head: self.head.unwrap_or(base.head),
            repetition_stop: self.stop_repetition.unwrap_or(base.repetition_stop),
            decode_threads: self.decode_threads.unwrap_or(base.decode_threads),
            speculation,
            document_drafts: self.document_drafts.unwrap_or(base.document_drafts),
            drafter: self.drafter.unwrap_or(if self.draft_head.is_some() {
                Drafter::Head
            } else {
                base.drafter
            }),
            draft_head: self.draft_head.clone().or(base.draft_head.clone()),
            draft_confidence: self.draft_confidence.unwrap_or(base.draft_confidence),
            exp: self.exp.unwrap_or(base.exp),
            tuning: Tuning::from_pairs(&self.tune)?,
            ..base
        };
        // `auto` before the weights are known; the commands size it again
        // once they are.
        Ok(RunnerConfig {
            batch_size: auto::auto_batch_size(&config, self.batch_size, false, None, None).unwrap_or(batch_size),
            ..config
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Test {
        #[command(flatten)]
        runner: RunnerArgs,
    }

    #[test]
    fn unset_flags_keep_the_base_and_set_flags_override_it() {
        let none = Test::parse_from(["t"]).runner.apply(RunnerConfig::default()).unwrap();
        let auto = RunnerConfig::default();
        assert_eq!(none.threads, auto.threads);
        assert_eq!(none.head, auto.head);
        assert_eq!(none.speculation, auto.speculation);
        assert_eq!(none.repetition_stop, auto.repetition_stop);
        let reference = Test::parse_from(["t"]).runner.apply(RunnerConfig::reference()).unwrap();
        assert_eq!(reference.head, RunnerConfig::reference().head);
        assert!(reference.speculation.is_none() && !reference.repetition_stop);
        let set = Test::parse_from([
            "t",
            "--threads",
            "3",
            "--stop-repetition=false",
            "--speculate",
            "2",
            "--speculate-min-match",
            "3",
            "--decode-threads",
            "pool",
            "--tune",
            "phases=1",
        ])
        .runner
        .apply(RunnerConfig::default())
        .unwrap();
        assert_eq!(set.threads, 3);
        assert!(!set.repetition_stop);
        assert_eq!(
            set.speculation,
            Some(Speculation {
                max_draft: 2,
                min_match: 3
            })
        );
        assert_eq!(set.decode_threads, DecodeThreads::Pool);
        assert!(set.tuning.phases);
        // Bare boolean flags mean true; `--speculate 0` turns speculation off.
        let bare = Test::parse_from(["t", "--stop-repetition", "--document-drafts", "--speculate", "0"])
            .runner
            .apply(RunnerConfig::reference())
            .unwrap();
        assert!(bare.repetition_stop && bare.document_drafts && bare.speculation.is_none());
    }

    /// The `--tune` help names every knob the parser accepts (the parser's
    /// own list, from its unknown-knob error), each with a value it takes.
    #[test]
    fn the_tune_help_lists_every_knob() {
        use clap::CommandFactory;
        let command = Test::command();
        let tune = command.get_arguments().find(|arg| arg.get_id() == "tune").unwrap();
        let help = tune.get_help().unwrap().to_string();
        let error = Tuning::default().set("unknown=1").unwrap_err().to_string();
        let keys = error.split_once('(').unwrap().1.trim_end_matches(')');
        for key in keys.split(", ") {
            let start = help
                .find(&format!("`{key}="))
                .unwrap_or_else(|| panic!("--tune help misses {key}: {help}"));
            let example = &help[start + 1..];
            let example = &example[..example.find('`').unwrap()];
            // The first listed value, with N as a number.
            let value = example
                .split_once('=')
                .unwrap()
                .1
                .split(['|', '.'])
                .next()
                .unwrap()
                .replace('N', "2");
            Tuning::default()
                .set(&format!("{key}={value}"))
                .unwrap_or_else(|error| panic!("{key}={value}: {error}"));
        }
    }
}
