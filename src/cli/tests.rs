//! Unit tests for `focr` CLI configuration, `DeferredEscalation` isolation,
//! `split_exact` eligibility, and `PageSlot` error flushing.
use std::path::PathBuf;

use super::{
    args::{self, Action, Cli, Format, ProductCommand},
    escalate::deferred_escalation,
    product,
    run::{
        RunSettings, check_sizes, run_settings,
        slots::{
            PageSlot, Report, emit_result, flush_leading_slots, keep_writable_escalations, settle, take_over_held,
        },
        unmatched_resume,
    },
    run_args::RunArgs,
    sink::{Out, Sink},
};
use crate::{
    AdaptivePipeline, DecodeThreads, Drafter, Mode, OcrResult, Pipeline, RunnerConfig,
    auto::{DRAFT_HEAD_FILE, DRAFT_HEAD_W4_FILE, WeightsPlan},
    book::Summary,
    diag::{self, Level},
    model::WeightsSource,
    quant::Profile,
};
use product::apply_mode_defaults;

/// A sink that shows each page's JSON record on `w`, as `run --json` does
/// on a pipe, with `records` as the `--records` file.
fn json_sink<W: std::io::Write>(w: W, records: Option<std::fs::File>) -> Sink<W> {
    let out = Out::Write {
        w,
        file: None,
        form_feeds: true,
    };
    Sink::new(out, Format::Json, records, None)
}

/// A parsed product command line: its flags and its command.
struct Parsed {
    /// The flags.
    cli: Cli,
    /// The product command.
    command: ProductCommand,
}

fn parse(arguments: &[&str]) -> Parsed {
    match args::parse(std::iter::once("focr").chain(arguments.iter().copied())) {
        Ok((cli, Action::Product { command, .. })) => Parsed { cli, command },
        Ok((_, Action::Eval(_))) => panic!("not a product command"),
        Err(error) => panic!("{arguments:?}: {error}"),
    }
}

/// [`product::runner_config`] of the product command `parsed`.
fn runner_config(parsed: &Parsed) -> anyhow::Result<RunnerConfig> {
    product::runner_config(&parsed.cli, &parsed.command)
}

/// [`product::compute_split_exact`] of the product command `parsed`.
fn compute_split_exact(parsed: &Parsed) -> bool {
    product::compute_split_exact(&parsed.cli, &parsed.command)
}

/// The `run` arguments of `parsed`.
fn run_args(parsed: &Parsed) -> &RunArgs {
    match &parsed.command {
        ProductCommand::Run(run) => run,
        _ => panic!("not a run command"),
    }
}

/// [`run_settings`] of the `run` command `parsed`.
fn settings(parsed: &Parsed) -> anyhow::Result<RunSettings> {
    run_settings(run_args(parsed))
}

/// Every `run` flag that changes a page or the pipeline reaches the
/// options, the pipeline or the runner configuration: a flag dropped on
/// the way would change the output without an error.
#[test]
fn run_flags_reach_the_options_the_pipeline_and_the_config() {
    let cli = parse(&[
        "--batch-size",
        "3",
        "--decode-threads",
        "1",
        "run",
        "page.png",
        "--max-new-tokens",
        "24",
        "--min-dimension",
        "32",
        "--max-dimension",
        "auto",
        "--crop-margins=40",
        "--pipeline",
        "--prefill-threads",
        "1",
    ]);
    let (options, pipeline, adaptive) = settings(&cli).unwrap();
    assert_eq!(
        (options.max_new_tokens, options.fit_budget, options.min_dimension),
        (24, false, 32)
    );
    assert_eq!((options.max_dimension, options.route), (1536, true));
    assert_eq!(options.crop_margins, Some(40));
    assert_eq!(
        pipeline,
        Some(Pipeline {
            prefill_threads: Some(1)
        })
    );
    assert_eq!(adaptive, None);
    let config = runner_config(&cli).unwrap();
    assert_eq!((config.batch_size, config.decode_threads), (3, DecodeThreads::Fixed(1)));
    // Defaults: the fitted budget, no crop, no pipeline, one page at a time.
    let cli = parse(&["run", "page.png", "--max-dimension", "1024"]);
    let (options, pipeline, adaptive) = settings(&cli).unwrap();
    assert_eq!((options.max_new_tokens, options.fit_budget), (8192, true));
    assert_eq!(
        (options.max_dimension, options.route, options.crop_margins),
        (1024, false, None)
    );
    assert_eq!(pipeline, None);
    assert_eq!(adaptive, None);
    assert_eq!(runner_config(&cli).unwrap().batch_size, 1);
    // A bare --crop-margins keeps 24 pixels; --pipeline alone sizes its
    // second pool from the decode team.
    let cli = parse(&["run", "page.png", "--crop-margins", "--pipeline"]);
    let (options, pipeline, adaptive) = settings(&cli).unwrap();
    assert_eq!(options.crop_margins, Some(24));
    assert_eq!(pipeline, Some(Pipeline::default()));
    assert_eq!(adaptive, None);
    // --adaptive enables adaptive routing, crop-margins=24, and pipelined prefill.
    let cli = parse(&["run", "page.png", "--adaptive", "--prefill-threads", "4"]);
    let (options, pipeline, adaptive) = settings(&cli).unwrap();
    assert_eq!(options.max_dimension, 1536);
    assert!(options.route);
    assert_eq!(options.route_policy, crate::RoutePolicy::Adaptive);
    assert_eq!(options.crop_margins, Some(24));
    assert_eq!(
        pipeline,
        Some(Pipeline {
            prefill_threads: Some(4)
        })
    );
    assert_eq!(
        adaptive,
        Some(AdaptivePipeline {
            pipeline: Pipeline {
                prefill_threads: Some(4)
            },
            crop_margins: Some(24),
        })
    );
    // --adaptive --no-crop-margins disables margin cropping cleanly, while
    // conflicting --max-dimension values are rejected instead of clobbered.
    let cli = parse(&["run", "page.png", "--adaptive", "--no-crop-margins"]);
    let (options, _, adaptive) = settings(&cli).unwrap();
    assert_eq!(options.crop_margins, None);
    assert_eq!(adaptive.unwrap().crop_margins, None);
    for dim in ["1024", "auto"] {
        let conflict = parse(&["run", "page.png", "--adaptive", "--max-dimension", dim]);
        assert!(settings(&conflict).is_err(), "{dim}");
    }
}

/// A --min-dimension or --crop-margins padding that does not fit the
/// smallest cap a page runs at is a usage error in the flags' words, which
/// leaves nothing for the library's own check of the options to refuse.
#[test]
fn sizes_that_do_not_fit_the_cap_are_usage_errors() {
    let check = |arguments: &[&str]| {
        let (options, ..) = settings(&parse(arguments)).unwrap();
        let checked = check_sizes(&options);
        assert_eq!(checked.is_ok(), options.validate().is_ok(), "{arguments:?}");
        checked.err().map(|error| match error.downcast::<args::Usage>() {
            Ok(usage) => usage.0,
            Err(error) => panic!("{arguments:?}: not a usage error: {error:#}"),
        })
    };
    let router = "768, the smallest size the resolution router runs a page at";
    for (arguments, expected) in [
        (&["--min-dimension", "1536"][..], None),
        (
            &["--min-dimension", "1537"],
            Some("--min-dimension 1537 must be at most the --max-dimension cap 1536".to_owned()),
        ),
        (&["--min-dimension", "800", "--max-dimension", "1024"], None),
        (
            &["--min-dimension", "800", "--max-dimension", "auto"],
            Some(format!("--min-dimension 800 must be at most {router}")),
        ),
        (&["--min-dimension", "768", "--adaptive"], None),
        (&["--crop-margins=1023", "--max-dimension", "1024"], None),
        (
            &["--crop-margins=1024", "--max-dimension", "1024"],
            Some("--crop-margins=1024 must be below the --max-dimension cap 1024".to_owned()),
        ),
        (&["--crop-margins=767", "--adaptive"], None),
        (
            &["--crop-margins=768", "--adaptive"],
            Some(format!("--crop-margins=768 must be below {router}")),
        ),
    ] {
        let arguments = [&["run", "page.png"], arguments].concat();
        let message = check(&arguments);
        match (&message, &expected) {
            (Some(message), Some(expected)) => assert!(message.starts_with(expected.as_str()), "{message}"),
            _ => assert_eq!(message, expected, "{arguments:?}"),
        }
    }
}

#[test]
fn adaptive_escalate_defaults_routed_margin_floor_to_three() {
    assert_eq!(
        runner_config(&parse(&["run", "page.png", "--adaptive"]))
            .unwrap()
            .tuning
            .routed_margin_floor,
        None
    );
    assert_eq!(
        runner_config(&parse(&["run", "page.png", "--escalate"]))
            .unwrap()
            .tuning
            .routed_margin_floor,
        None
    );
    assert_eq!(
        runner_config(&parse(&["run", "page.png", "--adaptive", "--escalate"]))
            .unwrap()
            .tuning
            .routed_margin_floor,
        Some(3.0)
    );
    assert_eq!(
        runner_config(&parse(&[
            "--tune",
            "routed-margin-floor=1.5",
            "run",
            "page.png",
            "--adaptive",
            "--escalate"
        ]))
        .unwrap()
        .tuning
        .routed_margin_floor,
        Some(1.5)
    );
    assert_eq!(
        runner_config(&parse(&[
            "--tune",
            "routed-margin-floor=0",
            "run",
            "page.png",
            "--adaptive",
            "--escalate"
        ]))
        .unwrap()
        .tuning
        .routed_margin_floor,
        Some(0.0)
    );
}

#[test]
fn adaptive_escalate_defaults_strict_digits_to_ten() {
    assert_eq!(
        runner_config(&parse(&["run", "page.png", "--adaptive"]))
            .unwrap()
            .tuning
            .strict_digits,
        None
    );
    assert_eq!(
        runner_config(&parse(&["run", "page.png", "--escalate"]))
            .unwrap()
            .tuning
            .strict_digits,
        None
    );
    assert_eq!(
        runner_config(&parse(&["run", "page.png", "--adaptive", "--escalate"]))
            .unwrap()
            .tuning
            .strict_digits,
        Some(10)
    );
    assert_eq!(
        runner_config(&parse(&[
            "--tune",
            "strict-digits=6",
            "run",
            "page.png",
            "--adaptive",
            "--escalate"
        ]))
        .unwrap()
        .tuning
        .strict_digits,
        Some(6)
    );
    assert_eq!(
        runner_config(&parse(&[
            "--tune",
            "strict-digits=0",
            "run",
            "page.png",
            "--adaptive",
            "--escalate"
        ]))
        .unwrap()
        .tuning
        .strict_digits,
        Some(0)
    );
}

#[test]
fn w4_mode_defaults_draft_confidence_to_point_four_five() {
    let cli_w4 = parse(&["--mode", "w4", "run", "page.png"]);
    let mut cfg_w4 = runner_config(&cli_w4).unwrap();
    apply_mode_defaults(
        &mut cfg_w4,
        Some(Mode::W4),
        cli_w4.cli.runner.draft_confidence.is_none(),
    );
    assert!((cfg_w4.draft_confidence - 0.45).abs() < 1e-6);

    let cli_explicit = parse(&["--mode", "w4", "--draft-confidence", "0.30", "run", "page.png"]);
    let mut cfg_explicit = runner_config(&cli_explicit).unwrap();
    apply_mode_defaults(
        &mut cfg_explicit,
        Some(Mode::W4),
        cli_explicit.cli.runner.draft_confidence.is_none(),
    );
    assert!((cfg_explicit.draft_confidence - 0.30).abs() < 1e-6);

    let cli_fast = parse(&["--mode", "fast", "run", "page.png"]);
    let mut cfg_fast = runner_config(&cli_fast).unwrap();
    apply_mode_defaults(
        &mut cfg_fast,
        Some(Mode::Fast),
        cli_fast.cli.runner.draft_confidence.is_none(),
    );
    assert!((cfg_fast.draft_confidence - 0.35).abs() < 1e-6);
}

#[test]
fn deferred_escalation_isolates_draft_head_and_kv_layers_across_rungs() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(root.join(DRAFT_HEAD_FILE), b"stock-fp32-head").unwrap();
    std::fs::write(root.join(DRAFT_HEAD_W4_FILE), b"w4-qat-head").unwrap();

    let fast_plan = WeightsPlan {
        allow_unverified_weights: false,
        source: WeightsSource::Packed {
            path: root.join("falcon-ocr-v1.5-int8-gptq-g64.safetensors"),
        },
        mode: Some(Mode::Fast),
        profile: Profile::W8_BODY_KV_Q8,
    };
    let near_plan = WeightsPlan {
        allow_unverified_weights: false,
        source: WeightsSource::Packed {
            path: root.join("falcon-ocr-v1.5-int16-g64.safetensors"),
        },
        mode: Some(Mode::NearExact),
        profile: Profile::W16_BODY_KV_Q16,
    };

    let cli = parse(&["--mode", "w4", "run", "page.png", "--adaptive", "--escalate"]);
    let mut base_cfg = runner_config(&cli).unwrap();
    // Simulate a W4 QAT `kv_q8_layers` mask leaking into `base_cfg` without `--tune kv-layers`:
    // `DeferredEscalation` must still clear `kv_q8_layers = 0` on both `Fast` and `NearExact`,
    // select `DRAFT_HEAD_FILE` (NEVER `DRAFT_HEAD_W4_FILE`), and restore `draft_confidence = 0.35`.
    base_cfg.tuning.kv_q8_layers = (1 << 13) | (1 << 14) | (1 << 16);

    let esc = deferred_escalation(
        Some(fast_plan.clone()),
        near_plan.clone(),
        Some(Mode::W4),
        &base_cfg,
        root,
        root,
        false,
        None,
        false,
        false,
        true,
    );
    assert!(esc.stock_draft_head.is_none());
    assert_eq!(esc.batch_size(Some(1), Mode::Fast, 10), 1);
    assert_eq!(esc.batch_size(Some(1), Mode::NearExact, 10), 1);

    for (label, rung_plan) in [("fast", &fast_plan), ("near-exact", &near_plan)] {
        let cfg = esc.rung_config(rung_plan, 4);
        assert_eq!(
            cfg.draft_head.as_deref(),
            Some(root.join(DRAFT_HEAD_FILE).as_path()),
            "{label} rung must receive DRAFT_HEAD_FILE, never DRAFT_HEAD_W4_FILE"
        );
        assert_ne!(
            cfg.draft_head.as_deref(),
            Some(root.join(DRAFT_HEAD_W4_FILE).as_path()),
            "{label} rung must NEVER receive DRAFT_HEAD_W4_FILE"
        );
        assert!((cfg.draft_confidence - 0.35).abs() < 1e-6, "{label}");
        assert_eq!(cfg.tuning.kv_q8_layers, 0, "{label}");
        assert_eq!(cfg.tuning.strict_digits, None, "{label}");
    }

    // `--drafter head` without `--draft-head`: the rungs draft from the
    // stock head too.
    let head_cfg = runner_config(&parse(&[
        "--mode",
        "w4",
        "--drafter",
        "head",
        "run",
        "page.png",
        "--escalate",
    ]))
    .unwrap();
    let esc_head = deferred_escalation(
        Some(fast_plan.clone()),
        near_plan.clone(),
        Some(Mode::W4),
        &head_cfg,
        root,
        root,
        false,
        None,
        true,
        false,
        true,
    );
    for rung_plan in [&fast_plan, &near_plan] {
        let cfg = esc_head.rung_config(rung_plan, 2);
        assert_eq!(
            (cfg.drafter, cfg.draft_head),
            (Drafter::Head, Some(root.join(DRAFT_HEAD_FILE)))
        );
    }

    // With ONLY `DRAFT_HEAD_W4_FILE` on disk, `Fast` and `NearExact` leave `draft_head: None`.
    std::fs::remove_file(root.join(DRAFT_HEAD_FILE)).unwrap();
    assert_eq!(esc.rung_config(&fast_plan, 2).draft_head, None);
    assert_eq!(esc.rung_config(&near_plan, 2).draft_head, None);

    // Explicit `--tune kv-layers=2` on W4 is cleared on incompatible `Fast` (`Kv::Q8`)
    // and preserved on compatible `NearExact` (`Kv::Q16`).
    let explicit_kv_cfg = runner_config(&parse(&[
        "--mode",
        "w4",
        "--tune",
        "kv-layers=2",
        "run",
        "page.png",
        "--escalate",
    ]))
    .unwrap();
    assert_eq!(explicit_kv_cfg.tuning.kv_q8_layers, 1 << 2);
    let esc_explicit_kv = deferred_escalation(
        Some(fast_plan.clone()),
        near_plan.clone(),
        Some(Mode::W4),
        &explicit_kv_cfg,
        root,
        root,
        false,
        None,
        false,
        true,
        true,
    );
    assert_eq!(esc_explicit_kv.rung_config(&fast_plan, 2).tuning.kv_q8_layers, 0);
    assert_eq!(esc_explicit_kv.rung_config(&near_plan, 2).tuning.kv_q8_layers, 1 << 2);
}

#[test]
fn split_exact_stays_enabled_for_adaptive_and_automatic_batches() {
    for args in [
        &["--mode", "exact", "run", "page.png"][..],
        &["--mode", "exact", "run", "page.png", "--adaptive"],
        &["--mode", "exact", "--batch-size", "auto", "doctor"],
    ] {
        assert!(
            compute_split_exact(&parse(args)),
            "expected split_exact=true for {args:?}"
        );
    }
    for args in [
        &["trace", "--fixture", "f.safetensors", "--output", "o.safetensors"][..],
        &["pack", "--output", "o.safetensors"],
        &["--cache-layout", "expanded", "run", "page.png"],
        &["--weight-layout", "phase-packed", "run", "page.png"],
    ] {
        assert!(
            !compute_split_exact(&parse(args)),
            "expected split_exact=false for {args:?}"
        );
    }
}

/// The finished pages a run leaves unwritten from `next_emit` on.
fn unwritten(slots: &[Option<PageSlot>], next_emit: usize) -> usize {
    let mut summary = Summary::default();
    settle(&mut summary, slots, next_emit, &[], None, |_| false, |_| false);
    summary.unwritten
}

#[test]
fn error_flushing_drains_leading_ready_slots_and_counts_buffered_pass1_pages() {
    let dummy_result = |text: &str| -> OcrResult {
        serde_json::from_value(serde_json::json!({
            "text": text, "token_ids": [11], "finish_reason": "eos", "width": 64, "height": 64,
            "input_tokens": 16, "output_tokens": 1, "precision": "w4-body-kv-q4r", "backend": "avx2",
            "mode": "w4", "teacher_forced": false,
            "timings": {"image_decode_ms": 0.0, "preprocessing_ms": 0.0, "prefill_ms": 0.0,
                        "decode_ms": 0.0, "total_ms": 1.0, "time_to_first_token_ms": 0.0}
        }))
        .unwrap()
    };
    let p0 = PathBuf::from("p0.png");
    let p1 = PathBuf::from("p1.png");
    let p2 = PathBuf::from("p2.png");
    let p3 = PathBuf::from("p3.png");
    let todo = vec![(0, &p0), (1, &p1), (2, &p2), (3, &p3)];

    // Page 0 Ready, Page 1 NeedsEscalation, Page 2 Ready, Page 3 failed (`!keep_going`):
    // Page 0 flushes (`done = 1`), Pages 1 and 2 count as buffered Pass-1 (`buffered = 2`),
    // leaving `not_run = 0` when Page 3 failed (`failed = 1`).
    let mut slots = vec![
        Some(PageSlot::Ready(dummy_result("zero"))),
        Some(PageSlot::NeedsEscalation(dummy_result("one"))),
        Some(PageSlot::Ready(dummy_result("two"))),
        None,
    ];
    let mut next_emit = 0_usize;
    let mut summary = Summary {
        failed: 1,
        ..Summary::default()
    };
    let mut out_buf = Vec::new();
    {
        let mut sink = json_sink(&mut out_buf, None);
        flush_leading_slots(
            &mut slots,
            &mut next_emit,
            &todo,
            &mut sink,
            &mut summary,
            &mut Report::default(),
            false,
        )
        .unwrap();
    }
    assert_eq!(next_emit, 1);
    assert_eq!(summary.done, 1);
    let out_str = String::from_utf8(out_buf).unwrap();
    assert!(out_str.contains("\"path\":\"p0.png\"") && !out_str.contains("p2.png"));
    let buffered = unwritten(&slots, next_emit);
    assert_eq!(buffered, 2);
    assert_eq!(todo.len().saturating_sub(summary.done + summary.failed + buffered), 0);

    // A write failure leaves the ready record and cursor available for recovery.
    let file = tempfile::NamedTempFile::new().unwrap();
    let read_only = std::fs::File::open(file.path()).unwrap();
    let mut sink = json_sink(Vec::new(), Some(read_only));
    let mut pending = [Some(PageSlot::Ready(dummy_result("saved")))];
    let mut cursor = 0;
    assert!(
        flush_leading_slots(
            &mut pending,
            &mut cursor,
            &todo,
            &mut sink,
            &mut Summary::default(),
            &mut Report::default(),
            true
        )
        .is_err()
    );
    assert_eq!((cursor, unwritten(&pending, cursor)), (0, 1));

    // A failed run still rereads its queued pages (`RunJob::run`), which turns
    // Page 1 into `Ready`: Pages 1 and 2 are then written in input order, up to
    // the failed Page 3, and nothing completed stays buffered.
    slots[1] = Some(PageSlot::Ready(dummy_result("one escalated")));
    let mut out_buf = Vec::new();
    {
        let mut sink = json_sink(&mut out_buf, None);
        flush_leading_slots(
            &mut slots,
            &mut next_emit,
            &todo,
            &mut sink,
            &mut summary,
            &mut Report::default(),
            true,
        )
        .unwrap();
    }
    assert_eq!((next_emit, summary.done, summary.failed), (3, 3, 1));
    let out_str = String::from_utf8(out_buf).unwrap();
    let (one, two) = (out_str.find("p1.png").unwrap(), out_str.find("p2.png").unwrap());
    assert!(one < two && !out_str.contains("p3.png"), "{out_str}");
    assert_eq!(unwritten(&slots, next_emit), 0);
}

#[test]
fn a_failed_page_prints_one_error_line_whatever_the_run() {
    let path = PathBuf::from("/tmp/x/broken.png");
    let error = anyhow::anyhow!("unexpected end of file");
    // The page is the second of three finished, in a run that shows a line
    // per page, whose text streams to the terminal, or in a run of one.
    for (single, streamed, done, total, line) in [
        (
            false,
            false,
            1,
            3,
            " failed  2/3  /tmp/x/broken.png: unexpected end of file",
        ),
        (
            false,
            true,
            1,
            3,
            " failed  2/3  /tmp/x/broken.png: unexpected end of file",
        ),
        (
            true,
            false,
            0,
            1,
            " failed  1/1  /tmp/x/broken.png: unexpected end of file",
        ),
    ] {
        let mut shown = Vec::new();
        let mut summary = Summary {
            done,
            ..Summary::default()
        };
        let mut report = Report {
            single,
            streamed,
            line: None,
            headers: vec!["page 1/3  a.png".to_owned(), "page 2/3  broken.png".to_owned()],
        };
        let (written, lines) = diag::capture(|| {
            let mut sink = json_sink(&mut shown, None);
            emit_result(
                &mut sink,
                &mut summary,
                &mut report,
                &path,
                1,
                done + 1,
                total,
                Err(&error),
            )
        });
        written.unwrap();
        // One line, a failed page (so `-q` shows it), not the old `page 1
        // (…) failed: …` besides it.
        assert_eq!(lines, [(Level::Failed, line.to_owned())], "{single} {streamed}");
        assert_eq!((summary.done, summary.failed), (done, 1));
        assert!(report.line.is_none());
        // The record counts pages from 0 and names the same failure.
        assert_eq!(
            String::from_utf8(shown).unwrap(),
            "{\"path\":\"/tmp/x/broken.png\",\"page\":1,\"error\":\"unexpected end of file\"}\n"
        );
    }
}

#[test]
fn a_pages_warnings_count_it_as_its_line_does_and_its_record_keeps_its_index() {
    // Input 4 (the inputs before it skipped by --resume) is page 2 of the
    // run's 3; it looped, and its escalation failed.
    let path = PathBuf::from("scans/p4.png");
    let mut looped = crate::book::test_result("la la");
    looped.finish_reason = crate::FinishReason::Repetition;
    looped.escalation_error = Some("no near-exact model".to_owned());
    let mut shown = Vec::new();
    let mut summary = Summary {
        done: 1,
        ..Summary::default()
    };
    let (written, lines) = diag::capture(|| {
        let mut sink = json_sink(&mut shown, None);
        emit_result(
            &mut sink,
            &mut summary,
            &mut Report::default(),
            &path,
            4,
            2,
            3,
            Ok(&looped),
        )
    });
    written.unwrap();
    // The two warnings are warnings (so `-q` keeps them), the page's line a
    // note.
    let levels: Vec<Level> = lines.iter().map(|(level, _)| *level).collect();
    assert_eq!(levels, [Level::Warning, Level::Warning, Level::Note]);
    let lines: Vec<&str> = lines.iter().map(|(_, line)| line.as_str()).collect();
    assert_eq!(
        lines[0],
        "page 2/3 (scans/p4.png): kept the near-exact-mode result: no near-exact model"
    );
    assert_eq!(
        lines[1],
        "page 2/3 (scans/p4.png): the repetition stop ended the page after 2 tokens; use \
         --stop-repetition=false to read through repeated or templated content"
    );
    assert!(lines[2].starts_with("stopped  2/3  2 tokens  "), "{lines:?}");
    let record = String::from_utf8(shown).unwrap();
    assert!(record.starts_with(r#"{"path":"scans/p4.png","page":4,"#), "{record}");
}

#[test]
fn each_text_page_on_a_terminal_has_its_header_before_its_text_streamed_or_not() {
    let paths: Vec<PathBuf> = ["a.png", "b.png"].into_iter().map(PathBuf::from).collect();
    let headers: Vec<String> = (paths.iter().enumerate())
        .map(|(index, path)| crate::cli::ui::page_header(index + 1, 2, path))
        .collect();
    let todo: Vec<(usize, &PathBuf)> = paths.iter().enumerate().collect();
    // The text is written at each page's end (batched, routed or escalated
    // runs): the report prints the header right before the page's text.
    // When the text streams, the stream prints it as the text starts.
    for streamed in [false, true] {
        let report_headers = if streamed { Vec::new() } else { headers.clone() };
        let mut report = Report {
            streamed,
            headers: report_headers,
            ..Report::default()
        };
        let mut slots: Vec<Option<PageSlot>> = ["A", "B"]
            .into_iter()
            .map(|text| Some(PageSlot::Ready(crate::book::test_result(text))))
            .collect();
        let mut sink = Sink::new(
            Out::Write {
                w: Vec::new(),
                file: None,
                form_feeds: false,
            },
            Format::Text,
            None,
            None,
        );
        let (written, lines) = diag::capture(|| {
            flush_leading_slots(
                &mut slots,
                &mut 0,
                &todo,
                &mut sink,
                &mut Summary::default(),
                &mut report,
                false,
            )
        });
        written.unwrap();
        let lines: Vec<&str> = lines.iter().map(|(_, line)| line.as_str()).collect();
        let (first, second) = (
            "   done  1/2  2 tokens  0.0 s  500.0 tok/s  a.png",
            "   done  2/2  2 tokens  0.0 s  500.0 tok/s  b.png",
        );
        match streamed {
            false => assert_eq!(lines, ["page 1/2  a.png", first, "page 2/2  b.png", second]),
            true => assert_eq!(lines, [first, second]),
        }
    }
}

#[test]
fn held_pages_of_a_killed_run_are_taken_over_in_place() {
    let dummy_result = |text: &str, reason: &str| -> OcrResult {
        serde_json::from_value(serde_json::json!({
            "text": text, "token_ids": [11], "finish_reason": reason, "width": 64, "height": 64,
            "input_tokens": 16, "output_tokens": 1, "precision": "w4-body-kv-q4r", "backend": "avx2",
            "mode": "w4", "teacher_forced": false,
            "timings": {"image_decode_ms": 0.0, "preprocessing_ms": 0.0, "prefill_ms": 0.0,
                        "decode_ms": 0.0, "total_ms": 1.0, "time_to_first_token_ms": 0.0}
        }))
        .unwrap()
    };
    let paths: Vec<PathBuf> = (0..5).map(|i| PathBuf::from(format!("p{i}.png"))).collect();
    let todo: Vec<(usize, &PathBuf)> = paths.iter().enumerate().collect();
    // The killed run had written nothing of these: Page 1 looped and was
    // queued, Pages 2 and 3 finished behind it, Pages 0 and 4 never finished.
    // A held page that is not among this run's pages is left alone.
    let mut held: std::collections::HashMap<String, OcrResult> = [
        ("p1.png", dummy_result("one", "repetition")),
        ("p2.png", dummy_result("two", "eos")),
        ("p3.png", dummy_result("three", "eos")),
        ("other.png", dummy_result("other", "eos")),
    ]
    .into_iter()
    .map(|(path, result)| (path.to_owned(), result))
    .collect();
    let mut slots: Vec<Option<PageSlot>> = (0..todo.len()).map(|_| None).collect();
    let mut pending_esc = Vec::new();
    let taken = take_over_held(&mut held, &todo, &mut slots, &mut pending_esc, |result| {
        result.finish_reason == crate::FinishReason::Repetition
    });
    assert_eq!(taken, (3, 1));
    assert_eq!(pending_esc, [1]);
    // An unread earlier slot prevents writing the recovered escalation.
    let mut blocked = pending_esc.clone();
    keep_writable_escalations(&slots, 0, &mut blocked);
    assert!(blocked.is_empty());
    // Once the gap is settled, the queued result can reach the output.
    let mut writable = pending_esc.clone();
    keep_writable_escalations(&slots, 1, &mut writable);
    assert_eq!(writable, [1]);
    assert_eq!(held.keys().collect::<Vec<_>>(), ["other.png"]);
    assert!(matches!(slots[1], Some(PageSlot::NeedsEscalation(_))));
    assert!(matches!(slots[2], Some(PageSlot::Ready(_))) && matches!(slots[3], Some(PageSlot::Ready(_))));
    // Only the pages nothing was held for are read again.
    let remaining: Vec<usize> = (0..todo.len()).filter(|&index| slots[index].is_none()).collect();
    assert_eq!(remaining, [0, 4]);

    // Page 0 is read: it is written, and the held pages stay behind Page 1
    // until it is reread, then follow in input order up to the unread Page 4.
    let mut next_emit = 0_usize;
    let mut summary = Summary::default();
    let mut out_buf = Vec::new();
    {
        let mut sink = json_sink(&mut out_buf, None);
        let mut flush = |slots: &mut [Option<PageSlot>], next_emit: &mut usize, summary: &mut Summary| {
            flush_leading_slots(
                slots,
                next_emit,
                &todo,
                &mut sink,
                summary,
                &mut Report::default(),
                true,
            )
            .unwrap();
        };
        slots[0] = Some(PageSlot::Ready(dummy_result("zero", "eos")));
        flush(&mut slots, &mut next_emit, &mut summary);
        assert_eq!((next_emit, unwritten(&slots, next_emit)), (1, 3));
        slots[1] = Some(PageSlot::Ready(dummy_result("one escalated", "eos")));
        flush(&mut slots, &mut next_emit, &mut summary);
    }
    assert_eq!((next_emit, summary.done), (4, 4));
    let out_str = String::from_utf8(out_buf).unwrap();
    let at = |path: &str| out_str.find(path).unwrap();
    assert!(at("p0.png") < at("p1.png") && at("p1.png") < at("p2.png") && at("p2.png") < at("p3.png"));
    assert!(
        out_str.contains("one escalated") && !out_str.contains("p4.png"),
        "{out_str}"
    );
}

#[test]
fn a_looser_load_than_the_pinned_model_is_a_warning_that_quiet_shows() {
    let plan = |allow_unverified_weights, mode, rtn| WeightsPlan {
        allow_unverified_weights,
        source: WeightsSource::Checkpoint {
            dir: PathBuf::from("artifacts/model"),
            overlay: None,
            rtn,
        },
        mode: Some(mode),
        profile: Profile::W8_BODY_KV_Q8,
    };
    let unverified = "unverified weights: skipping pinned checkpoint SHA-256 check (--allow-unverified-weights)";
    let rtn = "fast mode: quantizing round-to-nearest at load (--allow-rtn); the GPTQ overlay is closer to FP32";
    let warned = |plan: WeightsPlan| diag::capture(|| product::warn_of_looser_weights(&plan)).1;
    assert_eq!(
        warned(plan(true, Mode::NearExact, false)),
        [(Level::Warning, unverified.to_owned())]
    );
    assert_eq!(
        warned(plan(false, Mode::Fast, true)),
        [(Level::Warning, rtn.to_owned())]
    );
    assert_eq!(
        warned(plan(true, Mode::Fast, true)),
        [
            (Level::Warning, unverified.to_owned()),
            (Level::Warning, rtn.to_owned())
        ]
    );
    // A pinned load, and round-to-nearest in another mode, say nothing.
    assert_eq!(warned(plan(false, Mode::Fast, false)), []);
    assert_eq!(warned(plan(false, Mode::NearExact, true)), []);
}

#[test]
fn a_resumed_run_that_matches_no_record_says_so() {
    let records = std::path::Path::new("book.jsonl");
    let done: crate::book::Pages = ["scans/b.png", "scans/p.png", "a.png"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let inputs = |names: &[&str]| -> Vec<PathBuf> { names.iter().map(PathBuf::from).collect() };
    // Paths compare as written: `./scans/p.png` is not `scans/p.png`. The
    // warning names the record of the same file name, and the input; the
    // writers add its label.
    assert_eq!(
        unmatched_resume(records, &done, &inputs(&["./scans/p.png", "./scans/q.png"])).as_deref(),
        Some(
            "none of the inputs has a record in book.jsonl, whose 3 successful records name other paths, such as \
             scans/p.png (this run reads ./scans/p.png); --resume compares paths as written, so every page runs"
        )
    );
    // Without a record of that file name, the first recorded path.
    let warning = unmatched_resume(records, &done, &inputs(&["c.png"])).unwrap();
    assert!(warning.contains("such as a.png (this run reads c.png)"), "{warning}");
    // One record is named as one.
    let one: crate::book::Pages = ["p.png".to_owned()].into_iter().collect();
    let warning = unmatched_resume(records, &one, &inputs(&["./p.png"])).unwrap();
    assert!(
        warning.contains("book.jsonl, whose one successful record names p.png (this run reads ./p.png);"),
        "{warning}"
    );
    // One input that matches, or no successful record at all: no warning.
    assert_eq!(unmatched_resume(records, &done, &inputs(&["x.png", "a.png"])), None);
    assert_eq!(
        unmatched_resume(records, &crate::book::Pages::<()>::default(), &inputs(&["a.png"])),
        None
    );
}
