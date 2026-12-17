//! Single-image product options and model configuration.
use std::path::PathBuf;

use super::{
    args::{self, Action, Cli, ProductCommand},
    product,
    run::{check_sizes, run_settings},
};
use crate::{
    DecodeThreads, GenerationOptions, Mode, RunnerConfig,
    auto::WeightsPlan,
    diag::{self, Level},
    model::WeightsSource,
    quant::Profile,
};
use product::apply_mode_defaults;

struct Parsed {
    cli: Cli,
    command: ProductCommand,
}

fn parse(arguments: &[&str]) -> Parsed {
    match args::parse(std::iter::once("focr").chain(arguments.iter().copied())) {
        Ok((cli, Action::Product { command, .. })) => Parsed { cli, command },
        Ok((_, Action::Eval(_))) => panic!("not a product command"),
        Err(error) => panic!("{arguments:?}: {error}"),
    }
}

fn runner_config(parsed: &Parsed) -> anyhow::Result<RunnerConfig> {
    product::runner_config(&parsed.cli, &parsed.command)
}

fn settings(parsed: &Parsed) -> anyhow::Result<GenerationOptions> {
    let ProductCommand::Run(run) = &parsed.command else {
        panic!("not recognition")
    };
    run_settings(run)
}

#[test]
fn run_flags_reach_the_generation_options_and_runner_config() {
    let cli = parse(&[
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
    ]);
    let options = settings(&cli).unwrap();
    assert_eq!(
        (options.max_new_tokens, options.fit_budget, options.min_dimension),
        (24, false, 32)
    );
    assert_eq!(
        (options.max_dimension, options.route, options.crop_margins),
        (1536, true, Some(40))
    );
    let config = runner_config(&cli).unwrap();
    assert_eq!((config.batch_size, config.decode_threads), (1, DecodeThreads::Fixed(1)));
    assert!(!config.document_drafts);
    let cli = parse(&["run", "page.png", "--max-dimension", "1024"]);
    let options = settings(&cli).unwrap();
    assert_eq!((options.max_new_tokens, options.fit_budget), (8192, true));
    assert_eq!(
        (options.max_dimension, options.route, options.crop_margins),
        (1024, false, None)
    );
    let options = settings(&parse(&["run", "page.png", "--crop-margins"])).unwrap();
    assert_eq!(options.crop_margins, Some(24));
}

#[test]
fn sizes_that_do_not_fit_the_cap_are_usage_errors() {
    let check = |arguments: &[&str]| {
        let options = settings(&parse(arguments)).unwrap();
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
        (&["--crop-margins=1023", "--max-dimension", "1024"], None),
        (
            &["--crop-margins=1024", "--max-dimension", "1024"],
            Some("--crop-margins=1024 must be below the --max-dimension cap 1024".to_owned()),
        ),
        (&["--crop-margins=767", "--max-dimension", "auto"], None),
        (
            &["--crop-margins=768", "--max-dimension", "auto"],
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
fn split_exact_is_used_for_recognition_and_doctor() {
    for arguments in [
        &["--mode", "exact", "run", "page.png"][..],
        &["--mode", "exact", "doctor"],
    ] {
        let parsed = parse(arguments);
        assert!(
            product::compute_split_exact(&parsed.cli, &parsed.command),
            "{arguments:?}"
        );
    }
    for arguments in [
        &["trace", "--fixture", "f.safetensors", "--output", "o.safetensors"][..],
        &["pack", "--output", "o.safetensors"],
        &["--cache-layout", "expanded", "run", "page.png"],
        &["--weight-layout", "phase-packed", "run", "page.png"],
    ] {
        let parsed = parse(arguments);
        assert!(
            !product::compute_split_exact(&parsed.cli, &parsed.command),
            "{arguments:?}"
        );
    }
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
