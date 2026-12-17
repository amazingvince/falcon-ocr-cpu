//! Tests of the model request `eval doctor` reports ([`loader_request`]) and
//! of the batch size it plans with.
use clap::ValueEnum;

use super::*;
use crate::{
    auto::{HostInfo, doctor, fabricate_packed, recommend_batch_size, resolve_weights},
    cli::args::{Action, parse},
};

/// `eval doctor` plans the weights that the commands that run load
/// ([`Session::load`]): for every research profile from the checkpoint,
/// with and without a named overlay, and for every published file with and
/// without a profile, the plans agree, and their profile is the one the
/// commands check their options and size their batch with
/// ([`run_profile`]). Where the request cannot be served, `doctor` has no
/// plan.
#[test]
fn doctor_plans_the_weights_the_commands_load() {
    let temporary = tempfile::tempdir().unwrap();
    let dir = temporary.path();
    for name in crate::Model::CHECKPOINT_FILES {
        std::fs::write(
            dir.join(name),
            include_str!("../../../tests/fixtures/model-config.json"),
        )
        .unwrap();
    }
    let overlay = dir.join("named-w8.safetensors");
    std::fs::write(&overlay, b"stub").unwrap();
    let files: Vec<_> = [
        crate::Mode::Exact,
        crate::Mode::NearExact,
        crate::Mode::Fast,
        crate::Mode::W4,
    ]
    .into_iter()
    .map(|mode| {
        let path = dir.join(mode.packed_file_name().unwrap());
        fabricate_packed(&path, mode.profile(false).label());
        path
    })
    .collect();
    let profiles = std::iter::once(None).chain(Profile::value_variants().iter().copied().map(Some));
    let (mut planned, mut cases) = (0, 0);
    for profile in profiles {
        let sources = std::iter::once((None, None))
            .chain([(None, Some(&overlay))])
            .chain(files.iter().map(|file| (Some(file), None)));
        for (model_file, w8) in sources {
            let mut flags = vec!["--model".to_owned(), dir.display().to_string()];
            if let Some(file) = model_file {
                flags.extend(["--model-file".to_owned(), file.display().to_string()]);
            }
            if let Some(w8) = w8 {
                flags.extend(["--w8-artifact".to_owned(), w8.display().to_string()]);
            }
            if let Some(profile) = profile {
                flags.extend(["--profile".to_owned(), profile.label().to_owned()]);
            }
            let request_of = |command: &[&str]| {
                let args = ["focr", "eval"]
                    .into_iter()
                    .map(str::to_owned)
                    .chain(flags.iter().cloned())
                    .chain(command.iter().map(|word| (*word).to_owned()));
                let (cli, Action::Eval(eval)) = parse(args).unwrap() else {
                    panic!("not an eval command");
                };
                let request = loader_request(&cli.model, &eval.opts);
                (
                    resolve_weights(&request).map_err(|error| format!("{error:#}")),
                    doctor(&request, &RunnerConfig::reference(), false, false).unwrap(),
                )
            };
            let (doctor_plan, report) = request_of(&["doctor"]);
            let (run_plan, _) = request_of(&["trace", "--fixture", "f", "--output", "o"]);
            let context = format!("{flags:?}");
            assert_eq!(doctor_plan, run_plan, "{context}");
            cases += 1;
            let Ok(run) = run_plan else {
                assert!(report.plan.is_none(), "{context}");
                continue;
            };
            assert_eq!(
                run_profile(model_file.map(PathBuf::as_path), profile).unwrap(),
                run.profile,
                "{context}"
            );
            let plan = report.plan.unwrap_or_else(|| panic!("{context}: {:?}", report.error));
            assert_eq!(
                (plan.mode, plan.profile, plan.weights),
                (run.mode, run.profile, run.source),
                "{context}"
            );
            planned += 1;
        }
    }
    // Every published file plans with no profile and with each profile of
    // its weights; the checkpoint with every profile but the 4-bit ones,
    // and with the named overlay only for 8-bit ones.
    assert!(planned > 20 && planned < cases, "{planned} of {cases}");
}

/// Run `check` on the request that `focr eval <flags> doctor` builds.
fn with_request(flags: &[&str], check: impl FnOnce(&ModelRequest<'_>)) {
    let args = ["focr", "eval"]
        .into_iter()
        .chain(flags.iter().copied())
        .chain(["doctor"]);
    let (cli, Action::Eval(eval)) = parse(args).unwrap() else {
        panic!("not an eval command");
    };
    check(&loader_request(&cli.model, &eval.opts));
}

#[test]
fn the_request_carries_the_options_of_the_checkpoint_loader() {
    with_request(&[], |request| {
        assert!(request.keep_fp32.is_empty() && !request.weights_bf16);
    });
    let flags = ["--keep-fp32", "layers.3.*,*.w2.weight", "--weights-bf16"];
    with_request(&flags, |request| {
        assert_eq!(request.keep_fp32, ["layers.3.*", "*.w2.weight"]);
        assert!(request.weights_bf16);
    });
}

#[test]
fn the_request_carries_the_flag_that_checks_the_model_file() {
    with_request(&[], |request| assert!(!request.verify));
    with_request(&["--verify-model-file"], |request| assert!(request.verify));
}

#[test]
fn auto_batch_size_is_the_recommendation_for_the_profile() {
    let config = |extra: &[&'static str]| {
        let args = ["focr", "--threads", "8", "eval", "--profile", "w8-body-kv-q8"]
            .into_iter()
            .chain(extra.iter().copied())
            .chain(["doctor"]);
        let (cli, Action::Eval(eval)) = parse(args).unwrap() else {
            panic!("not an eval command");
        };
        let mut config = checked_config(&cli.model, &cli.runner, &eval.opts).unwrap();
        apply_auto_batch_size(&mut config, &eval.opts, Some(Profile::W8_BODY_KV_Q8));
        config
    };
    assert_eq!(config(&[]).batch_size, RunnerConfig::reference().batch_size);
    let auto = config(&["--batch-size", "auto"]);
    let recommended = recommend_batch_size(
        HostInfo::detect(),
        8,
        Some(crate::Mode::Fast),
        auto.speculation.is_some(),
        crate::cpu::available_memory_bytes(),
        None,
    );
    assert_eq!(auto.batch_size, recommended);
}

#[test]
fn research_flags_reach_the_runner_configuration() {
    for (flags, batch, document) in [
        (&[][..], 1, false),
        (&["--batch-size", "3", "--document-drafts"], 3, true),
        (&["--batch-size", "2", "--document-drafts=false"], 2, false),
    ] {
        let args = ["focr", "eval"]
            .into_iter()
            .chain(flags.iter().copied())
            .chain(["doctor"]);
        let (cli, Action::Eval(eval)) = parse(args).unwrap() else {
            panic!("not an eval command");
        };
        let config = checked_config(&cli.model, &cli.runner, &eval.opts).unwrap();
        assert_eq!(config.batch_size, batch);
        assert_eq!(config.document_drafts, document);
    }
}
