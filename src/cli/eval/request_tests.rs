//! Tests of the model request `eval doctor` reports ([`loader_request`]) and
//! of the batch size it plans with.
use super::*;
use crate::cli::args::{Action, parse};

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
        apply_auto_batch_size(&mut config, &cli.runner, Some(Profile::W8_BODY_KV_Q8));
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
