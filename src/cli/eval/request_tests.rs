//! Tests of the model request `eval doctor` reports ([`loader_request`]).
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
fn the_request_carries_the_flag_that_checks_the_model_file() {
    with_request(&[], |request| assert!(!request.verify));
    with_request(&["--verify-model-file"], |request| assert!(request.verify));
}
