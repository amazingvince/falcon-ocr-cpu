//! Tests of the model request each product command builds
//! ([`model_request`]): `doctor` plans the weights that recognition loads,
//! in every mode, from header-only stand-ins of the model files.
use std::path::Path;

use super::*;
use crate::{
    auto::{doctor, fabricate_packed},
    cli::{
        args::{Action, parse},
        escalate::check_escalates,
    },
};

/// The command and the request that `focr <flags> <command…>` makes for
/// the folder `dir`.
fn request_of<'a>(cli: &'a Cli, action: &Action, dir: &'a Path) -> ModelRequest<'a> {
    let Action::Product { command, .. } = action else {
        panic!("not a product command");
    };
    model_request(cli, command, command_mode(cli, command).unwrap(), dir)
}

/// The parsed command line `focr <flags> <command…>`.
fn parsed(flags: &[&str], command: &[&str]) -> (Cli, Action) {
    let args = ["focr"].iter().chain(flags).chain(command).copied();
    parse(args).unwrap()
}

/// The weights `doctor` plans and `run` resolves are the same for every
/// mode, a research KV cache and round-to-nearest, from the published
/// files and from the checkpoint; where a folder cannot serve the request,
/// both fail with the same error. `inspect` checks the tensor digests,
/// `doctor` and `run` only with `--verify-model-file`.
#[test]
fn doctor_plans_the_weights_the_run_loads() {
    let temporary = tempfile::tempdir().unwrap();
    let packed = temporary.path().join("packed");
    let checkpoint = temporary.path().join("checkpoint");
    for dir in [&packed, &checkpoint] {
        std::fs::create_dir(dir).unwrap();
    }
    for mode in [Mode::Exact, Mode::NearExact, Mode::Fast, Mode::W4] {
        fabricate_packed(
            &packed.join(mode.packed_file_name().unwrap()),
            mode.profile(false).label(),
        );
    }
    for name in Model::CHECKPOINT_FILES {
        std::fs::write(
            checkpoint.join(name),
            include_str!("../../../tests/fixtures/model-config.json"),
        )
        .unwrap();
    }
    std::fs::write(checkpoint.join(crate::auto::DEFAULT_OVERLAY), b"stub").unwrap();
    let cases: [&[&str]; 8] = [
        &[],
        &["--mode", "exact"],
        &["--mode", "near-exact"],
        &["--mode", "fast"],
        &["--mode", "w4"],
        &["--mode", "fast", "--kv-cache", "q8r"],
        &["--mode", "fast", "--allow-rtn"],
        &["--verify-model-file"],
    ];
    let mut planned = 0;
    for flags in cases {
        for dir in [&packed, &checkpoint] {
            let (cli, action) = parsed(flags, &["doctor"]);
            let doctor_request = request_of(&cli, &action, dir);
            let (run_cli, run_action) = parsed(flags, &["run", "page.png"]);
            let run_request = request_of(&run_cli, &run_action, dir);
            let context = format!("{flags:?} in {}", dir.display());
            assert_eq!(
                doctor_request.verify,
                flags.contains(&"--verify-model-file"),
                "{context}"
            );
            assert_eq!(run_request.verify, doctor_request.verify, "{context}");
            let report = doctor(&doctor_request, &RunnerConfig::default(), false, false).unwrap();
            match resolve_weights(&run_request) {
                Ok(run) => {
                    assert_eq!(resolve_weights(&doctor_request).unwrap(), run, "{context}");
                    let plan = report.plan.unwrap_or_else(|| panic!("{context}: {:?}", report.error));
                    assert_eq!(
                        (plan.mode, plan.profile, plan.weights),
                        (run.mode, run.profile, run.source)
                    );
                    planned += 1;
                }
                Err(error) => {
                    assert!(report.plan.is_none(), "{context}");
                    assert_eq!(report.error, Some(format!("{error:#}")), "{context}");
                }
            }
        }
    }
    // Every case plans from the published files, and all but w4 (which
    // needs QAT weights) from the checkpoint.
    assert_eq!(planned, 2 * cases.len() - 1);
    let (cli, action) = parsed(&[], &["inspect"]);
    assert!(request_of(&cli, &action, &packed).verify);
}

/// `--escalate` is refused by one rule before the lookup, with the profile
/// the flags name, and once the weights resolve: both give one message,
/// and both let fast and w4 runs through.
#[test]
fn escalation_is_refused_alike_before_and_after_the_lookup() {
    let temporary = tempfile::tempdir().unwrap();
    let dir = temporary.path();
    for mode in [Mode::Exact, Mode::NearExact, Mode::Fast, Mode::W4] {
        fabricate_packed(&dir.join(mode.packed_file_name().unwrap()), mode.profile(false).label());
    }
    let cases: [(&[&str], bool); 6] = [
        (&[], false),
        (&["--mode", "exact"], false),
        (&["--mode", "fast"], true),
        (&["--mode", "w4"], true),
        (&["--mode", "fast", "--kv-cache", "q16"], false),
        (&["--mode", "exact", "--kv-cache", "q16"], false),
    ];
    for (flags, escalates) in cases {
        let (cli, action) = parsed(flags, &["run", "page.png", "--escalate"]);
        let request = request_of(&cli, &action, dir);
        let before = escalation_refusal(flag_profile(&request).unwrap(), &request);
        let after = check_escalates(&resolve_weights(&request).unwrap(), &request).err();
        assert_eq!(before.is_none(), escalates, "{flags:?}");
        assert_eq!(before, after.map(|error| error.to_string()), "{flags:?}");
    }
}
