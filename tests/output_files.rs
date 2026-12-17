//! Standard streams and explicit command outputs must spare actual files
//! a command reads. No predicted page-output paths are needed for the
//! single-image product command.
use std::{fs, process::Command};

#[path = "support/output_case.rs"]
mod output_case;
use output_case::{Case, NO_MODEL, STUB_LOAD, fails, output};

/// A diagnostic redirected into a command file must not alter that file.
fn refused_silently(case: &Case, mut command: Command, file: &str) {
    let before = fs::read(case.path(file)).unwrap();
    let refused = command.stderr(case.append(file)).output().unwrap();
    assert_eq!(refused.status.code(), Some(1), "{file}");
    assert!(refused.stdout.is_empty(), "{file}: {:?}", refused.stdout);
    assert_eq!(fs::read(case.path(file)).unwrap(), before, "{file} was written to");
}

#[test]
fn stdout_cannot_be_the_named_input_image() {
    let case = Case::new();
    let before = fs::read(case.path("valid.png")).unwrap();
    for format in ["--text", "--json"] {
        let mut command = case.run(&["valid.png", format]);
        command.stdout(case.append("valid.png"));
        fails(
            &output(&mut command),
            "stdout is valid.png, a file this command reads or writes",
        );
        assert_eq!(fs::read(case.path("valid.png")).unwrap(), before);
    }
    // An ordinary destination can share stdout and stderr.
    case.write("log.txt", b"");
    let mut command = case.run(&["valid.png"]);
    command.stdout(case.append("log.txt")).stderr(case.append("log.txt"));
    assert_eq!(output(&mut command).status.code(), Some(1));
    assert!(fs::read_to_string(case.path("log.txt")).unwrap().contains(NO_MODEL));
}

#[test]
fn stderr_cannot_be_an_image_config_model_or_draft_head_file() {
    let case = Case::new();
    let stub = case.stub();
    refused_silently(&case, case.run(&["valid.png"]), "valid.png");
    case.write("config.toml", b"quiet = false\n");
    let mut command = case.focr(Some("config.toml"));
    command.args(["--model", stub, "--mode", "exact", "valid.png"]);
    refused_silently(&case, command, "config.toml");
    for file in ["stub/model.safetensors", "stub/config.json", "stub/tokenizer.json"] {
        let mut command = case.focr(None);
        command.args(["--model", stub, "--mode", "exact", "valid.png"]);
        refused_silently(&case, command, file);
    }
    case.draft_head("head.safetensors");
    let mut command = case.focr(None);
    command.args(["--model", stub, "--draft-head", "head.safetensors", "valid.png"]);
    refused_silently(&case, command, "head.safetensors");
}

#[test]
fn stdin_image_file_is_spared_by_stdout_and_stderr() {
    let case = Case::new();
    let before = fs::read(case.path("valid.png")).unwrap();
    for input in [&[][..], &["-"]] {
        let mut command = case.run(input);
        command.stdin(case.read("valid.png")).stdout(case.append("valid.png"));
        fails(&output(&mut command), "stdout is the file stdin reads");
        assert_eq!(fs::read(case.path("valid.png")).unwrap(), before);
        let mut command = case.run(input);
        command.stdin(case.read("valid.png"));
        refused_silently(&case, command, "valid.png");
    }
}

#[test]
fn another_name_of_the_input_is_the_same_file() {
    let case = Case::new();
    fs::hard_link(case.path("valid.png"), case.path("hard.png")).unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("valid.png", case.path("soft.png")).unwrap();
    }
    let aliases: &[&str] = if cfg!(unix) {
        &["hard.png", "soft.png"]
    } else {
        &["hard.png"]
    };
    let before = fs::read(case.path("valid.png")).unwrap();
    for alias in aliases {
        let mut command = case.run(&["valid.png"]);
        command.stdout(case.append(alias));
        fails(&output(&mut command), "stdout is valid.png");
        refused_silently(&case, case.run(&["valid.png"]), alias);
        assert_eq!(fs::read(case.path("valid.png")).unwrap(), before);
    }
}

#[test]
fn stderr_redirected_to_a_file_the_other_commands_write_is_refused_without_a_word() {
    let case = Case::new();
    let stub = case.stub();
    // `pack --output p.safetensors 2>> p.safetensors`, before the
    // checkpoint is read.
    case.write("p.safetensors", b"packed");
    let mut command = case.focr(None);
    command.args(["--model", stub, "--mode", "exact", "pack", "--output", "p.safetensors"]);
    refused_silently(&case, command, "p.safetensors");
    // `trace`: the trace, its sidecar and the fixture.
    case.write("fixture.safetensors", b"fixture");
    case.write("t.safetensors", b"");
    case.write("t.json", b"");
    for file in ["t.safetensors", "t.json", "fixture.safetensors"] {
        let mut command = case.focr(None);
        command.args([
            "--model",
            stub,
            "trace",
            "--fixture",
            "fixture.safetensors",
            "--output",
            "t.safetensors",
        ]);
        refused_silently(&case, command, file);
    }
    // `focr eval`: the report, which the shell has created and which must
    // not exist, the top-K dump, the reference and the trace.
    case.write("report.json", b"");
    let mut command = case.focr(None);
    command.args(["--model", stub, "eval", "bench", "--report", "report.json", "valid.png"]);
    refused_silently(&case, command, "report.json");
    case.write("dump.json", b"{}");
    for file in ["report-new.json", "dump.json", "reference.json"] {
        case.write(file, b"{}");
        let mut command = case.focr(None);
        command.args(["--model", stub, "eval", "agree", "--reference", "reference.json"]);
        command.args(["--report", "report-new.json", "--dump-topk", "dump.json", "valid.png"]);
        refused_silently(&case, command, file);
    }
    let mut command = case.focr(None);
    command.args([
        "--model",
        stub,
        "eval",
        "trace",
        "--fixture",
        "fixture.safetensors",
        "--output",
        "t.safetensors",
    ]);
    refused_silently(&case, command, "t.json");
}

#[test]
fn pack_and_trace_spare_the_config_file_and_the_draft_head() {
    let case = Case::new();
    let stub = case.stub();
    case.write("config.toml", b"");
    let refused = output(
        case.focr(Some("config.toml"))
            .args(["--model", stub, "pack", "--output", "config.toml"]),
    );
    fails(
        &refused,
        "pack would write config.toml, which is config.toml, a file the command reads",
    );
    assert_eq!(fs::read(case.path("config.toml")).unwrap(), b"");
    // trace: its output is the --draft-head file, or its result beside it
    // is the config file.
    let head = case.draft_head("head.safetensors");
    let head_bytes = fs::read(&head).unwrap();
    case.write("fixture.safetensors", b"");
    let trace = ["trace", "--fixture", "fixture.safetensors", "--output"];
    let refused = output(
        case.focr(None)
            .args(["--model", stub, "--draft-head", "head.safetensors"])
            .args(trace)
            .arg("head.safetensors"),
    );
    fails(
        &refused,
        "trace would write head.safetensors, which is head.safetensors",
    );
    assert_eq!(fs::read(&head).unwrap(), head_bytes);
    case.write("x.json", b"");
    let refused = output(
        case.focr(Some("x.json"))
            .args(["--model", stub])
            .args(trace)
            .arg("x.safetensors"),
    );
    fails(
        &refused,
        "trace would write x.json, which is x.json, a file the command reads",
    );
    assert_eq!(fs::read(case.path("x.json")).unwrap(), b"");
    // Other files: both reach the load, and write nothing.
    let pack = output(
        case.focr(Some("config.toml"))
            .args(["--model", stub, "pack", "--output", "new.safetensors"]),
    );
    fails(&pack, STUB_LOAD);
    let traced = output(
        case.focr(Some("config.toml"))
            .args(["--model", stub, "--draft-head", "head.safetensors"])
            .args(trace)
            .arg("t.safetensors"),
    );
    fails(&traced, STUB_LOAD);
    for name in ["new.safetensors", "t.safetensors", "t.json"] {
        assert!(!case.path(name).exists(), "{name}");
    }
}

#[test]
fn trace_does_not_print_its_result_into_a_file_it_writes() {
    let case = Case::new();
    case.write("fixture.safetensors", b"fixture");
    let trace = |case: &Case| {
        let mut command = case.focr(None);
        command.args(["--model", "absent", "trace", "--fixture", "fixture.safetensors"]);
        command.args(["--output", "t.safetensors"]);
        command
    };
    // `focr trace … > t.json`, where `t.json` is the result's sidecar, and
    // the trace itself: refused before the model is looked up (it is
    // absent), with the file as it was.
    for name in ["t.json", "t.safetensors"] {
        let before = case.write(name, b"{\"earlier\":true}\n");
        let mut command = trace(&case);
        command.stdout(case.append(name));
        let refused = output(&mut command);
        fails(
            &refused,
            &format!("stdout is {name}, a file this command reads or writes, where its output would be written"),
        );
        assert_eq!(fs::read(&before).unwrap(), b"{\"earlier\":true}\n");
    }
    // Any other stdout reaches the lookup.
    case.write("log.txt", b"");
    let mut command = trace(&case);
    command.stdout(case.append("log.txt"));
    fails(&output(&mut command), "model in");
}
