//! The files the research commands (`focr eval`) write, never replaced: a
//! report, a top-K dump, a trace with its sidecar and a Gram folder that
//! exists are refused before the model is looked for. Actual writes also
//! create new files, leaving traversal errors to the operating system.
use std::{fs, process::Command};

#[path = "support/cli_run.rs"]
mod cli_run;
#[path = "support/output_case.rs"]
mod output_case;
use cli_run::failure;
use output_case::files::write_file;
use output_case::{Case, arg, output};

/// The research commands make the folder of their reports, traces and Grams
/// and never replace one that exists. Existing parent aliases resolve
/// through std::fs; missing parent traversal is left to actual I/O.
#[test]
fn existing_eval_outputs_are_never_replaced() {
    let case = Case::new();
    let fixture = write_file(case.directory.path(), "fixture.safetensors", b"fixture\n");
    let fixture = arg(&fixture);
    let reference = write_file(case.directory.path(), "reference.json", b"{}\n");
    let reference = arg(&reference);
    let earlier = |name: &str| write_file(case.directory.path(), name, b"earlier\n");
    let (report, dump, trace, sidecar) = (
        earlier("report.json"),
        earlier("dump.json"),
        earlier("trace.safetensors"),
        earlier("trace.json"),
    );
    earlier("grams/layers.0.attention.wqkv.weight.gram.npy");
    fs::create_dir(case.path("parent")).unwrap();
    // Existing directories allow the OS to resolve each alternate spelling.
    let build = |command: &str, name: &str| -> Command {
        match command {
            "bench" => case.run(&["eval", "bench", "--report", name, "valid.png"]),
            "agree" => case.run(&["eval", "agree", "--reference", reference, "--report", name, "valid.png"]),
            "agree --dump-topk" => case.run(&[
                "eval",
                "agree",
                "--reference",
                reference,
                "--report",
                "fresh.json",
                "--dump-topk",
                name,
                "valid.png",
            ]),
            "capture-gram" => case.run(&["eval", "capture-gram", "--output", name, "valid.png"]),
            _ => case.run(&["eval", "trace", "--fixture", fixture, "--output", name]),
        }
    };
    // The sidecar alone is enough to refuse a trace.
    earlier("other.json");
    let commands = [
        ("bench", "report.json", "report already exists"),
        ("agree", "report.json", "report already exists"),
        ("agree --dump-topk", "dump.json", "top-K dump already exists"),
        ("capture-gram", "grams", "output directory already exists"),
        ("trace", "trace.safetensors", "trace or sidecar already exists"),
        ("trace sidecar", "other.safetensors", "trace or sidecar already exists"),
    ];
    for (command, name, refusal) in commands {
        let through = format!("parent/../{name}");
        for spelling in [name, through.as_str()] {
            let refused = output(&mut build(command, spelling));
            failure(&refused, 1, Some(refusal));
            assert!(!case.path("missing").exists(), "{command} {spelling}");
        }
        // A name that is free: past the checks, to what comes next.
        let free = format!("missing/../free-{name}");
        let accepted = output(&mut build(command, &free));
        let stderr = String::from_utf8_lossy(&accepted.stderr);
        assert_eq!(accepted.status.code(), Some(1), "{command}: {stderr}");
        assert!(!stderr.contains("already exists"), "{command}: {stderr}");
        assert!(!case.path("missing").exists(), "{command}: {stderr}");
    }
    for file in [&report, &dump, &trace, &sidecar] {
        assert_eq!(fs::read_to_string(file).unwrap(), "earlier\n");
    }
    assert_eq!(fs::read_dir(case.path("grams")).unwrap().count(), 1);
}

/// A link at the name of an output is taken, whatever it leads to: writing
/// the output with `create_new` would refuse it.
#[cfg(unix)]
#[test]
fn a_link_at_the_name_of_an_eval_output_is_taken_even_when_it_leads_nowhere() {
    use std::os::unix::fs::symlink;

    let case = Case::new();
    symlink("nowhere/deeper", case.path("dangling.json")).unwrap();
    symlink("nowhere/deeper", case.path("dangling-grams")).unwrap();
    let refused = output(&mut case.run(&["eval", "bench", "--report", "dangling.json", "valid.png"]));
    failure(&refused, 1, Some("report already exists"));
    let refused = output(&mut case.run(&["eval", "capture-gram", "--output", "dangling-grams", "valid.png"]));
    failure(&refused, 1, Some("output directory already exists"));
    assert!(!case.path("missing").exists());
    assert!(!case.path("nowhere").exists());
}

/// Parsed, invalid and early-refused list commands all protect list members.
#[test]
fn research_batch_diagnostics_never_append_to_a_listed_image() {
    let case = Case::new();
    write_file(case.directory.path(), "pages.txt", b"valid.png\n");
    write_file(case.directory.path(), "invalid.txt", b"valid.png\n\xff\n");
    write_file(case.directory.path(), "broken.toml", b"not valid [toml\n");
    let before = fs::read(case.path("valid.png")).unwrap();
    for (list, config, tail) in [
        ("pages.txt", None, vec![]),
        ("pages.txt", Some("broken.toml"), vec!["--model", "missing"]),
        ("pages.txt", None, vec!["--bogus"]),
        ("invalid.txt", None, vec!["--model", "missing"]),
        ("invalid.txt", None, vec!["--bogus"]),
    ] {
        let result = cli_run::cli(Some(case.directory.path()), config, None)
            .args(["eval", "batch", "--list", list, "--records", "out.jsonl"])
            .args(tail)
            .stderr(case.append("valid.png"))
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert_eq!(fs::read(case.path("valid.png")).unwrap(), before);
        assert!(!case.path("out.jsonl").exists());
    }
    let error = cli_run::cli(Some(case.directory.path()), None, None)
        .args([
            "eval",
            "batch",
            "--model",
            "missing",
            "--list",
            "invalid.txt",
            "--records",
            "out.jsonl",
        ])
        .output()
        .unwrap();
    failure(&error, 1, Some("stream did not contain valid UTF-8"));
    #[cfg(unix)]
    if std::path::Path::new("/dev/stdin").exists() {
        use std::{io::Write, process::Stdio};
        for extra in [b"".as_slice(), b"\xff\n"] {
            let mut child = cli_run::cli(Some(case.directory.path()), None, None)
                .args([
                    "eval",
                    "batch",
                    "--model",
                    "missing",
                    "--list",
                    "/dev/stdin",
                    "--records",
                    "out.jsonl",
                ])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(case.append("valid.png"))
                .spawn()
                .unwrap();
            let mut stdin = child.stdin.take().unwrap();
            stdin.write_all(b"valid.png\n").unwrap();
            stdin.write_all(extra).unwrap();
            drop(stdin);
            assert!(!child.wait_with_output().unwrap().status.success());
            assert_eq!(fs::read(case.path("valid.png")).unwrap(), before);
        }
        // A parser error does not read a pipe to look for more paths.
        // When there is no known alias, it still writes the diagnostic.
        let log = write_file(case.directory.path(), "error.log", b"");
        let error = cli_run::cli(Some(case.directory.path()), None, None)
            .args([
                "eval",
                "batch",
                "--list",
                "/dev/stdin",
                "--records",
                "out.jsonl",
                "--bogus",
            ])
            .stdin(Stdio::null())
            .stderr(case.append("error.log"))
            .output()
            .unwrap();
        assert_eq!(error.status.code(), Some(2));
        assert!(
            fs::read_to_string(log)
                .unwrap()
                .contains("unexpected argument '--bogus'")
        );
        assert_eq!(fs::read(case.path("valid.png")).unwrap(), before);
    }
    for (list, expected) in [
        ("absent.txt", "reading the input list absent.txt"),
        ("invalid.txt", "stream did not contain valid UTF-8"),
    ] {
        let log = std::fs::File::create(case.path("error.log")).unwrap();
        let error = cli_run::cli(Some(case.directory.path()), None, None)
            .args([
                "eval",
                "batch",
                "--model",
                "missing",
                "--list",
                list,
                "--records",
                "out.jsonl",
            ])
            .stderr(log)
            .output()
            .unwrap();
        assert_eq!(error.status.code(), Some(1));
        let diagnostic = fs::read_to_string(case.path("error.log")).unwrap();
        assert!(diagnostic.starts_with("error: reading the input list"), "{diagnostic}");
        assert!(diagnostic.contains(expected), "{diagnostic}");
        assert!(!case.path("out.jsonl").exists());
    }
}

#[test]
fn research_batch_records_cannot_replace_its_inputs_or_config() {
    let case = Case::new();
    write_file(case.directory.path(), "pages.txt", b"valid.png\n");
    write_file(case.directory.path(), "empty.toml", b"");
    let model = case.stub();
    for name in ["pages.txt", "valid.png", "empty.toml", "stub/model.safetensors"] {
        let before = fs::read(case.path(name)).unwrap();
        let result = cli_run::cli(Some(case.directory.path()), Some("empty.toml"), None)
            .args([
                "eval",
                "batch",
                "--model",
                model,
                "--mode",
                "exact",
                "--list",
                "pages.txt",
                "--records",
                name,
            ])
            .output()
            .unwrap();
        failure(&result, 1, Some("would write"));
        assert_eq!(fs::read(case.path(name)).unwrap(), before);
    }
}

#[test]
fn research_batch_checks_its_records_and_draft_head_before_loading_weights() {
    let case = Case::new();
    write_file(case.directory.path(), "pages.txt", b"valid.png\n");
    fs::create_dir(case.path("directory.jsonl")).unwrap();
    fs::write(case.path("notes.jsonl"), b"not a record\n").unwrap();
    let model = case.stub();
    let batch = |records: &str, extra: &[&str]| {
        let mut command = cli_run::cli(Some(case.directory.path()), None, None);
        command
            .args([
                "eval",
                "batch",
                "--model",
                model,
                "--mode",
                "exact",
                "--list",
                "pages.txt",
                "--records",
                records,
            ])
            .args(extra);
        command
    };
    for (path, flags, message) in [
        ("directory.jsonl", &[][..], "is a directory"),
        ("absent/records.jsonl", &[][..], "opening the records file"),
        ("notes.jsonl", &[][..], "line 1 is not a record"),
        (
            "unused.jsonl",
            &["--drafter", "head"][..],
            "the draft-head drafters need a draft head file",
        ),
    ] {
        let error = failure(&output(&mut batch(path, flags)), 1, Some(message));
        assert!(!error.contains(output_case::STUB_LOAD), "{error}");
    }
    failure(&output(&mut batch("valid.jsonl", &[])), 1, Some(output_case::STUB_LOAD));
    assert!(!case.path("unused.jsonl").exists());
    assert_eq!(fs::read(case.path("notes.jsonl")).unwrap(), b"not a record\n");

    #[cfg(unix)]
    {
        use std::{
            process::Stdio,
            time::{Duration, Instant},
        };

        let made = Command::new("mkfifo").arg(case.path("records.pipe")).status();
        if made.is_ok_and(|status| status.success()) {
            let mut child = batch("records.pipe", &[]).stderr(Stdio::piped()).spawn().unwrap();
            let began = Instant::now();
            while child.try_wait().unwrap().is_none() {
                if began.elapsed() > Duration::from_secs(5) {
                    child.kill().unwrap();
                    child.wait().unwrap();
                    panic!("batch waited for a records pipe reader before reporting its broken model");
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            failure(&child.wait_with_output().unwrap(), 1, Some(output_case::STUB_LOAD));
        }
    }
}
