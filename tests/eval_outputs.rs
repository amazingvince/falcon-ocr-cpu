//! The files the research commands (`focr eval`) write, never replaced: a
//! report, a top-K dump, a trace with its sidecar and a Gram folder that
//! exists are refused before the model is looked for, whatever the name is
//! spelled like, and so is an output of theirs, `pack` or `trace` that
//! cannot be made. No weights: a check made before the lookup is reached
//! with an absent model folder.
use std::{fs, process::Command};

#[cfg(unix)]
#[path = "support/names.rs"]
mod names;
#[path = "support/output_case.rs"]
mod output_case;
#[cfg(unix)]
use names::name_max;
use output_case::{Case, arg, fails, output};

/// The research commands make the folder of their reports, traces and Grams
/// and never replace one that exists: the check asks the name as it will be
/// once the folders are made, so `missing/..` does not hide the file, and a
/// link at the name, to nothing too, is taken as `create_new` takes it. Each
/// refusal comes before the model is looked for and leaves what is there and
/// makes nothing; the control, a name that is free, gets past every check.
#[test]
fn the_eval_outputs_through_a_folder_not_made_yet_are_never_replaced() {
    let case = Case::new();
    let fixture = case.write("fixture.safetensors", b"fixture\n");
    let fixture = arg(&fixture);
    let reference = case.write("reference.json", b"{}\n");
    let reference = arg(&reference);
    let earlier = |name: &str| case.write(name, b"earlier\n");
    let (report, dump, trace, sidecar) = (
        earlier("report.json"),
        earlier("dump.json"),
        earlier("trace.safetensors"),
        earlier("trace.json"),
    );
    earlier("grams/layers.0.attention.wqkv.weight.gram.npy");
    // The commands, each with the file name it must not replace, spelled
    // `missing/../NAME`, which is NAME, and its refusal.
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
        let through = format!("missing/../{name}");
        for spelling in [name, through.as_str()] {
            let refused = output(&mut build(command, spelling));
            fails(&refused, refusal);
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
    for name in ["dangling.json", "missing/../dangling.json"] {
        let refused = output(&mut case.run(&["eval", "bench", "--report", name, "valid.png"]));
        fails(&refused, "report already exists");
    }
    let refused = output(&mut case.run(&["eval", "capture-gram", "--output", "dangling-grams", "valid.png"]));
    fails(&refused, "output directory already exists");
    assert!(!case.path("missing").exists());
    assert!(!case.path("nowhere").exists());
}

/// Every command that writes an output once its work is done (the `eval`
/// reports, dump, trace and Grams, after the whole timed run; `pack` and
/// `trace` after the load) refuses before the model is looked for an
/// output that cannot be made: a name longer than the file system takes,
/// a loop of links or a file on the way, a link to nothing on the way, a
/// file name ending in a separator, and for `pack` and `trace`, which make
/// no folder, a folder that does not exist (the `eval` commands make
/// theirs). A free name, the control, gets past every check, and no
/// refusal makes anything.
#[cfg(unix)]
#[test]
fn an_output_that_cannot_be_made_is_refused_before_the_lookup() {
    use std::os::unix::fs::symlink;

    let case = Case::new();
    let fixture = case.write("fixture.safetensors", b"fixture\n");
    let fixture = arg(&fixture);
    let reference = case.write("reference.json", b"{}\n");
    let reference = arg(&reference);
    case.write("file.txt", b"a file\n");
    symlink("lb", case.path("la")).unwrap();
    symlink("la", case.path("lb")).unwrap();
    symlink("nowhere/x", case.path("dangling")).unwrap();
    symlink("nowhere/result", case.path("sidecar.json")).unwrap();
    fs::create_dir(case.path("results")).unwrap();
    symlink("file.txt/../results", case.path("blocked")).unwrap();
    symlink("pending/../results", case.path("later")).unwrap();
    symlink("results", case.path("folder.st")).unwrap();
    symlink("folder.st/result.json", case.path("folder.json")).unwrap();
    let long = "n".repeat(name_max(case.directory.path()) + 1);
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
            "eval trace" => case.run(&["eval", "trace", "--fixture", fixture, "--output", name]),
            "trace" => case.run(&["trace", "--fixture", fixture, "--output", name]),
            _ => case.run(&["pack", "--output", name]),
        }
    };
    // The tensor writer replaces the link. Only the JSON writer needs
    // the folder at the other end.
    for command in ["trace", "pack"] {
        let accepted = output(&mut build(command, "dangling"));
        let free = output(&mut build(command, "free-out"));
        assert_eq!(accepted.stderr, free.stderr);
        // Replacing this directory link would cut off the sidecar.
        fails(&output(&mut build(command, "folder.st")), "folder.st is a directory");
    }
    fails(
        &output(&mut build("trace", "sidecar.st")),
        "the trace's result sidecar.json",
    );
    // (command, makes its folders, its output is a folder)
    let commands = [
        ("bench", true, false),
        ("agree", true, false),
        ("agree --dump-topk", true, false),
        ("capture-gram", true, true),
        ("eval trace", true, false),
        ("trace", false, false),
        ("pack", false, false),
    ];
    for (command, makes_folders, folder) in commands {
        // (name, refused, what the refusal says)
        let names = [
            (long.as_str(), true, "File name too long"),
            ("la/out", true, "Too many levels of symbolic links"),
            ("file.txt/out", true, ""),
            ("file.txt/../results/out", true, ""),
            ("la/../results/out", true, ""),
            ("blocked/out", true, ""),
            ("dangling/out", true, ""),
            ("new/", !folder, "a name that ends in a separator can only be a folder"),
            ("new/sub/out", !makes_folders, "does not exist"),
            ("pending/../later/out", !makes_folders, "does not exist"),
            ("free-out", false, ""),
        ];
        for (name, refused, says) in names {
            let ran = output(&mut build(command, name));
            let stderr = String::from_utf8_lossy(&ran.stderr);
            let shown = &name[..name.len().min(40)];
            assert_eq!(ran.status.code(), Some(1), "{command} {shown}: {stderr}");
            // A refusal names the output; any other failure (the absent
            // model, the stub reference) does not.
            assert_eq!(
                stderr.contains(&format!(" {name}")),
                refused,
                "{command} {shown}: {stderr}"
            );
            assert!(!refused || stderr.contains(says), "{command} {shown}: {stderr}");
            assert!(
                !case.path("new").exists() && !case.path("nowhere").exists() && !case.path("pending").exists(),
                "{command} {shown}"
            );
        }
    }
}
