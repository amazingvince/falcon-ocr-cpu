//! A command whose stderr is a regular file holds its lines until it knows
//! the file is none of its own, and then writes them all, in order; one
//! whose stderr is one of its files writes nothing there and exits 1,
//! whatever it would have said: a usage error of the parser, a usage error
//! of the flags, a failure before the inputs are read, an error about the
//! model. A command whose stdout is one of its files, where it would print,
//! is refused with an error. Each refusal has a control: the same command
//! with stderr on a pipe, which says what it would have written. No
//! weights: every command here ends before a model loads.
use std::{
    fs::{self, File, OpenOptions},
    path::PathBuf,
    process::{Command, Output, Stdio},
};

// The fixture's helper reads these through `super`.
use falcon_ocr::{
    model::{PACKED_FORMAT, PACKED_FORMAT_FP32},
    quant::Profile,
};
#[path = "support/cli_run.rs"]
mod cli_run;
#[path = "support/files.rs"]
mod files;
#[path = "support/images.rs"]
mod images;
use files::write_file;
use images::white_png;

#[path = "support/packed_fixture.rs"]
mod packed_fixture;
use packed_fixture::fabricate_packed;

/// A temporary working directory with a page in it, `p.png`, and a home,
/// cache and config folder of its own.
struct Case {
    root: tempfile::TempDir,
    isolation: cli_run::Isolation,
}

impl Case {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        for dir in ["work", "home", "cache", "config"] {
            fs::create_dir(root.path().join(dir)).unwrap();
        }
        let isolation = cli_run::Isolation {
            cache: "cache".into(),
            config: Some("config"),
            removals: &["NO_COLOR", "CLICOLOR_FORCE", "RAYON_NUM_THREADS", "RAYON_RS_NUM_CPUS"],
        };
        let case = Self { root, isolation };
        white_png(&case.path("p.png"));
        case
    }

    /// `name` in the working directory.
    fn path(&self, name: &str) -> PathBuf {
        self.root.path().join("work").join(name)
    }

    /// A folder `w` with a near-exact kernel-ready header as
    /// `w/near.safetensors` and the files a model file has beside it.
    fn model_file(&self) -> &'static str {
        fs::create_dir_all(self.path("w")).unwrap();
        fabricate_packed(&self.path("w/near.safetensors"), "w16-body-kv-q16");
        write_file(&self.path(""), "w/tokenizer.json", b"{\"tokenizer\":1}\n");
        write_file(&self.path(""), "w/config.json", b"{\"config\":1}\n");
        write_file(&self.path(""), "w/falcon-ocr-v1.5-draft-head.safetensors", b"head");
        "w/near.safetensors"
    }

    /// The file `name` opened for appending, for a redirected stream.
    fn append(&self, name: &str) -> Stdio {
        Stdio::from(OpenOptions::new().append(true).open(self.path(name)).unwrap())
    }

    /// The file `name` opened for reading, for a redirected stdin.
    fn read(&self, name: &str) -> Stdio {
        Stdio::from(File::open(self.path(name)).unwrap())
    }

    /// Run the command `make` gives with its stderr appended to `file`, one
    /// of its own: exit 1, nothing on stdout (a pipe here), and `file` as it
    /// was. Then the same command with stderr on a pipe: exit `code`, and
    /// `said` on stderr, which is what the file was spared.
    fn spared(&self, file: &str, code: i32, said: &str, make: impl Fn() -> Command) {
        let before = fs::read(self.path(file)).unwrap();
        let mut command = make();
        let refused = command.stderr(self.append(file)).output().unwrap();
        assert_eq!(refused.status.code(), Some(1), "{file}: {said}");
        assert!(refused.stdout.is_empty(), "{file}: {:?}", refused.stdout);
        let after = fs::read(self.path(file)).unwrap();
        assert!(
            after == before,
            "{file} was written to: {}",
            String::from_utf8_lossy(&after)
        );
        let control = make().output().unwrap();
        let stderr = String::from_utf8_lossy(&control.stderr);
        assert_eq!(control.status.code(), Some(code), "{file}: {stderr}");
        assert!(stderr.contains(said), "{file}: expected {said:?}, got {stderr:?}");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn a_parser_error_uses_the_same_config_for_colour_and_model_files() {
    use std::io::Write;

    let case = Case::new();
    let tokenizer = write_file(&case.path(""), "m/tokenizer.json", b"{}\n");
    let mut child = case
        .isolation
        .command(case.root.path(), &["--config", "/dev/stdin", "--offline", "--bad-flag"])
        .stdin(Stdio::piped())
        .stderr(case.append("m/tokenizer.json"))
        .spawn()
        .unwrap();
    writeln!(child.stdin.take().unwrap(), "model = '{}'", case.path("m").display()).unwrap();
    assert_eq!(child.wait().unwrap().code(), Some(1));
    assert_eq!(fs::read(tokenizer).unwrap(), b"{}\n");
}

/// The flags that make recognition a usage error after parsing.
const TOO_SMALL: [&str; 4] = ["--min-dimension", "200", "--max-dimension", "128"];

#[test]
fn help_and_version_do_not_use_command_files() {
    let case = Case::new();
    let log = write_file(&case.path(""), "artifacts/model/log", b"earlier\n");
    for flag in ["--help", "--version"] {
        let ran = case
            .isolation
            .command(case.root.path(), &["--no-config", "--offline", flag])
            .stderr(case.append("artifacts/model/log"))
            .output()
            .unwrap();
        assert!(ran.status.success());
        assert!(!ran.stdout.is_empty());
        assert_eq!(fs::read(&log).unwrap(), b"earlier\n");
    }
}

#[test]
fn the_named_image_gets_no_line_before_option_validation() {
    let case = Case::new();
    case.spared("p.png", 2, "--min-dimension 200 must be at most", || {
        case.isolation.command(
            case.root.path(),
            &[&["--no-config", "--offline", "p.png"][..], &TOO_SMALL].concat(),
        )
    });
    case.spared("p.png", 2, "--decode-threads must be", || {
        case.isolation.command(
            case.root.path(),
            &[
                "--no-config",
                "--offline",
                "p.png",
                "--threads",
                "2",
                "--decode-threads",
                "8",
            ],
        )
    });
}

#[test]
fn the_file_stdin_reads_gets_no_line() {
    let case = Case::new();
    let stdin = |flags: &[&str], file: &str| {
        let mut command = case.isolation.command(case.root.path(), &["--no-config", "--offline"]);
        command.args(flags).stdin(case.read(file));
        command
    };
    case.spared("p.png", 2, "unexpected argument", || stdin(&["-", "-"], "p.png"));
    let page = fs::read(case.path("p.png")).unwrap();
    write_file(&case.path(""), "cut.png", &page[..page.len() / 2]);
    case.spared("cut.png", 1, "decoding the image on stdin", || stdin(&["-"], "cut.png"));
    for file in ["comments.txt", "bytes.bin"] {
        write_file(&case.path(""), file, b"not an image\n");
        case.spared(file, 1, "decoding the image on stdin", || stdin(&["-"], file));
    }
}

#[cfg(unix)]
#[test]
fn a_searchable_model_folder_need_not_allow_listing() {
    use std::os::unix::fs::PermissionsExt;

    let case = Case::new();
    let file = write_file(&case.path(""), "m/tokenizer.json", b"{}\n");
    fs::hard_link(file, case.path("log")).unwrap();
    let dir = case.path("m");
    let permissions = fs::metadata(&dir).unwrap().permissions();
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o311)).unwrap();
    case.spared("log", 2, "unexpected argument '--bad-flag'", || {
        case.isolation.command(
            case.root.path(),
            &["--no-config", "--offline", "--model", "m", "--bad-flag"],
        )
    });
    fs::set_permissions(dir, permissions).unwrap();
}

#[test]
fn an_unrelated_log_in_the_model_folder_receives_diagnostics() {
    let case = Case::new();
    let model_file = case.model_file();
    write_file(&case.path(""), "m/tokenizer.json", b"{}\n");
    write_file(&case.path(""), "exists.json", b"{}\n");
    for (log, arguments) in [
        ("m/ocr.log", &["--no-config", "--offline", "--model", "m", "p.png"][..]),
        (
            "m/ocr.log",
            &["--no-config", "--offline", "--model", "m", "--bad-flag", "p.png"],
        ),
        (
            "w/ocr.log",
            &[
                "--no-config",
                "--offline",
                "--model-file",
                model_file,
                "--mode",
                "fast",
                "p.png",
            ],
        ),
        (
            "m/ocr.log",
            &[
                "--no-config",
                "eval",
                "--model",
                "m",
                "bench",
                "--report",
                "exists.json",
                "p.png",
            ],
        ),
    ] {
        let control = case.isolation.command(case.root.path(), arguments).output().unwrap();
        assert!(!control.status.success());
        assert!(!control.stderr.is_empty());
        write_file(&case.path(""), log, b"earlier\n");
        let logged = case
            .isolation
            .command(case.root.path(), arguments)
            .stderr(case.append(log))
            .output()
            .unwrap();
        assert_eq!(logged.status.code(), control.status.code(), "{arguments:?}");
        assert_eq!(logged.stdout, control.stdout);
        let mut expected = b"earlier\n".to_vec();
        expected.extend_from_slice(&control.stderr);
        assert_eq!(fs::read(case.path(log)).unwrap(), expected, "{arguments:?}");
    }
}

#[test]
fn the_files_beside_a_model_file_get_no_line() {
    let case = Case::new();
    let model_file = case.model_file();
    let focr = |flags: &[&str]| {
        let mut command = case.isolation.command(
            case.root.path(),
            &["--no-config", "--offline", "--model-file", model_file],
        );
        command.args(flags);
        command
    };
    for file in [
        "w/tokenizer.json",
        "w/config.json",
        "w/falcon-ocr-v1.5-draft-head.safetensors",
    ] {
        case.spared(file, 1, "--mode fast was requested", || {
            focr(&["--mode", "fast", "p.png"])
        });
    }
    write_file(&case.path(""), "exists.json", b"{}\n");
    case.spared("w/tokenizer.json", 1, "report already exists", || {
        focr(&["eval", "bench", "--report", "exists.json", "p.png"])
    });
    case.spared("w/tokenizer.json", 1, "nope.json", || {
        focr(&[
            "eval",
            "agree",
            "--reference",
            "nope.json",
            "--report",
            "r.json",
            "p.png",
        ])
    });
}

#[test]
fn a_parser_error_spares_named_image_config_and_model_files() {
    let case = Case::new();
    let unknown = "unexpected argument '--no-such-flag'";
    case.spared("p.png", 2, unknown, || {
        case.isolation
            .command(case.root.path(), &["--no-config", "p.png", "--no-such-flag"])
    });
    write_file(&case.path(""), "c.toml", b"model = \"m\"\noffline = true\n");
    write_file(&case.path(""), "m/tokenizer.json", b"{}\n");
    for config in [&["--config", "c.toml"][..], &["--config=c.toml"]] {
        for file in ["c.toml", "m/tokenizer.json"] {
            case.spared(file, 2, unknown, || {
                case.isolation
                    .command(case.root.path(), &[config, &["--no-such-flag", "p.png"]].concat())
            });
        }
    }
}

#[test]
fn parser_error_file_names_follow_claps_argument_boundaries() {
    let case = Case::new();
    let unknown = "unexpected argument '--no-such-flag'";
    for name in ["doctor", "eval", "run", "pack", "inspect", "trace"] {
        write_file(&case.path(""), name, b"earlier\n");
        case.spared(name, 2, unknown, || {
            case.isolation
                .command(case.root.path(), &["--no-config", "--no-such-flag", "--", name])
        });
    }
    write_file(&case.path(""), "head.safetensors", b"earlier\n");
    case.spared("head.safetensors", 2, unknown, || {
        case.isolation.command(
            case.root.path(),
            &[
                "--no-config",
                "--draft-head=head.safetensors",
                "--no-such-flag",
                "p.png",
            ],
        )
    });
    // A subcommand word without `--` names no file.
    write_file(&case.path(""), "doctor", b"earlier\n");
    let output = case
        .isolation
        .command(case.root.path(), &["--no-config", "--no-such-flag", "doctor"])
        .stderr(case.append("doctor"))
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(fs::read_to_string(case.path("doctor")).unwrap().contains(unknown));
}

#[test]
fn a_file_named_where_a_folder_is_expected_gets_no_line() {
    let case = Case::new();
    write_file(&case.path(""), "m/tokenizer.json", b"{}\n");
    let not_a_folder = "is not a folder";
    case.spared("m/tokenizer.json", 1, not_a_folder, || {
        case.isolation.command(
            case.root.path(),
            &["--no-config", "--model", "m/tokenizer.json", "p.png"],
        )
    });
    case.spared("m/tokenizer.json", 1, not_a_folder, || {
        case.isolation.command(
            case.root.path(),
            &[
                "--no-config",
                "eval",
                "--model",
                "m/tokenizer.json",
                "bench",
                "--report",
                "r.json",
                "p.png",
            ],
        )
    });
    write_file(&case.path(""), "c.toml", b"model = \"m/tokenizer.json\"\n");
    case.spared("m/tokenizer.json", 1, not_a_folder, || {
        case.isolation
            .command(case.root.path(), &["--config", "c.toml", "p.png"])
    });
}

#[test]
fn a_usage_error_of_the_parser_gets_no_file_a_flag_makes_the_commands() {
    let case = Case::new();
    let unknown = "unexpected argument '--bogus'";
    let model_file = case.model_file();
    write_file(&case.path(""), "T.json", b"{\"old\":1}\n");
    case.spared("T.json", 2, unknown, || {
        case.isolation.command(
            case.root.path(),
            &[
                "--no-config",
                "trace",
                "--fixture",
                "fx.json",
                "--output",
                "T.st",
                "--bogus",
            ],
        )
    });
    case.spared("w/tokenizer.json", 2, unknown, || {
        case.isolation.command(
            case.root.path(),
            &["--no-config", "--model-file", model_file, "--bogus", "p.png"],
        )
    });
    // A file beside a page is none of the command's: the usage error is
    // written there.
    write_file(&case.path(""), "run.log", b"");
    let logged = case
        .isolation
        .command(case.root.path(), &["--no-config", "--bogus", "p.png"])
        .stderr(case.append("run.log"))
        .output()
        .unwrap();
    assert_eq!(logged.status.code(), Some(2));
    let log = fs::read_to_string(case.path("run.log")).unwrap();
    assert!(log.starts_with("error: unexpected argument '--bogus'"), "{log}");
}

#[test]
fn a_report_on_stdout_is_not_written_into_a_file_the_command_reads() {
    let case = Case::new();
    let model_file = case.model_file();
    write_file(&case.path(""), "conf.toml", b"quiet = false\n");
    write_file(&case.path(""), "w/head.safetensors", b"head");
    // What the refusal says the file is: one the command reads, or one in
    // a model folder it may use, which is to be left.
    let reads = "a file this command reads or writes, where its output would be written; redirect stdout elsewhere";
    let in_w = "a file in w, a model folder this command may use, where its output would be written; redirect stdout \
                to a file outside that folder";
    let printed = |file: &str, why: &str, args: &[&str]| {
        let before = fs::read(case.path(file)).unwrap();
        let refused = case
            .isolation
            .command(case.root.path(), args)
            .stdout(case.append(file))
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&refused.stderr);
        assert_eq!(refused.status.code(), Some(1), "{file}: {stderr}");
        let expected = format!("error: stdout is {file}, {why}");
        assert!(stderr.contains(&expected), "{file}: {stderr}");
        assert!(fs::read(case.path(file)).unwrap() == before, "{file} was written to");
    };
    printed("p.png", reads, &["--no-config", "eval", "route", "p.png"]);
    let tokenizer = PathBuf::from("w").join("tokenizer.json");
    let config = PathBuf::from("w").join("config.json");
    printed(
        tokenizer.to_str().unwrap(),
        in_w,
        &["--no-config", "--offline", "--model-file", model_file, "doctor"],
    );
    printed(
        config.to_str().unwrap(),
        in_w,
        &["--no-config", "--offline", "--model", "w", "doctor"],
    );
    printed(
        "conf.toml",
        reads,
        &["--offline", "--config", "conf.toml", "eval", "doctor"],
    );
    printed(
        "w/head.safetensors",
        reads,
        &[
            "--no-config",
            "--offline",
            "--draft-head",
            "w/head.safetensors",
            "doctor",
        ],
    );
    printed(
        config.to_str().unwrap(),
        in_w,
        &["--no-config", "--offline", "--model-file", model_file, "inspect"],
    );
    // Any other file gets the report.
    write_file(&case.path(""), "route.json", b"");
    let routed = case
        .isolation
        .command(case.root.path(), &["--no-config", "eval", "route", "p.png"])
        .stdout(case.append("route.json"))
        .output()
        .unwrap();
    assert!(routed.status.success(), "{}", String::from_utf8_lossy(&routed.stderr));
    assert!(
        fs::read_to_string(case.path("route.json"))
            .unwrap()
            .contains("\"route\"")
    );
}

fn same_lines(case: &Case, make: impl Fn() -> Command) -> (Output, String) {
    let piped = make().output().unwrap();
    write_file(&case.path(""), "log.txt", b"");
    let logged = make().stderr(case.append("log.txt")).output().unwrap();
    let log = fs::read_to_string(case.path("log.txt")).unwrap();
    assert_eq!(log, String::from_utf8_lossy(&piped.stderr));
    assert_eq!(logged.status.code(), piped.status.code(), "{log}");
    assert_eq!(logged.stdout, piped.stdout);
    (piped, log)
}

#[test]
fn held_diagnostics_reach_an_unrelated_file_whole_and_in_order() {
    let case = Case::new();
    let (output, log) = same_lines(&case, || {
        case.isolation
            .command(case.root.path(), &["--no-config", "--no-such-flag"])
    });
    assert_eq!(output.status.code(), Some(2));
    assert!(log.starts_with("error: unexpected argument '--no-such-flag'"), "{log}");
    assert!(log.ends_with("For more information, try '--help'.\n"), "{log}");
    let (output, log) = same_lines(&case, || {
        case.isolation.command(
            case.root.path(),
            &[&["--no-config", "--offline", "p.png"][..], &TOO_SMALL].concat(),
        )
    });
    assert_eq!(output.status.code(), Some(2));
    assert!(log.starts_with("error: --min-dimension 200"), "{log}");
    let (output, log) = same_lines(&case, || {
        case.isolation.command(
            case.root.path(),
            &["--no-config", "--offline", "--model", "absent", "p.png"],
        )
    });
    assert_eq!(output.status.code(), Some(1));
    assert!(log.contains("error: no near-exact model in"), "{log}");
}

#[cfg(unix)]
fn cache(case: &Case) -> PathBuf {
    let output = case
        .isolation
        .command(case.root.path(), &["--no-config", "--offline", "doctor", "--json"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let record: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    PathBuf::from(record["model_lookup"]["cache"]["dir"].as_str().unwrap())
}

#[cfg(unix)]
#[test]
fn a_partial_download_and_the_download_lock_get_no_line() {
    let case = Case::new();
    let cache = cache(&case);
    fs::create_dir_all(&cache).unwrap();
    for name in ["falcon-ocr-v1.5-int16-g64.safetensors.part", ".focr-download.lock"] {
        let file = cache.join(name);
        fs::write(&file, b"partial").unwrap();
        // Through a link in the working directory, which `spared` names.
        let link = format!("{name}.link");
        std::os::unix::fs::symlink(&file, case.path(&link)).unwrap();
        // Without --offline the refused run would download.
        case.spared(&link, 1, "no near-exact model in", || {
            let mut command = case.isolation.command(case.root.path(), &["--no-config", "p.png"]);
            command.arg("--offline");
            command
        });
        let mut command = case.isolation.command(case.root.path(), &["--no-config", "p.png"]);
        let refused = command.stderr(case.append(&link)).output().unwrap();
        assert_eq!(refused.status.code(), Some(1));
        assert_eq!(fs::read(&file).unwrap(), b"partial");
    }
}

#[cfg(all(unix, feature = "download"))]
#[test]
fn the_download_is_announced_while_it_runs() {
    use std::time::{Duration, Instant};

    let case = Case::new();
    write_file(&case.path(""), "log.txt", b"");
    let mut child = case
        .isolation
        .command(case.root.path(), &["--no-config", "p.png"])
        .stdout(Stdio::null())
        .stderr(case.append("log.txt"))
        .spawn()
        .unwrap();
    let start = Instant::now();
    let announced = loop {
        let log = fs::read_to_string(case.path("log.txt")).unwrap();
        if log.contains("downloading") {
            break child.try_wait().unwrap().is_none();
        }
        if child.try_wait().unwrap().is_some() || start.elapsed() > Duration::from_secs(10) {
            break false;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let _ = child.kill();
    let _ = child.wait();
    assert!(announced, "{}", fs::read_to_string(case.path("log.txt")).unwrap());
}
