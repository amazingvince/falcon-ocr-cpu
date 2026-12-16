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
use image::{ImageFormat, Rgb, RgbImage};

#[path = "support/packed_fixture.rs"]
mod packed_fixture;
use packed_fixture::fabricate_packed;

/// A temporary working directory with a page in it, `p.png`, and a home,
/// cache and config folder of its own.
struct Case {
    root: tempfile::TempDir,
}

impl Case {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        for dir in ["work", "home", "cache", "config"] {
            fs::create_dir(root.path().join(dir)).unwrap();
        }
        let case = Self { root };
        case.page("p.png");
        case
    }

    /// `name` in the working directory.
    fn path(&self, name: &str) -> PathBuf {
        self.root.path().join("work").join(name)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.path(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, bytes).unwrap();
        path
    }

    /// A small white PNG page at `name`.
    fn page(&self, name: &str) -> PathBuf {
        let path = self.path(name);
        RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]))
            .save_with_format(&path, ImageFormat::Png)
            .unwrap();
        path
    }

    /// A folder `w` with a near-exact kernel-ready header as
    /// `w/near.safetensors` and the files a model file has beside it.
    fn model_file(&self) -> &'static str {
        fs::create_dir_all(self.path("w")).unwrap();
        fabricate_packed(&self.path("w/near.safetensors"), "w16-body-kv-q16");
        self.write("w/tokenizer.json", b"{\"tokenizer\":1}\n");
        self.write("w/config.json", b"{\"config\":1}\n");
        self.write("w/falcon-ocr-v1.5-draft-head.safetensors", b"head");
        "w/near.safetensors"
    }

    /// `focr ARGS` from the working directory, with the case's home, cache
    /// and config folders, a proxy that refuses every connection and stdin
    /// `/dev/null`.
    fn focr(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_focr"));
        command
            .current_dir(self.path(""))
            .env("HOME", self.root.path().join("home"))
            .env("XDG_CACHE_HOME", self.root.path().join("cache"))
            .env("XDG_CONFIG_HOME", self.root.path().join("config"))
            .env_remove("NO_PROXY")
            .env_remove("no_proxy")
            .env_remove("NO_COLOR")
            .env_remove("CLICOLOR_FORCE")
            .env_remove("RAYON_NUM_THREADS")
            .env_remove("RAYON_RS_NUM_CPUS")
            .stdin(Stdio::null())
            .args(args);
        for proxy in [
            "ALL_PROXY",
            "all_proxy",
            "HTTPS_PROXY",
            "https_proxy",
            "HTTP_PROXY",
            "http_proxy",
        ] {
            command.env(proxy, "http://127.0.0.1:9");
        }
        command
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

/// Reading the config from a pipe for the colour leaves nothing for
/// a second read. The same config must protect the model's files.
#[cfg(target_os = "linux")]
#[test]
fn a_parser_error_uses_the_same_config_for_colour_and_model_files() {
    use std::io::Write;

    let case = Case::new();
    let tokenizer = case.write("m/tokenizer.json", b"{}\n");
    let mut child = case
        .focr(&["--config", "/dev/stdin", "--offline", "--bad-flag"])
        .stdin(Stdio::piped())
        .stderr(case.append("m/tokenizer.json"))
        .spawn()
        .unwrap();
    writeln!(child.stdin.take().unwrap(), "model = '{}'", case.path("m").display()).unwrap();
    assert_eq!(child.wait().unwrap().code(), Some(1));
    assert_eq!(fs::read(tokenizer).unwrap(), b"{}\n");
}

/// The flags that make recognition a usage error after the arguments
/// parse.
const TOO_SMALL: [&str; 4] = ["--min-dimension", "200", "--max-dimension", "128"];

#[test]
fn help_and_version_do_not_use_command_files() {
    let case = Case::new();
    let log = case.write("artifacts/model/log", b"earlier\n");
    for flag in ["--help", "--version"] {
        let ran = case
            .focr(&["--no-config", "--offline", flag])
            .stderr(case.append("artifacts/model/log"))
            .output()
            .unwrap();
        assert!(ran.status.success());
        assert!(!ran.stdout.is_empty());
        assert_eq!(fs::read(&log).unwrap(), b"earlier\n");
    }
}

#[test]
fn a_page_that_a_list_names_gets_no_line_before_the_list_is_read() {
    let case = Case::new();
    case.write("list.txt", b"# pages\np.png\n");
    let recognize = |flags: &[&str]| {
        let mut command = case.focr(&["--no-config", "--offline"]);
        command.args(flags);
        command
    };
    let usage = "--min-dimension 200 must be at most";
    // A usage error of the flags, with the page named in a --list file and
    // in a list on stdin.
    case.spared("p.png", 2, usage, || {
        recognize(&[&["--list", "list.txt"][..], &TOO_SMALL].concat())
    });
    case.spared("p.png", 2, usage, || {
        let mut command = recognize(&[&["-"][..], &TOO_SMALL].concat());
        command.stdin(case.read("list.txt"));
        command
    });
    // A --records folder that does not exist, and a decode team larger
    // than the pool, which the runner checks first.
    case.spared("p.png", 1, "the folder nodir does not exist", || {
        recognize(&["--list", "list.txt", "--records", "nodir/book.jsonl"])
    });
    case.spared("p.png", 2, "--decode-threads must be", || {
        recognize(&["--list", "list.txt", "--threads", "2", "--decode-threads", "8"])
    });
    // The page file of a listed page, and of a page on the command line,
    // spared an error about the draft head.
    case.write("out/p.txt", b"earlier text\n");
    for inputs in [&["--list", "list.txt"][..], &["p.png"]] {
        case.spared("out/p.txt", 1, "absent.safetensors", || {
            recognize(&[inputs, &["--output-dir", "out", "--draft-head", "absent.safetensors"]].concat())
        });
    }
}

#[test]
fn the_file_stdin_reads_gets_no_line() {
    let case = Case::new();
    let stdin = |flags: &[&str], file: &str| {
        let mut command = case.focr(&["--no-config", "--offline"]);
        command.args(flags).stdin(case.read(file));
        command
    };
    // An image under `--list -`, stdin named twice, and an image that
    // stops short.
    case.spared("p.png", 2, "stdin holds an image", || stdin(&["--list", "-"], "p.png"));
    case.spared("p.png", 2, "stdin can be read only once", || {
        stdin(&["-", "-"], "p.png")
    });
    let page = fs::read(case.path("p.png")).unwrap();
    case.write("cut.png", &page[..page.len() / 2]);
    case.spared("cut.png", 1, "decoding the image on stdin", || stdin(&["-"], "cut.png"));
    // A list of comments only, and bytes that are neither image nor text.
    case.write("comments.txt", b"# nothing yet\n");
    case.spared("comments.txt", 1, "stdin lists none", || stdin(&["-"], "comments.txt"));
    case.write("bytes.bin", b"\xff\xfe\x00data");
    case.spared("bytes.bin", 1, "neither a PNG or JPEG image", || {
        stdin(&["-"], "bytes.bin")
    });
}

#[cfg(unix)]
#[test]
fn a_searchable_model_folder_need_not_allow_listing() {
    use std::os::unix::fs::PermissionsExt;

    let case = Case::new();
    let file = case.write("m/tokenizer.json", b"{}\n");
    fs::hard_link(file, case.path("log")).unwrap();
    let dir = case.path("m");
    let permissions = fs::metadata(&dir).unwrap().permissions();
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o311)).unwrap();
    case.spared("log", 2, "unexpected argument '--bad-flag'", || {
        case.focr(&["--no-config", "--offline", "--model", "m", "--bad-flag"])
    });
    fs::set_permissions(dir, permissions).unwrap();
}

#[test]
fn the_files_beside_a_model_file_get_no_line() {
    let case = Case::new();
    let model_file = case.model_file();
    let focr = |flags: &[&str]| {
        let mut command = case.focr(&["--no-config", "--offline", "--model-file", model_file]);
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
    // `doctor` notes the batch size it plans before its report.
    case.spared(
        "w/tokenizer.json",
        0,
        "is the automatic size for a run of at least",
        || focr(&["--batch-size", "auto", "doctor"]),
    );
    case.write("exists.json", b"{}\n");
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
fn a_usage_error_of_the_parser_gets_no_file_the_arguments_name() {
    let case = Case::new();
    let parse = |args: &[&str]| case.focr(args);
    let unknown = "unexpected argument '--no-such-flag'";
    case.spared("p.png", 2, "--output is not a flag of recognition", || {
        parse(&["--no-config", "p.png", "--output", "x"])
    });
    case.write("list.txt", b"p.png\n");
    case.spared("list.txt", 2, unknown, || {
        parse(&["--no-config", "--list", "list.txt", "--no-such-flag"])
    });
    // A page that only the list names.
    case.spared("p.png", 2, unknown, || {
        parse(&["--no-config", "--list", "list.txt", "--no-such-flag"])
    });
    // The config file, given as `--config=FILE` too, and a file of the
    // model folder its `model` names.
    case.write("c.toml", b"model = \"m\"\noffline = true\n");
    case.write("m/tokenizer.json", b"{}\n");
    for config in [&["--config", "c.toml"][..], &["--config=c.toml"]] {
        for file in ["c.toml", "m/tokenizer.json"] {
            case.spared(file, 2, unknown, || {
                parse(&[config, &["--no-such-flag", "p.png"]].concat())
            });
        }
    }
    // The page file an --output-dir would write for an input.
    case.write("pages/q.txt", b"earlier\n");
    case.spared("pages/q.txt", 2, unknown, || {
        parse(&["--no-config", "--output-dir", "pages", "--no-such-flag", "q.png"])
    });
}

/// The words of a command line that does not parse are cut as clap cuts
/// them: a word spelled like a subcommand after `--` or after a page is a
/// page, and `-o=FILE` names FILE.
#[test]
fn a_usage_error_gets_no_file_named_as_clap_reads_the_words() {
    let case = Case::new();
    let unknown = "unexpected argument '--no-such-flag'";
    for name in ["doctor", "eval", "run", "pack", "inspect", "trace"] {
        case.write(name, b"earlier\n");
        case.spared(name, 2, unknown, || {
            case.focr(&["--no-config", "--no-such-flag", "--", name])
        });
    }
    case.spared("doctor", 2, unknown, || {
        case.focr(&["--no-config", "--no-such-flag", "p.png", "doctor"])
    });
    case.write("out.txt", b"earlier\n");
    for output in ["-o=out.txt", "-qo=out.txt"] {
        case.spared("out.txt", 2, unknown, || {
            case.focr(&["--no-config", output, "--no-such-flag", "p.png"])
        });
    }
    // A word clap reads as the subcommand names no file, nor does the `=`
    // before a short's value: the usage error lands in them.
    for (file, args) in [
        ("doctor", &["--no-config", "--no-such-flag", "doctor"][..]),
        ("=out.txt", &["--no-config", "-o=out.txt", "--no-such-flag", "p.png"]),
    ] {
        case.write(file, b"earlier\n");
        let output = case.focr(args).stderr(case.append(file)).output().unwrap();
        assert_eq!(output.status.code(), Some(2), "{file}");
        let text = fs::read_to_string(case.path(file)).unwrap();
        assert!(
            text.starts_with("earlier\n") && text.contains(unknown),
            "{file}: {text}"
        );
    }
}

#[test]
fn a_file_named_where_a_folder_is_expected_gets_no_line() {
    let case = Case::new();
    case.write("m/tokenizer.json", b"{}\n");
    let not_a_folder = "is not a folder";
    case.spared("m/tokenizer.json", 1, not_a_folder, || {
        case.focr(&["--no-config", "--model", "m/tokenizer.json", "p.png"])
    });
    case.spared("m/tokenizer.json", 1, not_a_folder, || {
        case.focr(&[
            "--no-config",
            "eval",
            "--model",
            "m/tokenizer.json",
            "bench",
            "--report",
            "r.json",
            "p.png",
        ])
    });
    case.write("c.toml", b"model = \"m/tokenizer.json\"\n");
    case.spared("m/tokenizer.json", 1, not_a_folder, || {
        case.focr(&["--config", "c.toml", "p.png"])
    });
    case.write("pages.txt", b"earlier\n");
    case.spared("pages.txt", 1, "is not a directory", || {
        case.focr(&["--no-config", "--offline", "--output-dir", "pages.txt", "p.png"])
    });
}

#[test]
fn a_usage_error_of_the_parser_gets_no_file_a_flag_makes_the_commands() {
    let case = Case::new();
    let unknown = "unexpected argument '--bogus'";
    let model_file = case.model_file();
    case.write("R.jsonl", b"");
    for held in ["R.jsonl.held", "R.jsonl.held.v1"] {
        case.write(held, b"{\"falcon_ocr_held_v1\":[]}\n");
        case.spared(held, 2, unknown, || {
            case.focr(&["--no-config", "--records", "R.jsonl", "--bogus", "p.png"])
        });
    }
    case.write("T.json", b"{\"old\":1}\n");
    case.spared("T.json", 2, unknown, || {
        case.focr(&[
            "--no-config",
            "trace",
            "--fixture",
            "fx.json",
            "--output",
            "T.st",
            "--bogus",
        ])
    });
    case.spared("w/tokenizer.json", 2, unknown, || {
        case.focr(&["--no-config", "--model-file", model_file, "--bogus", "p.png"])
    });
    // A file beside a page is none of the command's: the usage error is
    // written there.
    case.write("run.log", b"");
    let logged = case
        .focr(&["--no-config", "--bogus", "p.png"])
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
    case.write("conf.toml", b"quiet = false\n");
    case.write("w/head.safetensors", b"head");
    // What the refusal says the file is: one the command reads, or one in
    // a model folder it may use, which is to be left.
    let reads = "a file this command reads or writes, where its output would be written; redirect stdout elsewhere";
    let in_w = "a file in w, a model folder this command may use, where its output would be written; redirect stdout \
                to a file outside that folder";
    let printed = |file: &str, why: &str, args: &[&str]| {
        let before = fs::read(case.path(file)).unwrap();
        let refused = case.focr(args).stdout(case.append(file)).output().unwrap();
        let stderr = String::from_utf8_lossy(&refused.stderr);
        assert_eq!(refused.status.code(), Some(1), "{file}: {stderr}");
        let expected = format!("error: stdout is {file}, {why}");
        assert!(stderr.contains(&expected), "{file}: {stderr}");
        assert!(fs::read(case.path(file)).unwrap() == before, "{file} was written to");
    };
    printed("p.png", reads, &["--no-config", "eval", "route", "p.png"]);
    printed(
        "w/tokenizer.json",
        in_w,
        &["--no-config", "--offline", "--model-file", model_file, "doctor"],
    );
    printed(
        "w/config.json",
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
        "w/config.json",
        in_w,
        &["--no-config", "--offline", "--model-file", model_file, "inspect"],
    );
    // Any other file gets the report.
    case.write("route.json", b"");
    let routed = case
        .focr(&["--no-config", "eval", "route", "p.png"])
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

/// The stderr of `command`, once on a pipe and once appended to a file
/// that is none of the command's: the same lines, whole and in order, and
/// the same exit code and stdout.
fn same_lines(case: &Case, make: impl Fn() -> Command) -> (Output, String) {
    let piped = make().output().unwrap();
    case.write("log.txt", b"");
    let logged = make().stderr(case.append("log.txt")).output().unwrap();
    let log = fs::read_to_string(case.path("log.txt")).unwrap();
    assert_eq!(log, String::from_utf8_lossy(&piped.stderr));
    assert_eq!(logged.status.code(), piped.status.code(), "{log}");
    assert_eq!(logged.stdout, piped.stdout);
    (piped, log)
}

#[test]
fn held_lines_reach_a_file_that_is_none_of_the_commands_whole_and_in_order() {
    let case = Case::new();
    // A usage error of the parser, and a usage error of the flags.
    let (output, log) = same_lines(&case, || case.focr(&["--no-config", "--no-such-flag"]));
    assert_eq!(output.status.code(), Some(2));
    assert!(log.starts_with("error: unexpected argument '--no-such-flag'"), "{log}");
    assert!(log.ends_with("For more information, try '--help'.\n"), "{log}");
    let (output, log) = same_lines(&case, || {
        case.focr(&[&["--no-config", "--offline", "p.png"][..], &TOO_SMALL].concat())
    });
    assert_eq!(output.status.code(), Some(2));
    assert!(log.starts_with("error: --min-dimension 200"), "{log}");
    // A run that succeeds: every page has its record, so it reads none.
    case.write("book.jsonl", b"{\"path\":\"p.png\",\"page\":0,\"text\":\"t\"}\n");
    let (output, log) = same_lines(&case, || {
        case.focr(&[
            "--no-config",
            "--offline",
            "--records",
            "book.jsonl",
            "--resume",
            "p.png",
        ])
    });
    assert!(output.status.success(), "{log}");
    assert!(log.starts_with("pages: 0 done, 0 failed, 1 skipped"), "{log}");
    // A warning written once the inputs are known, then the error of the
    // lookup: in that order.
    let (output, log) = same_lines(&case, || {
        case.focr(&[
            "--no-config",
            "--offline",
            "--model",
            "absent",
            "--records",
            "book.jsonl",
            "p.png",
        ])
    });
    assert_eq!(output.status.code(), Some(1));
    let warning = log.find("warning: book.jsonl already holds records of 1").expect(&log);
    let error = log.find("error: no near-exact model in").expect(&log);
    assert!(warning < error, "{log}");
}

/// The per-user cache folder `focr` downloads to in `case`.
#[cfg(unix)]
fn cache(case: &Case) -> PathBuf {
    let output = case
        .focr(&["--no-config", "--offline", "doctor", "--json"])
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
            let mut command = case.focr(&["--no-config", "p.png"]);
            command.arg("--offline");
            command
        });
        let mut command = case.focr(&["--no-config", "p.png"]);
        let refused = command.stderr(case.append(&link)).output().unwrap();
        assert_eq!(refused.status.code(), Some(1));
        assert_eq!(fs::read(&file).unwrap(), b"partial");
    }
}

/// A run whose stderr is a file that is none of its own writes its lines
/// there as they happen: the download's announcement lands before the
/// download gives up. Only a build with the downloader announces one.
#[cfg(all(unix, feature = "download"))]
#[test]
fn the_download_is_announced_while_it_runs() {
    use std::time::{Duration, Instant};

    let case = Case::new();
    case.write("log.txt", b"");
    let mut child = case
        .focr(&["--no-config", "p.png"])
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
