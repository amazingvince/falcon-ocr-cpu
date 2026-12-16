//! The config file end to end, without weights or the network: each run
//! has an empty working directory (so no ./artifacts/model), its own home,
//! config and cache folders, and a proxy that refuses every connection, so
//! a download that should not happen fails instead of reaching the network.
//! Every run names its config file with --config, except where the default
//! location is the subject (Unix only: Windows names that folder through a
//! known-folder lookup that no variable redirects).
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output, Stdio},
};

use image::{ImageFormat, Rgb, RgbImage};
use serde_json::Value;

// Only the Unix-only test of the download rules reads these.
#[cfg(unix)]
#[path = "support/downloader.rs"]
mod downloader;
#[cfg(unix)]
use downloader::{DOWNLOADER, rules_out};

/// A working directory with a page in it, a config file in a folder of its
/// own, and a home, config and cache folder.
struct Case {
    /// Holds everything.
    root: tempfile::TempDir,
}

impl Case {
    /// A case whose config file holds `text`.
    fn new(text: &str) -> Self {
        let root = tempfile::tempdir().unwrap();
        for dir in ["work", "conf", "home", "xdg-config", "xdg-cache"] {
            fs::create_dir(root.path().join(dir)).unwrap();
        }
        RgbImage::from_pixel(64, 64, Rgb([255, 255, 255]))
            .save_with_format(root.path().join("work/page.png"), ImageFormat::Png)
            .unwrap();
        fs::write(root.path().join("conf/config.toml"), text).unwrap();
        Self { root }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.path().join(name)
    }

    /// The config file.
    fn config(&self) -> PathBuf {
        self.path("conf/config.toml")
    }

    /// `focr --config <config file> <arguments>`.
    fn focr(&self, arguments: &[&str]) -> Output {
        let config = self.config();
        let mut command = self.command();
        command.arg("--config").arg(&config).args(arguments);
        command.output().unwrap()
    }

    /// `focr`, run from the working directory with the case's home, config
    /// and cache folders and the refusing proxy, stdin `/dev/null`.
    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_focr"));
        command
            .current_dir(self.path("work"))
            .stdin(Stdio::null())
            .env("HOME", self.path("home"))
            .env("XDG_CONFIG_HOME", self.path("xdg-config"))
            .env("XDG_CACHE_HOME", self.path("xdg-cache"))
            .env_remove("NO_PROXY")
            .env_remove("no_proxy")
            .env_remove("NO_COLOR")
            .env_remove("CLICOLOR")
            .env_remove("CLICOLOR_FORCE");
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
}

fn stdout(output: &Output) -> String {
    String::from_utf8(output.stdout.clone()).unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).unwrap()
}

/// A run that succeeded; its stdout.
fn success(output: &Output) -> String {
    assert!(output.status.success(), "{}", stderr(output));
    stdout(output)
}

/// A failure with exit code 1 and nothing on stdout; its stderr.
fn failure(output: &Output) -> String {
    assert_eq!(output.status.code(), Some(1), "{}", stderr(output));
    assert!(output.stdout.is_empty(), "{}", stdout(output));
    stderr(output)
}

/// The `config` field of `doctor --json`'s record.
fn doctor_config(output: &Output) -> Value {
    let record: Value = serde_json::from_str(&success(output)).unwrap();
    record["config"].clone()
}

#[test]
fn a_configured_output_makes_doctor_print_json_and_text_overrides_it() {
    let case = Case::new("output = \"json\"\n");
    let config = doctor_config(&case.focr(&["--offline", "doctor"]));
    assert_eq!(config["state"], "loaded");
    assert_eq!(config["path"], serde_json::json!(case.config()));
    assert_eq!(
        config["settings"]["output"],
        serde_json::json!({"value": "json", "source": "config"})
    );
    for arguments in [
        &["--offline", "--text", "doctor"][..],
        &["--offline", "doctor", "--text"],
    ] {
        let text = success(&case.focr(arguments));
        assert!(serde_json::from_str::<Value>(&text).is_err(), "{text}");
        assert!(
            text.contains(&format!("config: {} (loaded)\n", case.config().display())),
            "{text}"
        );
        assert!(text.contains("config: output   text (command line)\n"), "{text}");
    }
}

/// The tip after a mistyped subcommand is a note: a configured quiet hides
/// it, and -v or --no-quiet shows it again. The error shows either way.
#[test]
fn a_configured_quiet_hides_the_tip_and_v_or_no_quiet_bring_it_back() {
    let case = Case::new("quiet = true\n");
    let error = "error: reading image doctr: ";
    let tip = "tip: no file named 'doctr'; a similar subcommand exists: 'doctor'\n";
    let quiet = failure(&case.focr(&["doctr"]));
    assert!(quiet.starts_with(error) && !quiet.contains(tip), "{quiet}");
    for flag in ["-v", "--no-quiet"] {
        for arguments in [&[flag, "doctr"][..], &["doctr", flag]] {
            let shown = failure(&case.focr(arguments));
            assert!(
                shown.starts_with(error) && shown.ends_with(tip),
                "{arguments:?}: {shown}"
            );
        }
    }
}

#[cfg(unix)]
#[test]
fn a_configured_offline_stops_a_download_and_no_offline_allows_it() {
    let case = Case::new("offline = true\n");
    let stderr = failure(&case.focr(&["page.png"]));
    let configured = format!(
        "offline = true in {} (--no-offline overrides it)",
        case.config().display()
    );
    assert!(
        stderr.contains(&format!(
            ", and {}; fetch them with: hf download BEE-spoke-data/falcon-ocr-v1.5-cpu ",
            rules_out(&configured, "4 files (906 MB)")
        )),
        "{stderr}"
    );
    assert_eq!(stderr.lines().count(), 1, "{stderr}");
    // A build without the downloader gives no reason for the lack of a
    // download, so the setting and where it came from are in doctor's record.
    let output = case.focr(&["doctor", "--json"]);
    let record: Value = serde_json::from_str(&success(&output)).unwrap();
    assert_eq!(
        record["config"]["settings"]["offline"],
        serde_json::json!({"value": true, "source": "config"})
    );
    // --offline on the command line is named as itself.
    let stderr = failure(&case.focr(&["--offline", "page.png"]));
    assert!(
        stderr.contains(&format!(", and {}", rules_out("--offline", "4 files"))),
        "{stderr}"
    );
    // --no-offline lets recognition download, in a build that can; doctor
    // says so without downloading.
    let output = case.focr(&["--no-offline", "doctor", "--json"]);
    let record: Value = serde_json::from_str(&success(&output)).unwrap();
    assert_eq!(record["model_lookup"]["download"]["automatic"], DOWNLOADER, "{record}");
    assert_eq!(
        record["config"]["settings"]["offline"],
        serde_json::json!({"value": false, "source": "command_line"})
    );
    let cache = PathBuf::from(record["model_lookup"]["cache"]["dir"].as_str().unwrap());
    assert!(cache.starts_with(case.root.path()), "{}", cache.display());
    assert!(!cache.exists(), "{} was created", cache.display());
}

#[test]
fn a_relative_model_folder_is_read_from_the_config_file_s_folder() {
    let case = Case::new("model = \"models/focr\"\n");
    // The config file's folder joined with the value, as the program joins
    // them, so the separator between the two is the platform's.
    let folder = case.config().parent().unwrap().join("models/focr");
    let output = case.focr(&["--json", "doctor"]);
    let record: Value = serde_json::from_str(&success(&output)).unwrap();
    // Used as --model DIR is: as it is, never a download.
    assert_eq!(record["model_lookup"]["found"], "explicit");
    assert_eq!(record["model_lookup"]["dir"], serde_json::json!(folder));
    assert_eq!(record["model_lookup"]["download"], Value::Null);
    assert_eq!(
        record["config"]["settings"]["model"],
        serde_json::json!({"value": folder, "source": "config"})
    );
    let text = success(&case.focr(&["doctor"]));
    assert!(
        text.contains(&format!(
            "model: {} (model in {})\n",
            folder.display(),
            case.config().display()
        )),
        "{text}"
    );
    // Recognition reads it too, and fails naming it, without a download.
    let stderr = failure(&case.focr(&["page.png"]));
    assert!(
        stderr.starts_with(&format!("error: no near-exact model in {}: ", folder.display())),
        "{stderr}"
    );
    // --model on the command line wins, relative to the working directory.
    let output = case.focr(&["--model", "here", "--json", "doctor"]);
    let record: Value = serde_json::from_str(&success(&output)).unwrap();
    assert_eq!(record["model_lookup"]["dir"], "here");
}

#[test]
fn an_unknown_key_fails_naming_the_file_the_line_and_the_keys() {
    let case = Case::new("quiet = false\ncolour = \"never\"\n");
    for arguments in [&["page.png"][..], &["inspect"], &["eval", "route", "page.png"]] {
        let stderr = failure(&case.focr(arguments));
        assert_eq!(
            stderr,
            format!(
                "error: config file {}: line 2: unknown key 'colour'; a config file holds only output, color, quiet, \
                 model and offline, settings that cannot change the recognized text\n",
                case.config().display()
            ),
            "{arguments:?}"
        );
    }
}

#[test]
fn doctor_reports_a_broken_file_and_runs_on_the_defaults() {
    let case = Case::new("output = \"json\"\nquiet = \"yes\"\n");
    let why = "line 2, key quiet: invalid type: string \"yes\", expected a boolean";
    let text = success(&case.focr(&["--offline", "doctor"]));
    assert!(text.starts_with("host: "), "{text}");
    assert!(
        text.contains(&format!("config: {} (error: {why})\n", case.config().display())),
        "{text}"
    );
    // The file's output does not count: the report is text.
    assert!(text.contains("config: output   text (default)\n"), "{text}");
    let config = doctor_config(&case.focr(&["--offline", "--json", "doctor"]));
    assert_eq!(config["state"], "error");
    assert_eq!(config["error"], why);
    // Every other command stops on it.
    let stderr = failure(&case.focr(&["--offline", "page.png"]));
    assert_eq!(
        stderr,
        format!("error: config file {}: {why}\n", case.config().display())
    );
}

/// `eval doctor` reports the config file too, with the settings it reads:
/// output, color and quiet, not model and offline, which it ignores. A
/// broken file is reported, not a stop.
#[test]
fn eval_doctor_reports_the_config_file_and_the_settings_it_reads() {
    let case = Case::new("output = \"text\"\nmodel = \"elsewhere\"\n");
    let text = success(&case.focr(&["eval", "doctor"]));
    assert!(serde_json::from_str::<Value>(&text).is_err(), "{text}");
    for row in [
        format!("config: {} (loaded)\n", case.config().display()),
        "config: output   text (config)\n".to_owned(),
        "config: quiet    false (default)\n".to_owned(),
    ] {
        assert!(text.contains(&row), "{row:?} not in {text}");
    }
    assert!(
        !text.contains("config: model") && !text.contains("config: offline"),
        "{text}"
    );
    let config = doctor_config(&case.focr(&["eval", "doctor", "--json"]));
    assert_eq!(config["state"], "loaded");
    let mut keys: Vec<_> = config["settings"].as_object().unwrap().keys().cloned().collect();
    keys.sort();
    assert_eq!(keys, ["color", "output", "quiet"]);
    assert_eq!(
        config["settings"]["output"],
        serde_json::json!({"value": "json", "source": "command_line"})
    );
    let broken = Case::new("quiet = \"yes\"\n");
    let config = doctor_config(&broken.focr(&["eval", "doctor"]));
    assert_eq!(config["state"], "error");
    assert_eq!(
        config["error"],
        "line 1, key quiet: invalid type: string \"yes\", expected a boolean"
    );
}

#[test]
fn a_named_config_file_must_exist() {
    let case = Case::new("");
    let missing = case.path("conf/missing.toml");
    let mut command = case.command();
    let output = command
        .arg("--config")
        .arg(&missing)
        .args(["--offline", "page.png"])
        .output()
        .unwrap();
    let stderr = failure(&output);
    assert!(
        stderr.starts_with(&format!("error: config file {}: ", missing.display())),
        "{stderr}"
    );
    assert_eq!(stderr.lines().count(), 1, "{stderr}");
}

#[test]
fn no_config_ignores_a_broken_file() {
    let case = Case::new("quiet = \"yes\"\n");
    // The later of --config and --no-config wins, on either side of the
    // subcommand.
    for arguments in [
        &["--no-config", "--json", "doctor"][..],
        &["--json", "doctor", "--no-config"],
    ] {
        let config = doctor_config(&case.focr(&[&["--offline"], arguments].concat()));
        assert_eq!(config["state"], "disabled", "{arguments:?}");
        assert_eq!(
            config["settings"]["quiet"],
            serde_json::json!({"value": false, "source": "default"})
        );
    }
    // A run fails over its input, not over the file.
    let stderr = failure(&case.focr(&["--offline", "--no-config", "absent.png"]));
    assert!(stderr.starts_with("error: reading image absent.png: "), "{stderr}");
}

/// The file at the default location: absent is silent, present is read,
/// broken stops a run, and --no-config passes it by.
#[cfg(unix)]
#[test]
fn the_default_location_is_read_and_may_be_absent() {
    let case = Case::new("");
    let base = if cfg!(target_os = "macos") {
        case.path("home/Library/Application Support")
    } else {
        case.path("xdg-config")
    };
    let default = base.join("falcon-ocr/config.toml");
    let doctor = |arguments: &[&str]| {
        let output = case
            .command()
            .args(arguments)
            .args(["--offline", "--json", "doctor"])
            .output()
            .unwrap();
        doctor_config(&output)
    };
    let absent = doctor(&[]);
    assert_eq!(
        (&absent["state"], &absent["path"]),
        (&Value::from("absent"), &serde_json::json!(default))
    );
    fs::create_dir_all(default.parent().unwrap()).unwrap();
    fs::write(&default, "quiet = true\n").unwrap();
    let loaded = doctor(&[]);
    assert_eq!(loaded["state"], "loaded");
    assert_eq!(loaded["settings"]["quiet"]["source"], "config");
    fs::write(&default, "quiet = 1\n").unwrap();
    let output = case.command().args(["--offline", "page.png"]).output().unwrap();
    let stderr = failure(&output);
    assert!(
        stderr.starts_with(&format!(
            "error: config file {}: line 1, key quiet: ",
            default.display()
        )),
        "{stderr}"
    );
    assert_eq!(doctor(&["--no-config"])["state"], "disabled");
}
