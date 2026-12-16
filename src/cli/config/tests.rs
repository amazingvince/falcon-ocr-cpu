//! Unit tests for the config file: its parsing ([`parse`]), the merge with
//! the command line ([`Settings::new`]), what `doctor` reports of it, and
//! the reference and example under `config/`.
use std::path::{Path, PathBuf};

use clap::ColorChoice;

use super::*;
use crate::cli::{
    args::{Format, ModelDir, parse_with},
    input::StdinKind,
};

/// The parsed command line `focr ARGUMENTS`, run from a terminal.
fn command_line(arguments: &[&str]) -> (Cli, Action) {
    parse_with(std::iter::once("focr").chain(arguments.iter().copied()), || {
        StdinKind::Terminal
    })
    .unwrap_or_else(|error| panic!("{arguments:?}: {error}"))
}

/// The settings of `focr ARGUMENTS` with the config file `text` read from
/// `path`, as `main` makes them.
fn settings(arguments: &[&str], text: &str, path: &str) -> Settings {
    let (cli, action) = command_line(arguments);
    let values = parse(text, Path::new(path)).unwrap_or_else(|error| panic!("{text:?}: {error:#}"));
    let loaded = Loaded {
        path: Some(path.into()),
        state: State::Loaded,
        values,
    };
    Settings::new(&cli, &action, loaded)
}

/// The error of the config file `text`, read from `config.toml`.
fn error(text: &str) -> String {
    match parse(text, Path::new("config.toml")) {
        Ok(values) => panic!("{text:?} parsed: {values:?}"),
        Err(error) => format!("{error:#}"),
    }
}

/// A file that sets every key away from its default.
const EVERY_KEY: &str = r#"
output = "json"
color = "never"
quiet = true
model = "/srv/focr"
offline = true
"#;

/// The five settings, in [`KEYS`] order.
type Five = (
    Setting<Option<Format>>,
    Setting<ColorChoice>,
    Setting<bool>,
    Setting<ModelDir>,
    Setting<bool>,
);

/// The five settings of `settings` as values and sources.
fn values(settings: &Settings) -> Five {
    (
        settings.output.clone(),
        settings.color.clone(),
        settings.quiet.clone(),
        settings.model.clone(),
        settings.offline.clone(),
    )
}

/// `value` from `source`.
fn from<T>(value: T, source: Source) -> Setting<T> {
    Setting { value, source }
}

fn dir(path: &str) -> ModelDir {
    ModelDir::Dir(PathBuf::from(path))
}

#[test]
fn every_key_comes_from_the_default_the_file_or_the_command_line() {
    use Source::{CommandLine, Config, Default};
    // Neither: the built-in defaults.
    assert_eq!(
        values(&settings(&["doctor"], "", "config.toml")),
        (
            from(None, Default),
            from(ColorChoice::Auto, Default),
            from(false, Default),
            from(ModelDir::Auto, Default),
            from(false, Default),
        )
    );
    // The file alone.
    assert_eq!(
        values(&settings(&["doctor"], EVERY_KEY, "config.toml")),
        (
            from(Some(Format::Json), Config),
            from(ColorChoice::Never, Config),
            from(true, Config),
            from(dir("/srv/focr"), Config),
            from(true, Config),
        )
    );
    // The command line alone.
    let flags = [
        "--json",
        "--color",
        "always",
        "-q",
        "--model",
        "m",
        "--offline",
        "doctor",
    ];
    assert_eq!(
        values(&settings(&flags, "", "config.toml")),
        (
            from(Some(Format::Json), CommandLine),
            from(ColorChoice::Always, CommandLine),
            from(true, CommandLine),
            from(dir("m"), CommandLine),
            from(true, CommandLine),
        )
    );
}

#[test]
fn every_flag_overrides_the_file_both_ways() {
    use Source::{CommandLine, Config};
    let opposite = r#"
output = "text"
color = "always"
quiet = false
model = "auto"
offline = false
"#;
    // Each flag against the file that sets its key the other way.
    let over = |arguments: &[&str], text: &str| values(&settings(arguments, text, "config.toml"));
    assert_eq!(
        over(&["--text", "doctor"], EVERY_KEY).0,
        from(Some(Format::Text), CommandLine)
    );
    assert_eq!(
        over(&["doctor", "--json"], opposite).0,
        from(Some(Format::Json), CommandLine)
    );
    assert_eq!(
        over(&["--color", "auto", "doctor"], EVERY_KEY).1,
        from(ColorChoice::Auto, CommandLine)
    );
    assert_eq!(
        over(&["doctor", "--color=never"], opposite).1,
        from(ColorChoice::Never, CommandLine)
    );
    assert_eq!(over(&["-q", "doctor"], opposite).2, from(true, CommandLine));
    assert_eq!(over(&["--no-quiet", "doctor"], EVERY_KEY).2, from(false, CommandLine));
    // -v clears a configured quiet as --no-quiet does.
    assert_eq!(over(&["doctor", "-v"], EVERY_KEY).2, from(false, CommandLine));
    assert_eq!(over(&["-v", "-q", "doctor"], opposite).2, from(true, CommandLine));
    assert_eq!(
        over(&["--model", "m", "doctor"], opposite).3,
        from(dir("m"), CommandLine)
    );
    assert_eq!(
        over(&["--model", "auto", "doctor"], EVERY_KEY).3,
        from(ModelDir::Auto, CommandLine)
    );
    assert_eq!(over(&["--offline", "doctor"], opposite).4, from(true, CommandLine));
    assert_eq!(over(&["--no-offline", "doctor"], EVERY_KEY).4, from(false, CommandLine));
    // A flag leaves the other keys to the file.
    assert_eq!(over(&["--text", "doctor"], EVERY_KEY).2, from(true, Config));
    assert_eq!(
        over(&["--no-offline", "doctor"], EVERY_KEY).3,
        from(dir("/srv/focr"), Config)
    );
}

#[test]
fn model_and_offline_apply_to_recognition_and_doctor_only() {
    use Source::{Config, Default};
    for arguments in [&["p.png"][..], &["run", "p.png"], &["doctor"]] {
        let settings = settings(arguments, EVERY_KEY, "config.toml");
        assert_eq!(settings.model, from(dir("/srv/focr"), Config), "{arguments:?}");
        assert_eq!(settings.offline, from(true, Config), "{arguments:?}");
    }
    for arguments in [
        &["inspect"][..],
        &["pack", "--output", "x.safetensors"],
        &["trace", "--fixture", "f", "--output", "o"],
        &["eval", "doctor"],
        &["eval", "route", "p.png"],
    ] {
        let settings = settings(arguments, EVERY_KEY, "config.toml");
        assert_eq!(settings.model, from(ModelDir::Auto, Default), "{arguments:?}");
        assert_eq!(settings.offline, from(false, Default), "{arguments:?}");
        // The presentation keys apply to every command.
        assert_eq!(settings.output, from(Some(Format::Json), Config), "{arguments:?}");
        assert_eq!(settings.color, from(ColorChoice::Never, Config), "{arguments:?}");
        assert_eq!(settings.quiet, from(true, Config), "{arguments:?}");
    }
    // A configured output replaces each command's own default, `eval
    // doctor`'s JSON too.
    let text = settings(&["eval", "doctor"], "output = \"text\"", "config.toml");
    assert_eq!(text.format(Format::Json), Format::Text);
    assert_eq!(
        settings(&["eval", "doctor"], "", "config.toml").format(Format::Json),
        Format::Json
    );
    assert_eq!(
        settings(&["p.png"], "", "config.toml").format(Format::Text),
        Format::Text
    );
}

#[test]
fn a_relative_model_folder_resolves_against_the_file_s_folder() {
    let model = |text: &str, path: &str| parse(text, Path::new(path)).unwrap().model;
    assert_eq!(
        model("model = \"models/focr\"", "/home/u/.config/falcon-ocr/config.toml"),
        Some(dir("/home/u/.config/falcon-ocr/models/focr"))
    );
    assert_eq!(model("model = \"../m\"", "conf/c.toml"), Some(dir("conf/../m")));
    // A file in the working directory: relative to it.
    assert_eq!(model("model = \"m\"", "c.toml"), Some(dir("m")));
    // An absolute folder is used as it is; `auto` is the lookup, and a
    // folder named auto is spelled as a path.
    assert_eq!(model("model = \"/srv/m\"", "conf/c.toml"), Some(dir("/srv/m")));
    assert_eq!(model("model = \"auto\"", "conf/c.toml"), Some(ModelDir::Auto));
    assert_eq!(model("model = \"./auto\"", "conf/c.toml"), Some(dir("conf/./auto")));
    // The command line's folder stays relative to the working directory.
    let settings = settings(&["--model", "m", "doctor"], "model = \"x\"", "conf/c.toml");
    assert_eq!(settings.model.value, dir("m"));
}

#[test]
fn an_empty_file_or_one_of_comments_sets_nothing() {
    for text in ["", "\n\n", "# focr\n# quiet = true\n", "   \n# only a comment"] {
        assert_eq!(parse(text, Path::new("c.toml")).unwrap(), Values::default(), "{text:?}");
    }
}

#[test]
fn an_unknown_key_is_refused_naming_the_keys_there_are() {
    let message = error("quiet = true\ncolour = \"never\"\n");
    assert_eq!(
        message,
        "line 2: unknown key 'colour'; a config file holds only output, color, quiet, model and offline, settings \
         that cannot change the recognized text"
    );
    // Flags and tables are not keys: no per-command sections.
    assert!(error("threads = 4").starts_with("line 1: unknown key 'threads'; "));
    assert!(error("[run]\nquiet = true").starts_with("line 1: unknown key 'run'; "));
    // The first error in the file is reported, whatever the key order.
    assert!(error("zzz = 1\naaa = 2").starts_with("line 1: unknown key 'zzz'"));
}

#[test]
fn a_value_of_the_wrong_type_or_choice_names_its_line_and_key() {
    for (text, expected) in [
        (
            "\n\nquiet = \"yes\"",
            "line 3, key quiet: invalid type: string \"yes\", expected a boolean",
        ),
        (
            "offline = 1",
            "line 1, key offline: invalid type: integer `1`, expected a boolean",
        ),
        (
            "output = \"xml\"",
            "line 1, key output: unknown variant `xml`, expected `text` or `json`",
        ),
        (
            "output = \"JSON\"",
            "line 1, key output: unknown variant `JSON`, expected `text` or `json`",
        ),
        (
            "color = \"sometimes\"",
            "line 1, key color: unknown variant `sometimes`, expected one of `auto`, `always`, `never`",
        ),
        (
            "model = 3",
            "line 1, key model: invalid type: integer `3`, expected a string",
        ),
        // An empty folder is refused as --model refuses it.
        (
            "quiet = true\nmodel = \"\"",
            "line 2, key model: an empty path names no folder; give a folder or auto",
        ),
        // A table is no value of these keys.
        (
            "[output]\nkind = \"json\"",
            "line 1, key output: unknown variant `kind`, expected `text` or `json`",
        ),
        ("[quiet]", "line 1, key quiet: invalid type: map, expected a boolean"),
    ] {
        let message = error(text);
        assert!(message.starts_with(expected), "{text:?}: {message}");
    }
}

#[test]
fn broken_toml_names_its_line() {
    for (text, line) in [
        ("quiet = ", "line 1: "),
        ("quiet = true\nquiet = false", "line 2: "),
        ("output = \"json", "line 1: "),
        ("\ncolor = never", "line 2: "),
    ] {
        let message = error(text);
        assert!(message.starts_with(line), "{text:?}: {message}");
        assert!(!message.contains('\n'), "{text:?}: {message}");
    }
}

/// The config file the output checks protect is the one the run reads: the
/// candidate path stays for `doctor`'s report, but `--no-config` reads, and
/// so protects, none, and a default location with no file is protected.
#[test]
fn only_the_config_file_the_run_reads_is_protected() {
    let (cli, action) = command_line(&["doctor"]);
    let loaded = |state| Loaded {
        path: Some("conf/c.toml".into()),
        state,
        values: Values::default(),
    };
    for state in [State::Loaded, State::Absent, State::Broken("why".to_owned())] {
        let settings = Settings::new(&cli, &action, loaded(state));
        assert_eq!(settings.read_path(), Some(Path::new("conf/c.toml")));
    }
    let disabled = Settings::new(&cli, &action, loaded(State::Disabled));
    assert_eq!(disabled.read_path(), None);
    // `doctor` still names the file that was not read.
    let report = disabled.report(Format::Json);
    assert_eq!(report.path.as_deref(), Some(Path::new("conf/c.toml")));
    // No default location and no file: nothing to protect.
    let none = Loaded {
        path: None,
        state: State::Absent,
        values: Values::default(),
    };
    assert_eq!(Settings::new(&cli, &action, none).read_path(), None);
}

/// A broken file counts nowhere, stops every command but `doctor`, and is
/// reported there.
#[test]
fn a_broken_file_sets_nothing_and_says_why() {
    let (cli, action) = command_line(&["--json", "doctor"]);
    let loaded = Loaded {
        path: Some("conf/c.toml".into()),
        state: State::Broken(error("quiet = \"yes\"")),
        values: Values::default(),
    };
    let settings = Settings::new(&cli, &action, loaded);
    assert_eq!(settings.quiet, from(false, Source::Default));
    assert_eq!(settings.output, from(Some(Format::Json), Source::CommandLine));
    assert_eq!(
        format!("{:#}", settings.error().unwrap()),
        "config file conf/c.toml: line 1, key quiet: invalid type: string \"yes\", expected a boolean"
    );
    let report = settings.report(Format::Json);
    assert_eq!(
        report.to_string().lines().next().unwrap(),
        "config: conf/c.toml (error: line 1, key quiet: invalid type: string \"yes\", expected a boolean)"
    );
    let json = serde_json::to_value(&report).unwrap();
    assert_eq!(json["state"], "error");
    assert_eq!(
        json["error"],
        "line 1, key quiet: invalid type: string \"yes\", expected a boolean"
    );
}

#[test]
fn the_doctor_report_shows_each_setting_and_its_source() {
    let settings = settings(
        &["--no-offline", "doctor"],
        "quiet = true\nmodel = \"m\"\n",
        "/etc/focr/c.toml",
    );
    let report = settings.report(Format::Text);
    // The folder is the file's folder joined with `m`, so its separator is
    // the platform's.
    let model = Path::new("/etc/focr").join("m").display().to_string();
    assert_eq!(
        report.to_string(),
        format!(
            "config: /etc/focr/c.toml (loaded)\n\
             config: output   text (default)\n\
             config: color    auto (default)\n\
             config: quiet    true (config)\n\
             config: model    {model} (config)\n\
             config: offline  false (command line)\n"
        )
    );
    assert_eq!(
        serde_json::to_value(&report).unwrap(),
        serde_json::json!({
            "path": "/etc/focr/c.toml",
            "state": "loaded",
            "settings": {
                "output": {"value": "text", "source": "default"},
                "color": {"value": "auto", "source": "default"},
                "quiet": {"value": true, "source": "config"},
                "model": {"value": model, "source": "config"},
                "offline": {"value": false, "source": "command_line"},
            }
        })
    );
    // The key order of the JSON object is the reference's.
    let json = serde_json::to_string(&report).unwrap();
    let at = |key: &str| json.find(&format!("\"{key}\":{{")).unwrap();
    assert!(KEYS.windows(2).all(|pair| at(pair[0]) < at(pair[1])), "{json}");
    // Where the folder and offline came from, as messages name it.
    assert_eq!(
        settings.origin(&settings.model, "--model", "model"),
        "model in /etc/focr/c.toml"
    );
    assert_eq!(
        settings.origin(&settings.offline, "--offline", "offline = true"),
        "--offline"
    );
}

#[test]
fn the_report_names_an_absent_or_disabled_file_or_no_folder() {
    let state = |state: State, path: Option<&str>| {
        let (cli, action) = command_line(&["doctor"]);
        let loaded = Loaded {
            path: path.map(PathBuf::from),
            state,
            values: Values::default(),
        };
        let report = Settings::new(&cli, &action, loaded).report(Format::Text);
        let first = report.to_string().lines().next().unwrap().to_owned();
        (first, serde_json::to_value(&report).unwrap()["state"].clone())
    };
    assert_eq!(
        state(State::Absent, Some("/h/.config/falcon-ocr/config.toml")),
        (
            "config: /h/.config/falcon-ocr/config.toml (absent)".to_owned(),
            "absent".into()
        )
    );
    assert_eq!(
        state(State::Disabled, Some("/h/.config/falcon-ocr/config.toml")),
        (
            "config: /h/.config/falcon-ocr/config.toml (disabled by --no-config)".to_owned(),
            "disabled".into()
        )
    );
    assert_eq!(
        state(State::Absent, None),
        (
            "config: none (this system names no per-user config folder)".to_owned(),
            "absent".into()
        )
    );
}

#[test]
fn load_reads_the_named_file_or_none_and_requires_a_named_one() {
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("c.toml");
    std::fs::write(&file, "quiet = true\n").unwrap();
    let args = |config: Option<&Path>, no_config: bool| ConfigArgs {
        config: config.map(Path::to_path_buf),
        no_config,
    };
    let loaded = load(&args(Some(&file), false));
    assert_eq!((loaded.state, loaded.values.quiet), (State::Loaded, Some(true)));
    assert_eq!(loaded.path.as_deref(), Some(file.as_path()));
    let disabled = load(&args(None, true));
    assert_eq!((disabled.state, disabled.values), (State::Disabled, Values::default()));
    assert_eq!(disabled.path, default_path());
    // A named file must exist; a folder is no file.
    let missing = folder.path().join("missing.toml");
    for path in [missing.as_path(), folder.path()] {
        let loaded = load(&args(Some(path), false));
        assert!(matches!(loaded.state, State::Broken(_)), "{path:?}: {loaded:?}");
        assert_eq!(loaded.values, Values::default());
    }
    std::fs::write(&file, "quiet = 1\n").unwrap();
    let broken = load(&args(Some(&file), false));
    assert_eq!(
        broken.state,
        State::Broken("line 1, key quiet: invalid type: integer `1`, expected a boolean".to_owned())
    );
}

/// The annotated reference loads through the real loader, every value in it
/// is the built-in default, and it spells every key there is, each once.
#[test]
fn the_reference_lists_every_key_at_its_default() {
    let reference = include_str!("../../../config/config_reference.toml");
    let path = Path::new("config/config_reference.toml");
    let values = parse(reference, path).unwrap_or_else(|error| panic!("{error:#}"));
    assert_eq!(
        values,
        Values {
            output: None,
            color: Some(ColorChoice::Auto),
            quiet: Some(false),
            model: Some(ModelDir::Auto),
            offline: Some(false),
        }
    );
    // Each key line, set or commented out: `key = value` or `# key = value`.
    let keys: Vec<&str> = reference
        .lines()
        .filter_map(|line| line.strip_prefix("# ").unwrap_or(line).split_once(" = "))
        .map(|(key, _)| key)
        .filter(|key| key.chars().all(|c| c.is_ascii_lowercase() || c == '_'))
        .collect();
    assert_eq!(keys, KEYS);
    // The commented-out key loads too.
    let output = reference.replace("# output = ", "output = ");
    assert_eq!(parse(&output, path).unwrap().output, Some(Format::Json));
}

/// The minimal example loads through the real loader.
#[test]
fn the_example_loads() {
    let example = include_str!("../../../config/example.toml");
    let values = parse(example, Path::new("config/example.toml")).unwrap_or_else(|error| panic!("{error:#}"));
    assert_eq!(
        values,
        Values {
            model: Some(dir("config/../models/falcon-ocr-cpu")),
            ..Values::default()
        }
    );
}

/// Of `--config` and `--no-config`, on either side of a subcommand, the one
/// given last wins, both as the parsed arguments settle them and as the raw
/// arguments give them to a usage error's colour ([`ConfigArgs::of_arguments`]).
#[test]
fn the_last_of_config_and_no_config_is_the_one_given() {
    let mut command = <Cli as clap::CommandFactory>::command();
    command.build();
    for (arguments, file) in [
        (&["--config", "a.toml", "--no-config", "doctor"][..], None),
        (&["--no-config", "--config", "a.toml", "doctor"], Some("a.toml")),
        (&["--no-config", "doctor", "--config", "a.toml"], Some("a.toml")),
        (&["--config", "a.toml", "doctor", "--no-config"], None),
        (&["--config", "a.toml", "--config", "b.toml", "doctor"], Some("b.toml")),
        (&["doctor"], None),
    ] {
        let args: Vec<std::ffi::OsString> = std::iter::once("focr")
            .chain(arguments.iter().copied())
            .map(Into::into)
            .collect();
        let raw = ConfigArgs::of_arguments(&command, &args);
        let expected = file.map(PathBuf::from);
        assert_eq!(raw.config, expected, "{arguments:?}");
        assert_eq!(
            raw.no_config,
            file.is_none() && arguments != ["doctor"],
            "{arguments:?}"
        );
        let (cli, _) = command_line(arguments);
        assert_eq!(
            (cli.config.config, cli.config.no_config),
            (raw.config, raw.no_config),
            "{arguments:?}"
        );
    }
}
