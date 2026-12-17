//! The config file: defaults for five flags, read once right after the
//! arguments are parsed ([`load`]), and the settings they make with the
//! command line ([`Settings`]), which `doctor` reports ([`Report`]).
//!
//! The file is TOML with five top-level keys and no tables: `output`
//! (--text, --json), `color` (--color), `quiet` (-q, --no-quiet, -v),
//! `model` (--model) and `offline` (--offline, --no-offline). None of them
//! can change the text the model recognizes: the file applies to every run
//! without appearing on its command line, so it holds only settings of the
//! display and of where the model is read, and the recognized text depends
//! on the command line alone. A command copied from a script or a report
//! gives the same text under any user's config file. Each setting is the
//! command line's, else the file's, else the built-in default; `model` and
//! `offline` apply to recognition and `doctor` only. The keys are listed in
//! `config/config_reference.toml`.
use std::{
    collections::BTreeMap,
    ffi::OsString,
    fmt, fs, io,
    path::{Path, PathBuf},
};

use anyhow::{Result, anyhow};
use clap::{Args, ColorChoice};
use serde::{Deserialize, Serialize, Serializer};
use toml::Spanned;

use super::args::{Action, Cli, Format, ModelDir, given_last, given_values};

#[cfg(test)]
mod tests;

/// The keys a config file may hold, in the order the reference lists them.
pub(crate) const KEYS: [&str; 5] = ["output", "color", "quiet", "model", "offline"];

/// The config file flags, global to every command. Help heading: Config
/// file, under `--help` only: the file is set up once, not passed each run.
#[derive(Args)]
#[command(next_help_heading = "Config file")]
pub(crate) struct ConfigArgs {
    /// Read the settings from FILE instead of the default config file.
    ///
    /// FILE must exist; the default file, <config
    /// folder>/falcon-ocr/config.toml (`doctor` names it), may be absent.
    /// Its keys replace the built-in defaults of flags: of --text/--json,
    /// --color and -q for every command, and of --model and --offline for
    /// recognition and doctor (config/config_reference.toml in the source
    /// lists them).
    #[arg(
        long,
        value_name = "FILE",
        global = true,
        overrides_with = "no_config",
        hide_short_help = true
    )]
    pub(crate) config: Option<PathBuf>,
    /// Read no config file: every flag not given takes its built-in
    /// default.
    #[arg(long, global = true, overrides_with = "config", hide_short_help = true)]
    pub(crate) no_config: bool,
}

impl ConfigArgs {
    /// Settle `--config` and `--no-config` given on both sides of a
    /// subcommand of `command`, `args` being the parsed command line: the
    /// later one wins ([`ConfigArgs::of_arguments`]), as clap's override
    /// settles them on one side.
    pub(crate) fn settle(&mut self, command: &clap::Command, args: &[OsString]) {
        if self.config.is_some() && self.no_config {
            if Self::of_arguments(command, args).no_config {
                self.config = None;
            } else {
                self.no_config = false;
            }
        }
    }

    /// The flags as the raw command line `args` of `command` gives them,
    /// before it is parsed: the one given last wins, `--no-config` when it
    /// is the last of the two ([`given_last`]), else the last `--config`
    /// FILE, if any. A usage error that must be coloured by the config
    /// file reads them this way, as does [`ConfigArgs::settle`].
    pub(crate) fn of_arguments(command: &clap::Command, args: &[OsString]) -> Self {
        match given_last(command, args, &["config", "no_config"]) {
            Some(1) => Self {
                config: None,
                no_config: true,
            },
            _ => Self {
                config: given_values::<PathBuf>(command, args, "config")
                    .ok()
                    .and_then(|files| files.last().cloned()),
                no_config: false,
            },
        }
    }
}

/// Where the config file is read from without --config:
/// `<config folder>/falcon-ocr/config.toml`, for example
/// `~/.config/falcon-ocr/config.toml` on Linux. `None` when the platform
/// names no config folder for this user.
pub(crate) fn default_path() -> Option<PathBuf> {
    dirs::config_dir().map(|dir| dir.join("falcon-ocr").join("config.toml"))
}

/// The config file as read: where, what came of it, and its values.
#[derive(Debug)]
pub(crate) struct Loaded {
    /// The file: --config's, else the default location (`None` when the
    /// platform names none).
    pub(crate) path: Option<PathBuf>,
    /// What came of reading it.
    pub(crate) state: State,
    /// Its values; all `None` unless it was read.
    pub(crate) values: Values,
}

/// What came of reading the config file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum State {
    /// Read, and its values used.
    Loaded,
    /// No file at the default location (or no default location).
    Absent,
    /// Not read: --no-config.
    Disabled,
    /// Unreadable, or not a valid config file: why, for example
    /// `line 2: unknown key 'colour'; ...`.
    Broken(String),
}

/// The values a config file sets; `None` for a key it leaves out.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Values {
    /// `output`: text or JSON.
    pub(crate) output: Option<Format>,
    /// `color`: when stderr is coloured.
    pub(crate) color: Option<ColorChoice>,
    /// `quiet`: only warnings and errors on stderr.
    pub(crate) quiet: Option<bool>,
    /// `model`: `auto`, or a folder resolved against the file's folder.
    pub(crate) model: Option<ModelDir>,
    /// `offline`: never download.
    pub(crate) offline: Option<bool>,
}

/// The value of `color` as the file spells it.
#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum When {
    /// `auto`.
    Auto,
    /// `always`.
    Always,
    /// `never`.
    Never,
}

impl From<When> for ColorChoice {
    fn from(when: When) -> Self {
        match when {
            When::Auto => ColorChoice::Auto,
            When::Always => ColorChoice::Always,
            When::Never => ColorChoice::Never,
        }
    }
}

/// Read the config file `args` choose: none under --no-config, else
/// --config's, which must exist, else the one at [`default_path`], which
/// may be absent. Never fails: a file that cannot be read or used is
/// [`State::Broken`], for the caller to stop on or report.
pub(crate) fn load(args: &ConfigArgs) -> Loaded {
    let (path, required) = match &args.config {
        Some(path) => (Some(path.clone()), true),
        None => (default_path(), false),
    };
    let (state, values) = match &path {
        _ if args.no_config => (State::Disabled, Values::default()),
        None => (State::Absent, Values::default()),
        Some(path) => match fs::read_to_string(path) {
            Ok(text) => match parse(&text, path) {
                Ok(values) => (State::Loaded, values),
                Err(error) => (State::Broken(format!("{error:#}")), Values::default()),
            },
            Err(error) if !required && error.kind() == io::ErrorKind::NotFound => (State::Absent, Values::default()),
            Err(error) => (State::Broken(error.to_string()), Values::default()),
        },
    };
    Loaded { path, state, values }
}

/// The values of the config file `text`, read from `path`: a relative
/// `model` folder is resolved against `path`'s folder. An error names the
/// line, and the key unless the TOML itself is broken: an unknown key, or
/// a value of the wrong type or outside its choices.
pub(crate) fn parse(text: &str, path: &Path) -> Result<Values> {
    let table: BTreeMap<String, Spanned<toml::Value>> = toml::from_str(text).map_err(|error| match error.span() {
        Some(span) => anyhow!("line {}: {}", line(text, span.start), error.message()),
        None => anyhow!("{}", error.message()),
    })?;
    // In the file's order, so that the first error is the first in the file.
    let mut entries: Vec<_> = table.into_iter().collect();
    entries.sort_by_key(|(_, value)| value.span().start);
    let mut values = Values::default();
    for (key, value) in entries {
        let at = line(text, value.span().start);
        let value = value.into_inner();
        let set = match key.as_str() {
            "output" => value.try_into().map(|output| values.output = Some(output)),
            "color" => value.try_into::<When>().map(|when| values.color = Some(when.into())),
            "quiet" => value.try_into().map(|quiet| values.quiet = Some(quiet)),
            "model" => value.try_into::<String>().and_then(|model| {
                let dir = model_dir(&model, path).map_err(serde::de::Error::custom)?;
                values.model = Some(dir);
                Ok(())
            }),
            "offline" => value.try_into().map(|offline| values.offline = Some(offline)),
            _ => {
                let (last, rest) = KEYS.split_last().expect("KEYS is not empty");
                return Err(anyhow!(
                    "line {at}: unknown key '{key}'; a config file holds only {} and {last}, settings that cannot \
                     change the recognized text",
                    rest.join(", ")
                ));
            }
        };
        set.map_err(|error| anyhow!("line {at}, key {key}: {}", error.message()))?;
    }
    Ok(values)
}

/// The line of byte `offset` in `text`, from 1.
fn line(text: &str, offset: usize) -> usize {
    text.as_bytes()[..offset.min(text.len())]
        .iter()
        .filter(|&&byte| byte == b'\n')
        .count()
        + 1
}

/// The `model` value `value` of the config file at `path`, read as
/// `--model` reads its value: `auto`, or a folder, which is resolved
/// against the file's folder when relative; an empty value is an error.
fn model_dir(value: &str, path: &Path) -> Result<ModelDir, &'static str> {
    Ok(match value.parse()? {
        ModelDir::Dir(dir) => ModelDir::Dir(path.parent().unwrap_or(Path::new("")).join(dir)),
        ModelDir::Auto => ModelDir::Auto,
    })
}

/// Where a setting's value came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Source {
    /// The built-in default.
    Default,
    /// The config file.
    Config,
    /// A flag on the command line.
    CommandLine,
}

/// A setting's value and where it came from.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Setting<T> {
    /// The value in force.
    pub(crate) value: T,
    /// Where it came from.
    pub(crate) source: Source,
}

impl<T> Setting<T> {
    /// The command line's value, else the file's, else `default`.
    fn pick(command_line: Option<T>, file: Option<T>, default: T) -> Self {
        match (command_line, file) {
            (Some(value), _) => Self {
                value,
                source: Source::CommandLine,
            },
            (None, Some(value)) => Self {
                value,
                source: Source::Config,
            },
            (None, None) => Self {
                value: default,
                source: Source::Default,
            },
        }
    }
}

/// The five settings in force, each from the command line, the config
/// file or the built-in default, with what came of reading the file.
#[derive(Debug)]
pub(crate) struct Settings {
    /// What stdout prints; `None` leaves it to the command (text, or JSON
    /// for `eval doctor`).
    pub(crate) output: Setting<Option<Format>>,
    /// When stderr is coloured.
    pub(crate) color: Setting<ColorChoice>,
    /// Only warnings and errors on stderr.
    pub(crate) quiet: Setting<bool>,
    /// The model folder, or the lookup.
    pub(crate) model: Setting<ModelDir>,
    /// Never download.
    pub(crate) offline: Setting<bool>,
    /// Whether the command reads `model` and `offline`
    /// ([`Action::reads_model_settings`]); the report leaves them out of
    /// one that does not.
    reads_model: bool,
    /// The config file, read or looked for.
    path: Option<PathBuf>,
    /// What came of reading it.
    state: State,
}

impl Settings {
    /// The settings of `cli`'s flags over the values of `loaded`. The file's
    /// `model` and `offline` count only where `action` reads them
    /// ([`Action::reads_model_settings`]); a broken file counts nowhere.
    pub(crate) fn new(cli: &Cli, action: &Action, loaded: Loaded) -> Self {
        let Loaded { path, state, values } = loaded;
        let reads_model = action.reads_model_settings();
        let (model, offline) = match reads_model {
            true => (values.model, values.offline),
            false => (None, None),
        };
        let model_args = &cli.model;
        let offline_given = if model_args.offline {
            Some(true)
        } else {
            model_args.no_offline.then_some(false)
        };
        Self {
            output: Setting::pick(cli.ui.given().map(Some), values.output.map(Some), None),
            color: Setting::pick(cli.display.color, values.color, ColorChoice::Auto),
            quiet: Setting::pick(cli.display.quiet_given(), values.quiet, false),
            model: Setting::pick(model_args.dir.clone(), model, ModelDir::Auto),
            offline: Setting::pick(offline_given, offline, false),
            reads_model,
            path,
            state,
        }
    }

    /// What stdout prints for a command whose own default is `default`.
    pub(crate) fn format(&self, default: Format) -> Format {
        self.output.value.unwrap_or(default)
    }

    /// The config file this run reads or would read: `--config`'s, or the
    /// default location, which is the file also while it does not exist;
    /// none under `--no-config`, which names the candidate for `doctor`'s
    /// report ([`Settings::report`]) but reads nothing. What the output
    /// checks protect as a file the run loads.
    pub(crate) fn read_path(&self) -> Option<&Path> {
        match self.state {
            State::Disabled => None,
            _ => self.path.as_deref(),
        }
    }

    /// The error that stops a command other than `doctor` and `eval doctor`
    /// when the config file is broken: `config file PATH: WHY`.
    pub(crate) fn error(&self) -> Option<anyhow::Error> {
        match (&self.state, &self.path) {
            (State::Broken(why), Some(path)) => Some(anyhow!("config file {}: {why}", path.display())),
            _ => None,
        }
    }

    /// How a message names where `setting`'s value came from: `flag` on the
    /// command line, else `KEY in PATH` (`key` spelling the key and its
    /// value).
    pub(crate) fn origin<T>(&self, setting: &Setting<T>, flag: &str, key: &str) -> String {
        match (setting.source, &self.path) {
            (Source::Config, Some(path)) => format!("{key} in {}", path.display()),
            _ => flag.to_owned(),
        }
    }

    /// What `doctor` or `eval doctor` reports, its format being `format`:
    /// the settings the command reads, so `eval doctor`'s leave out `model`
    /// and `offline`.
    pub(crate) fn report(&self, format: Format) -> Report {
        let (state, error) = match &self.state {
            State::Loaded => ("loaded", None),
            State::Absent => ("absent", None),
            State::Disabled => ("disabled", None),
            State::Broken(why) => ("error", Some(why.clone())),
        };
        let text = |value: &str, source| Entry {
            value: Value::Text(value.to_owned()),
            source,
        };
        let flag = |setting: &Setting<bool>| Entry {
            value: Value::Flag(setting.value),
            source: setting.source,
        };
        let model = match &self.model.value {
            ModelDir::Auto => "auto".to_owned(),
            ModelDir::Dir(dir) => dir.display().to_string(),
        };
        let mut settings = vec![
            ("output", text(format.name(), self.output.source)),
            ("color", text(&self.color.value.to_string(), self.color.source)),
            ("quiet", flag(&self.quiet)),
        ];
        if self.reads_model {
            settings.extend([
                ("model", text(&model, self.model.source)),
                ("offline", flag(&self.offline)),
            ]);
        }
        Report {
            path: self.path.clone(),
            state,
            error,
            settings,
        }
    }
}

/// What `doctor` reports of the config file (the JSON field `config`).
#[derive(Debug, Serialize)]
pub(crate) struct Report {
    /// The file read, or looked for; `None` when the platform names no
    /// config folder.
    path: Option<PathBuf>,
    /// `loaded`, `absent`, `disabled` (--no-config) or `error`.
    state: &'static str,
    /// With `error`: why the file could not be used.
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    /// Each setting the command reads by its key, in [`KEYS`] order: its
    /// value and source.
    #[serde(serialize_with = "as_map")]
    settings: Vec<(&'static str, Entry)>,
}

/// A setting in the report.
#[derive(Debug, Serialize)]
struct Entry {
    /// Its value.
    value: Value,
    /// Where it came from: `default`, `config` or `command_line`.
    source: Source,
}

/// A setting's value as the report shows it: a word or path, or a boolean.
#[derive(Debug, Serialize)]
#[serde(untagged)]
enum Value {
    /// `text`, `auto`, a folder.
    Text(String),
    /// `true` or `false`.
    Flag(bool),
}

/// Serialize `entries` as a JSON object in their order.
fn as_map<S: Serializer>(entries: &[(&'static str, Entry)], serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_map(entries.iter().map(|(key, entry)| (key, entry)))
}

impl fmt::Display for Report {
    /// The text rows of `doctor`: the file and its state, then each
    /// setting's value and source.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let place = self
            .path
            .as_ref()
            .map_or_else(|| "none".to_owned(), |path| path.display().to_string());
        let state = match (self.state, &self.error, &self.path) {
            (_, Some(error), _) => format!("error: {error}"),
            ("disabled", ..) => "disabled by --no-config".to_owned(),
            (_, None, None) => "this system names no per-user config folder".to_owned(),
            (state, None, Some(_)) => state.to_owned(),
        };
        writeln!(f, "config: {place} ({state})")?;
        for (key, entry) in &self.settings {
            let value = match &entry.value {
                Value::Text(text) => text.clone(),
                Value::Flag(flag) => flag.to_string(),
            };
            let source = match entry.source {
                Source::Default => "default",
                Source::Config => "config",
                Source::CommandLine => "command line",
            };
            writeln!(f, "config: {key:8} {value} ({source})")?;
        }
        Ok(())
    }
}
