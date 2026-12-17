//! Files named by an invalid command line, so parser diagnostics cannot
//! corrupt an input, model, config, or research output.
use std::{ffi::OsString, path::PathBuf};

use clap::CommandFactory;

use super::{
    super::{
        args::{self, Cli, ModelDir},
        config::{self, ConfigArgs, Loaded, State},
        fetch,
        files::{self, Named},
        lookup::LOCAL,
    },
    Files,
};

/// The files the command line `args` (the program name first) names, as
/// far as can be told without parsing it ([`raw`](self)).
pub(super) fn files(args: &[OsString], loaded: Option<Loaded>) -> Files {
    let mut command = Cli::command();
    command.build();
    let given = args::given(&command, args);
    let trace = given.subcommands.last().is_some_and(|name| name == "trace");
    let inputs: Vec<PathBuf> = given.operands.iter().map(PathBuf::from).collect();
    let mut named: Vec<Named> = inputs.iter().cloned().map(Named::File).collect();
    for (id, value) in given.values {
        named.extend(named_by(&id, trace, PathBuf::from(value)));
    }
    let loaded = loaded.unwrap_or_else(|| config::load(&ConfigArgs::of_arguments(&command, args)));
    if loaded.state != State::Disabled {
        named.extend(loaded.path.map(Named::File));
    }
    if let Some(ModelDir::Dir(dir)) = &loaded.values.model {
        named.push(Named::ModelFolder(dir.clone()));
    }
    named.push(Named::ModelFolder(PathBuf::from(LOCAL)));
    named.extend(fetch::cache_dir().map(Named::ModelFolder));
    let mut files = files::own(named);
    // Parsing failed: retain the identity of redirected stdin, without
    // reading it merely to protect a diagnostic.
    files.stdin = true;
    files
}

/// The path `value`, given to the argument `id`, as the parsed command
/// would name it (`files::named`); `trace` says the subcommand is a
/// trace's, whose `--output` has a result beside it. Scalar options name
/// no file, and `--model auto` asks for the default lookup folders.
fn named_by(id: &str, trace: bool, value: PathBuf) -> Option<Named> {
    Some(match id {
        "model_file" => Named::ModelFile(value),
        "list" => Named::List(value),
        "model" if value.as_os_str() == "auto" => return None,
        "model" => Named::ModelFolder(value),
        "output" if trace => Named::TraceOutput(value),
        "w8_artifact" | "w4_artifact" | "draft_head" | "config" | "fixture" | "output" | "report" | "reference"
        | "dump_topk" | "reference_topk" | "records" => Named::File(value),
        _ => return None,
    })
}
