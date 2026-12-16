//! The files a command line names when it does not parse: what a usage
//! error of the parser must not be written into. The line is read as clap
//! reads it ([`args::given`]), which tells the subcommands it names, the
//! argument each option's value is given to and the operands, and each
//! path is [`Named`] as the parsed command would name it, so that the
//! files it makes the command's own are those of [`Named::add`]: a
//! `--records` file with its held files, a trace's `--output` with its
//! result, a `--model-file` and a model folder with the files of their
//! folders, an `--output-dir` with the page files of the operands. An
//! operand, and the value of any other option, is a file as it is: the
//! folder of a path no option names a folder of is none of the command's.
//! To them come the config file the command would read and the model
//! folder its `model` key names, and the folders a model is looked for in
//! by default. The inputs a `--list` file or stdin names come at the
//! settle, as for a command that parsed (`Own::read_later`).
use std::{ffi::OsString, path::PathBuf};

use clap::CommandFactory;

use super::{
    super::{
        args::{self, Cli, Format, ModelDir},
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
        named.push(named_by(&id, trace, PathBuf::from(value)));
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
    // The format as the parsed command would settle it: the later of
    // --text and --json, else the config file's `output`.
    let format = match args::given_last(&command, args, &["text", "json"]) {
        Some(0) => Format::Text,
        Some(_) => Format::Json,
        None => loaded.values.output.unwrap_or(Format::Text),
    };
    let mut files = files::own(named, &inputs, format);
    // Whether the command reads stdin is not known: a list on stdin counts.
    files.stdin = true;
    files.later.stdin = true;
    files
}

/// The path `value`, given to the argument `id`, as the parsed command
/// would name it (`files::named`); `trace` says the subcommand is a
/// trace's, whose `--output` has a result beside it. Every other argument
/// that takes a path names a file as it is.
fn named_by(id: &str, trace: bool, value: PathBuf) -> Named {
    match id {
        "records" => Named::Records(value),
        "list" if value.as_os_str() != "-" => Named::List(value),
        "model_file" => Named::ModelFile(value),
        "model" => Named::ModelFolder(value),
        "output_dir" => Named::PageFolder(value),
        "output" if trace => Named::TraceOutput(value),
        _ => Named::File(value),
    }
}
