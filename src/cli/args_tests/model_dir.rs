//! `--model`: a folder of any encoding, or `auto`.
use std::path::PathBuf;

use super::{ModelDir, focr, usage_error};

/// The `--model` value of `focr` followed by `arguments`.
fn model(arguments: &[&str]) -> Option<ModelDir> {
    focr(arguments)
        .unwrap_or_else(|error| panic!("{arguments:?}: {error}"))
        .0
        .model
        .dir
}

#[test]
fn only_exactly_auto_is_the_lookup() {
    assert_eq!(model(&["--model", "auto", "p.png"]), Some(ModelDir::Auto));
    assert_eq!(model(&["--model=auto", "p.png"]), Some(ModelDir::Auto));
    for folder in ["./auto", "auto/", "Auto", "models/auto"] {
        assert_eq!(
            model(&["--model", folder, "p.png"]),
            Some(ModelDir::Dir(PathBuf::from(folder))),
            "{folder}"
        );
    }
    assert_eq!(model(&["p.png"]), None);
}

#[test]
fn an_empty_folder_is_refused_with_its_message() {
    let (_, message) = usage_error(&["--model", "", "p.png"]);
    assert!(
        message.contains("an empty path names no folder; give a folder or auto"),
        "{message}"
    );
    assert_eq!(
        "".parse::<ModelDir>(),
        Err("an empty path names no folder; give a folder or auto")
    );
    // The config file's reader takes text.
    assert_eq!("auto".parse(), Ok(ModelDir::Auto));
    assert_eq!("./auto".parse(), Ok(ModelDir::Dir("./auto".into())));
}

/// A path that is not UTF-8 is valid on Unix and names a folder.
#[cfg(unix)]
#[test]
fn a_folder_that_is_not_utf8_is_an_explicit_folder() {
    use std::{
        ffi::OsString,
        os::unix::ffi::{OsStrExt, OsStringExt},
    };

    let folder = OsString::from_vec(b"models/\xff-dir".to_vec());
    assert!(folder.to_str().is_none());
    for form in [
        vec![OsString::from("--model"), folder.clone(), OsString::from("p.png")],
        vec![
            OsString::from("p.png"),
            OsString::from("doctor"),
            OsString::from("--model"),
            folder.clone(),
        ],
        vec![
            OsString::from_vec([b"--model=".as_slice(), folder.as_bytes()].concat()),
            OsString::from("p.png"),
        ],
    ] {
        let arguments: Vec<OsString> = std::iter::once(OsString::from("focr")).chain(form).collect();
        let (cli, _) = crate::cli::args::parse_with(arguments.clone(), || crate::cli::input::StdinKind::Terminal)
            .unwrap_or_else(|error| panic!("{arguments:?}: {error}"));
        assert_eq!(
            cli.model.dir,
            Some(ModelDir::Dir(PathBuf::from(&folder))),
            "{arguments:?}"
        );
    }
}
