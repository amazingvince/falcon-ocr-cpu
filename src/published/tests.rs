//! Tests of the advice that fetches model files by hand.
use std::path::Path;

use super::*;
use crate::{
    Model,
    auto::{MissingModel, ModelRequest, resolve_weights},
};

#[test]
fn windows_arguments_preserve_quotes_and_trailing_backslashes() {
    for (input, expected) in [
        (r"C:\models", r"C:\models"),
        (r"C:\my models\", "\"C:\\my models\\\\\""),
        ("a\"b", "\"a\\\"b\""),
        ("a\\\"b", "\"a\\\\\\\"b\""),
        ("", "\"\""),
    ] {
        assert_eq!(windows_word(input), expected, "{input:?}");
    }
}

/// Every error message about a missing model file that the library gives
/// without a model, for the folder `dir` (which holds nothing at first):
/// each mode's missing model, the checkpoint's missing config, the overlays
/// that apply to a checkpoint the folder lacks, and fast and w4 mode beside
/// a checkpoint without their quantized weights.
fn advice(dir: &Path) -> Vec<String> {
    let resolved = |request: ModelRequest<'_>| format!("{:#}", resolve_weights(&request).unwrap_err());
    let base = ModelRequest {
        model_dir: dir,
        ..ModelRequest::default()
    };
    let overlay = dir.join("overlay.safetensors");
    let mut messages: Vec<String> = [
        None,
        Some(Mode::Exact),
        Some(Mode::NearExact),
        Some(Mode::Fast),
        Some(Mode::W4),
    ]
    .into_iter()
    .map(|mode| {
        MissingModel {
            mode,
            dir: dir.to_path_buf(),
        }
        .to_string()
    })
    .collect();
    messages.push(resolved(ModelRequest {
        mode: Some(Mode::Fast),
        w8_artifact: Some(&overlay),
        ..base.clone()
    }));
    messages.push(resolved(ModelRequest {
        w4_artifact: Some(&overlay),
        ..base.clone()
    }));
    std::fs::write(dir.join(Model::CHECKPOINT), b"stub").unwrap();
    messages.push(resolved(base.clone()));
    std::fs::write(
        dir.join(Model::CHECKPOINT_CONFIG),
        include_str!("../../tests/fixtures/model-config.json"),
    )
    .unwrap();
    for mode in [Mode::Fast, Mode::W4] {
        messages.push(resolved(ModelRequest {
            mode: Some(mode),
            ..base.clone()
        }));
    }
    messages
}

/// No message gives an `hf download` command without the pinned revision,
/// or names the repository other than in such a command, and every command
/// quotes its folder for the shell.
#[test]
fn every_download_command_is_pinned_and_quoted() {
    let temporary = tempfile::tempdir().unwrap();
    let dir = temporary.path().join("a folder");
    std::fs::create_dir(&dir).unwrap();
    let messages = advice(&dir);
    assert_eq!(messages.len(), 10);
    let mut commands = 0;
    for message in &messages {
        let pinned = format!("hf download {REPO} ");
        assert_eq!(
            message.matches(REPO).count(),
            message.matches(&pinned).count(),
            "{message}"
        );
        for command in message.split(&pinned).skip(1) {
            commands += 1;
            let revision = format!(" --revision {REVISION} --local-dir {}", quoted(&dir));
            assert!(command.contains(&revision), "{message}");
        }
        for command in message.split("python scripts/fetch_reference.py").skip(1) {
            commands += 1;
            assert!(command.starts_with(&format!(" --output {}", quoted(&dir))), "{message}");
        }
    }
    // Every message gives at least one command.
    assert!(commands >= messages.len(), "{messages:#?}");
}

/// A backslash is quoted for a Unix shell, which would otherwise eat it, and
/// left bare on Windows, where it separates folders.
#[test]
fn a_backslash_alone_is_quoted_on_unix_only() {
    let path = Path::new(r"a\b");
    assert_eq!(quoted(path), if cfg!(windows) { r"a\b" } else { r"'a\b'" });
}

/// A relative folder that starts with `-` is written `./-…`, so that the
/// tool does not read it as an option; absolute paths and `-` inside a path
/// are left alone.
#[test]
fn a_relative_folder_that_starts_with_a_dash_is_not_an_option() {
    let dotted = Path::new(".").join("-d");
    assert_eq!(quoted(Path::new("-d")), quoted(&dotted));
    assert!(quoted(Path::new("-d")).ends_with("-d"));
    assert!(!quoted(Path::new("-d")).starts_with('-'));
    assert_eq!(quoted(Path::new("a/-d")), "a/-d");
    assert_eq!(quoted(Path::new("a-d")), "a-d");
}

/// What a shell makes of the commands for a folder: the last argument that
/// `hf download` and `fetch_reference.py` receive is the folder, byte for
/// byte, for every awkward spelling of it. The `$'…'` form of a path that is
/// not printable UTF-8 is read by bash, not by every `sh`.
#[cfg(unix)]
#[test]
fn a_shell_passes_each_folder_to_the_download_commands_as_it_is() {
    use std::{ffi::OsStr, os::unix::ffi::OsStrExt, process::Command};

    /// The last argument of `command` run by `shell` with the two tools
    /// stubbed to print their arguments, NUL-terminated.
    fn received(shell: &str, command: &str) -> Option<Vec<u8>> {
        let script = format!("hf() {{ printf '%s\\0' \"$@\"; }}\npython() {{ printf '%s\\0' \"$@\"; }}\n{command}");
        let output = Command::new(shell).arg("-c").arg(script).output().ok()?;
        assert!(output.status.success(), "{shell}: {command}");
        output
            .stdout
            .strip_suffix(&[0])
            .map(|arguments| arguments.rsplit(|&byte| byte == 0).next().unwrap().to_vec())
    }

    let printable: [&[u8]; 14] = [
        b"plain/folder",
        b"a b",
        b"a'b",
        b"a\"b",
        b"a$HOME",
        b"a`id`b",
        b"~x",
        b"a*b",
        br"a\b",
        br"\",
        b"a#b",
        b"a;b",
        b"a!b&c(d)",
        b"caf\xc3\xa9",
    ];
    let awkward: [&[u8]; 4] = [b"a\nb", b"a\xffb", b"a\tb\\\xfe'", b"\xc2\x85\xff"];
    for (shell, folders) in [("sh", &printable[..]), ("bash", &awkward[..])] {
        for folder in folders {
            for path in [
                folder.to_vec(),
                [&b"-d/"[..], folder].concat(),
                [&b"/"[..], folder].concat(),
            ] {
                let path = Path::new(OsStr::from_bytes(&path));
                let expected = if path.is_relative() && path.as_os_str().as_bytes().starts_with(b"-") {
                    Path::new(".").join(path)
                } else {
                    path.to_path_buf()
                };
                for command in [manual_command(path, &[]), fetch_reference_command(path)] {
                    // A shell without the form is not a failure of the quoting.
                    let Some(got) = received(shell, &command) else { continue };
                    assert_eq!(
                        got,
                        expected.as_os_str().as_bytes(),
                        "{shell} read {command:?} for {path:?}"
                    );
                }
            }
        }
    }
    // A leading `-` stays an option-free argument, in the plain form too.
    let got = received("sh", &fetch_reference_command(Path::new("-d"))).unwrap();
    assert_eq!(got, b"./-d");
}

/// The checkpoint's command names the folder as a shell word, as the
/// `hf download` command does.
#[test]
fn the_checkpoint_command_quotes_its_folder() {
    assert_eq!(
        fetch_reference_command(Path::new("artifacts/model")),
        "python scripts/fetch_reference.py --output artifacts/model"
    );
    let spaced = Path::new("my models");
    assert!(fetch_reference_command(spaced).ends_with(&quoted(spaced)));
    assert_ne!(quoted(spaced), "my models");
}
