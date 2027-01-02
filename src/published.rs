//! The published model files and the commands that fetch model files by
//! hand: the Hugging Face repository and the revision every download reads,
//! the pinned file table, which files a mode reads, and the `hf download`
//! and `scripts/fetch_reference.py` commands that every message of the
//! crate gives. Plain data and string formatting, so that the library's
//! errors (`auto`) and the command line's download (`cli::fetch`, Cargo
//! feature `download`) give the same advice.
use std::path::Path;

use crate::auto::{DRAFT_HEAD_FILE, DRAFT_HEAD_W4_FILE, Mode};

#[cfg(test)]
mod tests;

/// The Hugging Face repository that publishes the kernel-ready files.
pub(crate) const REPO: &str = "BEE-spoke-data/falcon-ocr-v1.5-cpu";
/// The revision of [`REPO`] that every download reads; [`PUBLISHED`] pins
/// its files.
pub(crate) const REVISION: &str = "ac2a99c688596ce9193a8a6bf8eb99789ac37e5e";

/// One published file: its name in [`REPO`], its size in bytes and the
/// lowercase hex SHA-256 of its contents at [`REVISION`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Published {
    /// File name in the repository and on disk.
    pub(crate) name: &'static str,
    /// Size in bytes.
    pub(crate) size: u64,
    /// Lowercase hex SHA-256 of the contents.
    pub(crate) sha256: &'static str,
}

/// Every file of [`REPO`] at [`REVISION`] that a mode reads. The large-file
/// digests are the Hub's own; the two tokenizer files are plain git files
/// there, and their digests are the ones the tokenizer loader pins.
pub(crate) static PUBLISHED: [Published; 9] = [
    Published {
        name: "falcon-ocr-v1.5-unified.safetensors",
        size: 301_764_616,
        sha256: "4ee4041919faedee8e7faca9b0d149a1eec16b64f7cb04c82825858473d16513",
    },
    Published {
        name: "falcon-ocr-v1.5-int16-g64.safetensors",
        size: 806_440_736,
        sha256: "765d73ab8d392c780f28e043b9ad6a9e325fd2726695bd1411955ce199e0c2dc",
    },
    Published {
        name: "falcon-ocr-v1.5-int8-gptq-g64.safetensors",
        size: 637_751_072,
        sha256: "de4ad4c942bc8c770e5d938fad85b89e9dc79a099bd4aae7a4fec6912d894760",
    },
    Published {
        name: "falcon-ocr-v1.5-fp32.safetensors",
        size: 1_133_267_848,
        sha256: "eaf780855dbf5353ed542a6776f2e3ad2ffb18d486e9571c341061cc4d9f4d64",
    },
    Published {
        name: "falcon-ocr-v1.5-int4-qat-g32.safetensors",
        size: 322_564_128,
        sha256: "482bbaa74fc5d98719658d85027262bc2bcaf249842d8ec38443132820bb2869",
    },
    Published {
        name: "falcon-ocr-v1.5-draft-head.safetensors",
        size: 94_438_476,
        sha256: "cd45e373d69748c0558705cf6d6df8b56554cfe0b277e7b0fbb18ffa2921b86b",
    },
    Published {
        name: "falcon-ocr-v1.5-draft-head-w4.safetensors",
        size: 14_816_156,
        sha256: "4d48e16028d96edfe6faa4722efa7c72a3f47a8369b1ea09c65cc39dfdc91d95",
    },
    Published {
        name: "tokenizer.json",
        size: 5_063_163,
        sha256: "4a9892af2b1ef021a421f140c7e3c064f5b255f7d75ba18c883996d86e1cf15a",
    },
    Published {
        name: "tokenizer_config.json",
        size: 4_352,
        sha256: "074e03d3fd56d190dac763ec5dfe75a728e15783fc5d919d4b5cbe72bcd24d26",
    },
];

/// The table entry for the file called `name`, if it is published.
pub(crate) fn published(name: &str) -> Option<&'static Published> {
    PUBLISHED.iter().find(|file| file.name == name)
}

/// The published weights, draft head and tokenizer for `mode`.
/// [`Mode::Unified`] embeds its own W4G32 EAGLE-3 draft head inside the
/// unified pack, so it downloads no separate draft-head file.
pub(crate) fn files_for(mode: Mode) -> Vec<&'static Published> {
    let mut names = Vec::new();
    names.extend(mode.packed_file_name());
    if mode != Mode::Unified {
        names.push(draft_head_name(mode));
    }
    names.extend(["tokenizer.json", "tokenizer_config.json"]);
    let mut files: Vec<&'static Published> = Vec::new();
    for name in names {
        let file = published(name).expect("every file a mode reads is in the published table");
        if !files.contains(&file) {
            files.push(file);
        }
    }
    files
}

/// The published files a command that never downloads reads in `mode`: the
/// mode's packed file and, with `tokenizer`, the two tokenizer files, but
/// no published head (`inspect` loads the weights alone, and `trace` needs
/// a head only on request). A trace requiring the published head uses
/// [`files_for`] instead.
pub(crate) fn files_read(mode: Mode, tokenizer: bool) -> Vec<&'static Published> {
    let mut files = vec![packed_file(mode)];
    if tokenizer {
        files.extend(
            ["tokenizer.json", "tokenizer_config.json"]
                .map(|name| published(name).expect("the tokenizer files are in the published table")),
        );
    }
    files
}

/// The draft head `mode` drafts with when it sits beside the model files, as
/// `auto::with_default_draft_head` looks it up.
fn draft_head_name(mode: Mode) -> &'static str {
    if mode == Mode::W4 {
        DRAFT_HEAD_W4_FILE
    } else {
        DRAFT_HEAD_FILE
    }
}

/// The command that downloads the published draft head into `dir`: the w4
/// one when `w4`, else the shared one ([`manual_command`]).
pub(crate) fn draft_head_command(dir: &Path, w4: bool) -> String {
    let name = draft_head_name(if w4 { Mode::W4 } else { Mode::NearExact });
    manual_command(
        dir,
        &[published(name).expect("both draft heads are in the published table")],
    )
}

/// The published kernel-ready file of `mode` as a table entry.
pub(crate) fn packed_file(mode: Mode) -> &'static Published {
    mode.packed_file_name()
        .and_then(published)
        .expect("every mode's packed file is in the published table")
}

/// The command that downloads `files` into `dir` by hand with the Hugging
/// Face CLI, for when this build cannot download or a download failed:
/// `hf download <repo> <files…> --revision <revision> --local-dir <dir>`.
pub(crate) fn manual_command(dir: &Path, files: &[&Published]) -> String {
    let mut command = format!("hf download {REPO}");
    for file in files {
        command.push(' ');
        command.push_str(file.name);
    }
    format!("{command} --revision {REVISION} --local-dir {}", quoted(dir))
}

/// [`manual_command`] for the published tokenizer files among `names`
/// ([`OcrTokenizer::FILES`](crate::tokenizer::OcrTokenizer::FILES), or the
/// ones a folder lacks).
pub(crate) fn tokenizer_command(dir: &Path, names: &[&str]) -> String {
    let files: Vec<_> = names.iter().filter_map(|name| published(name)).collect();
    manual_command(dir, &files)
}

/// The command that fetches the FP32 checkpoint, with its config and
/// tokenizer, into `dir`: `python scripts/fetch_reference.py --output <dir>`.
pub(crate) fn fetch_reference_command(dir: &Path) -> String {
    format!("python scripts/fetch_reference.py --output {}", quoted(dir))
}

/// `path` as one shell word that passes the path itself to the command it is
/// pasted into. A relative path that starts with `-` gets a `./` in front,
/// which the tools would otherwise read as an option. Then:
/// - Unix, a path of printable UTF-8: bare when it holds only characters no
///   shell treats specially (a `\` is not one); else in single quotes, inside
///   which nothing expands (a `'` in it written `'\''`);
/// - Unix, a path with a byte that is not UTF-8 or a control character
///   (a newline included): in the `$'…'` form with `\xNN` escapes for those
///   bytes, which bash, zsh and ksh read; a plain `sh` may not;
/// - Windows: bare, or in double quotes.
pub(crate) fn quoted(path: &Path) -> String {
    if path.is_relative() && path.as_os_str().to_string_lossy().starts_with('-') {
        return shell_word(&Path::new(".").join(path));
    }
    shell_word(path)
}

/// [`quoted`] for the path as it is.
#[cfg(unix)]
fn shell_word(path: &Path) -> String {
    use std::os::unix::ffi::OsStrExt;
    let bytes = path.as_os_str().as_bytes();
    match std::str::from_utf8(bytes) {
        Ok(text) if !text.chars().any(char::is_control) => {
            let plain = !text.is_empty()
                && text
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "/:._-+,@=".contains(c));
            if plain {
                text.to_owned()
            } else {
                format!("'{}'", text.replace('\'', r"'\''"))
            }
        }
        _ => {
            let mut word = String::from("$'");
            for chunk in bytes.utf8_chunks() {
                for c in chunk.valid().chars() {
                    match c {
                        '\\' | '\'' => {
                            word.push('\\');
                            word.push(c);
                        }
                        c if c.is_control() => {
                            let mut utf8 = [0; 4];
                            for byte in c.encode_utf8(&mut utf8).bytes() {
                                word.push_str(&format!("\\x{byte:02x}"));
                            }
                        }
                        c => word.push(c),
                    }
                }
                for byte in chunk.invalid() {
                    word.push_str(&format!("\\x{byte:02x}"));
                }
            }
            word.push('\'');
            word
        }
    }
}

/// [`quoted`] for the path as it is.
#[cfg(not(unix))]
fn shell_word(path: &Path) -> String {
    let text = path.display().to_string();
    windows_word(&text)
}

/// Quote one Windows command-line argument, doubling backslashes before
/// quotes and the closing quote so that they survive argument decoding.
#[cfg(any(not(unix), test))]
fn windows_word(text: &str) -> String {
    let plain = !text.is_empty()
        && text
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "/\\:._-+,@=".contains(c));
    if plain {
        return text.to_owned();
    }
    let mut quoted = String::from("\"");
    let mut slashes = 0;
    for character in text.chars() {
        if character == '\\' {
            slashes += 1;
            continue;
        }
        quoted.extend(std::iter::repeat_n(
            '\\',
            if character == '"' { slashes * 2 + 1 } else { slashes },
        ));
        slashes = 0;
        quoted.push(character);
    }
    quoted.extend(std::iter::repeat_n('\\', slashes * 2));
    quoted.push('"');
    quoted
}
