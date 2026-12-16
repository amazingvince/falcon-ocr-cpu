//! Outputs the file system answers with something other than "it exists"
//! or "not found" (a loop of links, a name longer than it takes) are
//! refused before the run reads a page, in the system's words.
#![cfg(unix)]

use std::{fs, os::unix::fs::symlink, path::Path};

use super::{arg, target};
use crate::cli::{args::Format, sink::check_creatable};

/// The longest file name the file system holding `dir` takes.
fn name_max(dir: &Path) -> usize {
    let path = std::ffi::CString::new(dir.as_os_str().as_encoded_bytes()).unwrap();
    // SAFETY: `path` is a NUL-terminated string that outlives the call.
    let max = unsafe { libc::pathconf(path.as_ptr(), libc::_PC_NAME_MAX) };
    assert!(max > 0, "pathconf(_PC_NAME_MAX) of {}", dir.display());
    max as usize
}

/// The message of `Target::new`'s refusal, or `None` when it accepts.
fn refused(arguments: &[&str], inputs: &[&Path]) -> Option<String> {
    target(arguments, inputs, Format::Text)
        .err()
        .map(|error| format!("{error:#}"))
}

#[test]
fn an_output_through_a_loop_of_links_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    let page = path("page.png");
    fs::write(&page, b"").unwrap();
    symlink("lb", path("la")).unwrap();
    symlink("la", path("lb")).unwrap();
    let la = path("la");
    for arguments in [["-o", arg(&la)], ["--output-dir", arg(&la)]] {
        let message = refused(&arguments, &[&page]).unwrap_or_else(|| panic!("{arguments:?} was accepted"));
        assert!(
            message.starts_with(&format!("{} {}: ", arguments[0], la.display())),
            "{message}"
        );
    }
    let message = format!("{:#}", check_creatable("--records", &la).unwrap_err());
    assert!(
        message.starts_with(&format!("--records {}: ", la.display())),
        "{message}"
    );
    // A link to a file that exists, beside it, is written through.
    fs::write(path("file.txt"), b"").unwrap();
    symlink("file.txt", path("to-file")).unwrap();
    assert_eq!(refused(&["-o", arg(&path("to-file"))], &[&page]), None);
    check_creatable("--records", &path("to-file")).unwrap();
}

/// A name one byte longer than the file system takes is refused for `-o`,
/// `--records` and a page file, in a folder that exists and in one the run
/// would make; the longest name it takes is accepted.
#[test]
fn an_output_name_longer_than_the_file_system_takes_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let max = name_max(dir.path());
    let path = |name: &str| dir.path().join(name);
    let page = path("page.png");
    fs::write(&page, b"").unwrap();
    let long = path(&"n".repeat(max + 1));
    let longest = path(&"n".repeat(max));
    let message = refused(&["-o", arg(&long)], &[&page]).expect("an over-long -o was accepted");
    assert!(message.starts_with(&format!("-o {}: ", long.display())), "{message}");
    assert!(check_creatable("--records", &long).is_err());
    assert_eq!(refused(&["-o", arg(&longest)], &[&page]), None);
    check_creatable("--records", &longest).unwrap();
    assert!(!longest.exists());

    // Page files: `<stem>.txt`, from inputs `<stem>.p`.
    let input = |stem_length: usize| {
        let input = path(&format!("{}.p", "q".repeat(stem_length)));
        fs::write(&input, b"").unwrap();
        input
    };
    let (too_long, longest_page) = (input(max - 3), input(max - 4));
    fs::create_dir(path("out")).unwrap();
    for out in [path("out"), path("new/pages")] {
        let message = refused(&["--output-dir", arg(&out)], &[&too_long])
            .unwrap_or_else(|| panic!("an over-long page file in {} was accepted", out.display()));
        assert!(message.starts_with("--output-dir would write "), "{message}");
        assert_eq!(refused(&["--output-dir", arg(&out)], &[&longest_page]), None);
    }
    assert!(!path("new").exists());
}
