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
    fs::create_dir(path("out")).unwrap();
    check_before_dot_dot(&la, &page);
    assert!(fs::create_dir_all(la.join("../out")).is_err());

    // Linux counts all 40 links together, even across a folder that is
    // missing at preflight. `p1` follows 39, `p0` follows 40.
    #[cfg(target_os = "linux")]
    {
        symlink(".", path("p39")).unwrap();
        for n in 0..39 {
            symlink(format!("p{}", n + 1), path(&format!("p{n}"))).unwrap();
        }
        fs::create_dir(path("inner")).unwrap();
        symlink("inner", path("s")).unwrap();
        symlink("pending/../s", path("later")).unwrap();
        let direct = path("p0/pending/../s/../out");
        let through = path("p1/pending/../later/../out");
        let limit = path("p1/pending/../s/../out");
        for out in [&direct, &through] {
            let message = refused(&["--output-dir", arg(out)], &[&page]).unwrap();
            assert!(message.contains("symbolic links"), "{message}");
        }
        assert_eq!(refused(&["--output-dir", arg(&limit)], &[&page]), None);
        assert!(!path("pending").exists());
        assert!(fs::create_dir_all(direct).is_err());
        assert!(fs::create_dir_all(through).is_err());
        fs::create_dir_all(limit).unwrap();
    }
}

/// A later `..` does not erase a failure to traverse a name, even when
/// the system first reports a missing folder earlier in the path.
fn check_before_dot_dot(blocker: &Path, page: &Path) {
    let dir = blocker.parent().unwrap();
    let reason = fs::metadata(blocker).unwrap_err().to_string();
    for prefix in [dir.to_owned(), dir.join("new/..")] {
        let out = prefix.join(blocker.file_name().unwrap()).join("../out");
        let message = refused(&["--output-dir", arg(&out)], &[page]).unwrap();
        assert!(message.contains(&reason), "{message}");
        assert!(!dir.join("new").exists());
    }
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
    check_before_dot_dot(&long, &page);
    let nested = path("new").join(long.file_name().unwrap()).join("../../out");
    assert!(refused(&["--output-dir", arg(&nested)], &[&page]).is_some());
    assert!(!path("new").exists());
    assert!(fs::create_dir_all(nested).is_err());
}
