//! Where an output will be once the run has made its folders: a path
//! through a folder not created yet, the `--output-dir` folder and the
//! files in it, and files that cannot be read.
use std::fs;

use super::{arg, refusal, target};
use crate::cli::{
    args::Format,
    sink::{place, same_file},
};

#[test]
fn a_path_through_a_folder_not_created_yet_is_the_file_it_will_name() {
    let dir = tempfile::tempdir().unwrap();
    let list = dir.path().join("pages.txt");
    fs::write(&list, b"pages.png\n").unwrap();
    // `create_dir_all` makes `generated` a plain directory, so its `..` is
    // the folder it is made in.
    assert!(same_file(&dir.path().join("generated/../pages.txt"), &list));
    assert!(same_file(&dir.path().join("a/b/../../pages.txt"), &list));
    assert!(!same_file(&dir.path().join("generated/pages.txt"), &list));
    // Files not created yet compare the same way.
    assert!(same_file(
        &dir.path().join("x/../new.json"),
        &dir.path().join("./new.json")
    ));
    assert!(!dir.path().join("generated").exists());
    assert_eq!(place(&dir.path().join("g/./h/..")), place(&dir.path().join("g")));
}

#[test]
fn an_output_dir_through_a_folder_not_created_yet_spares_the_runs_files() {
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str, bytes: &[u8]| {
        let path = dir.path().join(name);
        fs::write(&path, bytes).unwrap();
        path
    };
    let pages = file("pages.png", b"");
    let list = file("pages.txt", b"pages.png\n");
    let generated = dir.path().join("generated/../");
    let message = refusal(
        &["--list", arg(&list), "--output-dir", arg(&generated)],
        &[&pages],
        Format::Text,
    );
    assert!(
        message.ends_with(&format!("which is the --list file {}", list.display())),
        "{message}"
    );
    let book = file("book.png", b"");
    let journal = file("book.txt", b"");
    let message = refusal(
        &["--records", arg(&journal), "--output-dir", arg(&generated)],
        &[&book],
        Format::Text,
    );
    assert!(message.contains("which is the --records file"), "{message}");
    assert!(!dir.path().join("generated").exists());
    // A new folder for the pages is fine.
    target(
        &["--output-dir", arg(&dir.path().join("new/text"))],
        &[&book],
        Format::Text,
    )
    .unwrap();
}

#[test]
fn the_output_dir_can_be_made_and_its_files_written() {
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("a.png");
    fs::write(&a, b"").unwrap();
    // The --records file, made first, would be where DIR is, or above it.
    let out = dir.path().join("out");
    for dir_arg in [out.clone(), out.join("sub")] {
        let message = refusal(
            &["--records", arg(&out), "--output-dir", arg(&dir_arg)],
            &[&a],
            Format::Json,
        );
        assert_eq!(
            message,
            format!(
                "--records {} is the --output-dir folder {} or a folder above it",
                out.display(),
                dir_arg.display()
            )
        );
    }
    assert!(!out.exists());
    // A file where DIR needs a folder.
    let blocker = dir.path().join("blocker");
    fs::write(&blocker, b"notes\n").unwrap();
    let message = refusal(&["--output-dir", arg(&blocker.join("out"))], &[&a], Format::Text);
    assert_eq!(
        message,
        format!(
            "--output-dir {}: {} is not a directory",
            blocker.join("out").display(),
            blocker.display()
        )
    );
    // A directory where a page's file goes.
    fs::create_dir_all(out.join("a.txt")).unwrap();
    let message = refusal(&["--output-dir", arg(&out)], &[&a], Format::Text);
    assert_eq!(
        message,
        format!(
            "--output-dir would write {}, which is a directory",
            out.join("a.txt").display()
        )
    );
    // The records file in DIR, and DIR beside it, are fine.
    let fresh = dir.path().join("fresh");
    target(
        &["--records", arg(&fresh.join("book.jsonl")), "--output-dir", arg(&fresh)],
        &[&a],
        Format::Json,
    )
    .unwrap();
}

#[test]
fn a_page_file_that_cannot_be_written_is_refused_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let a = dir.path().join("a.png");
    fs::write(&a, b"").unwrap();
    let out = dir.path().join("out");
    fs::create_dir(&out).unwrap();
    let locked = out.join("a.txt");
    fs::write(&locked, b"old\n").unwrap();
    let mut permissions = fs::metadata(&locked).unwrap().permissions();
    permissions.set_readonly(true);
    fs::set_permissions(&locked, permissions).unwrap();
    // (A superuser writes it all the same.)
    if fs::OpenOptions::new().write(true).open(&locked).is_ok() {
        return;
    }
    let message = refusal(&["--output-dir", arg(&out)], &[&a], Format::Text);
    assert!(
        message.starts_with(&format!("--output-dir would write {}: ", locked.display())),
        "{message}"
    );
    assert_eq!(fs::read(&locked).unwrap(), b"old\n");
}

/// Hard links that cannot be read (mode 0200) are still one file.
#[cfg(unix)]
#[test]
fn two_names_of_a_file_that_cannot_be_read_are_one_file() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let (a, b) = (dir.path().join("a.png"), dir.path().join("b.png"));
    for path in [&a, &b] {
        fs::write(path, b"").unwrap();
    }
    let out = dir.path().join("out");
    fs::create_dir(&out).unwrap();
    fs::write(out.join("a.txt"), b"").unwrap();
    fs::hard_link(out.join("a.txt"), out.join("b.txt")).unwrap();
    fs::set_permissions(out.join("a.txt"), fs::Permissions::from_mode(0o200)).unwrap();
    // (A superuser reads it all the same.)
    if fs::File::open(out.join("a.txt")).is_ok() {
        return;
    }
    let message = refusal(&["--output-dir", arg(&out)], &[&a, &b], Format::Text);
    assert!(message.contains("are one file"), "{message}");
    assert!(same_file(&out.join("a.txt"), &out.join("b.txt")));
}
