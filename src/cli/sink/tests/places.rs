//! Where an output will be once the run has made its folders: a path
//! through a folder not created yet, the `--output-dir` folder and the
//! files in it, and files that cannot be read.
use std::{fs, path::Path};

use super::{arg, refusal, target};
use crate::cli::{
    args::Format,
    sink::{Sink, place, same_file},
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
    // Win32 collapses a component before `..` in an ordinary path.
    // Unix requires the component to be a directory.
    let through = blocker.join("..").join("fresh-via-parent");
    let checked = target(&["--output-dir", arg(&through)], &[&a], Format::Text);
    assert!(!dir.path().join("fresh-via-parent").exists());
    assert_eq!(checked.is_ok(), fs::create_dir_all(through).is_ok());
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

/// Every question the display's checks ask of an `--output-dir` through a
/// folder not made yet (`missing/../pages`, which is `pages` once `missing`
/// is made) is asked of `pages`: whether a page file exists, is a directory
/// or cannot be written, whose file it is, and whether DIR can be made.
#[test]
fn an_output_dir_through_a_folder_not_created_yet_is_checked_where_it_lands() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let path = |name: &str| root.join(name);
    let through = root.join("missing/../pages");
    let (a, b) = (path("a/page.png"), path("b/page.png"));
    fs::create_dir_all(path("a")).unwrap();
    fs::create_dir_all(path("b")).unwrap();
    for page in [&a, &b] {
        fs::write(page, b"").unwrap();
    }
    fs::create_dir(path("pages")).unwrap();
    let shown = path("pages/page.json");
    fs::write(&shown, b"the page of a\n").unwrap();
    // The file of `a/page.png`, which has a record, is the file `b/page.png`
    // would replace.
    let recorded: crate::book::Pages = [a.to_string_lossy().into_owned()].into_iter().collect();
    let book = path("book.jsonl");
    let check = |dir: &Path| {
        let display = target(&["--output-dir", arg(dir)], &[&b], Format::Json).unwrap();
        display.check_recorded(std::slice::from_ref(&b), |_| true, &book, &recorded, Format::Json)
    };
    for dir in [path("pages"), through.clone()] {
        let error = check(&dir).unwrap_err();
        assert!(
            format!("{error:#}").contains(&format!("the file of {}, which has a record", a.display())),
            "{} was accepted: {error:#}",
            dir.display()
        );
    }
    assert_eq!(fs::read(&shown).unwrap(), b"the page of a\n");
    // Nothing to replace: the same inputs pass.
    fs::remove_file(&shown).unwrap();
    check(&through).unwrap();
    assert!(!path("missing").exists());
    // A directory where the page's file goes, and a file where DIR goes.
    fs::create_dir(&shown).unwrap();
    let message = refusal(&["--output-dir", arg(&through)], &[&b], Format::Json);
    assert_eq!(
        message,
        format!(
            "--output-dir would write {}, which is a directory",
            through.join("page.json").display()
        )
    );
    fs::remove_dir(&shown).unwrap();
    fs::remove_dir(path("pages")).unwrap();
    fs::write(path("pages"), b"notes\n").unwrap();
    let message = refusal(&["--output-dir", arg(&through)], &[&b], Format::Json);
    assert_eq!(
        message,
        format!("--output-dir {} is not a directory", through.display())
    );
    assert!(!path("missing").exists());
}

/// The page file of a failed page is removed where the pages go: the
/// display's file written through the same path.
#[test]
fn the_file_of_a_failed_page_is_removed_through_a_folder_made_for_it() {
    let dir = tempfile::tempdir().unwrap();
    let page = dir.path().join("b.png");
    fs::write(&page, b"").unwrap();
    fs::create_dir(dir.path().join("pages")).unwrap();
    let shown = dir.path().join("pages/b.json");
    fs::write(&shown, b"{}\n").unwrap();
    let through = dir.path().join("missing/../pages");
    let display = target(&["--output-dir", arg(&through)], &[&page], Format::Json).unwrap();
    let mut sink = Sink::new(display.open().unwrap(), Format::Json, None, None);
    sink.error(&page, 0, &anyhow::anyhow!("boom")).unwrap();
    assert!(!shown.exists());
    // Unix must create `missing` to traverse its `..`. Win32 can
    // resolve the two names away before creating anything.
    #[cfg(unix)]
    assert!(dir.path().join("missing").is_dir());
}

/// `-o FILE` names a file the write can create: a name that ends in a
/// separator is refused, and so is a file in a folder that does not exist;
/// a file named beside an existing one is not.
#[test]
fn an_output_file_that_cannot_exist_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let page = dir.path().join("page.png");
    fs::write(&page, b"").unwrap();
    let folder_like = format!("{}{}", dir.path().join("newfile").display(), std::path::MAIN_SEPARATOR);
    let message = refusal(&["-o", &folder_like], &[&page], Format::Text);
    assert!(
        message.contains("a name that ends in a separator can only be a folder"),
        "{message}"
    );
    assert!(target(&["-o", arg(&dir.path().join("newfile"))], &[&page], Format::Text).is_ok());
}

/// A link that `-o` names writes the file at its end: a link into a folder
/// that does not exist is refused before the run reads a page, a link to a
/// missing file in a folder that exists is not (the write creates it).
#[cfg(unix)]
#[test]
fn an_output_link_into_a_missing_folder_is_refused() {
    use std::os::unix::fs::symlink;

    let dir = tempfile::tempdir().unwrap();
    let page = dir.path().join("page.png");
    fs::write(&page, b"").unwrap();
    let dangling = dir.path().join("dangling.txt");
    symlink("nowhere/x", &dangling).unwrap();
    let message = refusal(&["-o", arg(&dangling)], &[&page], Format::Text);
    assert!(
        message.contains("nowhere") && message.contains("does not exist"),
        "{message}"
    );
    let later = dir.path().join("later.txt");
    symlink("created.txt", &later).unwrap();
    assert!(target(&["-o", arg(&later)], &[&page], Format::Text).is_ok());
    assert!(!dir.path().join("created.txt").exists());
}

/// An `--output-dir` that is, or lies under, a link to nothing is refused
/// before the run reads a page: `create_dir_all` makes no folder through
/// such a link, whether the folder of its target exists or not. A link to
/// an existing folder, and a path through a folder not made yet, are not.
#[cfg(unix)]
#[test]
fn an_output_dir_through_a_link_to_nothing_is_refused() {
    use std::os::unix::fs::symlink;

    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| dir.path().join(name);
    let page = path("page.png");
    fs::write(&page, b"").unwrap();
    fs::create_dir(path("real")).unwrap();
    symlink("nowhere/x", path("dangling")).unwrap();
    symlink("real/missing", path("inside")).unwrap();
    symlink("real", path("to-real")).unwrap();
    fs::write(path("blocker"), b"notes").unwrap();
    symlink("blocker/../real", path("blocked")).unwrap();
    symlink("missing/../real", path("unreachable")).unwrap();
    let out_dir = |dir: &Path| target(&["--output-dir", arg(dir)], &[&page], Format::Text);
    for link in ["blocked", "unreachable"] {
        assert!(fs::create_dir_all(path(link)).is_err());
        assert!(out_dir(&path(link)).is_err());
        assert!(out_dir(&path("new/..").join(link).join("sub")).is_err());
    }
    for (link, under) in [
        (path("dangling"), path("dangling/sub")),
        (path("inside"), path("inside")),
    ] {
        // What the refusal stands for: the folder cannot be made there,
        // and nothing is made trying.
        assert!(fs::create_dir_all(&under).is_err());
        assert!(fs::create_dir_all(&link).is_err());
        for dir in [&link, &under] {
            let message = match out_dir(dir) {
                Ok(_) => panic!("{} was accepted", dir.display()),
                Err(error) => format!("{error:#}"),
            };
            assert!(
                message.contains(&format!("{} is a link to", link.display()))
                    && message.contains("no folder is made through a link"),
                "{message}"
            );
        }
    }
    assert!(out_dir(&path("to-real")).is_ok());
    assert!(out_dir(&path("missing/../pages")).is_ok());
    assert!(!path("missing").exists() && !path("pages").exists());
    assert!(!path("real/missing").exists() && !path("nowhere").exists());

    // A directory that cannot be searched cannot be crossed to reach
    // its `..`, even if a missing folder hides the error at first.
    use std::os::unix::fs::PermissionsExt;
    fs::create_dir(path("closed")).unwrap();
    symlink("missing/../closed/../real", path("via-closed")).unwrap();
    fs::set_permissions(path("closed"), fs::Permissions::from_mode(0o600)).unwrap();
    if let Err(error) = fs::metadata(path("closed/.")) {
        for sub in ["closed/../real", "via-closed"] {
            let dir = path("missing/..").join(sub);
            let message = refusal(&["--output-dir", arg(&dir)], &[&page], Format::Text);
            assert!(message.contains(&error.to_string()), "{message}");
        }
    }
    fs::set_permissions(path("closed"), fs::Permissions::from_mode(0o700)).unwrap();

    // The same link becomes reachable when an earlier component makes
    // the directory it crosses. The check itself must not create it.
    let through = path("missing/../unreachable/sub");
    out_dir(&through).unwrap();
    assert!(!path("missing").exists() && !path("real/sub").exists());
    fs::create_dir_all(through).unwrap();
    assert!(path("real/sub").is_dir());
}
