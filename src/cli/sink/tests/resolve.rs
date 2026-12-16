//! Where a path lands once the run has made the folders it lacks
//! ([`resolved`]), and the display checks that rest on it, for paths that
//! pass through a link behind a folder that does not exist yet. Links are
//! made without a privilege on Unix only.
#![cfg(unix)]

use std::{
    fs,
    os::unix::fs::symlink,
    path::{Path, PathBuf},
};

use super::{arg, refusal, target};
use crate::cli::{
    args::Format,
    sink::{resolved, same_file},
};

/// A folder with `actual/deep` in it, `out` a link to `actual/deep`, and
/// the list `actual/pages.txt` of the page `page.png`; the folder's own
/// canonical path.
struct Layout {
    /// Holds everything.
    _dir: tempfile::TempDir,
    /// The folder, canonical.
    root: PathBuf,
}

impl Layout {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let root = fs::canonicalize(dir.path()).unwrap();
        fs::create_dir_all(root.join("actual/deep")).unwrap();
        symlink("actual/deep", root.join("out")).unwrap();
        fs::write(root.join("actual/pages.txt"), b"page.png\n").unwrap();
        fs::write(root.join("page.png"), b"").unwrap();
        Self { _dir: dir, root }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }
}

#[test]
fn a_dot_dot_after_a_link_goes_up_from_where_the_link_leads() {
    let layout = Layout::new();
    // `out/..` is `actual`, not the folder `out` is in.
    assert_eq!(resolved(&layout.path("out/..")), layout.path("actual"));
    assert_eq!(
        resolved(&layout.path("out/../pages.txt")),
        layout.path("actual/pages.txt")
    );
    // A folder not made yet before the link is the folder it is made in,
    // so the link is followed from where it lies: the reviewer's path.
    assert_eq!(resolved(&layout.path("scratch/../out/..")), layout.path("actual"));
    assert_eq!(
        resolved(&layout.path("scratch/../out/../pages.txt")),
        layout.path("actual/pages.txt")
    );
    assert!(!layout.path("scratch").exists());
    // Several folders not made yet, and the names after the last `..`.
    assert_eq!(
        resolved(&layout.path("a/b/../../out/../new/x.json")),
        layout.path("actual/new/x.json")
    );
    // A `..` in a path that does not pass through a link is lexical.
    assert_eq!(
        resolved(&layout.path("generated/../pages.txt")),
        layout.path("pages.txt")
    );
    assert_eq!(resolved(&layout.path("generated/./sub/..")), layout.path("generated"));
    // Where nothing exists, as it is.
    assert_eq!(resolved(&layout.path("x/y/z")), layout.path("x/y/z"));
}

#[test]
fn a_link_that_leads_nowhere_is_the_file_writing_it_creates() {
    let layout = Layout::new();
    // A link to a file that does not exist yet, relative and absolute, and
    // one that goes through a folder that does not exist yet.
    symlink("later.txt", layout.path("actual/dangling")).unwrap();
    assert_eq!(
        resolved(&layout.path("actual/dangling")),
        layout.path("actual/later.txt")
    );
    symlink(layout.path("actual/far.txt"), layout.path("far")).unwrap();
    assert_eq!(resolved(&layout.path("far")), layout.path("actual/far.txt"));
    symlink("made/../over.txt", layout.path("actual/winding")).unwrap();
    assert_eq!(resolved(&layout.path("actual/winding")), layout.path("actual/over.txt"));
    // After a link to a folder not made yet, a name is below it.
    symlink("future", layout.path("actual/ahead")).unwrap();
    assert_eq!(
        resolved(&layout.path("actual/ahead/page.json")),
        layout.path("actual/future/page.json")
    );
    // A loop of links ends, at the link it ran out on.
    symlink("loop-b", layout.path("loop-a")).unwrap();
    symlink("loop-a", layout.path("loop-b")).unwrap();
    assert!(resolved(&layout.path("loop-a")).starts_with(&layout.root));
}

#[test]
fn two_paths_through_links_and_missing_folders_are_one_file() {
    let layout = Layout::new();
    let list = layout.path("actual/pages.txt");
    assert!(same_file(&layout.path("scratch/../out/../pages.txt"), &list));
    assert!(same_file(&layout.path("out/../pages.txt"), &list));
    assert!(!same_file(&layout.path("scratch/../out/pages.txt"), &list));
    // Files not created yet compare by where they will be.
    assert!(same_file(
        &layout.path("scratch/../out/../new.json"),
        &layout.path("actual/./new.json")
    ));
    // The cases already right stay right.
    assert!(same_file(&layout.path("generated/../actual/pages.txt"), &list));
}

#[test]
fn an_output_dir_behind_a_missing_folder_and_a_link_spares_the_list() {
    let layout = Layout::new();
    let list = layout.path("actual/pages.txt");
    // The page `pages.png` is shown in `pages.txt` of the folder.
    let page = layout.path("pages.png");
    fs::write(&page, b"").unwrap();
    // `--output-dir out/..` was refused, and so is the same folder reached
    // through a folder not made yet.
    for dir in ["out/..", "scratch/../out/.."] {
        let dir = layout.path(dir);
        let message = refusal(
            &["--list", arg(&list), "--output-dir", arg(&dir)],
            &[&page],
            Format::Text,
        );
        assert_eq!(
            message,
            format!(
                "--output-dir would write {}, which is the --list file {}",
                dir.join("pages.txt").display(),
                list.display()
            )
        );
    }
    assert_eq!(fs::read(&list).unwrap(), b"page.png\n");
    assert!(!layout.path("scratch").exists());
    // A folder that leads elsewhere is fine.
    let elsewhere = layout.path("scratch/../out/../fresh");
    target(&["--output-dir", arg(&elsewhere)], &[&page], Format::Text).unwrap();
}

#[test]
fn a_page_file_that_is_the_records_file_through_such_a_path_is_refused() {
    let layout = Layout::new();
    let page = layout.path("page.png");
    let dir = layout.path("scratch/../out/..");
    // The records file is not made yet: `actual/page.json` is both.
    let records = layout.path("actual/page.json");
    let message = refusal(
        &["--records", arg(&records), "--output-dir", arg(&dir)],
        &[&page],
        Format::Json,
    );
    assert!(message.contains("which is the --records file"), "{message}");
    assert!(
        message.contains(&format!("--output-dir would write {}", dir.join("page.json").display())),
        "{message}"
    );
    // And when it exists: the same file under another name.
    fs::write(&records, b"{\"path\":\"earlier.png\",\"page\":0,\"text\":\"t\"}\n").unwrap();
    let message = refusal(
        &["--records", arg(&records), "--output-dir", arg(&dir)],
        &[&page],
        Format::Json,
    );
    assert!(message.contains("which is the --records file"), "{message}");
    assert_eq!(
        fs::read_to_string(&records).unwrap(),
        "{\"path\":\"earlier.png\",\"page\":0,\"text\":\"t\"}\n"
    );
    assert!(!layout.path("scratch").exists());
}

#[test]
fn the_final_target_may_be_an_existing_file_or_a_link_to_one() {
    let layout = Layout::new();
    let page = layout.path("page.png");
    let list = layout.path("actual/pages.txt");
    // `-o` through a link and `..` to the list itself, which exists.
    let through = layout.path("out/../pages.txt");
    let message = refusal(&["--list", arg(&list), "-o", arg(&through)], &[&page], Format::Text);
    assert!(message.contains("is the --list file"), "{message}");
    // A link in the linked folder that leads back to the list.
    symlink("../pages.txt", layout.path("actual/deep/alias.txt")).unwrap();
    let alias = layout.path("out/alias.txt");
    let message = refusal(&["--list", arg(&list), "-o", arg(&alias)], &[&page], Format::Text);
    assert!(message.contains("is the --list file"), "{message}");
    // A link to a list that is not made yet is that list.
    symlink("../later.txt", layout.path("actual/deep/ahead.txt")).unwrap();
    let ahead = layout.path("out/ahead.txt");
    let later = layout.path("actual/later.txt");
    let message = refusal(&["--list", arg(&later), "-o", arg(&ahead)], &[&page], Format::Text);
    assert!(message.contains("is the --list file"), "{message}");
    assert_eq!(fs::read(&list).unwrap(), b"page.png\n");
    // Another file there is fine, and `-o` still wants its folder to exist.
    let other: &Path = &layout.path("out/other.txt");
    target(&["--list", arg(&list), "-o", arg(other)], &[&page], Format::Text).unwrap();
    let missing = layout.path("scratch/../out/other.txt");
    let message = refusal(&["-o", arg(&missing)], &[&page], Format::Text);
    assert!(message.contains("does not exist"), "{message}");
}
