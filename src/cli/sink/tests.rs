//! File comparisons use actual file-system identities and stdout failures
//! keep a distinct closed-pipe marker.
use std::{fs, io};

use super::{StdoutClosed, file_id, same_file, stdout_error};

#[test]
fn regular_files_and_their_hard_links_have_one_identity() {
    let directory = tempfile::tempdir().unwrap();
    let page = directory.path().join("page.png");
    let alias = directory.path().join("alias.png");
    let other = directory.path().join("other.png");
    fs::write(&page, b"page").unwrap();
    fs::hard_link(&page, &alias).unwrap();
    fs::write(&other, b"page").unwrap();
    assert!(same_file(&page, &alias));
    assert!(same_file(&page, &directory.path().join("./page.png")));
    assert!(!same_file(&page, &other));
    assert!(file_id(&page).is_some());
    assert!(file_id(directory.path()).is_none());
    assert!(file_id(&directory.path().join("missing")).is_none());
    assert!(same_file(
        &directory.path().join("missing/report.json"),
        &directory.path().join("missing/deeper/../report.json")
    ));
    assert!(same_file(&page, &directory.path().join("missing/../page.png")));
}

#[cfg(unix)]
#[test]
fn symbolic_links_identify_the_file_the_os_opens() {
    use std::os::unix::fs::symlink;

    let directory = tempfile::tempdir().unwrap();
    fs::create_dir(directory.path().join("actual")).unwrap();
    let page = directory.path().join("actual/page.png");
    fs::write(&page, b"page").unwrap();
    symlink("actual", directory.path().join("folder-link")).unwrap();
    symlink("actual/page.png", directory.path().join("page-link")).unwrap();
    for alias in ["page-link", "folder-link/page.png"] {
        assert!(same_file(&page, &directory.path().join(alias)), "{alias}");
    }
    assert!(same_file(
        &directory.path().join("actual/new/report.json"),
        &directory.path().join("folder-link/new/deeper/../report.json")
    ));
}

#[cfg(unix)]
#[test]
fn identifying_an_unreadable_file_does_not_require_opening_it() {
    use std::os::unix::fs::PermissionsExt;

    let directory = tempfile::tempdir().unwrap();
    let page = directory.path().join("page.png");
    let alias = directory.path().join("alias.png");
    fs::write(&page, b"page").unwrap();
    fs::hard_link(&page, &alias).unwrap();
    fs::set_permissions(&page, fs::Permissions::from_mode(0o200)).unwrap();
    assert!(same_file(&page, &alias));
    assert!(file_id(&page).is_some());
    fs::set_permissions(&page, fs::Permissions::from_mode(0o600)).unwrap();
}

#[cfg(any(unix, windows))]
#[test]
fn a_stream_is_a_file_only_when_it_is_a_regular_file() {
    let mut file = tempfile::tempfile().unwrap();
    use std::io::{Read, Seek, Write};
    file.write_all(b"page").unwrap();
    file.rewind().unwrap();
    #[cfg(unix)]
    let identity = super::stream_file(&file);
    #[cfg(windows)]
    let identity = super::stream_file(same_file::Handle::from_file(file.try_clone().unwrap()));
    assert!(identity.is_some());
    #[cfg(unix)]
    assert!(super::stream_metadata(&file).unwrap().is_file());
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).unwrap();
    assert_eq!(bytes, b"page", "identity checks leave the stream unread");
    let (reader, writer) = io::pipe().unwrap();
    #[cfg(unix)]
    {
        assert!(super::stream_file(reader).is_none());
        assert!(super::stream_file(writer).is_none());
    }
    #[cfg(windows)]
    for handle in [
        std::os::windows::io::OwnedHandle::from(reader),
        std::os::windows::io::OwnedHandle::from(writer),
    ] {
        assert!(super::stream_file(same_file::Handle::from_file(fs::File::from(handle))).is_none());
    }
}

#[test]
fn a_closed_stdout_remains_distinguishable_through_error_context() {
    let closed = stdout_error(io::ErrorKind::BrokenPipe.into()).context("writing a result");
    assert!(StdoutClosed::caused(&closed));
    let failed = stdout_error(io::Error::other("device failed"));
    assert!(!StdoutClosed::caused(&failed));
    assert_eq!(format!("{failed:#}"), "stdout: device failed");
}
