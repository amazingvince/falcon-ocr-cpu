//! The file name limit of the file system the tests write in.

/// The longest file name the file system holding `dir` takes.
pub fn name_max(dir: &std::path::Path) -> usize {
    let path = std::ffi::CString::new(dir.as_os_str().as_encoded_bytes()).unwrap();
    // SAFETY: `path` is a NUL-terminated string that outlives the call.
    let max = unsafe { libc::pathconf(path.as_ptr(), libc::_PC_NAME_MAX) };
    assert!(max > 0, "pathconf(_PC_NAME_MAX) of {}", dir.display());
    max as usize
}
