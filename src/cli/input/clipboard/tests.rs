//! Unit tests for `--clipboard`: what a clipboard gives, files first, read
//! through a stand-in for the system one, and what the flag conflicts with.
use clap::error::ErrorKind;

use super::*;
use crate::cli::{
    args::{Action, ProductCommand, parse_with},
    input::StdinKind,
    run_args::RunArgs,
};

/// What a [`Fake`] clipboard answers to one kind of request.
enum Reply<T> {
    /// Nothing of that kind.
    Absent,
    /// This.
    Holds(T),
    /// The clipboard cannot be read: an error with this message.
    Fails(&'static str),
}

impl<T> Reply<T> {
    /// The answer to the request, which is made only once.
    fn answer(&mut self) -> Result<Option<T>> {
        match std::mem::replace(self, Reply::Absent) {
            Reply::Absent => Ok(None),
            Reply::Holds(value) => Ok(Some(value)),
            Reply::Fails(message) => bail!(message),
        }
    }
}

/// A clipboard that holds what it was given, and notes what was asked.
struct Fake {
    files: Reply<Vec<PathBuf>>,
    image: Reply<RgbaImage>,
    asked: Vec<&'static str>,
}

impl Fake {
    fn new(files: Reply<Vec<PathBuf>>, image: Reply<RgbaImage>) -> Self {
        Self {
            files,
            image,
            asked: Vec::new(),
        }
    }
}

impl Clipboard for Fake {
    fn files(&mut self) -> Result<Option<Vec<PathBuf>>> {
        self.asked.push("files");
        self.files.answer()
    }

    fn image(&mut self) -> Result<Option<RgbaImage>> {
        self.asked.push("image");
        self.image.answer()
    }
}

/// A small white image.
fn picture() -> RgbaImage {
    RgbaImage::from_pixel(16, 8, image::Rgba([255; 4]))
}

/// `names` as paths.
fn paths(names: &[&str]) -> Vec<PathBuf> {
    names.iter().map(PathBuf::from).collect()
}

/// The message of the error `clipboard` gives.
fn refusal(clipboard: &mut Fake) -> String {
    match collect_from(clipboard) {
        Ok(_) => panic!("the clipboard was accepted"),
        Err(error) => format!("{error:#}"),
    }
}

#[test]
fn one_copied_file_comes_first_and_is_decoded() {
    let dir = tempfile::tempdir().unwrap();
    for name in [
        "page.png",
        "page.webp",
        "page.tiff",
        "page.bmp",
        "page.gif",
        "page.ico",
        "page.pam",
    ] {
        let path = dir.path().join(name);
        picture().save(&path).unwrap();
        let mut clipboard = Fake::new(Reply::Holds(vec![path.clone()]), Reply::Holds(picture()));
        let input = collect_from(&mut clipboard).unwrap();
        assert_eq!(input.path, path);
        assert_eq!(input.source.dimensions(), (16, 8));
        assert!(input.decode_ms >= 0.0);
        // The image is never even asked for.
        assert_eq!(clipboard.asked, ["files"]);
    }
}

#[test]
fn several_copied_files_are_refused_without_trying_the_image() {
    let mut clipboard = Fake::new(
        Reply::Holds(paths(&["/pages/a.png", "/pages/b.jpg"])),
        Reply::Holds(picture()),
    );
    assert_eq!(
        refusal(&mut clipboard),
        "the clipboard holds 2 files; copy one image file"
    );
    assert_eq!(clipboard.asked, ["files"]);
}

#[test]
fn a_broken_copied_file_is_refused_before_model_loading() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("page.png");
    std::fs::write(&path, b"not an image").unwrap();
    let mut clipboard = Fake::new(Reply::Holds(vec![path]), Reply::Holds(picture()));
    assert!(!refusal(&mut clipboard).is_empty());
    assert_eq!(clipboard.asked, ["files"]);
}

/// The page `clipboard` gives, which must be the 16 x 8 [`picture`] named
/// `<clipboard>`, after asking for the files and then the image.
fn assert_picture_page(clipboard: &mut Fake) {
    let input = collect_from(clipboard).unwrap();
    assert_eq!(input.path, PathBuf::from(CLIPBOARD_PAGE));
    assert_eq!(input.source.dimensions(), (16, 8));
    assert!(input.decode_ms >= 0.0);
    assert_eq!(clipboard.asked, ["files", "image"]);
}

#[test]
fn an_image_is_the_page_named_clipboard() {
    assert_picture_page(&mut Fake::new(Reply::Absent, Reply::Holds(picture())));
}

#[test]
fn an_empty_file_list_falls_through_to_the_image() {
    assert_picture_page(&mut Fake::new(Reply::Holds(Vec::new()), Reply::Holds(picture())));
}

/// What an X11 owner that offers only an image does when asked for files.
#[test]
fn an_error_asking_for_files_still_finds_the_image() {
    assert_picture_page(&mut Fake::new(
        Reply::Fails("incorrect type received from clipboard"),
        Reply::Holds(picture()),
    ));
}

#[test]
fn an_empty_clipboard_is_refused() {
    let mut clipboard = Fake::new(Reply::Absent, Reply::Absent);
    assert_eq!(
        refusal(&mut clipboard),
        "the clipboard holds no image and no copied files"
    );
    assert_eq!(clipboard.asked, ["files", "image"]);
    // An image without pixels is as good as none.
    let mut clipboard = Fake::new(Reply::Absent, Reply::Holds(RgbaImage::new(0, 0)));
    assert_eq!(refusal(&mut clipboard), "the image on the clipboard has no pixels");
}

/// An error is set aside, not lost: when nothing else is found it is in the
/// message, so a failing clipboard is told from an empty one.
#[test]
fn errors_are_kept_in_the_message_when_nothing_is_found() {
    let nothing = "the clipboard holds no image and no copied files";
    // Files failed, no image.
    let mut clipboard = Fake::new(Reply::Fails("incorrect type received from clipboard"), Reply::Absent);
    assert_eq!(
        refusal(&mut clipboard),
        format!("{nothing} (incorrect type received from clipboard)")
    );
    assert_eq!(clipboard.asked, ["files", "image"]);
    // No files, the image failed.
    let mut clipboard = Fake::new(Reply::Absent, Reply::Fails("image is unreadable"));
    assert_eq!(refusal(&mut clipboard), format!("{nothing} (image is unreadable)"));
    // Both failed: both are named, files first.
    let mut clipboard = Fake::new(
        Reply::Fails("X server connection lost"),
        Reply::Fails("X server connection lost again"),
    );
    assert_eq!(
        refusal(&mut clipboard),
        format!("{nothing} (X server connection lost; X server connection lost again)")
    );
    assert_eq!(clipboard.asked, ["files", "image"]);
    // An empty file list is not a failure, and an error under the image is
    // not hidden by one.
    let mut clipboard = Fake::new(Reply::Holds(Vec::new()), Reply::Fails("image is unreadable"));
    assert_eq!(refusal(&mut clipboard), format!("{nothing} (image is unreadable)"));
}

/// Copied files are not given up for an image that fails.
#[test]
fn copied_files_win_over_an_image_that_would_fail() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("page.png");
    picture().save(&path).unwrap();
    let mut clipboard = Fake::new(Reply::Holds(vec![path.clone()]), Reply::Fails("image is unreadable"));
    assert_eq!(collect_from(&mut clipboard).unwrap().path, path);
    assert_eq!(clipboard.asked, ["files"]);
}

/// What stdin is, asked about by a parse that must not read it.
fn never_asked() -> StdinKind {
    panic!("stdin was asked about")
}

/// The `run` arguments of `focr` followed by `arguments`, with stdin
/// never asked about.
fn run_args(arguments: &[&str]) -> RunArgs {
    match parse_with(std::iter::once("focr").chain(arguments.iter().copied()), never_asked) {
        Ok((
            _,
            Action::Product {
                command: ProductCommand::Run(run),
                ..
            },
        )) => run,
        Ok(_) => panic!("{arguments:?} is not recognition"),
        Err(error) => panic!("{arguments:?}: {error}"),
    }
}

#[test]
fn the_clipboard_is_the_only_input_and_stdin_is_not_read() {
    // Neither piped data nor a terminal is asked about (`run_args` panics
    // if it is), and no `-` is put in the images' place.
    for arguments in [&["--clipboard"][..], &["-c"], &["run", "-c"], &["--json", "-c"]] {
        let run = run_args(arguments);
        assert!(run.clipboard, "{arguments:?}");
        assert!(run.image.is_none(), "{arguments:?}");
    }
    assert!(!run_args(&["page.png"]).clipboard);
    // Nor beside images or a list, with or without the subcommand.
    for arguments in [
        &["--clipboard", "page.png"][..],
        &["page.png", "-c"],
        &["-c", "-"],
        &["run", "-c", "page.png"],
    ] {
        let error = match parse_with(std::iter::once("focr").chain(arguments.iter().copied()), never_asked) {
            Ok(_) => panic!("{arguments:?} parsed"),
            Err(error) => error,
        };
        assert_eq!(error.kind(), ErrorKind::ArgumentConflict, "{arguments:?}");
        assert!(error.to_string().contains("--clipboard"), "{arguments:?}: {error}");
    }
}

#[test]
fn the_clipboard_is_a_recognition_option() {
    // Before a subcommand it is the mixing error, as every `run` flag is.
    let Err(error) = parse_with(["focr", "-c", "doctor"], never_asked) else {
        panic!("`focr -c doctor` parsed");
    };
    assert_eq!(error.kind(), ErrorKind::ArgumentConflict);
    assert!(error.to_string().contains("--clipboard"), "{error}");
}

/// Without the feature, `--clipboard` parses and fails when the run reads it.
#[cfg(not(feature = "clipboard"))]
#[test]
fn a_build_without_the_feature_says_so() {
    let Err(error) = system::open() else {
        panic!("a clipboard opened in a build without the feature");
    };
    assert_eq!(
        error.to_string(),
        "this build has no clipboard support; pipe the file in instead (`focr < page.png`)"
    );
}
