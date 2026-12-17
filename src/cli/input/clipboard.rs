//! `-c/--clipboard`: the input of a run read from the system clipboard. The
//! one file copied there, if any, is the input; otherwise the image
//! copied there is [`CLIPBOARD_PAGE`], decoded like a piped image. The
//! clipboard itself sits behind [`Clipboard`], and the
//! Cargo feature `clipboard` decides inside [`system`] whether a real one
//! exists.
use std::{path::PathBuf, time::Instant};

use anyhow::{Result, bail, ensure};
use image::RgbaImage;

use super::{CLIPBOARD_PAGE, Input};
use crate::preprocess::SourceImage;

#[cfg(test)]
mod tests;

#[cfg(feature = "clipboard")]
mod system;

/// The system clipboard is out of reach in a build without the feature.
#[cfg(not(feature = "clipboard"))]
mod system {
    use anyhow::{Result, bail};

    use super::Clipboard;

    /// Always an error: there is no clipboard in this build.
    pub(super) fn open() -> Result<Box<dyn Clipboard>> {
        bail!("this build has no clipboard support; pipe the file in instead (`focr < page.png`)")
    }
}

/// What a run asks of the clipboard. Each answer is `None` when the
/// clipboard holds nothing of that kind, and an error when it could not be
/// read. An owner that is asked for a kind it does not offer may answer with
/// either, so [`collect_from`] goes on to the other kind after an error.
pub(super) trait Clipboard {
    /// The paths of the files copied to the clipboard.
    fn files(&mut self) -> Result<Option<Vec<PathBuf>>>;
    /// The image copied to the clipboard, as 8-bit RGBA pixels.
    fn image(&mut self) -> Result<Option<RgbaImage>>;
}

/// The inputs the system clipboard gives ([`collect_from`]).
pub(super) fn collect() -> Result<Input> {
    collect_from(system::open()?.as_mut())
}

/// The image `clipboard` gives: one copied file, decoded before model
/// loading, else the copied image named [`CLIPBOARD_PAGE`], whose
/// `decode_ms` is the time spent reading it. Copied files win, and more
/// than one is refused. In every other case (an empty list, none, or
/// an error) the image is tried, so an owner that fails the request for files
/// instead of declining it does not hide an image. When neither is found the
/// run fails, with the text of each error that was set aside.
fn collect_from(clipboard: &mut dyn Clipboard) -> Result<Input> {
    let mut failures = Vec::new();
    match clipboard.files() {
        Ok(Some(paths)) if !paths.is_empty() => {
            // A refusal must not append diagnostics to a copied image.
            super::super::streams::add_inputs(&paths)?;
            ensure!(
                paths.len() == 1,
                "the clipboard holds {} files; copy one PNG, JPEG or WebP image file",
                paths.len()
            );
            let path = &paths[0];
            return Input::file(path);
        }
        Ok(_) => {}
        Err(error) => failures.push(format!("{error:#}")),
    }
    let started = Instant::now();
    let image = match clipboard.image() {
        Ok(Some(image)) => image,
        Ok(None) => bail!("{}", nothing(&failures)),
        Err(error) => {
            failures.push(format!("{error:#}"));
            bail!("{}", nothing(&failures))
        }
    };
    ensure!(
        image.width() > 0 && image.height() > 0,
        "the image on the clipboard has no pixels"
    );
    let source = SourceImage::from_rgba8(image);
    Ok(Input {
        path: PathBuf::from(CLIPBOARD_PAGE),
        source,
        decode_ms: started.elapsed().as_secs_f64() * 1000.0,
    })
}

/// The error of a clipboard that gave neither files nor an image: it holds
/// none, plus (in parentheses) what went wrong in the steps that failed
/// rather than finding nothing, so that a failure such as a lost X server
/// can still be told from an empty clipboard.
fn nothing(failures: &[String]) -> String {
    let message = "the clipboard holds no image and no copied files";
    if failures.is_empty() {
        message.to_owned()
    } else {
        format!("{message} ({})", failures.join("; "))
    }
}
