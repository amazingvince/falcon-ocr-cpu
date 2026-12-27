//! The system clipboard, through `arboard` (the Cargo feature `clipboard`).
//! Windows and macOS have their own; elsewhere on Unix the build reads it
//! over X11, so a Wayland session needs XWayland.
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use image::RgbaImage;

use super::Clipboard;

/// The clipboard of the desktop session.
struct System(arboard::Clipboard);

/// Open the clipboard of the desktop session. Where it is read over X11 and
/// no X11 display is set, this fails before `arboard` is called, which would
/// only report a connection that timed out.
pub(super) fn open() -> Result<Box<dyn Clipboard>> {
    if cfg!(all(unix, not(target_os = "macos"))) {
        let set = |name: &str| std::env::var_os(name).is_some_and(|value| !value.is_empty());
        if let Some(problem) = session_problem(set("DISPLAY"), set("WAYLAND_DISPLAY")) {
            bail!("{problem}; pipe the file in instead (`focr < page.png`)");
        }
    }
    let clipboard = arboard::Clipboard::new().context("opening the clipboard")?;
    Ok(Box::new(System(clipboard)))
}

/// Why no X11 clipboard can be reached when `DISPLAY` and `WAYLAND_DISPLAY`
/// are set (`display`, `wayland`) or not, if none can. `arboard` is built
/// without its Wayland support, so a Wayland session offers the clipboard
/// only through XWayland, which is what sets `DISPLAY` there.
fn session_problem(display: bool, wayland: bool) -> Option<&'static str> {
    match (display, wayland) {
        (true, _) => None,
        (false, true) => {
            Some("the clipboard is read over X11, and this Wayland session has no XWayland (DISPLAY is not set)")
        }
        (false, false) => Some(
            "there is no graphical session to read the clipboard from (neither DISPLAY nor WAYLAND_DISPLAY is set)",
        ),
    }
}

impl Clipboard for System {
    /// Over X11 arboard asks the owner for `text/uri-list` alone. An owner
    /// that declines (no property, or another target) is
    /// `ContentNotAvailable`, but one that answers with a property of another
    /// type is an `Unknown` error ("incorrect type received from
    /// clipboard"), which the caller treats like none when an image follows.
    fn files(&mut self) -> Result<Option<Vec<PathBuf>>> {
        match self.0.get().file_list() {
            Ok(files) => Ok(Some(files)),
            Err(arboard::Error::ContentNotAvailable) => Ok(None),
            Err(error) => Err(error).context("reading the copied files from the clipboard"),
        }
    }

    fn image(&mut self) -> Result<Option<RgbaImage>> {
        let image = match self.0.get_image() {
            Ok(image) => image,
            Err(arboard::Error::ContentNotAvailable) => return Ok(None),
            Err(error) => return Err(error).context("reading the image from the clipboard"),
        };
        let width = u32::try_from(image.width).context("the clipboard image is too wide")?;
        let height = u32::try_from(image.height).context("the clipboard image is too tall")?;
        match RgbaImage::from_raw(width, height, image.bytes.into_owned()) {
            Some(image) => Ok(Some(image)),
            None => bail!("the clipboard image holds fewer pixels than its {width} x {height} size"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_x11_display_reaches_the_clipboard() {
        assert_eq!(session_problem(true, false), None);
        assert_eq!(session_problem(true, true), None);
        let wayland = session_problem(false, true).unwrap();
        assert!(wayland.contains("no XWayland"), "{wayland}");
        let none = session_problem(false, false).unwrap();
        assert!(none.contains("no graphical session"), "{none}");
    }
}
