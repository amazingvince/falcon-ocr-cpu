//! One decoded file or piped image, and the kind of a descriptor stdin
//! could be.
use super::*;
use crate::cli::args::{Action, ProductCommand, parse};

/// The recognition arguments of `focr run` followed by `arguments`.
fn run_args(arguments: &[&str]) -> RunArgs {
    match parse(["focr", "run"].into_iter().chain(arguments.iter().copied())) {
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

/// A small white image encoded in the requested format.
fn white_image(format: image::ImageFormat) -> Vec<u8> {
    let mut bytes = Vec::new();
    image::RgbaImage::from_pixel(16, 8, image::Rgba([255; 4]))
        .write_to(&mut io::Cursor::new(&mut bytes), format)
        .unwrap();
    bytes
}

/// The piped input of `focr -`.
fn piped(bytes: &[u8], cap: u64) -> Result<Input> {
    let bytes = bytes.to_vec();
    collect_with(&run_args(&["-"]), |_| Ok(bytes), cap)
}

/// The error of piped `bytes`.
fn refusal(bytes: &[u8], cap: u64) -> String {
    format!("{:#}", piped(bytes, cap).err().unwrap())
}

#[test]
fn stdin_holds_one_image_decoded_before_model_loading() {
    use image::ImageFormat::{Bmp, Gif, Ico, Png, Pnm, Tiff, WebP};
    let check = |bytes: &[u8], dimensions| {
        let input = piped(bytes, CAP).unwrap();
        assert_eq!(input.path, Path::new(STDIN_PAGE));
        assert_eq!(input.source.dimensions(), dimensions);
        assert!(input.decode_ms >= 0.0);
    };
    check(
        include_bytes!("../../../tests/fixtures/images/rgb-q75-s0.jpg"),
        (33, 49),
    );
    for format in [Png, WebP, Tiff, Bmp, Gif, Ico, Pnm] {
        let bytes = white_image(format);
        check(&bytes, (16, 8));
        let error = refusal(&bytes[..16], CAP);
        assert!(error.starts_with("decoding the image on stdin"), "{format:?}: {error}");
    }
}

#[test]
fn stdin_refuses_empty_data_path_lists_and_images_over_the_cap() {
    assert_eq!(
        refusal(b"", CAP),
        "stdin is empty; pipe an image into it (`focr < page.png`)"
    );
    let error = refusal(b"a.png\nb.jpg\n", CAP);
    assert!(error.starts_with("decoding the image on stdin"), "{error}");
    let png = white_image(image::ImageFormat::Png);
    assert!(refusal(&png, png.len() as u64 - 1).contains("stdin holds more than"));
    assert!(piped(&png, png.len() as u64).is_ok());
}

#[test]
fn a_file_is_decoded_without_reading_stdin() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("page.png");
    // The signature decides the format even if the extension says otherwise.
    std::fs::write(&path, white_image(image::ImageFormat::WebP)).unwrap();
    let run = run_args(&[path.to_str().unwrap()]);
    let input = collect_with(&run, |_| panic!("stdin was read"), CAP).unwrap();
    assert_eq!(input.path, path);
    assert_eq!(input.source.dimensions(), (16, 8));
    assert!(input.decode_ms >= 0.0);
    std::fs::write(&path, b"not an image").unwrap();
    assert!(collect_with(&run, |_| panic!("stdin was read"), CAP).is_err());
    std::fs::remove_file(&path).unwrap();
    let error = collect_with(&run, |_| panic!("stdin was read"), CAP).err().unwrap();
    assert!(format!("{error:#}").contains("reading image"));
}

#[test]
fn stdin_reader_receives_the_cap_and_its_error_is_returned() {
    let error = collect_with(
        &run_args(&["-"]),
        |cap| {
            assert_eq!(cap, CAP);
            anyhow::bail!("the pipe failed")
        },
        CAP,
    )
    .err()
    .unwrap();
    assert_eq!(error.to_string(), "the pipe failed");
}

/// A regular file, a pipe and a socket hold data; `/dev/null` does not.
#[cfg(unix)]
#[test]
fn stdin_kinds_follow_the_file_type() {
    let file = tempfile::tempfile().unwrap();
    assert_eq!(kind_of(&file), StdinKind::Data);
    let (reader, _writer) = io::pipe().unwrap();
    assert_eq!(kind_of(&reader), StdinKind::Data);
    let (socket, _peer) = std::os::unix::net::UnixStream::pair().unwrap();
    assert_eq!(kind_of(&socket), StdinKind::Data);
    let null = std::fs::File::open("/dev/null").unwrap();
    assert_eq!(kind_of(&null), StdinKind::Nothing);
}

/// The Windows handle helper distinguishes disk files and pipes from NUL.
#[cfg(windows)]
#[test]
fn stdin_kinds_follow_the_windows_handle_type() {
    let file = tempfile::tempfile().unwrap();
    assert_eq!(kind_of(&file), StdinKind::Data);
    let (reader, _) = io::pipe().unwrap();
    let handle = std::os::windows::io::OwnedHandle::from(reader);
    assert_eq!(kind_of(&std::fs::File::from(handle)), StdinKind::Data);
    let null = std::fs::File::open("NUL").unwrap();
    assert_eq!(kind_of(&null), StdinKind::Nothing);
}
