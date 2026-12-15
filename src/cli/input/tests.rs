//! Unit tests for the inputs: what stdin holds, the inputs `-` and
//! `--list -` give, and the kind of a descriptor that stdin could be.
use super::*;
use crate::cli::args::{Action, ProductCommand, parse};

/// The `run` arguments of `focr run` followed by `arguments`.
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

/// A small white PNG.
fn png() -> Vec<u8> {
    let mut bytes = Vec::new();
    image::RgbImage::from_pixel(16, 8, image::Rgb([255; 3]))
        .write_to(&mut io::Cursor::new(&mut bytes), image::ImageFormat::Png)
        .unwrap();
    bytes
}

/// [`collect_with`] for `focr run` with `arguments`, stdin holding `stdin`.
fn collect(arguments: &[&str], stdin: &[u8]) -> Result<Inputs> {
    let stdin = stdin.to_vec();
    collect_with(&run_args(arguments), |_| Ok(stdin), CAP)
}

/// The message of the error [`collect`] gives.
fn refusal(arguments: &[&str], stdin: &[u8]) -> String {
    match collect(arguments, stdin) {
        Ok(_) => panic!("{arguments:?} was accepted"),
        Err(error) => format!("{error:#}"),
    }
}

/// `names` as paths.
fn paths(names: &[&str]) -> Vec<PathBuf> {
    names.iter().map(PathBuf::from).collect()
}

#[test]
fn stdin_holds_an_image_by_its_signature_and_a_list_otherwise() {
    let image = png();
    assert_eq!(classify(image.clone(), CAP).unwrap(), Piped::Image(image));
    let jpeg = b"\xff\xd8\xff\xe0\0\x10JFIF\0".to_vec();
    assert_eq!(classify(jpeg.clone(), CAP).unwrap(), Piped::Image(jpeg));
    // Lines that `image::guess_format` would take for a BMP or a PNM image
    // are file names.
    for text in ["BMW-2019.png\nP5-scan.jpg\n", "P5 page.png\r\nBM.png\n"] {
        let Piped::List(list) = classify(text.into(), CAP).unwrap() else {
            panic!("{text:?} is not a list");
        };
        assert_eq!(list, book::parse_list(text), "{text:?}");
        assert_eq!(list.len(), 2, "{text:?}");
    }
    let error = |bytes: &[u8], cap: u64| format!("{:#}", classify(bytes.to_vec(), cap).unwrap_err());
    // Nothing at all.
    assert_eq!(
        error(b"", CAP),
        "stdin is empty; pipe a PNG or JPEG image or a list of image paths"
    );
    // Neither an image nor text: what came is named.
    let message = error(b"GIF89a\x01\x00\x01\x00\x80\xff", CAP);
    assert!(
        message.contains("stdin holds a GIF image; only PNG and JPEG"),
        "{message}"
    );
    let message = error(b"\x00\xff\xfe\x01 data", CAP);
    assert!(
        message.contains("neither a PNG or JPEG image nor a UTF-8 list"),
        "{message}"
    );
    assert!(message.contains("bytes 00 ff fe 01 20 64 61 74"), "{message}");
    // More than the cap, however it starts.
    let message = error(&[b'a'; 11], 10);
    assert!(message.contains("stdin holds more than"), "{message}");
    let mut big_png = png();
    big_png.truncate(11);
    assert!(classify(big_png, 10).is_err());
    assert!(matches!(classify(vec![b'a'; 10], 10), Ok(Piped::List(_))));
}

#[test]
fn a_piped_image_is_decoded_now_and_is_the_only_input() {
    let inputs = collect(&["-"], &png()).unwrap();
    assert_eq!(inputs.paths, paths(&[STDIN_PAGE]));
    let page = inputs.page.unwrap();
    assert_eq!(page.origin, "stdin");
    assert!(page.decode_ms >= 0.0);
    // A broken image fails before the model loads.
    let message = refusal(&["-"], b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR");
    assert!(message.starts_with("decoding the image on stdin"), "{message}");
    // Not beside other inputs, and not as a list.
    let message = refusal(&["a.png", "-"], &png());
    assert!(
        message.contains("an image on stdin must be the only input"),
        "{message}"
    );
    let message = refusal(&["-", "--list", "pages.txt"], &png());
    assert!(
        message.contains("an image on stdin must be the only input"),
        "{message}"
    );
    let message = refusal(&["--list", "-"], &png());
    assert!(message.contains("--list - reads a list of image paths"), "{message}");
}

#[test]
fn a_piped_list_takes_the_place_of_its_dash() {
    let list = b"# chapter 1\nx.png\n\n  y.jpg  \n";
    assert_eq!(
        collect(&["a.png", "-", "b.png"], list).unwrap().paths,
        paths(&["a.png", "x.png", "y.jpg", "b.png"])
    );
    assert_eq!(
        collect(&["a.png", "--list", "-"], list).unwrap().paths,
        paths(&["a.png", "x.png", "y.jpg"])
    );
    assert!(collect(&["-"], list).unwrap().page.is_none());
    // A list on stdin with no paths gives no inputs.
    assert_eq!(
        refusal(&["-"], b"# nothing yet\n\n"),
        "no input images: stdin lists none"
    );
}

#[test]
fn stdin_is_read_once_and_only_for_a_dash() {
    let never = |_: u64| -> Result<Vec<u8>> { panic!("stdin was read") };
    for arguments in [&["-", "-"][..], &["-", "--list", "-"], &["a.png", "-", "b.png", "-"]] {
        let error = collect_with(&run_args(arguments), never, CAP).err().unwrap();
        assert_eq!(error.to_string(), "stdin can be read only once", "{arguments:?}");
    }
    let dir = tempfile::tempdir().unwrap();
    let list = dir.path().join("pages.txt");
    std::fs::write(&list, "c.png\n").unwrap();
    let inputs = collect_with(
        &run_args(&["a.png", "./-b.png", "--list", list.to_str().unwrap()]),
        never,
        CAP,
    )
    .unwrap();
    assert_eq!(inputs.paths, paths(&["a.png", "./-b.png", "c.png"]));
    // The reader is given the cap, and its error is the run's.
    let error = collect_with(
        &run_args(&["-"]),
        |cap| {
            assert_eq!(cap, CAP);
            bail!("stdin is a terminal")
        },
        CAP,
    )
    .err()
    .unwrap();
    assert_eq!(error.to_string(), "stdin is a terminal");
}

#[test]
fn how_stdin_is_named_is_a_usage_error_and_what_it_holds_is_not() {
    let usage = |arguments: &[&str], stdin: &[u8]| {
        let error = collect(arguments, stdin).err().unwrap();
        error.downcast_ref::<Usage>().is_some()
    };
    // Stdin named twice, an image there beside other inputs or as a list.
    for arguments in [
        &["-", "-"][..],
        &["-", "--list", "-"],
        &["a.png", "-"],
        &["--list", "-"],
    ] {
        assert!(usage(arguments, &png()), "{arguments:?}");
    }
    // Nothing there, a broken image, a list of no paths: the run fails.
    for stdin in [&b""[..], b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR", b"# nothing yet\n"] {
        assert!(!usage(&["-"], stdin), "{stdin:?}");
    }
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
