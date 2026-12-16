//! Unit tests for the sink: each display, the form-feed rule, failed pages
//! under `--keep-going`, `--output-dir` names and the display checks made
//! before the model loads (with paths through folders not made yet in
//! `places.rs`, and the standard streams in `streams.rs`), the records file
//! beside a display, a display that fails, and the closed-pipe error.
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
};

use super::*;
use crate::{
    book::{open_output, scan_output, test_result as result},
    cli::args::{Action, ProductCommand, parse},
    diag,
};

/// Outputs the file system refuses a name for.
mod names;
/// How an `--output-dir` page file is replaced.
mod page_file;
/// Where an output will be once the run has made its folders.
mod places;
/// Paths through links behind folders not made yet.
mod resolve;
/// The standard streams as files.
mod streams;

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

/// [`Target::new`] for `focr run` with `arguments` and the images `inputs`,
/// its standard streams none of them a file.
fn target(arguments: &[&str], inputs: &[&Path], format: Format) -> Result<Target> {
    target_with(arguments, inputs, format, Streams::default())
}

/// [`target`] with the standard streams `streams`.
fn target_with(arguments: &[&str], inputs: &[&Path], format: Format, streams: Streams) -> Result<Target> {
    let mut command_line = arguments.to_vec();
    command_line.extend(inputs.iter().map(|input| arg(input)));
    let inputs: Vec<PathBuf> = inputs.iter().map(|input| input.to_path_buf()).collect();
    Target::new(&run_args(&command_line), &inputs, None, format, streams)
}

/// The message of the error `target` gives for these arguments.
fn refusal(arguments: &[&str], inputs: &[&Path], format: Format) -> String {
    match target(arguments, inputs, format) {
        Ok(_) => panic!("{arguments:?} was accepted"),
        Err(error) => format!("{error:#}"),
    }
}

/// `path` as a command-line argument.
fn arg(path: &Path) -> &str {
    path.to_str().unwrap()
}

/// An in-memory stream display, as stdout on a pipe (`form_feeds`) or a
/// terminal.
fn stream(form_feeds: bool) -> Out<Vec<u8>> {
    Out::Write {
        w: Vec::new(),
        file: None,
        form_feeds,
    }
}

/// What the stream display of `sink` received.
fn shown(sink: Sink<Vec<u8>>) -> String {
    match sink.out {
        Out::Write { w, .. } => String::from_utf8(w).unwrap(),
        Out::Dir(_) | Out::Streamed(_) => panic!("not a stream"),
    }
}

/// A stream whose reader went away.
struct Closed;

impl Write for Closed {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::ErrorKind::BrokenPipe.into())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// A stream whose device fails every write.
struct Failing;

impl Write for Failing {
    fn write(&mut self, _: &[u8]) -> io::Result<usize> {
        Err(io::Error::other("device failed"))
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Recognize the pages `texts` (a page that is `None` failed) into `sink`,
/// as `a.png`, `b.png`, ….
fn pages<W: Write>(sink: &mut Sink<W>, texts: &[Option<&str>]) -> Result<()> {
    let failed = anyhow::anyhow!("corrupt");
    for (page, text) in texts.iter().enumerate() {
        let path = PathBuf::from(format!("{}.png", char::from(b'a' + page as u8)));
        match text {
            Some(text) => sink.page(&path, page, &result(text))?,
            None => sink.error(&path, page, &failed)?,
        }
    }
    Ok(())
}

#[test]
fn text_pages_on_a_pipe_or_file_are_separated_by_form_feed_lines() {
    let run = |form_feeds: bool, format: Format, texts: &[Option<&str>]| {
        let mut sink = Sink::new(stream(form_feeds), format, None, None);
        pages(&mut sink, texts).unwrap();
        shown(sink)
    };
    // One page is exactly its text and a newline.
    assert_eq!(run(true, Format::Text, &[Some("A")]), "A\n");
    // A form-feed line goes before every page but the first.
    let three = [Some("A"), Some("B\nb"), Some("C")];
    assert_eq!(run(true, Format::Text, &three), "A\n\x0c\nB\nb\n\x0c\nC\n");
    // A terminal gets no form feeds.
    assert_eq!(run(false, Format::Text, &three), "A\nB\nb\nC\n");
    // JSON is one record per line, whatever the stream.
    for form_feeds in [true, false] {
        let json = run(form_feeds, Format::Json, &three);
        let lines: Vec<&str> = json.lines().collect();
        assert_eq!(lines.len(), 3, "{json}");
        assert!(lines[0].starts_with(r#"{"path":"a.png","page":0,"text":"A""#), "{json}");
        assert!(lines[2].starts_with(r#"{"path":"c.png","page":2,"text":"C""#), "{json}");
        assert!(!json.contains('\x0c'));
    }
}

#[test]
fn a_failed_page_keeps_its_place_in_text_and_gives_its_record_in_json() {
    let run = |form_feeds: bool, format: Format, texts: &[Option<&str>]| {
        let mut sink = Sink::new(stream(form_feeds), format, None, None);
        pages(&mut sink, texts).unwrap();
        shown(sink)
    };
    // On a pipe or file the k-th chunk between form-feed lines is input k,
    // empty for a page that failed, the first one included.
    let text = run(true, Format::Text, &[Some("A"), None, Some("C")]);
    assert_eq!(text, "A\n\x0c\n\x0c\nC\n");
    assert_eq!(text.split("\x0c\n").collect::<Vec<_>>(), ["A\n", "", "C\n"]);
    let text = run(true, Format::Text, &[None, Some("B")]);
    assert_eq!(text.split("\x0c\n").collect::<Vec<_>>(), ["", "B\n"]);
    // A terminal shows only the pages that ran; the error is on stderr.
    assert_eq!(run(false, Format::Text, &[Some("A"), None, Some("C")]), "A\nC\n");
    // JSON gives the error record in its place.
    let json = run(true, Format::Json, &[Some("A"), None, Some("C")]);
    let lines: Vec<&str> = json.lines().collect();
    assert_eq!(lines[1], r#"{"path":"b.png","page":1,"error":"corrupt"}"#);
    assert!(lines[2].starts_with(r#"{"path":"c.png","page":2,"#), "{json}");
}

#[test]
fn an_output_dir_gets_one_file_per_input_and_none_for_a_failed_page() {
    let dir = tempfile::tempdir().unwrap();
    let inputs = dir.path().join("in");
    fs::create_dir(&inputs).unwrap();
    let (a, b) = (inputs.join("a.png"), inputs.join("b.scan.jpg"));
    for input in [&a, &b] {
        fs::write(input, b"").unwrap();
    }
    // The folder is created when the display opens, after the model loads.
    let out = dir.path().join("pages/text");
    let display = target(&["--output-dir", arg(&out)], &[&a, &b], Format::Text).unwrap();
    assert!(!out.exists());
    let out_files = display.open().unwrap();
    assert!(out.is_dir());
    let Out::Dir(files) = &out_files else {
        panic!("not a directory display");
    };
    assert_eq!(files, &[out.join("a.txt"), out.join("b.scan.txt")]);
    let mut sink = Sink::new(out_files, Format::Text, None, None);
    // An earlier run's file of the page that now fails is removed.
    fs::write(out.join("b.scan.txt"), "an earlier run's text\n").unwrap();
    pages(&mut sink, &[Some("A"), None]).unwrap();
    assert_eq!(fs::read_to_string(out.join("a.txt")).unwrap(), "A\n");
    assert!(!out.join("b.scan.txt").exists());
    // With --json each file holds the page's record and a newline.
    let out = dir.path().join("pages/json");
    let display = target(&["--output-dir", arg(&out)], &[&a], Format::Json).unwrap();
    let mut sink = Sink::new(display.open().unwrap(), Format::Json, None, None);
    pages(&mut sink, &[Some("A")]).unwrap();
    let record = fs::read_to_string(out.join("a.json")).unwrap();
    assert!(record.starts_with(r#"{"path":"a.png","page":0,"text":"A""#), "{record}");
    assert_eq!(record.lines().count(), 1);
    assert!(record.ends_with("}\n"));
}

#[test]
fn an_output_dir_refuses_colliding_names_and_files_it_would_replace() {
    let dir = tempfile::tempdir().unwrap();
    let path = |name: &str| {
        let path = dir.path().join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"").unwrap();
        path
    };
    let out = dir.path().join("out");
    let out_arg = arg(&out);
    // Two inputs of one name in different folders, or with different
    // extensions, would write one file.
    let (first, second) = (path("a/p.png"), path("b/p.jpg"));
    let message = refusal(&["--output-dir", out_arg], &[&first, &second], Format::Text);
    assert!(message.contains("would both write"), "{message}");
    assert!(message.contains(&out.join("p.txt").display().to_string()), "{message}");
    // That is a usage error; a file the run would replace is not.
    let usage = |arguments: &[&str], inputs: &[&Path]| {
        let error = target(arguments, inputs, Format::Text).err().unwrap();
        error.downcast_ref::<Usage>().is_some()
    };
    assert!(usage(&["--output-dir", out_arg], &[&first, &second]));
    assert!(!usage(&["-o", arg(&first)], &[&first]));
    // An input given twice writes its one file twice.
    target(&["--output-dir", out_arg], &[&first, &first], Format::Text).unwrap();
    // Names differing only in case collide where file names ignore case.
    let upper = path("c/P.png");
    let cased = target(&["--output-dir", out_arg], &[&first, &upper], Format::Text);
    assert_eq!(cased.is_err(), cfg!(any(target_os = "macos", target_os = "windows")));
    // A file the run reads or appends to is never written over: an input
    // (a PNG named .txt), the --list file and the --records file.
    let named_txt = path("out/scan.txt");
    let page = path("out/scan.png");
    let message = refusal(&["--output-dir", out_arg], &[&named_txt, &page], Format::Text);
    assert!(message.contains("which is the input"), "{message}");
    let list = dir.path().join("out/pages.txt");
    let pages = path("pages.png");
    let message = refusal(
        &["--output-dir", out_arg, "--list", arg(&list)],
        &[&pages],
        Format::Text,
    );
    assert!(message.contains("which is the --list file"), "{message}");
    let records = dir.path().join("out/p.json");
    let message = refusal(
        &["--output-dir", out_arg, "--records", arg(&records)],
        &[&first],
        Format::Json,
    );
    assert!(message.contains("which is the --records file"), "{message}");
    // The folder, when it exists, is a directory.
    let file = path("file");
    let message = refusal(&["--output-dir", arg(&file)], &[&first], Format::Text);
    assert!(message.contains("is not a directory"), "{message}");
}

#[test]
fn dash_o_replaces_its_file_and_refuses_the_runs_other_files() {
    let dir = tempfile::tempdir().unwrap();
    let page = dir.path().join("page.png");
    fs::write(&page, b"").unwrap();
    let out = dir.path().join("out.txt");
    let earlier = "an earlier run's text, much longer than this one\n";
    fs::write(&out, earlier).unwrap();
    let display = target(&["-o", arg(&out)], &[&page], Format::Text).unwrap();
    // Untouched when the display opens, and by a run that writes no page.
    let sink = Sink::new(display.open().unwrap(), Format::Text, None, None);
    drop(sink);
    assert_eq!(fs::read_to_string(&out).unwrap(), earlier);
    let absent = dir.path().join("absent.txt");
    let display = target(&["-o", arg(&absent)], &[&page], Format::Text).unwrap();
    drop(Sink::new(display.open().unwrap(), Format::Text, None, None));
    assert!(!absent.exists());
    // Replaced by the first page written to it.
    let display = target(&["-o", arg(&out)], &[&page], Format::Text).unwrap();
    let mut sink = Sink::new(display.open().unwrap(), Format::Text, None, None);
    pages(&mut sink, &[Some("A"), Some("B")]).unwrap();
    drop(sink);
    // A file gets form feeds, as a pipe does.
    assert_eq!(fs::read_to_string(&out).unwrap(), "A\n\x0c\nB\n");
    // A failed first page is written as the empty page it is.
    let display = target(&["-o", arg(&out)], &[&page], Format::Text).unwrap();
    let mut sink = Sink::new(display.open().unwrap(), Format::Text, None, None);
    pages(&mut sink, &[None]).unwrap();
    drop(sink);
    assert_eq!(fs::read_to_string(&out).unwrap(), "");
    // `-o -` is stdout.
    assert!(matches!(
        target(&["-o", "-"], &[&page], Format::Text).unwrap(),
        Target::Stdout
    ));
    // An existing file that cannot be written is refused, unchanged.
    let locked = dir.path().join("locked.txt");
    fs::write(&locked, earlier).unwrap();
    let mut permissions = fs::metadata(&locked).unwrap().permissions();
    permissions.set_readonly(true);
    fs::set_permissions(&locked, permissions).unwrap();
    // (A superuser writes it all the same.)
    if fs::OpenOptions::new().write(true).open(&locked).is_err() {
        let message = refusal(&["-o", arg(&locked)], &[&page], Format::Text);
        assert!(message.starts_with(&format!("-o {}: ", locked.display())), "{message}");
    }
    assert_eq!(fs::read_to_string(&locked).unwrap(), earlier);
    // A directory, a missing folder, and the run's other files are refused,
    // under any spelling of their path.
    let message = refusal(&["-o", arg(dir.path())], &[&page], Format::Text);
    assert!(
        message.contains("is a directory; --output-dir DIR writes one file per input"),
        "{message}"
    );
    let missing = dir.path().join("absent/out.txt");
    let message = refusal(&["-o", arg(&missing)], &[&page], Format::Text);
    assert!(message.contains("the folder"), "{message}");
    assert!(message.contains("does not exist"), "{message}");
    fs::create_dir(dir.path().join("sub")).unwrap();
    let records = dir.path().join("records.jsonl");
    let spelled = dir.path().join("sub/../records.jsonl");
    let message = refusal(
        &["-o", arg(&spelled), "--records", arg(&records)],
        &[&page],
        Format::Json,
    );
    assert!(message.contains("is the --records file"), "{message}");
    assert!(message.contains("which -o would replace"), "{message}");
    let message = refusal(&["-o", arg(&page)], &[&page], Format::Text);
    assert!(message.contains("is the input"), "{message}");
    let list = dir.path().join("pages.txt");
    let message = refusal(&["-o", arg(&list), "--list", arg(&list)], &[&page], Format::Text);
    assert!(message.contains("is the --list file"), "{message}");
    // Neither flag: stdout.
    assert!(matches!(target(&[], &[&page], Format::Text).unwrap(), Target::Stdout));
}

#[test]
fn a_hard_link_is_the_file_it_links() {
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str, bytes: &[u8]| {
        let path = dir.path().join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, bytes).unwrap();
        path
    };
    let link = |original: &Path, name: &str| {
        let path = dir.path().join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::hard_link(original, &path).unwrap();
        path
    };
    let page = file("a.png", b"\x89PNG\r\n\x1a\n");
    let list = file("pages.txt", b"a.png\n");
    let records = file("records.jsonl", b"");
    // -o naming another name of an input, the --list file or the --records
    // file is refused, and the file is left as it was.
    let message = refusal(&["-o", arg(&link(&page, "b.png"))], &[&page], Format::Text);
    assert!(message.contains("which -o would replace"), "{message}");
    assert!(message.contains("is the input"), "{message}");
    let message = refusal(
        &["-o", arg(&link(&list, "list.out")), "--list", arg(&list)],
        &[&page],
        Format::Text,
    );
    assert!(message.contains("is the --list file"), "{message}");
    let message = refusal(
        &["-o", arg(&link(&records, "records.out")), "--records", arg(&records)],
        &[&page],
        Format::Json,
    );
    assert!(message.contains("is the --records file"), "{message}");
    assert_eq!(fs::read(&page).unwrap(), b"\x89PNG\r\n\x1a\n");
    // So is an --output-dir file that is another name of one of them.
    let out = dir.path().join("out");
    link(&page, "out/a.txt");
    let message = refusal(&["--output-dir", arg(&out)], &[&page], Format::Text);
    assert!(message.contains("which is the input"), "{message}");
    link(&records, "out/c.json");
    let other = file("c.png", b"");
    let message = refusal(
        &["--output-dir", arg(&out), "--records", arg(&records)],
        &[&other],
        Format::Json,
    );
    assert!(message.contains("which is the --records file"), "{message}");
    // Two names of one input write one file, once per name.
    let twin = link(&page, "twin/a.png");
    target(
        &["--output-dir", arg(&dir.path().join("fresh"))],
        &[&page, &twin],
        Format::Text,
    )
    .unwrap();
    // Two --output-dir names of one file would hold the later page only:
    // refused for two inputs, as a failure and not a usage error, and
    // nothing to refuse for the two names of one input.
    let shared = dir.path().join("shared");
    link(&file("shared/a.txt", b""), "shared/c.txt");
    let error = target(&["--output-dir", arg(&shared)], &[&page, &other], Format::Text)
        .err()
        .unwrap();
    assert!(error.downcast_ref::<Usage>().is_none());
    let message = format!("{error:#}");
    assert!(message.contains("are one file"), "{message}");
    for name in ["a.txt", "c.txt", "a.png", "c.png"] {
        assert!(message.contains(name), "{message}");
    }
    target(&["--output-dir", arg(&shared)], &[&page, &twin], Format::Text).unwrap();
}

/// A symbolic link is created without a privilege on Unix only.
#[cfg(unix)]
#[test]
fn a_symbolic_link_is_the_file_it_names_created_or_not() {
    use std::os::unix::fs::symlink;

    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str| {
        let path = dir.path().join(name);
        fs::write(&path, b"").unwrap();
        path
    };
    let (a, b) = (file("a.png"), file("b.png"));
    // One --output-dir name linking another: to a file that exists, and to
    // one that the first page written through either name would create.
    for exists in [true, false] {
        let out = dir.path().join(format!("out-{exists}"));
        fs::create_dir(&out).unwrap();
        if exists {
            fs::write(out.join("a.txt"), b"").unwrap();
        }
        symlink("a.txt", out.join("b.txt")).unwrap();
        for inputs in [[&a, &b], [&b, &a]] {
            let message = refusal(&["--output-dir", arg(&out)], &[inputs[0], inputs[1]], Format::Text);
            assert!(message.contains("are one file"), "{exists}: {message}");
        }
        target(&["--output-dir", arg(&out)], &[&a], Format::Text).unwrap();
    }
    // -o through two links to a records file that does not exist yet.
    let records = dir.path().join("records.jsonl");
    symlink("records.jsonl", dir.path().join("hop")).unwrap();
    let link = dir.path().join("out.txt");
    symlink("hop", &link).unwrap();
    let message = refusal(&["-o", arg(&link), "--records", arg(&records)], &[&a], Format::Json);
    assert!(message.contains("is the --records file"), "{message}");
    // And the records file named through them, with -o naming the file.
    let message = refusal(&["-o", arg(&records), "--records", arg(&link)], &[&a], Format::Json);
    assert!(message.contains("is the --records file"), "{message}");
    // Links in a loop name no file, and following them ends.
    let (x, y) = (dir.path().join("x.txt"), dir.path().join("y.txt"));
    symlink("y.txt", &x).unwrap();
    symlink("x.txt", &y).unwrap();
    let _ = target(&["-o", arg(&x), "--records", arg(&records)], &[&a], Format::Json);
}

#[test]
fn a_display_file_is_none_of_the_files_the_run_loads() {
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str| {
        let path = dir.path().join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"").unwrap();
        path
    };
    let page = file("tokenizer.png");
    // What the run loads: weights that exist, and a file looked for.
    let weights = file("model/weights.safetensors");
    let loaded = [weights.clone(), dir.path().join("model/tokenizer.json")];
    let refusal = |arguments: &[&str], format| {
        let display = target(arguments, &[&page], format).unwrap();
        format!(
            "{:#}",
            display.check_loaded(&loaded, "a file the run loads").unwrap_err()
        )
    };
    let message = refusal(&["-o", arg(&weights)], Format::Text);
    assert!(
        message.contains("a file the run loads, which -o would replace"),
        "{message}"
    );
    // Another name of the weights, and another spelling of a missing file.
    let alias = dir.path().join("alias.txt");
    fs::hard_link(&weights, &alias).unwrap();
    let message = refusal(&["-o", arg(&alias)], Format::Text);
    assert!(
        message.contains("weights.safetensors, a file the run loads"),
        "{message}"
    );
    let spelled = dir.path().join("model/../model/tokenizer.json");
    refusal(&["-o", arg(&spelled)], Format::Json);
    // --output-dir names tokenizer.json after tokenizer.png.
    let model = dir.path().join("model");
    let message = refusal(&["--output-dir", arg(&model)], Format::Json);
    assert!(message.contains("--output-dir would write"), "{message}");
    assert!(message.contains("a file the run loads"), "{message}");
    // Anything else passes, and stdout has no file.
    for arguments in [&["--output-dir", arg(&model)][..], &["-o", arg(&file("out.txt"))], &[]] {
        let display = target(arguments, &[&page], Format::Text).unwrap();
        display.check_loaded(&loaded, "a file the run loads").unwrap();
    }
}

#[test]
fn a_page_from_stdin_goes_to_stdout_or_to_dash_o_only() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("out.txt");
    let stdin = [PathBuf::from("<stdin>")];
    let piped = |arguments: &[&str]| {
        Target::new(
            &run_args(arguments),
            &stdin,
            Some("stdin"),
            Format::Text,
            Streams::default(),
        )
    };
    assert!(matches!(piped(&["-"]).unwrap(), Target::Stdout));
    assert!(matches!(piped(&["-", "-o", arg(&out)]).unwrap(), Target::File(_)));
    let pages = dir.path().join("pages");
    let error = piped(&["-", "--output-dir", arg(&pages)]).err().unwrap();
    assert_eq!(error.to_string(), "stdin has no file name; use -o FILE");
    // How the run was invoked rules it out: a usage error.
    assert!(error.downcast_ref::<Usage>().is_some());
}

#[test]
fn the_records_file_gets_every_record_whatever_the_display_shows() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("book.jsonl");
    let records = || Some(open_output(&path).unwrap().0);
    // Text on the display, records in the file, the failed page's too.
    let mut sink = Sink::new(stream(true), Format::Text, records(), None);
    pages(&mut sink, &[Some("A"), None]).unwrap();
    assert_eq!(shown(sink), "A\n\x0c\n");
    let text = fs::read_to_string(&path).unwrap();
    assert_eq!(scan_output(&text).done, HashSet::from(["a.png".to_owned()]));
    assert!(
        text.ends_with("{\"path\":\"b.png\",\"page\":1,\"error\":\"corrupt\"}\n"),
        "{text}"
    );
    // Stdout closed by its reader beside the records file is a warning:
    // the records go on alone, and every page is done once its record is
    // in the file.
    fs::remove_file(&path).unwrap();
    let closed = Out::Write {
        w: Closed,
        file: None,
        form_feeds: true,
    };
    let mut sink = Sink::new(closed, Format::Text, records(), None);
    let ((), lines) = diag::capture(|| pages(&mut sink, &[Some("A"), Some("B")]).unwrap());
    assert!(sink.closed);
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert_eq!(lines[0].0, diag::Level::Warning);
    assert!(
        lines[0].1.ends_with("; the records still go to the --records file"),
        "{lines:?}"
    );
    let done = scan_output(&fs::read_to_string(&path).unwrap()).done;
    assert_eq!(done, HashSet::from(["a.png".to_owned(), "b.png".to_owned()]));
}

#[test]
fn a_display_that_fails_otherwise_stops_the_run_and_leaves_the_page_unrecorded() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("book.jsonl");
    let records = || Some(open_output(&path).unwrap().0);
    let unwritable = dir.path().join("absent/a.txt");
    // A full -o file, stdout failing otherwise than closed, or an
    // --output-dir file that cannot be written, with or without the records
    // file: the error names the file, and the page has no record, so that a
    // resumed run writes it.
    let displays = || -> [(Out<Box<dyn Write>>, String); 3] {
        [
            (
                Out::Write {
                    w: Box::new(Failing),
                    file: Some(PathBuf::from("out.txt")),
                    form_feeds: true,
                },
                "out.txt: device failed".to_owned(),
            ),
            (
                Out::Write {
                    w: Box::new(Failing),
                    file: None,
                    form_feeds: false,
                },
                "stdout: device failed".to_owned(),
            ),
            (Out::Dir(vec![unwritable.clone()]), unwritable.display().to_string()),
        ]
    };
    for with_records in [true, false] {
        for (out, expected) in displays() {
            let _ = fs::remove_file(&path);
            let records = if with_records { records() } else { None };
            let mut sink = Sink::new(out, Format::Text, records, None);
            let (result, lines) = diag::capture(|| pages(&mut sink, &[Some("A"), Some("B")]));
            let error = result.unwrap_err();
            assert!(format!("{error:#}").starts_with(&expected), "{error:#}");
            assert!(!StdoutClosed::caused(&error));
            assert!(lines.is_empty(), "{lines:?}");
            assert!(!sink.closed);
            if with_records {
                assert_eq!(fs::read_to_string(&path).unwrap(), "");
            }
        }
    }
    // A page shown has its record; the page whose file could not be
    // written has none.
    let failing_second = Out::Dir(vec![dir.path().join("a.txt"), unwritable]);
    let mut sink: Sink<Vec<u8>> = Sink::new(failing_second, Format::Json, records(), None);
    assert!(pages(&mut sink, &[Some("A"), Some("B")]).is_err());
    let done = scan_output(&fs::read_to_string(&path).unwrap()).done;
    assert_eq!(done, HashSet::from(["a.png".to_owned()]));
}

#[test]
fn a_closed_pipe_without_records_stops_the_run_with_stdout_closed() {
    for format in [Format::Text, Format::Json] {
        for texts in [&[Some("A")][..], &[None]] {
            let closed = Out::Write {
                w: Closed,
                file: None,
                form_feeds: true,
            };
            let mut sink = Sink::new(closed, format, None, None);
            let Err(error) = pages(&mut sink, texts) else {
                // A text page that failed shows nothing on its first page.
                assert_eq!((format, texts), (Format::Text, &[None][..]));
                continue;
            };
            assert!(StdoutClosed::caused(&error), "{error:#}");
            // `cli::main` recognises it under the run's context too.
            assert!(StdoutClosed::caused(&error.context("write the output")));
        }
    }
    // Any other failure is an ordinary error, naming the display.
    let failing = Out::Write {
        w: Failing,
        file: Some(PathBuf::from("out.txt")),
        form_feeds: true,
    };
    let mut sink = Sink::new(failing, Format::Text, None, None);
    let error = pages(&mut sink, &[Some("A")]).unwrap_err();
    assert!(!StdoutClosed::caused(&error));
    assert_eq!(format!("{error:#}"), "out.txt: device failed");
}
