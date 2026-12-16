//! Output recovery and resume comparisons, including escalated records.
use std::{collections::HashSet, path::Path};

use super::*;
use crate::book::{append, record_line, test_result as result};

mod inputs;
mod plan_labels;
mod reopen;
mod stream;

#[test]
fn resume_finds_successful_records_and_drops_a_record_cut_by_a_crash() {
    let ok = |path: &str, mode: &str, precision: &str| {
        format!(r#"{{"path":"{path}","page":0,"text":"t","mode":"{mode}","precision":"{precision}"}}"#)
    };
    let escalated = r#"{"path":"c.png","page":2,"text":"t","mode":"near-exact","precision":"w16-body-kv-q16","escalated_from":{"mode":"fast","finish_reason":"repetition","output_tokens":300,"total_ms":9.0}}"#;
    let failed = r#"{"path":"d.png","page":3,"error":"boom"}"#;
    let complete = format!(
        "{}\n{}\n{escalated}\n{failed}\n\n",
        ok("a.png", "fast", "w8-body-kv-q8"),
        ok("b.png", "fast", "w8-body-kv-q8")
    );
    let cut = r#"{"path":"e.png","page":4,"text":"half a rec"#;
    let text = format!("{complete}{cut}");
    let existing = scan_output(&text);
    let done: HashSet<String> = ["a.png", "b.png", "c.png"].map(String::from).into();
    assert_eq!(existing.done, done);
    assert_eq!((existing.keep, existing.cut), (complete.len(), cut.len()));
    assert!(!existing.unterminated && existing.foreign.is_none());
    let fast = Run {
        mode: Some("fast".to_owned()),
        precision: Some("w8-body-kv-q8".to_owned()),
        ..Run::default()
    };
    assert_eq!(existing.runs[&fast], 2);
    let escalated = Run {
        mode: Some("fast".to_owned()),
        escalated: true,
        final_mode: Some("near-exact".to_owned()),
        ..Run::default()
    };
    assert_eq!(existing.runs[&escalated], 1);
    // A complete last record without its newline is kept and gets one.
    let last = ok("f.png", "fast", "w8-body-kv-q8");
    let existing = scan_output(&format!("{complete}{last}"));
    assert!(existing.done.contains("f.png") && existing.unterminated && existing.cut == 0);
    // The first line that is not a record is found, even a last one or
    // a JSON object without a `path`; such lines are not cut.
    let existing = scan_output("not json\n[1]\nplain tail");
    assert_eq!(
        (existing.foreign, existing.keep, existing.unterminated),
        (Some(1), 23, true)
    );
    assert_eq!(scan_output(&format!("{complete}{{\"a\":1}}")).foreign, Some(6));
    assert_eq!(scan_output("{\"a\":1}").cut, 0);
    // NUL bytes after the last record (a power loss) were never written.
    let nuls = format!("{complete}\0\0\0\0");
    let existing = scan_output(&nuls);
    assert_eq!(
        (existing.keep, existing.cut, existing.foreign),
        (complete.len(), 4, None)
    );
    // NULs in place of an earlier record, newline included, run into
    // the next record's line: that record counts, the lost one does not,
    // and a line of NULs alone is skipped.
    let (lost, next) = (
        ok("g.png", "fast", "w8-body-kv-q8"),
        ok("h.png", "fast", "w8-body-kv-q8"),
    );
    let gap = format!("{complete}{}{next}\n\0\0\n", "\0".repeat(lost.len() + 1));
    let existing = scan_output(&gap);
    assert!(existing.done.contains("h.png") && !existing.done.contains("g.png"));
    assert_eq!((existing.keep, existing.cut, existing.foreign), (gap.len(), 0, None));
    // A hole of whole blocks starts and ends inside records: the line
    // that holds it is skipped, and both of its records' pages run again.
    let block = format!(
        "{complete}{}\0\0\0\0{}\n{}\n",
        &lost[..20],
        &next[20..],
        ok("i.png", "fast", "w8-body-kv-q8")
    );
    let existing = scan_output(&block);
    assert!(existing.done.contains("i.png") && !existing.done.contains("g.png") && !existing.done.contains("h.png"));
    assert_eq!((existing.keep, existing.cut, existing.foreign), (block.len(), 0, None));
    // A record cut short with NULs after it is cut, also as a file's
    // only line, and so is a tail of NULs alone.
    let tail = format!("{complete}{}\0\0", &lost[..20]);
    assert_eq!(scan_output(&tail).cut, 22);
    assert_eq!(scan_output(&lost[..20]).cut, 20);
    assert_eq!(scan_output("{\"pa").cut, 4);
    // A file of damaged lines and no record (UTF-16 text) is not an output.
    assert_eq!(scan_output("a\0b\0\n\0c\0\n").foreign, Some(1));
    // Nor is a one-line file that is not a record, with or without NULs:
    // it is refused, never taken for a cut record and truncated.
    for other in [
        "{\"note\": NaN}",
        "{\"note\":\"a\"}{\"todo\":\"keep this\"}",
        "{\0\"\0n\0o\0t\0e\0\"\0:\0 \x001\0}\0",
        "{\"path\":\"a.png\"\u{1}",
        "{\"path\":\"a.png\",\"score\":NaN}",
        "{\"path\":\"a.png\",}",
    ] {
        let existing = scan_output(other);
        assert_eq!((existing.cut, existing.foreign), (0, Some(1)), "{other:?}");
    }
    // A record cut short is cut whatever it holds that JSON writes raw
    // (DEL, C1 controls), and inside a number.
    for cut in [
        "{\"path\":\"a.png\",\"text\":\"x\u{7f}y\u{85}z",
        "{\"path\":\"a.png\",\"page\":1.",
    ] {
        assert_eq!(scan_output(cut).cut, cut.len(), "{cut:?}");
    }
    // A byte order mark is skipped and kept.
    let marked = format!("\u{feff}{}\r\n", ok("a.png", "fast", "w8-body-kv-q8"));
    let existing = scan_output(&marked);
    assert!(existing.done.contains("a.png") && existing.foreign.is_none());
    assert_eq!((existing.keep, existing.unterminated), (marked.len(), false));
    assert!(!scan_output("\u{feff}").unterminated);
    assert_eq!(scan_output(""), Existing::default());
}

/// A rerun without `--resume` appends a second record of a page; its last
/// record says what the page is: a failure after a success runs again, a
/// success after a failure is done, and a page reread in another mode or
/// escalated since counts only as that.
#[test]
fn the_last_record_of_a_page_decides_its_state() {
    let line = |path: &str, mode: &str, rest: &str| format!(r#"{{"path":"{path}","page":0,"mode":"{mode}"{rest}}}"#);
    let looped = r#","text":"t","finish_reason":"repetition""#;
    let escalated =
        r#","text":"t","finish_reason":"eos","escalated_from":{"mode":"fast","finish_reason":"repetition"}"#;
    let text = [
        line("failed-again.png", "fast", r#","text":"t""#),
        line("failed-again.png", "fast", r#","error":"boom""#),
        line("done-again.png", "fast", r#","error":"boom""#),
        line("done-again.png", "fast", r#","text":"t""#),
        line("escalated.png", "fast", looped),
        line("escalated.png", "near-exact", escalated),
        line("reread.png", "fast", looped),
        line("reread.png", "near-exact", r#","text":"t""#),
    ]
    .join("\n");
    let existing = scan_output(&text);
    let done: HashSet<String> = ["done-again.png", "escalated.png", "reread.png"]
        .map(String::from)
        .into();
    assert_eq!(existing.done, done);
    assert_eq!(existing.unescalated, 0);
    assert_eq!(escalation_warning(&existing), None);
    let modes: Vec<(Option<&str>, bool, usize)> = (existing.runs.iter())
        .map(|(run, count)| (run.mode.as_deref(), run.escalated, *count))
        .collect();
    assert_eq!(
        modes,
        [
            (Some("fast"), false, 1),
            (Some("fast"), true, 1),
            (Some("near-exact"), false, 1)
        ]
    );
}

#[test]
fn a_resume_with_escalate_warns_about_loops_it_will_not_reread() {
    let record = |path: &str, mode: &str, reason: &str, extra: &str| {
        format!(r#"{{"path":"{path}","page":0,"text":"t","mode":"{mode}","finish_reason":"{reason}"{extra}}}"#)
    };
    let escalated =
        r#","escalated_from":{"mode":"fast","finish_reason":"repetition","output_tokens":3,"total_ms":1.0}"#;
    let text = [
        record("a.png", "fast", "eos", ""),
        record("b.png", "fast", "repetition", ""),
        record("c.png", "near-exact", "eos", escalated),
        record("d.png", "fast", "repetition", r#","escalation_error":"no model""#),
        record("e.png", "near-exact", "repetition", ""),
    ]
    .join("\n");
    let existing = scan_output(&(text + "\n"));
    // The two fast loops without a near-exact rerun, the failed one too.
    assert_eq!(existing.unescalated, 2);
    let warning = escalation_warning(&existing).unwrap();
    assert!(
        warning.starts_with("the records file holds 2 fast-mode records"),
        "{warning}"
    );
    assert_eq!(
        escalation_warning(&scan_output(&record("a.png", "fast", "eos", ""))),
        None
    );
}

#[test]
fn the_output_file_is_repaired_before_records_are_appended() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("book.jsonl");
    // Append one record, as `focr run --records` does.
    let sink_line = |mut file| {
        let line = record_line(Path::new("z.png"), 9, Ok(&result("z")), None).unwrap();
        append(&mut file, &line).unwrap();
    };
    // Missing: created.
    let (file, existing) = open_output(&path).unwrap();
    assert_eq!(
        existing,
        Existing {
            source: Source::Missing,
            ..Existing::default()
        }
    );
    sink_line(file);
    // A record cut inside a multi-byte character is removed.
    let first = std::fs::read_to_string(&path).unwrap();
    let mut bytes = first.clone().into_bytes();
    bytes.extend_from_slice("{\"path\":\"y.png\",\"text\":\"é".as_bytes());
    bytes.pop();
    std::fs::write(&path, &bytes).unwrap();
    let (file, existing) = open_output(&path).unwrap();
    assert!(existing.done.contains("z.png") && existing.cut > 0);
    sink_line(file);
    let text = std::fs::read_to_string(&path).unwrap();
    assert_eq!(text, format!("{first}{first}"));
    // A last line without its newline gets one.
    std::fs::write(&path, first.trim_end()).unwrap();
    let (file, _) = open_output(&path).unwrap();
    sink_line(file);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), format!("{first}{first}"));
    // Invalid UTF-8 before the end is refused, and so is a line that is
    // not a record; the file is left as it is.
    std::fs::write(&path, b"\xff\n{}\n").unwrap();
    assert!(open_output(&path).is_err());
    let list = format!("{first}page.png\n");
    std::fs::write(&path, &list).unwrap();
    let error = format!("{:#}", open_output(&path).unwrap_err());
    assert!(
        error.contains("book.jsonl: its line 2 is not a record (a JSON object with a \"path\")"),
        "{error}"
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), list);
    // Only a regular file is read; a directory is not an output.
    assert!(is_file_or_missing(&path) && is_file_or_missing(&dir.path().join("new.jsonl")));
    assert!(!is_file_or_missing(dir.path()));
    let error = format!("{:#}", open_output(dir.path()).unwrap_err());
    assert!(error.contains("is a directory"), "{error}");
}

/// A device (or a pipe) is written to without reading it first, which
/// would block on `/dev/stdout` or a pipe.
#[cfg(unix)]
#[test]
fn a_device_output_is_written_without_being_read() {
    let null = Path::new("/dev/null");
    assert!(!is_file_or_missing(null));
    let (mut file, existing) = open_output(null).unwrap();
    assert_eq!(existing, Existing::default());
    let line = record_line(Path::new("a.png"), 0, Ok(&result("a")), None).unwrap();
    append(&mut file, &line).unwrap();
}

#[test]
fn an_escalated_record_compares_the_weights_of_its_fast_attempt() {
    let fixed = GenerationOptions {
        fit_budget: true,
        ..GenerationOptions::default()
    };
    let existing = scan_output(&line_with_options(
        &serde_json::from_str(concat!(
            r#"{"path":"a.png","text":"t","mode":"near-exact","precision":"w16-body-kv-q16","#,
            r#""escalated_from":{"mode":"fast","precision":"w8-body-kv-q8","overlay_sha256":"0123456789abcdef"}}"#
        ))
        .unwrap(),
        &fixed,
    ));
    // The fast run that wrote it reaches this page the same way again.
    let same = this_run(
        Some(Mode::Fast),
        "w8-body-kv-q8",
        Some("0123456789abcdef"),
        &fixed,
        None,
        true,
    );
    assert_eq!(resume_warning(&existing, &same), None);
    // Another overlay, and round-to-nearest in place of GPTQ: the fast
    // attempt would have run otherwise, so the page warns although its
    // record is a near-exact rerun.
    for overlay in [Some("fedcba9876543210"), None] {
        let other = this_run(Some(Mode::Fast), "w8-body-kv-q8", overlay, &fixed, None, true);
        let warning = resume_warning(&existing, &other).unwrap();
        assert!(
            warning.contains("1 escalated from fast (w8-body-kv-q8, overlay 0123456789ab"),
            "{warning}"
        );
    }
    // A record from before the weights were recorded has none to compare,
    // and still matches any run that reaches it.
    let legacy = scan_output(&line_with_options(
        &serde_json::from_str(r#"{"path":"a.png","text":"t","mode":"near-exact","precision":"w16-body-kv-q16","escalated_from":{"mode":"fast"}}"#).unwrap(),
        &fixed,
    ));
    assert_eq!(resume_warning(&legacy, &same), None);
    // Disabling escalation changes what this run would have done to an
    // escalated page, even when older records omit weights and plans.
    let disabled = Run {
        escalate: false,
        ..same.clone()
    };
    for existing in [&existing, &legacy] {
        let warning = resume_warning(existing, &disabled).expect("disabling escalation must warn");
        assert!(
            warning.contains("--escalate is off") && warning.contains("1 escalated from fast"),
            "{warning}"
        );
    }
    // Policy changes affect only records that were actually escalated.
    // Successful fast pages still match; failed attempts are covered by
    // the opposite-direction warning about loops resume cannot reread.
    let ordinary = [
        r#"{"path":"eos.png","text":"t","mode":"fast","finish_reason":"eos"}"#,
        r#"{"path":"loop.png","text":"t","mode":"fast","finish_reason":"repetition"}"#,
        r#"{"path":"failed.png","text":"t","mode":"fast","finish_reason":"repetition","escalation_error":"no model"}"#,
        r#"{"path":"error.png","error":"unreadable"}"#,
    ]
    .map(|record| line_with_options(&serde_json::from_str(record).unwrap(), &fixed))
    .concat();
    let ordinary = scan_output(&ordinary);
    assert_eq!(resume_warning(&ordinary, &same), None);
    assert_eq!(resume_warning(&ordinary, &disabled), None);
    assert_eq!(ordinary.unescalated, 2);
    assert!(!ordinary.done.contains("error.png"));
    assert!(escalation_warning(&ordinary).unwrap().contains("2 fast-mode records"));
    let mut mixed = ordinary;
    for (run, count) in legacy.runs {
        *mixed.runs.entry(run).or_default() += count;
    }
    assert_eq!(resume_warning(&mixed, &same), None);
    let warning = resume_warning(&mixed, &disabled).unwrap();
    assert!(
        warning.contains("1 escalated from fast") && !warning.contains(" in fast ("),
        "{warning}"
    );
}

#[test]
fn a_resume_from_another_mode_warns() {
    // `run`'s defaults: the fitted budget at a fixed 1536, or routed.
    let fixed = GenerationOptions {
        fit_budget: true,
        ..GenerationOptions::default()
    };
    let auto = GenerationOptions {
        route: true,
        ..fixed.clone()
    };
    let text = [
        r#"{"path":"a.png","text":"t","mode":"fast","precision":"w8-body-kv-q8"}"#,
        r#"{"path":"b.png","text":"t","mode":"near-exact","precision":"w16-body-kv-q16","escalated_from":{"mode":"fast"}}"#,
    ]
    .map(|record| line_with_options(&serde_json::from_str(record).unwrap(), &fixed))
    .concat();
    let existing = scan_output(&text);
    let fast_rtn = this_run(Some(Mode::Fast), "w8-body-kv-q8", None, &fixed, None, true);
    assert_eq!(resume_warning(&existing, &fast_rtn), None);
    let near_exact = this_run(Some(Mode::NearExact), "w16-body-kv-q16", None, &fixed, None, false);
    let warning = resume_warning(&existing, &near_exact).unwrap();
    assert!(
        warning.contains(
            "this run, near-exact (w16-body-kv-q16): 1 escalated from fast, 1 in fast (w8-body-kv-q8, round-to-nearest)"
        ),
        "{warning}"
    );
    // Same mode, another precision (for example exact mode's labels).
    assert!(resume_warning(&existing, &this_run(Some(Mode::Fast), "fp32", None, &fixed, None, true)).is_some());
    // The GPTQ overlay against round-to-nearest, and routing: the
    // legacy escalated record has no plan to compare.
    let gptq = this_run(
        Some(Mode::Fast),
        "w8-body-kv-q8",
        Some("0123456789abcdef"),
        &fixed,
        None,
        true,
    );
    let warning = resume_warning(&existing, &gptq).unwrap();
    assert!(
        warning.contains("fast (w8-body-kv-q8, overlay 0123456789ab): 1 in fast (w8-body-kv-q8, round-to-nearest);"),
        "{warning}"
    );
    let routed = this_run(Some(Mode::Fast), "w8-body-kv-q8", None, &auto, None, true);
    let warning = resume_warning(&existing, &routed).unwrap();
    assert!(warning.contains(": 1 escalated from fast, 1 in fast ("), "{warning}");
    // Records name their overlay in `plan` and their route in `route`.
    let existing = scan_output(&line_with_options(
        &serde_json::from_str(concat!(
            r#"{"path":"c.png","text":"t","mode":"fast","precision":"w8-body-kv-q8","#,
            r#""plan":{"overlay_sha256":"0123456789abcdef"},"route":{"max_dimension":768}}"#
        ))
        .unwrap(),
        &auto,
    ));
    let gptq_routed = this_run(
        Some(Mode::Fast),
        "w8-body-kv-q8",
        Some("0123456789abcdef"),
        &auto,
        None,
        true,
    );
    assert_eq!(resume_warning(&existing, &gptq_routed), None);
    let warning = resume_warning(&existing, &gptq).unwrap();
    assert!(warning.ends_with("1 in fast (w8-body-kv-q8, overlay 0123456789ab, --max-dimension auto); --resume skips their pages, it does not reread them"), "{warning}");
    // An edited record's digest that is not hex is shortened by
    // characters, not bytes.
    let existing = scan_output(&line_with_options(
        &serde_json::from_str(&format!(
            r#"{{"path":"d.png","text":"t","mode":"fast","precision":"w8-body-kv-q8","plan":{{"overlay_sha256":"a{}"}}}}"#,
            "é".repeat(12)
        )).unwrap(),
        &fixed,
    ));
    let warning = resume_warning(&existing, &gptq).unwrap();
    let shown = format!("1 in fast (w8-body-kv-q8, overlay a{})", "é".repeat(11));
    assert!(warning.contains(&shown), "{warning}");
}

/// Records carry the options their run asked for, so a resume notices
/// another margin crop or padding, another fixed size and another cap.
#[test]
fn a_resume_with_other_options_warns() {
    let fixed = GenerationOptions {
        fit_budget: true,
        ..GenerationOptions::default()
    };
    let with = |change: &dyn Fn(&mut GenerationOptions)| {
        let mut options = fixed.clone();
        change(&mut options);
        options
    };
    let cropped = with(&|options| options.crop_margins = Some(24));
    let page = result("t");
    let text: String = [(&fixed, "a.png"), (&cropped, "b.png"), (&cropped, "c.png")]
        .iter()
        .map(|(options, path)| record_line(Path::new(path), 0, Ok(&page), Some(options)).unwrap() + "\n")
        .collect();
    let existing = scan_output(&text);
    let run = |options: &GenerationOptions| {
        let this = this_run(Some(Mode::NearExact), "w16-body-kv-q16", None, options, None, false);
        resume_warning(&existing, &this)
    };
    let warning = run(&fixed).unwrap();
    assert!(
        warning
            .contains("this run, near-exact (w16-body-kv-q16): 2 in near-exact (w16-body-kv-q16, --crop-margins=24);"),
        "{warning}"
    );
    let warning = run(&cropped).unwrap();
    assert!(warning.contains(": 1 in near-exact (w16-body-kv-q16);"), "{warning}");
    for other in [
        with(&|options| options.crop_margins = Some(40)),
        with(&|options| options.max_dimension = 1024),
        with(&|options| {
            options.max_new_tokens = 24;
            options.fit_budget = false;
        }),
    ] {
        // Every record ran otherwise than this run.
        let warning = run(&other).unwrap();
        assert!(
            warning
                .contains(": 1 in near-exact (w16-body-kv-q16), 2 in near-exact (w16-body-kv-q16, --crop-margins=24);"),
            "{warning}"
        );
    }
    let flags = run(&with(&|options| {
        options.max_dimension = 1024;
        options.min_dimension = 32;
        options.max_new_tokens = 24;
        options.fit_budget = false;
    }))
    .unwrap();
    assert!(
        flags.contains(
            "this run, near-exact (w16-body-kv-q16, --max-new-tokens 24, --min-dimension 32, --max-dimension 1024):"
        ),
        "{flags}"
    );
    // A record without options matches no run.
    let bare =
        scan_output("{\"path\":\"d.png\",\"text\":\"t\",\"mode\":\"near-exact\",\"precision\":\"w16-body-kv-q16\"}\n");
    let this = this_run(Some(Mode::NearExact), "w16-body-kv-q16", None, &fixed, None, false);
    let warning = resume_warning(&bare, &this).unwrap();
    assert!(
        warning.contains(": 1 in near-exact (w16-body-kv-q16, no options);"),
        "{warning}"
    );
    // Standard (`auto`) and Adaptive (`adaptive`) routing policies warn when mixed.
    let std_routed = with(&|options| {
        options.route = true;
        options.route_policy = crate::router::RoutePolicy::Standard;
    });
    let adp_routed = with(&|options| {
        options.route = true;
        options.route_policy = crate::router::RoutePolicy::Adaptive;
    });
    let mut routed_page = page.clone();
    routed_page.route = Some(crate::router::Route {
        max_dimension: 1024,
        score_768: -1.0,
        score_1024: 1.0,
        line_height_px: 14.0,
        statistics_ms: 2.0,
        prune_patches: None,
        safety_net: None,
        margin64: None,
        expected_min_chars: None,
        multicol_tile: false,
        gutter_rescued: false,
    });
    let routed_text = record_line(Path::new("r.png"), 0, Ok(&routed_page), Some(&std_routed)).unwrap() + "\n";
    let routed_existing = scan_output(&routed_text);
    assert_eq!(
        resume_warning(
            &routed_existing,
            &this_run(Some(Mode::NearExact), "w16-body-kv-q16", None, &std_routed, None, false),
        ),
        None
    );
    let policy_warn = resume_warning(
        &routed_existing,
        &this_run(Some(Mode::NearExact), "w16-body-kv-q16", None, &adp_routed, None, false),
    )
    .unwrap();
    assert!(
        policy_warn.contains("--max-dimension adaptive") && policy_warn.contains("--max-dimension auto"),
        "{policy_warn}"
    );
    // W4 escalation matches its NearExact rerun cleanly despite W4 QAT `kv_q8_layers`,
    // and warns on unescalated W4 repetition stops.
    let w4_plan = serde_json::json!({
        "repetition_stop": true, "repetition_counting": true, "exp": "fast",
        "kv_cache": "q4r",
        "prefill": {"projection": "panel-i16-vnni", "attention": "bf16-static"},
        "escalation_prefill": {"projection": "panel-avx2", "attention": "avx512-wide-static"},
        "tuning": {"kv_q8_layers": 3}
    });
    let ne_rerun_plan = serde_json::json!({
        "repetition_stop": true, "repetition_counting": true, "exp": "fast",
        "kv_cache": "q16",
        "prefill": {"projection": "panel-avx2", "attention": "avx512-wide-static"},
        "tuning": {"kv_q8_layers": 0}
    });
    let w4_escalated_rec = serde_json::json!({
        "path": "w4_esc.png", "text": "t", "mode": "near-exact", "precision": "w16-body-kv-q16",
        "plan": ne_rerun_plan,
        "escalated_from": {
            "mode": "w4", "precision": "w4-body-kv-q4r", "overlay_sha256": "deadbeefcafe",
            "prefill": {"projection": "panel-i16-vnni", "attention": "bf16-static"}
        }
    });
    let w4_loop_rec = serde_json::json!({
        "path": "w4_loop.png", "text": "t", "mode": "w4", "precision": "w4-body-kv-q4r",
        "finish_reason": "repetition",
        "plan": {
            "repetition_stop": true, "repetition_counting": true, "exp": "fast",
            "kv_cache": "q4r",
            "prefill": {"projection": "panel-i16-vnni", "attention": "bf16-static"},
            "escalation_prefill": {"projection": "panel-avx2", "attention": "avx512-wide-static"},
            "overlay_sha256": "deadbeefcafe",
            "tuning": {"kv_q8_layers": 3}
        }
    });
    let w4_existing =
        scan_output(&(line_with_options(&w4_escalated_rec, &fixed) + &line_with_options(&w4_loop_rec, &fixed)));
    let w4_this = this_run(
        Some(Mode::W4),
        "w4-body-kv-q4r",
        Some("deadbeefcafe"),
        &fixed,
        Kernels::from_plan(&w4_plan),
        true,
    );
    assert_eq!(resume_warning(&w4_existing, &w4_this), None);
    let w4_esc_warn = escalation_warning(&w4_existing).unwrap();
    assert!(
        w4_esc_warn.contains("1 w4-mode record that the repetition stop ended and that was not reread"),
        "{w4_esc_warn}"
    );
}

/// Wrap a JSON record value with serialized `options` so `scan_output` parses `Settings`.
fn line_with_options(record: &Value, options: &GenerationOptions) -> String {
    let mut obj = record.as_object().unwrap().clone();
    obj.insert("options".to_owned(), serde_json::to_value(options).unwrap());
    format!("{}\n", Value::Object(obj))
}

#[test]
fn w4_recovery_distinguishes_packed_tensors_from_the_same_overlay() {
    let options = GenerationOptions::default();
    for (mode, precision) in [(Some(Mode::W4), "w4-body-kv-q4r"), (None, "w4-body-kv-q8")] {
        let record = serde_json::json!({
            "path": "p1.png", "text": "w4 text", "mode": mode.map(Mode::label),
            "precision": precision,
            "plan": {"packed_tensors_sha256": "old-tensors", "overlay_sha256": "same-overlay"}
        });
        let existing = scan_output(&line_with_options(&record, &options));
        let saved = existing.runs.keys().next().unwrap();
        let current = this_run(mode, precision, Some("same-overlay"), &options, None, false);
        assert!(saved.matches(&current.clone().with_packed_tensors_sha256(Some("old-tensors"))));
        assert!(!saved.matches(&current.with_packed_tensors_sha256(Some("new-tensors"))));
    }
}

#[test]
fn w4_adaptive_escalate_mixed_ladder_records_resume_without_warnings() {
    let adaptive = GenerationOptions {
        fit_budget: true,
        route: true,
        route_policy: RoutePolicy::Adaptive,
        crop_margins: Some(24),
        ..GenerationOptions::default()
    };
    let w4_plan = serde_json::json!({
        "mode": "w4",
        "repetition_stop": true, "repetition_counting": true, "exp": "fast",
        "kv_cache": "q4r",
        "prefill": {"projection": "panel-i16-vnni", "attention": "bf16-static"},
        "escalation_prefill": {"projection": "panel-avx2", "attention": "avx512-wide-static"},
        "overlay_sha256": "w4qat00112233",
        "tuning": {"kv_q8_layers": 3, "routed_margin_floor": 3.0, "strict_digits": 10}
    });
    let fast_plan = serde_json::json!({
        "mode": "fast",
        "repetition_stop": true, "repetition_counting": true, "exp": "fast",
        "kv_cache": "q8",
        "prefill": {"projection": "panel-i16-vnni", "attention": "bf16-static"},
        "escalation_prefill": {"projection": "panel-avx2", "attention": "avx512-wide-static"},
        "overlay_sha256": "fastgptq9988",
        "tuning": {"kv_q8_layers": 0}
    });
    let near_plan = serde_json::json!({
        "mode": "near-exact",
        "repetition_stop": true, "repetition_counting": true, "exp": "fast",
        "kv_cache": "q16",
        "prefill": {"projection": "panel-avx2", "attention": "avx512-wide-static"},
        "tuning": {"kv_q8_layers": 0}
    });

    let rec_w4_eos = serde_json::json!({
        "path": "p1.png", "text": "ok", "mode": "w4", "precision": "w4-body-kv-q4r",
        "finish_reason": "eos",
        "route": {"max_dimension": 768, "score_768": 0.9, "score_1024": 0.9, "line_height_px": 14.0, "statistics_ms": 1.0},
        "plan": w4_plan
    });
    let rec_w4_to_fast = serde_json::json!({
        "path": "p2.png", "text": "ok", "mode": "fast", "precision": "w8-body-kv-q8",
        "finish_reason": "eos",
        "route": {"max_dimension": 1024, "score_768": 0.5, "score_1024": 0.9, "line_height_px": 14.0, "statistics_ms": 1.0},
        "plan": fast_plan,
        "escalated_from": {
            "mode": "w4", "finish_reason": "repetition", "output_tokens": 120, "total_ms": 50.0,
            "precision": "w4-body-kv-q4r", "overlay_sha256": "w4qat00112233",
            "prefill": {"projection": "panel-i16-vnni", "attention": "bf16-static"},
            "routed_margin_floor": 3.0, "strict_digits": 10
        }
    });
    let rec_w4_to_near = serde_json::json!({
        "path": "p3.png", "text": "ok", "mode": "near-exact", "precision": "w16-body-kv-q16",
        "finish_reason": "eos",
        "route": {"max_dimension": 1024, "score_768": 0.5, "score_1024": 0.9, "line_height_px": 14.0, "statistics_ms": 1.0},
        "plan": near_plan,
        "escalated_from": {
            "mode": "w4", "finish_reason": "repetition", "output_tokens": 140, "total_ms": 60.0,
            "precision": "w4-body-kv-q4r", "overlay_sha256": "w4qat00112233",
            "prefill": {"projection": "panel-i16-vnni", "attention": "bf16-static"},
            "routed_margin_floor": 3.0, "strict_digits": 10
        }
    });

    let text = [
        line_with_options(&rec_w4_eos, &adaptive),
        line_with_options(&rec_w4_to_fast, &adaptive),
        line_with_options(&rec_w4_to_near, &adaptive),
    ]
    .concat();
    let existing = scan_output(&text);
    assert_eq!(existing.done.len(), 3);
    assert_eq!((existing.unescalated, existing.unescalated_w4), (0, 0));
    assert_eq!(escalation_warning(&existing), None);

    let w4_this = this_run(
        Some(Mode::W4),
        "w4-body-kv-q4r",
        Some("w4qat00112233"),
        &adaptive,
        Kernels::from_plan(&w4_plan),
        true,
    )
    .with_w4_rereads(true, 0);
    assert_eq!(resume_warning(&existing, &w4_this), None);

    let unavailable = w4_this.clone().with_w4_rereads(false, 0);
    let warning = resume_warning(&existing, &unavailable).unwrap();
    assert!(
        warning.contains("1 escalated from w4") && warning.contains("reread in fast"),
        "{warning}"
    );
    assert!(!warning.contains("reread in near-exact"), "{warning}");

    let mut direct_to_near = rec_w4_to_near.clone();
    direct_to_near["escalated_from"]["fast_available"] = false.into();
    let direct = scan_output(&line_with_options(&direct_to_near, &adaptive));
    assert_eq!(resume_warning(&direct, &unavailable), None);
    let warning = resume_warning(&direct, &w4_this).unwrap();
    assert!(
        warning.contains("reread in near-exact") && warning.contains("Fast unavailable"),
        "{warning}"
    );

    // The primary already uses this mask from QAT. Only the NearExact
    // reread changes when the caller explicitly requests it.
    let explicit_mask = w4_this.clone().with_w4_rereads(true, 3);
    let warning = resume_warning(&existing, &explicit_mask).unwrap();
    assert!(
        warning.contains("1 escalated from w4") && warning.contains("reread in near-exact"),
        "{warning}"
    );
    assert!(!warning.contains("reread in fast"), "{warning}");

    // Changes to primary thresholds also apply to records with a reread.
    let mut changed_plan = w4_plan.clone();
    changed_plan["tuning"]["strict_digits"] = 6.into();
    changed_plan["tuning"]["routed_margin_floor"] = 1.5.into();
    let changed_this = this_run(
        Some(Mode::W4),
        "w4-body-kv-q4r",
        Some("w4qat00112233"),
        &adaptive,
        Kernels::from_plan(&changed_plan),
        true,
    )
    .with_w4_rereads(true, 0);
    let tune_warn = resume_warning(&existing, &changed_this).expect("changed strict_digits/floor must warn");
    assert!(tune_warn.contains("--tune routed-margin-floor=1.5"), "{tune_warn}");
    assert!(tune_warn.contains("--tune strict-digits=6"), "{tune_warn}");
    assert_eq!(tune_warn.matches("1 escalated from w4").count(), 2, "{tune_warn}");

    // Display ignores `final_mode`, and disabling `--escalate` warns only on escalated pages.
    let no_escalate = Run {
        escalate: false,
        ..w4_this.clone()
    };
    let warning = resume_warning(&existing, &no_escalate).expect("disabling --escalate must warn");
    assert!(warning.contains("escalated from w4"), "{warning}");
    assert!(!warning.contains(" in w4 ("), "{warning}");

    // Changing W4 overlay warns on all 3 records.
    let other_overlay = this_run(
        Some(Mode::W4),
        "w4-body-kv-q4r",
        Some("different0000"),
        &adaptive,
        Kernels::from_plan(&w4_plan),
        true,
    );
    let warning = resume_warning(&existing, &other_overlay).expect("changed W4 overlay must warn");
    assert!(
        warning.contains("1 in w4 (") && warning.contains("escalated from w4"),
        "{warning}"
    );

    // Unescalated W4 `strict_digits` and `premature_eos` records are counted in `Existing`
    // and surface via `escalation_warning` when resuming with `--escalate`.
    let unesc_digits = serde_json::json!({
        "path": "p_digits.png", "text": "<table><tr><td>12.34</td></tr></table>",
        "mode": "w4", "precision": "w4-body-kv-q4r", "finish_reason": "eos",
        "low_margin_digits": 11, "plan": w4_plan
    });
    let unesc_eos = serde_json::json!({
        "path": "p_short.png", "text": "Column one only",
        "mode": "w4", "precision": "w4-body-kv-q4r", "finish_reason": "eos",
        "route": {"max_dimension": 1280, "expected_min_chars": 4000},
        "plan": w4_plan
    });
    let unesc_scan =
        scan_output(&(line_with_options(&unesc_digits, &adaptive) + &line_with_options(&unesc_eos, &adaptive)));
    assert_eq!(
        (
            unesc_scan.unescalated,
            unesc_scan.unescalated_w4,
            unesc_scan.unescalated_eos
        ),
        (2, 2, 2)
    );
    let esc_warn = escalation_warning(&unesc_scan).expect("unescalated W4 EOS triggers must warn");
    assert!(esc_warn.contains("2 w4-mode records"), "{esc_warn}");
}
