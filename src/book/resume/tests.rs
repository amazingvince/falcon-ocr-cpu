//! Output recovery and resume comparisons, including escalated records.
use super::*;
use crate::book::{append, record_line, test_result as result};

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
    assert_eq!(existing, Existing::default());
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
    assert!(w4_esc_warn.contains("1 w4-mode records"), "{w4_esc_warn}");
}

/// The FP32 tiles' softmax is a runner choice: records with the static
/// softmax (either tile width) match only runs with it. A fast run's own
/// BF16 records ignore `prefill-softmax-fp32`, but its escalated ones reran
/// on the FP32 tiles with a 16-bit body's softmax (static unless the knob
/// says online, also where the fast run's own FP32 tiles are online) and
/// match only runs that would rerun them alike.
#[test]
fn a_resume_compares_the_fp32_softmax() {
    // `fp32` is the plan's `prefill_softmax_fp32`: `None` serializes as the
    // default's null.
    let plan = |attention: &str, fp32: Option<&str>| {
        serde_json::json!({
            "repetition_stop": true, "repetition_counting": true, "exp": "fast",
            "prefill": {"projection": "panel-avx2", "attention": attention},
            "escalation_prefill": {
                "projection": "panel-avx2",
                "attention": if fp32 == Some("online") { "avx2" } else { "avx2-static" }
            },
            "tuning": {"decode_fast_exp": null, "prefill_softmax_fp32": fp32}
        })
    };
    let record = |attention: &str, fp32: Option<&str>| {
        serde_json::json!({
            "path": "a.png", "text": "t", "mode": "fast", "precision": "w8-body-kv-q8",
            "plan": plan(attention, fp32)
        })
    };
    let fixed = GenerationOptions {
        fit_budget: true,
        ..GenerationOptions::default()
    };
    let warning = |record: &Value, attention: &str, fp32: Option<&str>| {
        let existing = scan_output(&line_with_options(record, &fixed));
        let kernels = Kernels::from_plan(&plan(attention, fp32));
        resume_warning(
            &existing,
            &this_run(Some(Mode::Fast), "w8-body-kv-q8", None, &fixed, kernels, true),
        )
    };
    let (fixed_static, online) = (Some("static"), Some("online"));
    for (saved, current, matches) in [
        (
            ("avx2-static", fixed_static),
            ("avx512-wide-static", fixed_static),
            true,
        ),
        (
            ("avx512-wide-static", fixed_static),
            ("avx2-static", fixed_static),
            true,
        ),
        (("avx2-static", fixed_static), ("avx2", online), false),
        (("avx512-wide", online), ("avx512-wide-static", fixed_static), false),
        (("bf16-static", online), ("bf16-static", fixed_static), true),
        (("bf16", fixed_static), ("bf16", online), true),
        // Fast mode's FP32 fallback stays online by default.
        (("avx512-wide", online), ("avx2", None), true),
        (("bf16-static", None), ("bf16-static", online), true),
    ] {
        let found = warning(&record(saved.0, saved.1), current.0, current.1);
        assert_eq!(found.is_none(), matches, "{saved:?} against {current:?}: {found:?}");
    }
    let found = warning(&record("avx2", online), "avx2-static", fixed_static).unwrap();
    assert!(found.contains("fp32-static attention"), "{found}");
    // (record's rerun, its knob, the rerun's static softmax).
    for (rerun, knob, rerun_static) in [
        ("avx512-wide-static", fixed_static, true),
        ("avx2", online, false),
        ("avx512-wide-static", None, true),
    ] {
        let mut escalated = record(rerun, knob);
        escalated["mode"] = "near-exact".into();
        escalated["precision"] = "w16-body-kv-q16".into();
        escalated["escalated_from"] = serde_json::json!({"mode": "fast"});
        // (fast run's attention, its knob, its rerun's static softmax).
        for (attention, fp32, reruns_static) in [
            ("bf16-static", fixed_static, true),
            ("bf16", fixed_static, true),
            ("avx2-static", fixed_static, true),
            ("bf16-static", online, false),
            ("avx512-wide", online, false),
            ("bf16-static", None, true),
            ("avx512-wide", None, true),
        ] {
            let found = warning(&escalated, attention, fp32);
            assert_eq!(
                found.is_none(),
                reruns_static == rerun_static,
                "rerun {rerun} against {attention} {fp32:?}: {found:?}"
            );
        }
    }
    let mut escalated = record("avx2", online);
    escalated["mode"] = "near-exact".into();
    escalated["precision"] = "w16-body-kv-q16".into();
    escalated["escalated_from"] = serde_json::json!({"mode": "fast"});
    let found = warning(&escalated, "avx512-wide", None).unwrap();
    assert!(found.contains("fp32-static attention for escalated pages"), "{found}");
    // Older records do not predict reruns. A current plan carries the
    // resolver's answer even when its fast body uses GEMM projections.
    let mut older = plan("bf16-static", online);
    older.as_object_mut().unwrap().remove("escalation_prefill");
    assert_eq!(Kernels::from_plan(&older).unwrap().escalation_attention, None);
    let mut mixed = plan("avx2", None);
    mixed["prefill"]["projection"] = "gemm-f32".into();
    assert_eq!(
        Kernels::from_plan(&mixed).unwrap().escalation_attention.as_deref(),
        Some("fp32-static")
    );
}

/// Plans record whether the repetition stop ends counting loops. A record
/// whose plan predates the field ran a stop without this build's counting
/// rule, so it warns when resumed with the stop on; with the stop off on
/// both sides, neither ran it.
#[test]
fn a_resume_tells_a_stop_without_counting_loops_apart() {
    let fixed = GenerationOptions {
        fit_budget: true,
        ..GenerationOptions::default()
    };
    let plan = |stop: bool, counting: Option<bool>| {
        let mut plan = serde_json::json!({
            "repetition_stop": stop, "exp": "fast",
            "prefill": {"projection": "panel-avx2", "attention": "avx2"},
            "tuning": {"decode_fast_exp": null}
        });
        if let Some(counting) = counting {
            plan["repetition_counting"] = counting.into();
        }
        plan
    };
    let warning = |saved: Value, current: Value| {
        let record = serde_json::json!({
            "path": "a.png", "text": "t", "mode": "fast", "precision": "w8-body-kv-q8", "plan": saved
        });
        let kernels = Kernels::from_plan(&current);
        resume_warning(
            &scan_output(&line_with_options(&record, &fixed)),
            &this_run(Some(Mode::Fast), "w8-body-kv-q8", None, &fixed, kernels, true),
        )
    };
    let found = warning(plan(true, None), plan(true, Some(true))).expect("an older stop must warn");
    let shown = "1 in fast (w8-body-kv-q8, round-to-nearest, repetition stop without counting loops);";
    assert!(found.contains(shown), "{found}");
    assert_eq!(warning(plan(true, Some(true)), plan(true, Some(true))), None);
    assert_eq!(warning(plan(false, None), plan(false, Some(false))), None);
    assert!(warning(plan(true, Some(true)), plan(false, Some(false))).is_some());
}

/// Records written on aarch64 by a build that labelled the NEON FP32
/// panels `panel-avx2` resume under `panel-neon` without a warning: both are
/// the FP32 projection kind.
#[test]
fn an_aarch64_record_with_the_older_fp32_panel_label_resumes_quietly() {
    use crate::kernels::PrefillProjection::{self, PanelAvx2, PanelNeon};
    let options = GenerationOptions::default();
    let plan = |projection: PrefillProjection| {
        let prefill = serde_json::json!({"projection": projection, "attention": "neon"});
        serde_json::json!({
            "repetition_stop": true, "repetition_counting": true, "exp": "fast",
            "prefill": prefill, "escalation_prefill": prefill, "tuning": {"decode_fast_exp": null}
        })
    };
    let (saved, current) = (plan(PanelAvx2), plan(PanelNeon));
    assert_eq!(current["prefill"]["projection"], "panel-neon");
    let kernels = Kernels::from_plan(&current);
    assert_eq!(Kernels::from_plan(&saved), kernels);
    for (mode, precision) in [(Mode::NearExact, "w16-body-kv-q16"), (Mode::Fast, "w8-body-kv-q8")] {
        let record = serde_json::json!({
            "path": "a.png", "text": "t", "mode": mode.label(), "precision": precision, "plan": saved
        });
        let existing = scan_output(&line_with_options(&record, &options));
        let this = this_run(
            Some(mode),
            precision,
            None,
            &options,
            kernels.clone(),
            mode == Mode::Fast,
        );
        assert_eq!(resume_warning(&existing, &this), None, "{precision}");
    }
}

/// Records' plans hold the runner's token-changing choices: a resume
/// with another repetition stop, exp or prefill rounding warns, and the
/// AVX2 and AVX-512 FP32 tiles, which agree bitwise, count as one.
#[test]
fn a_resume_with_other_runner_choices_warns() {
    // Plans without `prefill_softmax_fp32` predate the knob: their FP32
    // tiles and their near-exact reruns ran the online softmax.
    let plan = |repetition_stop: bool, exp: &str, attention: &str, projection: &str| {
        serde_json::json!({
            "repetition_stop": repetition_stop, "repetition_counting": repetition_stop, "exp": exp,
            "prefill": {"projection": projection, "attention": attention},
            "escalation_prefill": {
                "projection": "panel-avx2",
                "attention": if matches!(attention, "neon" | "scalar") { attention } else { "avx2" }
            },
            "tuning": {"decode_fast_exp": null}
        })
    };
    let fixed = GenerationOptions {
        fit_budget: true,
        ..GenerationOptions::default()
    };
    let record = serde_json::json!({
        "path": "a.png", "text": "t", "mode": "fast", "precision": "w8-body-kv-q8",
        "plan": plan(true, "fast", "avx512-wide", "panel-avx2")
    });
    let existing = scan_output(&line_with_options(&record, &fixed));
    let run = |plan: Value| {
        let this = this_run(
            Some(Mode::Fast),
            "w8-body-kv-q8",
            None,
            &fixed,
            Kernels::from_plan(&plan),
            true,
        );
        resume_warning(&existing, &this)
    };
    assert_eq!(run(plan(true, "fast", "avx2", "panel-avx2")), None);
    let mut pinned = plan(true, "fast", "avx2", "panel-avx2");
    pinned["tuning"]["decode_fast_exp"] = true.into();
    for (other, flag) in [
        (plan(false, "fast", "avx2", "panel-avx2"), "--stop-repetition=false"),
        (plan(true, "exact", "avx2", "panel-avx2"), "--exp exact"),
        (plan(true, "fast", "bf16", "panel-avx2"), "BF16 attention"),
        (plan(true, "fast", "neon", "panel-avx2"), "neon attention"),
        (plan(true, "fast", "avx2", "panel-bf16"), "BF16 projections"),
        (plan(true, "fast", "avx2", "panel-i16-vnni"), "INT16 projections"),
        (plan(true, "fast", "avx2", "panel-i16-avx2"), "INT16 projections"),
        (pinned, "--tune decode-exp=fast"),
    ] {
        let warning = run(other).unwrap();
        assert!(
            warning.contains(&format!(
                "this run, fast (w8-body-kv-q8, round-to-nearest, {flag}): 1 in fast (w8-body-kv-q8, round-to-nearest);"
            )),
            "{warning}"
        );
    }
    // Projections compare by kind: the INT16 VNNI and AVX2 kernels agree
    // bitwise, and a record written with the removed BF16 panels matches
    // no current run.
    for (saved, current, matches) in [
        ("panel-i16-vnni", "panel-i16-avx2", true),
        ("panel-i16-avx2", "panel-i16-vnni", true),
        ("panel-bf16", "panel-avx2", false),
        ("panel-bf16", "panel-i16-vnni", false),
        ("panel-bf16", "panel-i16-avx2", false),
        ("panel-avx2", "panel-i16-vnni", false),
        ("panel-i16-avx2", "panel-avx2", false),
    ] {
        let mut kind = record.clone();
        kind["plan"] = plan(true, "fast", "avx2", saved);
        let existing = scan_output(&line_with_options(&kind, &fixed));
        let this = this_run(
            Some(Mode::Fast),
            "w8-body-kv-q8",
            None,
            &fixed,
            Kernels::from_plan(&plan(true, "fast", "avx2", current)),
            true,
        );
        let warning = resume_warning(&existing, &this);
        assert_eq!(warning.is_none(), matches, "{saved} against {current}: {warning:?}");
    }
    // Escalation keeps the near-exact plan. Its FP32 prefill is
    // expected even when fast mode uses BF16 attention or INT16
    // projections, but exp, the stop and pinned decode exp still have to
    // agree with the resumed run. A record that does not name its fast
    // attempt's prefill matches a run with any.
    let mut escalated = record.clone();
    escalated["mode"] = "near-exact".into();
    escalated["precision"] = "w16-body-kv-q16".into();
    escalated["escalated_from"] = serde_json::json!({"mode": "fast"});
    let existing = scan_output(&line_with_options(&escalated, &fixed));
    assert_eq!(
        existing.runs.keys().next().unwrap().kernels,
        Kernels::from_plan(&escalated["plan"])
    );
    let resumed = |plan: Value| {
        this_run(
            Some(Mode::Fast),
            "w8-body-kv-q8",
            None,
            &fixed,
            Kernels::from_plan(&plan),
            true,
        )
    };
    for attention in ["avx2", "avx512-wide", "bf16", "bf16-static"] {
        for projection in ["panel-avx2", "panel-bf16", "panel-i16-vnni", "panel-i16-avx2"] {
            assert_eq!(
                resume_warning(&existing, &resumed(plan(true, "fast", attention, projection))),
                None
            );
        }
    }
    // One that names them matches only runs whose prefill kinds are its
    // fast attempt's (the INT16 kernels agree bitwise): a fast run with
    // other kernels would have reached the page otherwise.
    let mut named = escalated.clone();
    named["escalated_from"]["prefill"] =
        serde_json::json!({"projection": "panel-i16-vnni", "attention": "bf16-static"});
    let existing_named = scan_output(&line_with_options(&named, &fixed));
    for (attention, projection, matches) in [
        ("bf16-static", "panel-i16-vnni", true),
        ("bf16-static", "panel-i16-avx2", true),
        ("bf16", "panel-i16-vnni", false),
        ("bf16-static", "panel-avx2", false),
        ("avx512-wide", "panel-avx2", false),
    ] {
        let warning = resume_warning(&existing_named, &resumed(plan(true, "fast", attention, projection)));
        assert_eq!(warning.is_none(), matches, "{attention} {projection}: {warning:?}");
        if let Some(warning) = warning {
            let shown = "1 escalated from fast (fast attempt: bf16-static attention and INT16 projections);";
            assert!(warning.contains(shown), "{warning}");
        }
    }
    let mut pinned = plan(true, "fast", "bf16", "panel-avx2");
    pinned["tuning"]["decode_fast_exp"] = true.into();
    for other in [
        plan(false, "fast", "bf16", "panel-avx2"),
        plan(true, "exact", "bf16", "panel-avx2"),
        plan(true, "fast", "neon", "panel-avx2"),
        plan(true, "fast", "scalar", "panel-avx2"),
        pinned,
    ] {
        assert!(resume_warning(&existing, &resumed(other)).is_some());
    }
    escalated["plan"]["exp"] = "exact".into();
    let existing = scan_output(&line_with_options(&escalated, &fixed));
    assert_eq!(
        resume_warning(&existing, &resumed(plan(true, "exact", "bf16", "panel-avx2"))),
        None
    );
    let warning = resume_warning(&existing, &resumed(plan(true, "fast", "bf16", "panel-avx2"))).unwrap();
    assert!(warning.contains("1 escalated from fast (--exp exact)"), "{warning}");
    // Plans also name the decoder and the effective split-cache chunking.
    // Explicit defaults match automatic choices; compact caches do not
    // use the split-cache knob at all.
    for (cache, default_chunks) in [
        ("f32-compact", None),
        ("f32-split", Some(1)),
        ("q16", Some(4)),
        ("q8", Some(4)),
        ("q8r", Some(4)),
        ("q4r", Some(4)),
    ] {
        let mut saved = record.clone();
        saved["path"] = "page.jpg".into();
        saved["plan"]["kv_cache"] = cache.into();
        saved["plan"]["image_decoder"] = "libjpeg-turbo (Pillow-exact)".into();
        let compare = |saved: &Value, current: &Value| {
            resume_warning(
                &scan_output(&line_with_options(saved, &fixed)),
                &resumed(current.clone()),
            )
        };
        let mut current = saved["plan"].clone();
        assert_eq!(compare(&saved, &current), None);
        current["image_decoder"] = "image-rs (not Pillow-exact)".into();
        let warning = compare(&saved, &current).expect("a changed decoder must warn");
        assert!(
            warning.contains("image-rs") && warning.contains("libjpeg-turbo"),
            "{warning}"
        );
        current = saved["plan"].clone();
        current["tuning"]["split_chunks"] = default_chunks.into();
        assert_eq!(compare(&saved, &current), None, "{cache}: explicit default");
        let different = if default_chunks == Some(4) { 1 } else { 4 };
        current["tuning"]["split_chunks"] = different.into();
        let warning = compare(&saved, &current);
        assert_eq!(warning.is_some(), default_chunks.is_some(), "{cache}: {warning:?}");
        if let Some(warning) = warning {
            assert!(
                warning.contains(&format!("--tune split-chunks={different}")),
                "{warning}"
            );
        }
        // A saved override must also warn when resuming with defaults.
        let automatic = saved["plan"].clone();
        saved["plan"] = current;
        assert_eq!(compare(&saved, &automatic).is_some(), default_chunks.is_some());
    }
    // The same metadata survives successful escalation to a 16-bit body.
    escalated["plan"]["exp"] = "fast".into();
    escalated["plan"]["kv_cache"] = "q16".into();
    escalated["plan"]["image_decoder"] = "libjpeg-turbo (Pillow-exact)".into();
    let existing = scan_output(&line_with_options(&escalated, &fixed));
    let mut current = escalated["plan"].clone();
    current["kv_cache"] = "q8".into();
    current["prefill"]["attention"] = "bf16".into();
    current["tuning"]["split_chunks"] = 4.into();
    assert_eq!(resume_warning(&existing, &resumed(current.clone())), None);
    current["tuning"]["split_chunks"] = 1.into();
    assert!(resume_warning(&existing, &resumed(current.clone())).is_some());
    current["tuning"]["split_chunks"] = 4.into();
    current["image_decoder"] = "image-rs (not Pillow-exact)".into();
    assert!(resume_warning(&existing, &resumed(current)).is_some());
    // A runner's own plan reads the same way.
    let facts = crate::auto::ModelFacts {
        source: crate::WeightsSource::Checkpoint {
            dir: "model".into(),
            overlay: None,
            rtn: true,
        },
        profile: crate::quant::Profile::W8_BODY_KV_Q8,
        config: serde_json::from_str(include_str!("../../../tests/fixtures/model-config.json")).unwrap(),
        body_bits: Some(8),
        qat_overlay: None,
        weights_sha256: None,
        packed_tensors_sha256: None,
        unverified_weights: false,
        overlay_sha256: None,
        exception_bytes: 0,
        i16_misfit: false,
        output_bf16: false,
    };
    let config = crate::RunnerConfig {
        repetition_stop: false,
        exp: crate::ExpMode::Exact,
        ..crate::RunnerConfig::default()
    };
    let resolved = crate::Resolved::new(crate::HostInfo::detect(), &config, &facts, Path::new("model"));
    let kernels = Kernels::of(&resolved).unwrap();
    assert_eq!(
        (
            kernels.repetition_stop,
            kernels.repetition_counting,
            kernels.exp.as_str()
        ),
        (false, false, "exact")
    );
    // This build's stop always ends counting loops too.
    let stopping = crate::Resolved::new(
        crate::HostInfo::detect(),
        &crate::RunnerConfig::default(),
        &facts,
        Path::new("model"),
    );
    assert!(Kernels::of(&stopping).unwrap().repetition_counting);
    assert!(["fp32", "bf16", "bf16-static", "neon", "scalar"].contains(&kernels.attention.as_str()));
    // Its near-exact reruns take the 16-bit body's default plan, which is
    // what a near-exact runner on this host plans.
    let near_exact = crate::auto::ModelFacts {
        profile: crate::quant::Profile::W16_BODY_KV_Q16,
        body_bits: Some(16),
        ..facts.clone()
    };
    let rerun = Kernels::of(&crate::Resolved::new(
        crate::HostInfo::detect(),
        &config,
        &near_exact,
        Path::new("model"),
    ))
    .unwrap();
    assert_eq!(rerun.escalation_attention, None);
    let expected = kernels.escalation_attention.as_ref().unwrap_or(&kernels.attention);
    assert_eq!(&rerun.attention, expected);
    // Fast mode's INT16 projections where this host runs them.
    let i16 = matches!(
        resolved.prefill.projection,
        crate::kernels::PrefillProjection::PanelI16Vnni | crate::kernels::PrefillProjection::PanelI16Avx2
    );
    assert_eq!(kernels.projection, if i16 { "i16" } else { "fp32" });
    assert_eq!(kernels.split_chunks, Some(4));
    assert_eq!(kernels.image_decoder.as_deref(), Some(resolved.image_decoder.as_str()));
    // A partial overlay makes the fast body mixed and selects GEMM, but
    // the near-exact rerun still has a uniform 16-bit body. Its own output
    // must match the run that produced it. Fast's Q8 cache does not accept
    // a mixed-layer mask.
    let config = crate::RunnerConfig::default();
    config.validate().unwrap();
    config
        .tuning
        .check_kv_layers(facts.profile.kv, facts.config.n_layers)
        .unwrap();
    for body_bits in [Some(8), None] {
        let fast = crate::Resolved::new(
            crate::HostInfo::detect(),
            &config,
            &crate::auto::ModelFacts {
                body_bits,
                ..facts.clone()
            },
            Path::new("model"),
        );
        let near = crate::Resolved::new(crate::HostInfo::detect(), &config, &near_exact, Path::new("model"));
        let record = serde_json::json!({
            "path": "mixed.png", "text": "t", "mode": "near-exact",
            "precision": "w16-body-kv-q16", "plan": near,
            "escalated_from": {"mode": "fast", "prefill": fast.prefill}
        });
        let existing = scan_output(&line_with_options(&record, &fixed));
        let current = |plan| this_run(Some(Mode::Fast), "w8-body-kv-q8", None, &fixed, Kernels::of(plan), true);
        assert_eq!(resume_warning(&existing, &current(&fast)), None, "{body_bits:?}");
    }
    // Compare masks on valid near-exact/Q16 runs, in both directions.
    for mask in [0, 0b101] {
        let mut config = config.clone();
        config.tuning.kv_q8_layers = mask;
        config
            .tuning
            .check_kv_layers(near_exact.profile.kv, near_exact.config.n_layers)
            .unwrap();
        if mask != 0 {
            assert!(
                config
                    .tuning
                    .check_kv_layers(facts.profile.kv, facts.config.n_layers)
                    .is_err()
            );
        }
        let near = crate::Resolved::new(crate::HostInfo::detect(), &config, &near_exact, Path::new("model"));
        let record = serde_json::json!({
            "path": "mixed-kv.png", "text": "t", "mode": "near-exact",
            "precision": "w16-body-kv-q16", "plan": near
        });
        let existing = scan_output(&line_with_options(&record, &fixed));
        let current = |plan| {
            this_run(
                Some(Mode::NearExact),
                "w16-body-kv-q16",
                None,
                &fixed,
                Kernels::of(plan),
                false,
            )
        };
        assert_eq!(resume_warning(&existing, &current(&near)), None);
        config.tuning.kv_q8_layers = if mask == 0 { 0b101 } else { 0 };
        config
            .tuning
            .check_kv_layers(near_exact.profile.kv, near_exact.config.n_layers)
            .unwrap();
        let changed = crate::Resolved::new(crate::HostInfo::detect(), &config, &near_exact, Path::new("model"));
        let warning = resume_warning(&existing, &current(&changed)).expect("changed Q8 layers must warn");
        assert!(warning.contains("--tune kv-layers="), "{warning}");
    }

    // Resuming a pinned-checkpoint book on a different source checkpoint warns.
    let pinned_near = crate::auto::ModelFacts {
        weights_sha256: Some(crate::config::WEIGHTS_SHA256.to_owned()),
        ..near_exact.clone()
    };
    let pinned_plan = crate::Resolved::new(crate::HostInfo::detect(), &config, &pinned_near, Path::new("model"));
    let pinned_record = serde_json::json!({
        "path": "pinned.png", "text": "t", "mode": "near-exact",
        "precision": "w16-body-kv-q16", "plan": pinned_plan
    });
    let existing = scan_output(&line_with_options(&pinned_record, &fixed));
    let same_weights = this_run(
        Some(Mode::NearExact),
        "w16-body-kv-q16",
        None,
        &fixed,
        Kernels::of(&pinned_plan),
        false,
    )
    .with_weights_sha256(Some(crate::config::WEIGHTS_SHA256));
    assert_eq!(resume_warning(&existing, &same_weights), None);
    let other_weights = same_weights
        .clone()
        .with_weights_sha256(Some("deadbeefcafebabe0000000000000000"));
    let warning = resume_warning(&existing, &other_weights).expect("different weights_sha256 must warn");
    assert!(warning.contains("weights deadbeefcafe"), "{warning}");

    // Records that differ only in their source checkpoint are counted apart,
    // whichever comes first: a record of the pinned checkpoint must not stand
    // for the ones another checkpoint wrote after it.
    let other_near = crate::auto::ModelFacts {
        weights_sha256: Some("deadbeefcafebabe0000000000000000".to_owned()),
        ..near_exact.clone()
    };
    let other_plan = crate::Resolved::new(crate::HostInfo::detect(), &config, &other_near, Path::new("model"));
    let other_record = serde_json::json!({
        "path": "other.png", "text": "t", "mode": "near-exact",
        "precision": "w16-body-kv-q16", "plan": other_plan
    });
    let (pinned_line, other_line) = (
        line_with_options(&pinned_record, &fixed),
        line_with_options(&other_record, &fixed),
    );
    for text in [
        format!("{pinned_line}{other_line}{other_line}"),
        format!("{other_line}{other_line}{pinned_line}"),
    ] {
        let existing = scan_output(&text);
        assert_eq!(existing.runs.len(), 2, "{:?}", existing.runs);
        let warning = resume_warning(&existing, &same_weights).expect("pages read on other weights must warn");
        assert!(
            warning.contains("2 in") && warning.contains("weights deadbeefcafe"),
            "{warning}"
        );
        let warning = resume_warning(&existing, &other_weights).expect("pages read on the pinned weights must warn");
        assert!(warning.contains("1 in") && !warning.contains("2 in"), "{warning}");
    }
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
