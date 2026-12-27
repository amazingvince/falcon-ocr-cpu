//! Compare independent sequential requests against bounded mixed-batch
//! execution: the fixed cohorts of `recognize_batch`, and the continuous
//! batching and page pipeline that `falcon-ocr run --batch-size N` and
//! `--pipeline` use. A page's bytes in memory (`recognize_bytes`,
//! `recognize_source`) also read like its file.
use falcon_ocr::{
    Backend, DecodeThreads, GenerationOptions, Model, OcrResult, Pipeline, Runner, RunnerConfig,
    preprocess::{decode_bytes, first_resize_rgb},
    router::{self, Route},
    runner::ControlFlow,
};
use image::{Rgb, RgbImage, imageops};

#[path = "support/synthetic_page.rs"]
mod synthetic_page;
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};
use synthetic_page::synthetic;

/// The fixture pages: a full page, its first line, a blank page and the full
/// page again (mixed stop lengths).
fn fixture_images() -> [RgbImage; 4] {
    let original = image::open("artifacts/reference/smoke-fp32/canonical-rgb.png")
        .unwrap()
        .to_rgb8();
    let one_line = imageops::crop_imm(&original, 0, 0, original.width(), 48).to_image();
    let blank = RgbImage::from_pixel(128, 64, Rgb([255; 3]));
    [original.clone(), one_line, blank, original]
}

#[test]
#[ignore = "requires pinned model and smoke input PNG"]
fn mixed_batches_preserve_tokens_order_stops_and_limits() {
    let model = Arc::new(Model::load("artifacts/model").unwrap());
    let images = fixture_images();
    let options = GenerationOptions {
        max_dimension: 256,
        max_new_tokens: 24,
        ..Default::default()
    };
    let sequential = Runner::new(
        model.clone(),
        "artifacts/model",
        RunnerConfig {
            threads: 4,
            batch_size: 1,
            ..RunnerConfig::reference()
        },
    )
    .unwrap();
    let expected = images
        .iter()
        .map(|image| sequential.recognize(image, &options).unwrap())
        .collect::<Vec<_>>();
    assert!(
        expected.iter().any(|r| r.output_tokens != expected[0].output_tokens),
        "fixture must exercise mixed stop lengths"
    );
    for size in [2, 4, 8] {
        let runner = Runner::new(
            model.clone(),
            "artifacts/model",
            RunnerConfig {
                threads: 4,
                batch_size: size,
                backend: Backend::Auto,
                ..RunnerConfig::reference()
            },
        )
        .unwrap();
        // A partial final chunk also exercises output indexing and order.
        let input = (0..7).map(|i| images[i % images.len()].clone()).collect::<Vec<_>>();
        let actual = runner.recognize_batch(&input, &options).unwrap();
        assert_eq!(actual.len(), input.len());
        for (i, result) in actual.iter().enumerate() {
            let reference = &expected[i % expected.len()];
            assert_eq!(result.token_ids, reference.token_ids, "batch {size}, request {i}");
            assert_eq!(result.finish_reason, reference.finish_reason);
            assert_eq!((result.width, result.height), (reference.width, reference.height));
            let projection = result.timings.image_projection_ms.unwrap();
            let transformer = result.timings.transformer_prefill_ms.unwrap();
            assert!(projection.is_finite() && projection >= 0.0);
            assert!(transformer.is_finite() && transformer >= 0.0);
            assert!(projection + transformer <= result.timings.prefill_ms + 1e-6);
        }
        let limited = runner
            .recognize_batch(
                &input,
                &GenerationOptions {
                    max_new_tokens: 3,
                    ..options.clone()
                },
            )
            .unwrap();
        for (i, result) in limited.iter().enumerate() {
            let expected = &expected[i % expected.len()];
            assert_eq!(result.token_ids, &expected.token_ids[..3.min(expected.token_ids.len())]);
            assert!(result.output_tokens <= 3);
        }
    }
}

/// `recognize_bytes` on a file's bytes, and `recognize_source` on those bytes
/// decoded beforehand, read the page `recognize_file` reads from the file:
/// the same tokens and text, at a fixed size and through the router.
#[test]
#[ignore = "requires pinned model and smoke input PNG"]
fn a_files_bytes_and_its_decoded_source_read_like_the_file() {
    let model = Arc::new(Model::load("artifacts/model").unwrap());
    let config = RunnerConfig {
        threads: 4,
        ..RunnerConfig::reference()
    };
    let runner = Runner::new(model, "artifacts/model", config).unwrap();
    let page = Path::new("artifacts/reference/smoke-fp32/canonical-rgb.png");
    let bytes = std::fs::read(page).unwrap();
    let fixed = GenerationOptions {
        max_dimension: 256,
        max_new_tokens: 24,
        ..Default::default()
    };
    let routed = GenerationOptions {
        route: true,
        max_new_tokens: 24,
        ..Default::default()
    };
    for (label, options) in [("fixed", &fixed), ("routed", &routed)] {
        let from_file = runner.recognize_file(page, options).unwrap();
        let from_bytes = runner.recognize_bytes(&bytes, options).unwrap();
        let (source, decode_ms) = decode_bytes(&bytes).unwrap();
        let from_source = runner.recognize_source(source, decode_ms, options).unwrap();
        assert_eq!(from_source.timings.image_decode_ms, decode_ms, "{label}");
        assert!(from_source.timings.total_ms >= decode_ms, "{label}");
        for (name, result) in [("bytes", from_bytes), ("source", from_source)] {
            assert_eq!(result.text, from_file.text, "{label}, {name}");
            assert_same_pages(&format!("{label}, {name}"), &[result], std::slice::from_ref(&from_file));
        }
    }
}

/// The time to the first token minus the preprocessing and prefill before
/// it: the file decoding, which every page counts once.
fn before_preparation(result: &OcrResult) -> f64 {
    let timings = &result.timings;
    timings.time_to_first_token_ms - timings.preprocessing_ms - timings.prefill_ms
}

/// A page read again by the router's safety net counts its file decoding in
/// its time to the first token, as a page read once does, and once in its
/// total: a page decoded beforehand (`recognize_source`, with a decode far
/// longer than the inference), and pages of continuous batching and of the
/// pipeline, decoded from their files. One output token makes the routed
/// note end by length below the cap, which the safety net reruns at the cap.
#[test]
#[ignore = "requires pinned model"]
fn a_reread_page_counts_its_decoding_before_its_first_token() {
    let model = Arc::new(Model::load("artifacts/model").unwrap());
    let config = |batch_size| RunnerConfig {
        threads: 4,
        batch_size,
        ..RunnerConfig::reference()
    };
    let runner = Runner::new(model.clone(), "artifacts/model", config(1)).unwrap();
    let note = Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/assets/note.png");
    let bytes = std::fs::read(&note).unwrap();
    let decode_ms = 30_000.0;
    let reread = |max_new_tokens| GenerationOptions {
        route: true,
        max_new_tokens,
        ..Default::default()
    };
    for (label, options, rerun) in [("control", reread(256), false), ("reread", reread(1), true)] {
        let (source, _) = decode_bytes(&bytes).unwrap();
        let began = std::time::Instant::now();
        let result = runner.recognize_source(source, decode_ms, &options).unwrap();
        let inference_ms = began.elapsed().as_secs_f64() * 1000.0;
        let route = result.route.as_ref().unwrap();
        assert_eq!(route.safety_net.is_some(), rerun, "{label}: {route:?}");
        if let Some(attempt) = &route.safety_net {
            assert!(attempt.total_ms >= decode_ms, "{label}: {attempt:?}");
        }
        let timings = &result.timings;
        assert_eq!(timings.image_decode_ms, decode_ms, "{label}");
        assert!(timings.time_to_first_token_ms >= decode_ms, "{label}: {timings:?}");
        assert!(
            timings.time_to_first_token_ms <= timings.total_ms,
            "{label}: {timings:?}"
        );
        assert!(
            timings.total_ms < decode_ms + inference_ms,
            "{label}: {timings:?}, {inference_ms} ms"
        );
        assert!(
            (before_preparation(&result) - decode_ms).abs() < 1e-3,
            "{label}: {timings:?}"
        );
    }
    // External decode time need not fit behind an Instant on this host.
    // This is a valid Duration but exceeds signed monotonic-clock ranges.
    let (source, _) = decode_bytes(&bytes).unwrap();
    let external_ms = 1e22;
    let result = runner.recognize_source(source, external_ms, &reread(1)).unwrap();
    assert_eq!(result.timings.image_decode_ms, external_ms);
    assert!(result.timings.preprocessing_ms >= 0.);
    assert!(result.timings.total_ms >= external_ms);
    assert!(result.timings.time_to_first_token_ms >= external_ms);
    assert!(result.route.unwrap().safety_net.unwrap().total_ms >= external_ms);
    let pages = [note.clone(), note.clone(), note];
    // The pipeline prefills on a second pool beside a one-thread team.
    let overlap = Pipeline {
        prefill_threads: Some(1),
    };
    for (label, batch_size) in [("streaming", 2), ("pipelined", 1), ("pipelined", 3)] {
        let pipelined = label == "pipelined";
        let config = RunnerConfig {
            decode_threads: if pipelined {
                DecodeThreads::Fixed(1)
            } else {
                RunnerConfig::reference().decode_threads
            },
            ..config(batch_size)
        };
        let runner = Runner::new(model.clone(), "artifacts/model", config).unwrap();
        let results = collect(|on_page| {
            if pipelined {
                runner.recognize_files_pipelined(&pages, &reread(1), &overlap, on_page)
            } else {
                runner.recognize_files_streaming(&pages, &reread(1), on_page)
            }
            .unwrap()
        });
        for (i, result) in results.iter().enumerate() {
            let label = format!("{label}, batch {batch_size}, page {i}");
            let timings = &result.timings;
            assert!(result.route.as_ref().unwrap().safety_net.is_some(), "{label}");
            assert!(timings.image_decode_ms > 0.0, "{label}: {timings:?}");
            assert!(
                timings.time_to_first_token_ms <= timings.total_ms,
                "{label}: {timings:?}"
            );
            let decoding = before_preparation(result);
            assert!(
                (decoding - timings.image_decode_ms).abs() < 1e-6,
                "{label}: {timings:?}"
            );
        }
    }
}

/// The smoke page's first line tiled down a 700 x 950 white page. Unlike the
/// router's synthetic page and the colour fixture, it gives the model text to
/// read to the length limit, so the safety net reruns it at the cap whenever
/// the router sends it below the cap.
fn tiled_text_page(line: &RgbImage) -> RgbImage {
    let (width, height) = (700, 950);
    let strip = imageops::crop_imm(line, 0, 0, line.width().min(width - 40), line.height()).to_image();
    let mut page = RgbImage::from_pixel(width, height, Rgb([255; 3]));
    let mut y = 40;
    while y + strip.height() + 40 <= height {
        imageops::replace(&mut page, &strip, 20, i64::from(y));
        y += strip.height() + 8;
    }
    page
}

/// A 480 x 640 page with wide margins (as tests/margin_crop.rs).
fn margin_page() -> RgbImage {
    RgbImage::from_fn(480, 640, |x, y| {
        let text = (100..380).contains(&x) && (120..512).contains(&y) && (y - 120) % 20 < 12 && (x - 100) % 35 < 28;
        Rgb(if text { [25, 22, 20] } else { [247, 245, 238] })
    })
}

/// A route without its timings.
fn untimed(route: &Option<Route>) -> Option<Route> {
    route.clone().map(|mut route| {
        route.statistics_ms = 0.0;
        if let Some(attempt) = route.safety_net.as_mut() {
            attempt.total_ms = 0.0;
        }
        route
    })
}

/// Every page's result in input order through `run` (a streaming entry
/// point with a callback).
fn collect(run: impl FnOnce(&mut dyn FnMut(usize, anyhow::Result<OcrResult>) -> ControlFlow<()>)) -> Vec<OcrResult> {
    let mut results = Vec::new();
    run(&mut |index, result| {
        assert_eq!(index, results.len(), "pages arrive in input order");
        results.push(result.unwrap());
        ControlFlow::Continue(())
    });
    results
}

/// `actual` is `expected` page for page: tokens, stop, input, crop, route.
fn assert_same_pages(label: &str, actual: &[OcrResult], expected: &[OcrResult]) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (i, (result, reference)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(result.token_ids, reference.token_ids, "{label}, page {i}");
        assert_eq!(result.finish_reason, reference.finish_reason, "{label}, page {i}");
        assert_eq!(
            (result.width, result.height, result.input_tokens),
            (reference.width, reference.height, reference.input_tokens),
            "{label}, page {i}"
        );
        assert_eq!(result.crop, reference.crop, "{label}, page {i}");
        assert_eq!(untimed(&result.route), untimed(&reference.route), "{label}, page {i}");
    }
}

/// `falcon-ocr run --batch-size N` and `--pipeline` keep every page's tokens:
/// continuous batching (`recognize_files_streaming`) at batch sizes 2, 4 and
/// 8, where rows refill as pages finish and a page that nothing would join
/// runs alone, and the page pipeline (`recognize_files_pipelined`) one page
/// at a time and over rows of 3, with a one-thread second pool beside a
/// one-thread decode team, all against sequential single pages. The same
/// runs cover routed pages whose safety net reruns them at the cap, and the
/// margin crop.
#[test]
#[ignore = "requires pinned model and smoke input PNG"]
fn continuous_batches_and_the_pipeline_keep_every_pages_tokens() {
    let images = fixture_images();
    let text_page = tiled_text_page(&images[1]);
    let model = Arc::new(Model::load("artifacts/model").unwrap());
    let directory = tempfile::tempdir().unwrap();
    let save = |name: &str, image: &RgbImage| -> PathBuf {
        let path = directory.path().join(name);
        image.save(&path).unwrap();
        path
    };
    // Seven pages: batches refill, and the last page runs alone.
    let pages: Vec<PathBuf> = (0..7)
        .map(|i| save(&format!("page-{i}.png"), &images[i % images.len()]))
        .collect();
    let routed_pages = [
        save("routed-text.png", &text_page),
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images/rgb.png"),
        save("routed-1024.png", &synthetic(700, 950, 1)),
    ];
    // A safety net needs a page routed below the cap. The router reads only
    // the page, so this holds whatever the weights; checked before any page
    // runs so a failure names the fixture, not the model.
    let below_cap = routed_pages
        .iter()
        .map(|path| {
            let page = image::open(path).unwrap().to_rgb8();
            router::route(&first_resize_rgb(&page, 64, router::CAP).unwrap()).max_dimension
        })
        .collect::<Vec<_>>();
    assert!(
        below_cap.iter().any(|&size| size < router::CAP),
        "no routed fixture page routes below the cap: {below_cap:?}"
    );
    let cropped_pages = [save("margins.png", &margin_page()), pages[1].clone()];
    let options = GenerationOptions {
        max_dimension: 256,
        max_new_tokens: 24,
        ..Default::default()
    };
    let routed = GenerationOptions {
        route: true,
        max_new_tokens: 24,
        ..Default::default()
    };
    let cropped = GenerationOptions {
        crop_margins: Some(24),
        ..options.clone()
    };
    let runs = [
        (&options, &pages[..]),
        (&routed, &routed_pages[..]),
        (&cropped, &cropped_pages[..]),
    ];
    let config = |batch_size: usize, decode_threads: Option<DecodeThreads>| RunnerConfig {
        threads: 4,
        batch_size,
        decode_threads: decode_threads.unwrap_or(RunnerConfig::reference().decode_threads),
        ..RunnerConfig::reference()
    };
    let sequential = Runner::new(model.clone(), "artifacts/model", config(1, None)).unwrap();
    let expected: Vec<Vec<OcrResult>> = runs
        .iter()
        .map(|(options, paths)| {
            paths
                .iter()
                .map(|path| sequential.recognize_file(path, options).unwrap())
                .collect()
        })
        .collect();
    let stops: std::collections::BTreeSet<usize> = expected[0].iter().map(|r| r.output_tokens).collect();
    assert!(stops.len() > 1, "the fixture must exercise mixed stop lengths");
    assert!(
        expected[1]
            .iter()
            .any(|r| r.route.as_ref().is_some_and(|route| route.safety_net.is_some())),
        "a routed page (the tiled text above all) must end by length or repetition below the cap so the \
         safety net reruns it"
    );
    assert!(expected[2][0].crop.is_some(), "the margin page must be cropped");
    for size in [2, 4, 8] {
        let runner = Runner::new(model.clone(), "artifacts/model", config(size, None)).unwrap();
        for ((options, paths), expected) in runs.iter().zip(&expected) {
            let actual = collect(|on_page| runner.recognize_files_streaming(paths, options, on_page).unwrap());
            assert_same_pages(&format!("streaming, batch {size}"), &actual, expected);
        }
    }
    let overlap = Pipeline {
        prefill_threads: Some(1),
    };
    for size in [1, 3] {
        let runner = Runner::new(
            model.clone(),
            "artifacts/model",
            config(size, Some(DecodeThreads::Fixed(1))),
        )
        .unwrap();
        for ((options, paths), expected) in runs.iter().zip(&expected) {
            let actual = collect(|on_page| {
                runner
                    .recognize_files_pipelined(paths, options, &overlap, on_page)
                    .unwrap()
            });
            assert_same_pages(&format!("pipelined, batch {size}"), &actual, expected);
        }
    }
}

/// The same guarantee in the configuration `falcon-ocr run` uses, with the
/// published packed near-exact and fast files: the automatic configuration
/// (screened head, speculation with the published draft head, the decode
/// tuner), where active rows below `MAX_ROWS` verify speculative trees jointly
/// (`DraftHead` trees or n-gram chains) and a page that runs alone drafts
/// with the full row budget. Continuous batching (rows of 3), the page pipeline (one page at a
/// time and over rows of 3, with a fixed decode team so the next page
/// prefills beside it) and the router's safety net must give each page the
/// tokens of a sequential run.
#[test]
#[ignore = "requires the published packed files in artifacts/packed"]
fn default_config_batches_and_the_pipeline_keep_every_pages_tokens_in_both_quantized_modes() {
    let images = fixture_images();
    let directory = tempfile::tempdir().unwrap();
    let save = |name: &str, image: &RgbImage| -> PathBuf {
        let path = directory.path().join(name);
        image.save(&path).unwrap();
        path
    };
    let pages: Vec<PathBuf> = (0..7)
        .map(|i| save(&format!("page-{i}.png"), &images[i % images.len()]))
        .collect();
    let routed_pages = [
        save("routed-text.png", &tiled_text_page(&images[1])),
        save("routed-1024.png", &synthetic(700, 950, 1)),
    ];
    let options = GenerationOptions {
        max_dimension: 256,
        max_new_tokens: 24,
        ..Default::default()
    };
    let routed = GenerationOptions {
        route: true,
        max_new_tokens: 24,
        ..Default::default()
    };
    let runs = [(&options, &pages[..]), (&routed, &routed_pages[..])];
    let packed = Path::new("artifacts/packed");
    for mode in [falcon_ocr::Mode::NearExact, falcon_ocr::Mode::Fast] {
        let model = Arc::new(Model::load_packed(packed.join(mode.packed_file_name().unwrap()), false).unwrap());
        let config = |batch_size: usize| {
            falcon_ocr::auto::with_default_draft_head(
                RunnerConfig {
                    batch_size,
                    ..RunnerConfig::default()
                },
                packed,
                Some(mode),
                false,
            )
        };
        assert!(
            config(1).draft_head.is_some(),
            "the published draft head must be in {}",
            packed.display()
        );
        let sequential = Runner::new(model.clone(), packed, config(1)).unwrap();
        let expected: Vec<Vec<OcrResult>> = runs
            .iter()
            .map(|(options, paths)| {
                paths
                    .iter()
                    .map(|path| sequential.recognize_file(path, options).unwrap())
                    .collect()
            })
            .collect();
        drop(sequential);
        let batched = Runner::new(model.clone(), packed, config(3)).unwrap();
        for ((options, paths), expected) in runs.iter().zip(&expected) {
            let actual = collect(|on_page| batched.recognize_files_streaming(paths, options, on_page).unwrap());
            assert_same_pages(&format!("{mode}, streaming, batch 3"), &actual, expected);
        }
        drop(batched);
        // A fixed team on 8 threads leaves the second pool 4 threads from
        // the first page on, whatever the host (tokens never depend on either).
        for size in [1, 3] {
            let pinned = RunnerConfig {
                threads: 8,
                decode_threads: DecodeThreads::Fixed(4),
                ..config(size)
            };
            let runner = Runner::new(model.clone(), packed, pinned).unwrap();
            for ((options, paths), expected) in runs.iter().zip(&expected) {
                let actual = collect(|on_page| {
                    runner
                        .recognize_files_pipelined(paths, options, &Pipeline::default(), on_page)
                        .unwrap()
                });
                assert_same_pages(&format!("{mode}, pipelined, batch {size}"), &actual, expected);
            }
        }

        // Adaptive pipeline + non-blocking safety-net re-queue + narrow post-crop
        // strip (<16 px downscale tier promotion) parity across b=1, cohort, and
        // pipelined b=2.
        let mut strip_img = RgbImage::from_pixel(1536, 400, image::Rgb([255, 255, 255]));
        for y in 192..210 {
            for x in 16..1520 {
                if (x / 7 + y) % 3 == 0 {
                    strip_img.put_pixel(x, y, image::Rgb([15, 15, 15]));
                }
            }
        }
        let strip_path = save(&format!("adaptive-strip-{mode}.png"), &strip_img);
        let adaptive_pages = [routed_pages[0].clone(), strip_path, routed_pages[1].clone()];
        let adaptive_cfg = falcon_ocr::AdaptivePipeline {
            pipeline: Pipeline {
                prefill_threads: Some(2),
            },
            crop_margins: Some(0),
        };
        let adaptive_opts = adaptive_cfg.apply(&GenerationOptions {
            max_new_tokens: 24,
            ..Default::default()
        });
        let seq_adp = Runner::new(model.clone(), packed, config(1)).unwrap();
        let adp_expected: Vec<OcrResult> = adaptive_pages
            .iter()
            .map(|p| seq_adp.recognize_file(p, &adaptive_opts).unwrap())
            .collect();
        assert!(
            adp_expected[1].crop.is_some() || adp_expected[1].route.as_ref().is_some_and(|r| r.safety_net.is_some()),
            "narrow strip must either stay cropped or retry uncropped via safety_net"
        );
        drop(seq_adp);

        let adp_runner = Runner::new(
            model.clone(),
            packed,
            RunnerConfig {
                threads: 8,
                decode_threads: DecodeThreads::Fixed(4),
                ..config(2)
            },
        )
        .unwrap();
        let actual_adp = collect(|on_page| {
            adp_runner
                .recognize_files_adaptive(
                    &adaptive_pages,
                    &GenerationOptions {
                        max_new_tokens: 24,
                        ..Default::default()
                    },
                    &adaptive_cfg,
                    on_page,
                )
                .unwrap()
        });
        assert_same_pages(
            &format!("{mode}, adaptive pipeline, batch 2"),
            &actual_adp,
            &adp_expected,
        );
        let actual_cohort = adp_runner.recognize_files(&adaptive_pages, &adaptive_opts).unwrap();
        assert_same_pages(
            &format!("{mode}, adaptive cohort, batch 2"),
            &actual_cohort,
            &adp_expected,
        );
    }
}

/// `--batch-size 12 --pipeline` over eleven long pages while short and medium
/// pages join and leave the twelfth row: the active count crosses the
/// batched-draft threshold (`MAX_ROWS = 12`) in both directions while the long
/// pages speculate, so feature rows a tree step recorded must be consumed
/// before the next plain step's forward.
#[test]
#[ignore = "requires the published packed files in artifacts/packed and corpus v3 pages"]
fn pipelined_batch_of_eight_crosses_the_draft_threshold_in_both_directions() {
    let packed = Path::new("artifacts/packed");
    let corpus = |id: &str| PathBuf::from(format!("artifacts/corpus/v3/{id}/canonical-rgb.png"));
    let smoke = PathBuf::from("artifacts/reference/smoke-fp32/canonical-rgb.png");
    let mut paths: Vec<PathBuf> = vec![corpus("754444afd4659b07"); 11];
    for id in [
        "539f9422d3c1a563",
        "696f39cdc7378704",
        "204617788e13cc1f",
        "92fe997f26aa2304",
    ] {
        paths.push(smoke.clone());
        paths.push(corpus(id));
    }
    let options = GenerationOptions {
        max_new_tokens: 2048,
        ..Default::default()
    };
    let model = Arc::new(
        Model::load_packed(
            packed.join(falcon_ocr::Mode::NearExact.packed_file_name().unwrap()),
            false,
        )
        .unwrap(),
    );
    let config = |batch_size: usize| {
        falcon_ocr::auto::with_default_draft_head(
            RunnerConfig {
                batch_size,
                ..RunnerConfig::default()
            },
            packed,
            Some(falcon_ocr::Mode::NearExact),
            false,
        )
    };
    let sequential = Runner::new(model.clone(), packed, config(1)).unwrap();
    let mut alone = std::collections::HashMap::<PathBuf, OcrResult>::new();
    let expected: Vec<OcrResult> = paths
        .iter()
        .map(|p| {
            alone
                .entry(p.clone())
                .or_insert_with(|| sequential.recognize_file(p, &options).unwrap())
                .clone()
        })
        .collect();
    drop(sequential);
    let batched = Runner::new(model, packed, config(12)).unwrap();
    let actual = collect(|on_page| {
        batched
            .recognize_files_pipelined(&paths, &options, &Pipeline::default(), on_page)
            .unwrap()
    });
    assert_same_pages(
        "near-exact, pipelined, batch 12 across 11<->12 rows",
        &actual,
        &expected,
    );
}
