//! Mode gates on the pinned model and corpus (`artifacts/`): run with
//! `cargo test --release --locked --test modes -- --ignored`.
//!
//! Every test uses the automatic configuration (`RunnerConfig::default()`)
//! unless it says otherwise, so what `falcon-ocr run` does with no flags is
//! what is gated. The trace hashes stay under `RunnerConfig::reference()`.
use std::{path::Path, sync::Arc};

use falcon_ocr::{
    Backend, DecodeThreads, Drafter, FinishReason, GenerationOptions, HeadMode, Mode, Model, Runner, RunnerConfig,
    Speculation,
    auto::{ModelRequest, load_model, resolve_weights, with_default_draft_head},
    quant::Profile,
    trace::{TensorTrace, Trace},
};
use sha2::{Digest, Sha256};

const MODEL_DIR: &str = "artifacts/model";
const PACKED_DIR: &str = "artifacts/packed";
const SMOKE_DIR: &str = "artifacts/reference/smoke-fp32";
/// 6,544 input tokens: the page every timing in the docs quotes.
const JOURNAL: &str = "artifacts/corpus/v3/3f294b5e60a0c2d4/canonical-rgb.png";
/// 1,977 input tokens.
const SHORT: &str = "artifacts/corpus/v3/68a0f0e94a55d7ae/canonical-rgb.png";
/// The FP32 model itself runs into a repetition loop on this page.
const LOOP: &str = "artifacts/corpus/v3/95928a9b09ccac9e/canonical-rgb.png";
/// The SHA-256 of the three pinned tensor traces: exact mode with the AVX2
/// backend, then the w16 and w8 profiles. The model takes `powf`, `sin`,
/// `cos`, `exp` and `ln` from the C maths library (the RoPE tables first), so
/// the tensors, and these hashes, belong to one library: a set for the
/// Windows UCRT and a set for glibc (recorded with 2.39; its exact hash is
/// the one in `reference/projector-intervention-production.json`). A change
/// to the numerics re-pins every set; no other target has one.
const TRACE_SHA256: Option<[&str; 3]> = if cfg!(all(target_arch = "x86_64", target_os = "windows", target_env = "msvc"))
{
    Some([
        "e2dad223ab7afc252a4a02e6294848ce17258ee0aad76dbd56f441af5fd85309",
        "40fd4fb413a60544592570229490853e58141f2df4a36c9e1881dd984507714d",
        "916b4df8fbbda7d1e9da73180350057816d88d069e4f82c0ca8332ce791c996b",
    ])
} else if cfg!(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu")) {
    Some([
        "659144c9728086c2647cf319c765c828c72140c643db761b1c37ec563103a5fc",
        "95223aa64f769e4c80bf75b4de5a816a0cc5dcdac63d5bc94ec900b7cd34d101",
        "0397a4b2f6dc97d79d16bfb604b9b85ffcd1ecbf75cc4233804a6beacc3eae49",
    ])
} else {
    None
};

/// `tests/fixtures/modes/*.json`: the first tokens of a mode on a page under
/// the automatic configuration (regenerate with the CLI; see
/// `tests/fixtures/modes/README.md`).
#[derive(serde::Deserialize)]
struct Fixture {
    page: String,
    mode: Mode,
    profile: Profile,
    overlay_sha256: Option<String>,
    max_dimension: u32,
    min_dimension: u32,
    max_new_tokens: usize,
    /// The prefill kernels of the recording host (`Resolved::prefill`).
    prefill: serde_json::Value,
    token_ids: Vec<u32>,
}

/// The attention and projection kinds of a plan's `prefill` as `--resume`
/// compares them (`book::Kernels`): kernels of one kind agree bitwise.
fn prefill_kinds(runner: &Runner, prefill: &serde_json::Value) -> (String, String) {
    let mut plan = serde_json::to_value(runner.resolved()).unwrap();
    plan["prefill"] = prefill.clone();
    let kernels = falcon_ocr::book::Kernels::from_plan(&plan).unwrap();
    (kernels.attention, kernels.projection)
}

/// A kernel mismatch fails the token gate unless skipping it was explicitly
/// requested. Pass the policy in so its default can be tested without weights
/// or process-global environment changes.
fn compare_fixture_kernels(
    name: &str,
    planned: &(String, String),
    recorded: &(String, String),
    allow_skip: bool,
) -> bool {
    if planned == recorded {
        return true;
    }
    assert!(
        allow_skip,
        "{name}: fixture kernel mismatch: planned {planned:?}, recorded {recorded:?}; \
         FALCON_OCR_ALLOW_FIXTURE_KERNEL_SKIP=1 explicitly skips this token comparison"
    );
    false
}

#[test]
fn fixture_kernel_mismatches_require_an_explicit_skip() {
    let fp32 = ("fp32".to_owned(), "fp32".to_owned());
    let bf16 = ("bf16".to_owned(), "fp32".to_owned());
    assert!(compare_fixture_kernels("same", &fp32, &fp32, false));
    assert!(compare_fixture_kernels("same", &fp32, &fp32, true));
    assert!(std::panic::catch_unwind(|| compare_fixture_kernels("different", &fp32, &bf16, false)).is_err());
    assert!(!compare_fixture_kernels("different", &fp32, &bf16, true));
}

#[test]
fn mode_fixtures_parse_and_cover_near_exact_fast_and_w4() {
    for (name, expected_mode, expected_profile) in [
        ("near-exact-journal-300", Mode::NearExact, Profile::W16_BODY_KV_Q16),
        ("fast-journal-300", Mode::Fast, Profile::W8_BODY_KV_Q8),
        ("w4-journal-300", Mode::W4, Profile::W4_BODY_KV_Q4R),
    ] {
        let f = fixture(name);
        assert_eq!(f.mode, expected_mode, "{name}");
        assert_eq!(f.profile, expected_profile, "{name}");
        assert_eq!(f.page, JOURNAL, "{name}");
        assert_eq!(f.max_new_tokens, 300, "{name}");
        assert_eq!(f.token_ids.len(), 300, "{name}");
    }
    let w4 = fixture("w4-journal-300");
    assert!(w4.overlay_sha256.as_deref().is_some_and(|s| s.len() == 64));
}

fn fixture(name: &str) -> Fixture {
    let text = std::fs::read_to_string(format!("tests/fixtures/modes/{name}.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn options(max_new_tokens: usize) -> GenerationOptions {
    GenerationOptions {
        max_new_tokens,
        min_dimension: 64,
        max_dimension: 1536,
        ..GenerationOptions::default()
    }
}

/// `mode` from the FP32 checkpoint, as `falcon-ocr run` loads it without a
/// packed file (fast mode with the GPTQ overlay).
fn checkpoint_model(mode: Mode) -> Arc<Model> {
    let plan = resolve_weights(&ModelRequest {
        model_dir: Path::new(MODEL_DIR),
        mode: Some(mode),
        split_exact: true,
        from_checkpoint: true,
        ..ModelRequest::default()
    })
    .unwrap();
    Arc::new(load_model(&plan, false).unwrap())
}

fn packed_model(mode: Mode) -> Arc<Model> {
    let path = Path::new(PACKED_DIR).join(mode.packed_file_name().unwrap());
    Arc::new(Model::load_packed(path, false).unwrap())
}

fn runner(model: Arc<Model>, tokenizer_dir: &str, config: RunnerConfig) -> Runner {
    Runner::new(model, tokenizer_dir, config).unwrap()
}

fn tokens(runner: &Runner, page: &str, max_new_tokens: usize) -> (Vec<u32>, FinishReason) {
    let result = runner.recognize_file(page, &options(max_new_tokens)).unwrap();
    (result.token_ids, result.finish_reason)
}

/// Counts target-model decode steps without enabling tensor capture, which
/// would disable speculation.
#[derive(Debug, Default)]
struct SpeculationProbe {
    steps: usize,
    verifies: usize,
}

impl Trace for SpeculationProbe {
    fn enabled(&self) -> bool {
        false
    }
    fn decode_step(&mut self, rows: usize, _: f64, _: usize) {
        self.steps += 1;
        self.verifies += usize::from(rows > 1);
    }
    fn tensor(&mut self, _: &str, _: &[usize], _: &[f32]) -> anyhow::Result<()> {
        unreachable!("tensor capture is disabled")
    }
}

/// The `__metadata__` map of a safetensors file, from its header alone.
fn safetensors_metadata(path: &Path) -> serde_json::Map<String, serde_json::Value> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).unwrap();
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix).unwrap();
    let mut header = vec![0u8; u64::from_le_bytes(prefix) as usize];
    file.read_exact(&mut header).unwrap();
    let header: serde_json::Value = serde_json::from_slice(&header).unwrap();
    header["__metadata__"].as_object().unwrap().clone()
}

fn file_sha256(path: &Path) -> String {
    format!("{:x}", Sha256::digest(std::fs::read(path).unwrap()))
}

#[test]
#[ignore = "needs artifacts/model and the GPU smoke reference"]
fn exact_mode_under_the_automatic_config_matches_the_gpu_smoke_tokens() {
    let metadata: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(Path::new(SMOKE_DIR).join("metadata.json")).unwrap()).unwrap();
    let expected: Vec<u32> = serde_json::from_value(metadata["token_ids"].clone()).unwrap();
    let model = Arc::new(Model::load_mode(MODEL_DIR, Mode::Exact).unwrap());
    assert_eq!(model.profile(), Profile::SPLIT_F32);
    let runner = runner(model, MODEL_DIR, RunnerConfig::default());
    let result = runner
        .recognize_file(
            Path::new(SMOKE_DIR).join("canonical-rgb.png"),
            &GenerationOptions {
                max_dimension: metadata["max_dimension"].as_u64().unwrap() as u32,
                min_dimension: metadata["min_dimension"].as_u64().unwrap() as u32,
                max_new_tokens: metadata["max_new_tokens"].as_u64().unwrap() as usize,
                ..GenerationOptions::default()
            },
        )
        .unwrap();
    assert_eq!(result.token_ids, expected);
    assert_eq!(result.finish_reason, FinishReason::Eos);
    assert_eq!(result.mode, Some(Mode::Exact));
    assert_eq!(result.precision, "fp32");
}

#[test]
#[ignore = "needs artifacts/model with the GPTQ overlay"]
fn near_exact_and_fast_reproduce_the_recorded_journal_tokens() {
    let allow_skip = std::env::var("FALCON_OCR_ALLOW_FIXTURE_KERNEL_SKIP").as_deref() == Ok("1");
    for name in ["near-exact-journal-300", "fast-journal-300"] {
        let fixture = fixture(name);
        let model = checkpoint_model(fixture.mode);
        assert_eq!(model.profile(), fixture.profile, "{name}");
        assert_eq!(model.overlay_sha256(), fixture.overlay_sha256.as_deref(), "{name}");
        let runner = runner(model, MODEL_DIR, RunnerConfig::default());
        assert_eq!(runner.resolved().mode, Some(fixture.mode));
        let planned = serde_json::to_value(runner.resolved().prefill).unwrap();
        let planned_kinds = prefill_kinds(&runner, &planned);
        let recorded_kinds = prefill_kinds(&runner, &fixture.prefill);
        if !compare_fixture_kernels(name, &planned_kinds, &recorded_kinds, allow_skip) {
            eprintln!(
                "{name}: skipping token comparison for {planned}; recorded with {}",
                fixture.prefill
            );
            continue;
        }
        let result = runner
            .recognize_file(
                &fixture.page,
                &GenerationOptions {
                    max_new_tokens: fixture.max_new_tokens,
                    min_dimension: fixture.min_dimension,
                    max_dimension: fixture.max_dimension,
                    ..GenerationOptions::default()
                },
            )
            .unwrap();
        assert_eq!(result.token_ids, fixture.token_ids, "{name}");
        assert_eq!(result.precision, fixture.profile.label(), "{name}");
    }
}

#[test]
#[ignore = "needs artifacts/packed with falcon-ocr-v1.5-int4-qat-g32.safetensors, W4 draft head, and corpus"]
fn w4_packed_file_reproduces_the_recorded_journal_tokens_and_round_trips() {
    let allow_skip = std::env::var("FALCON_OCR_ALLOW_FIXTURE_KERNEL_SKIP").as_deref() == Ok("1");
    let fixture = fixture("w4-journal-300");
    let published = Path::new(PACKED_DIR).join(Mode::W4.packed_file_name().unwrap());
    let plan = resolve_weights(&ModelRequest {
        model_dir: Path::new(PACKED_DIR),
        mode: Some(Mode::W4),
        ..ModelRequest::default()
    })
    .unwrap();
    let model = Arc::new(load_model(&plan, true).unwrap());
    assert_eq!(model.profile(), fixture.profile);
    assert_eq!(model.overlay_sha256(), fixture.overlay_sha256.as_deref());

    // Verify `write_packed` on a freshly loaded slim W4 file (before `Runner::new`
    // builds its lazy screen) reproduces the published W4 header and tensor SHA-256 bit-for-bit.
    let dir = tempfile::tempdir().unwrap();
    let repacked = dir.path().join(Mode::W4.packed_file_name().unwrap());
    model.write_packed(&repacked).unwrap();
    let (ours, theirs) = (safetensors_metadata(&repacked), safetensors_metadata(&published));
    for key in [
        "format",
        "profile",
        "weight_bits",
        "tensors_sha256",
        "source_sha256",
        "w4_artifact_sha256",
        "kv_q8_layers",
    ] {
        assert_eq!(ours[key], theirs[key], "w4 packed metadata {key}");
    }
    let reloaded = Arc::new(Model::load_packed(&repacked, true).unwrap());

    let head_cfg = with_default_draft_head(RunnerConfig::default(), Path::new(PACKED_DIR), Some(Mode::W4), false);
    assert_eq!(head_cfg.drafter, Drafter::Head);
    assert_eq!(
        head_cfg
            .draft_head
            .as_deref()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str()),
        Some("falcon-ocr-v1.5-draft-head-w4.safetensors")
    );
    let spec_runner = runner(model.clone(), PACKED_DIR, head_cfg);
    assert_eq!(spec_runner.resolved().mode, Some(Mode::W4));
    assert!(spec_runner.resolved().experimental);
    assert!(!spec_runner.resolved().unverified_weights);
    assert_eq!(
        spec_runner.resolved().tuning.kv_q8_layers,
        (1 << 13) | (1 << 14) | (1 << 16)
    );

    let planned = serde_json::to_value(spec_runner.resolved().prefill).unwrap();
    let planned_kinds = prefill_kinds(&spec_runner, &planned);
    let recorded_kinds = prefill_kinds(&spec_runner, &fixture.prefill);
    if !compare_fixture_kernels("w4-journal-300", &planned_kinds, &recorded_kinds, allow_skip) {
        return;
    }

    let gen_opts = GenerationOptions {
        max_new_tokens: fixture.max_new_tokens,
        min_dimension: fixture.min_dimension,
        max_dimension: fixture.max_dimension,
        ..Default::default()
    };
    let image = image::open(&fixture.page).unwrap().to_rgb8();
    let mut probe = SpeculationProbe::default();
    let result = spec_runner.recognize_with_trace(&image, &gen_opts, &mut probe).unwrap();
    assert_eq!(result.token_ids, fixture.token_ids, "w4 speculative tokens");
    assert_eq!(result.precision, fixture.profile.label());
    assert!(probe.verifies > 0, "w4 draft head must propose trees: {probe:?}");
    assert!(
        result.output_tokens > probe.steps + 1,
        "w4 draft head must accept tokens: {probe:?}"
    );

    let plain_runner = runner(
        reloaded,
        PACKED_DIR,
        RunnerConfig {
            speculation: None,
            ..RunnerConfig::default()
        },
    );
    let plain = plain_runner.recognize(&image, &gen_opts).unwrap();
    assert_eq!(plain.token_ids, fixture.token_ids, "w4 repacked non-speculative parity");
}

/// Reconstructs a `falcon-ocr-w4g32-asym-v2` overlay from the published W4
/// kernel-ready file, runs direct `--w4-artifact` inference against the FP32
/// checkpoint, packs to a new W4 file, reloads, and verifies identical
/// `tensors_sha256`, `MemoryReport` scan bytes, output tokens, stop reason, and
/// `--resume` metadata on `754444afd4659b07`.
#[test]
#[ignore = "needs artifacts/model, artifacts/packed/falcon-ocr-v1.5-int4-qat-g32.safetensors, and corpus v3"]
fn w4_direct_overlay_pack_and_reload_produce_identical_tokens() {
    use safetensors::{Dtype, SafeTensors, tensor::TensorView};

    let published_path = Path::new(PACKED_DIR).join(Mode::W4.packed_file_name().unwrap());
    let published_bytes = std::fs::read(&published_path).unwrap();
    let st = SafeTensors::deserialize(&published_bytes).unwrap();
    let pub_meta = safetensors_metadata(&published_path);

    let mut owned_tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    for name in st.names() {
        let t = st.tensor(name).unwrap();
        if name == "img_projector.weight"
            || name == "norm.weight"
            || (name.starts_with("layers.") && name.ends_with(".attention.sinks"))
        {
            owned_tensors.push(((*name).to_owned(), t.dtype(), t.shape().to_vec(), t.data().to_vec()));
        } else if let Some(prefix) = name.strip_suffix(".__qweight") {
            owned_tensors.push((
                format!("{prefix}.qweight"),
                Dtype::U8,
                t.shape().to_vec(),
                t.data().to_vec(),
            ));
            let sz = st.tensor(&format!("{prefix}.__sz")).unwrap();
            let mut scales = Vec::with_capacity(sz.data().len() / 2);
            let mut zeros = Vec::with_capacity(sz.data().len() / 2);
            for word in sz.data().chunks_exact(4) {
                scales.extend_from_slice(&word[0..2]);
                zeros.extend_from_slice(&word[2..4]);
            }
            owned_tensors.push((format!("{prefix}.scales"), Dtype::BF16, sz.shape().to_vec(), scales));
            owned_tensors.push((format!("{prefix}.zeros"), Dtype::BF16, sz.shape().to_vec(), zeros));
        } else if let Some(prefix) = name.strip_suffix(".__codes")
            && prefix.starts_with("layers.")
        {
            owned_tensors.push((
                format!("{prefix}.w8_codes"),
                Dtype::I8,
                t.shape().to_vec(),
                t.data().to_vec(),
            ));
            let sc = st.tensor(&format!("{prefix}.__scales")).unwrap();
            owned_tensors.push((
                format!("{prefix}.w8_scales"),
                Dtype::F32,
                sc.shape().to_vec(),
                sc.data().to_vec(),
            ));
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let overlay_path = dir.path().join("reconstructed-v2-overlay.safetensors");
    let mut ov_meta = std::collections::HashMap::from([
        ("format".to_owned(), "falcon-ocr-w4g32-asym-v2".to_owned()),
        (
            "source_sha256".to_owned(),
            pub_meta["source_sha256"].as_str().unwrap().to_owned(),
        ),
    ]);
    if let Some(kv) = pub_meta.get("kv_q8_layers").and_then(|v| v.as_str()) {
        ov_meta.insert("kv_q8_layers".to_owned(), kv.to_owned());
    }
    let views: Vec<_> = owned_tensors
        .iter()
        .map(|(n, dt, sh, d)| (n.clone(), TensorView::new(*dt, sh.clone(), d).unwrap()))
        .collect();
    safetensors::serialize_to_file(views, Some(ov_meta), &overlay_path).unwrap();

    let direct_plan = resolve_weights(&ModelRequest {
        model_dir: Path::new(MODEL_DIR),
        mode: Some(Mode::W4),
        w4_artifact: Some(&overlay_path),
        ..ModelRequest::default()
    })
    .unwrap();
    let direct = Arc::new(load_model(&direct_plan, true).unwrap());

    let repacked_path = dir.path().join("repacked-w4.safetensors");
    direct.write_packed(&repacked_path).unwrap();
    let repacked_meta = safetensors_metadata(&repacked_path);
    assert_eq!(
        repacked_meta["tensors_sha256"], pub_meta["tensors_sha256"],
        "packing reconstructed v2 overlay must reproduce published tensors_sha256"
    );

    let reloaded = Arc::new(Model::load_packed(&repacked_path, true).unwrap());
    let rep_direct = direct.memory_report();
    let rep_packed = reloaded.memory_report();
    assert_eq!(
        rep_packed.source_mapping_bytes,
        std::fs::metadata(&repacked_path).unwrap().len() as usize
    );
    assert_eq!(rep_packed.quantized_weight_payload_bytes, 118_849_536);
    assert_eq!(
        rep_packed.logical_decode_weight_scan_bytes,
        118_849_536 + 65_536 * 768 * 2
    );
    assert_eq!(
        rep_direct.logical_decode_weight_scan_bytes,
        118_849_536 + 65_536 * 768 * 4
    );

    let cfg = RunnerConfig {
        decode_threads: DecodeThreads::Fixed(8.min(falcon_ocr::cpu::logical_cpus())),
        speculation: None,
        ..RunnerConfig::default()
    };
    let page = "artifacts/corpus/v3/754444afd4659b07/canonical-rgb.png";
    let gen_opts = GenerationOptions {
        max_dimension: 512,
        ..options(384)
    };
    let direct_runner = runner(direct, MODEL_DIR, cfg.clone());
    let packed_runner = runner(reloaded, MODEL_DIR, cfg);
    assert_eq!(
        direct_runner.resolved().weights_sha256,
        packed_runner.resolved().weights_sha256
    );
    assert_eq!(
        direct_runner.resolved().overlay_sha256,
        packed_runner.resolved().overlay_sha256
    );
    let direct_res = direct_runner.recognize_file(page, &gen_opts).unwrap();
    let packed_res = packed_runner.recognize_file(page, &gen_opts).unwrap();
    assert_eq!(direct_res.token_ids, packed_res.token_ids);
    assert_eq!(direct_res.finish_reason, packed_res.finish_reason);
}

/// HILLCLIMB T12: a kernel-ready file holds what the checkpoint loader
/// computes. The gate compares selected metadata fields and generated tokens
/// with the published files, not metadata key order or whole-file bytes.
#[test]
#[ignore = "needs artifacts/model, the GPTQ overlay, artifacts/packed and temporary disk for all modes"]
fn packed_files_round_trip_the_checkpoint_loader_and_match_the_published_ones() {
    let dir = tempfile::tempdir().unwrap();
    for mode in [Mode::Exact, Mode::NearExact, Mode::Fast] {
        let model = if mode == Mode::Exact {
            Arc::new(Model::load(MODEL_DIR).unwrap())
        } else {
            checkpoint_model(mode)
        };
        model.prepare_screened_head().unwrap();
        let file = dir.path().join(mode.packed_file_name().unwrap());
        model.write_packed(&file).unwrap();
        let reloaded = Arc::new(Model::load_packed(&file, true).unwrap());
        assert_eq!(reloaded.profile(), model.profile());
        let published = Path::new(PACKED_DIR).join(mode.packed_file_name().unwrap());
        let (ours, theirs) = (safetensors_metadata(&file), safetensors_metadata(&published));
        for key in [
            "format",
            "profile",
            "weight_bits",
            "tensors_sha256",
            "source_sha256",
            "model_revision",
        ] {
            assert_eq!(ours[key], theirs[key], "{mode} packed metadata {key}");
        }
        let from_checkpoint = tokens(&runner(model, MODEL_DIR, RunnerConfig::default()), JOURNAL, 300);
        let from_file = tokens(&runner(reloaded, MODEL_DIR, RunnerConfig::default()), JOURNAL, 300);
        assert_eq!(from_file, from_checkpoint, "{mode}");
        let from_published = tokens(
            &runner(packed_model(mode), PACKED_DIR, RunnerConfig::default()),
            JOURNAL,
            300,
        );
        assert_eq!(from_published, from_checkpoint, "{mode} published file");
    }
}

/// Speculation, the decode team, cross-page drafts and the screened head
/// change timing only.
#[test]
#[ignore = "needs artifacts/packed"]
fn speculation_decode_team_drafts_and_head_never_change_tokens() {
    let model = packed_model(Mode::NearExact);
    let base = RunnerConfig::default();
    let expected = tokens(&runner(model.clone(), PACKED_DIR, base.clone()), JOURNAL, 300);
    assert_eq!(expected.1, FinishReason::Length);
    let variants = [
        (
            "no speculation",
            RunnerConfig {
                speculation: None,
                ..base.clone()
            },
        ),
        (
            "fixed decode team",
            RunnerConfig {
                decode_threads: DecodeThreads::Fixed(4),
                ..base.clone()
            },
        ),
        (
            "full head",
            RunnerConfig {
                head: HeadMode::Full,
                ..base.clone()
            },
        ),
        (
            "explicit avx2 backend",
            RunnerConfig {
                backend: Backend::Avx2,
                ..base.clone()
            },
        ),
    ];
    for (name, config) in variants {
        assert_eq!(
            tokens(&runner(model.clone(), PACKED_DIR, config), JOURNAL, 300),
            expected,
            "{name}"
        );
    }
    // Drafts continuing from the previous page of a document.
    let pages = [SHORT, JOURNAL];
    let with_drafts = runner(model.clone(), PACKED_DIR, base.clone())
        .recognize_files(&pages, &options(300))
        .unwrap();
    let without = runner(
        model,
        PACKED_DIR,
        RunnerConfig {
            document_drafts: false,
            ..base
        },
    )
    .recognize_files(&pages, &options(300))
    .unwrap();
    for (a, b) in with_drafts.iter().zip(&without) {
        assert_eq!(a.token_ids, b.token_ids, "document drafts");
    }
    assert_eq!(with_drafts[1].token_ids, expected.0);
}

/// Each drafter must verify and accept real proposals, as well as preserve
/// the non-speculative tokens and stop reason in every mode. Packed exact
/// mode must also reproduce the published GPU smoke receipt's tokens.
/// The n-gram-only arm uses three-token matches on the journal page so its
/// first proposal accepts before timing-based backoff can begin.
#[test]
#[ignore = "needs all three packed modes, the published draft head, JOURNAL page and smoke image"]
fn speculative_drafters_verify_accept_and_preserve_tokens_in_every_mode() {
    let image = image::open(JOURNAL).unwrap().to_rgb8();
    let base = RunnerConfig {
        threads: 8,
        decode_threads: DecodeThreads::Fixed(4),
        document_drafts: false,
        speculation: Some(Speculation {
            min_match: 3,
            ..Speculation::default()
        }),
        ..RunnerConfig::default()
    };
    let head = with_default_draft_head(base.clone(), Path::new(PACKED_DIR), None, false);
    assert_eq!(head.drafter, Drafter::Head, "the published head must be discovered");
    assert!(head.draft_head.is_some());
    for mode in [Mode::Exact, Mode::NearExact, Mode::Fast] {
        // Match product loading: exact also needs the split FP32 cache for
        // speculation, rather than the packed file's reference cache.
        let packed = Path::new(PACKED_DIR).join(mode.packed_file_name().unwrap());
        let plan = resolve_weights(&ModelRequest {
            model_dir: Path::new(PACKED_DIR),
            model_file: Some(&packed),
            mode: Some(mode),
            split_exact: true,
            ..ModelRequest::default()
        })
        .unwrap();
        let model = Arc::new(load_model(&plan, false).unwrap());
        assert_eq!(model.profile(), mode.profile(true));
        if mode == Mode::Exact {
            let receipt: serde_json::Value =
                serde_json::from_str(include_str!("../reference/official-smoke-fp32.json")).unwrap();
            let expected: Vec<u32> = serde_json::from_value(receipt["token_ids"].clone()).unwrap();
            let result = runner(model.clone(), PACKED_DIR, head.clone())
                .recognize_file(
                    Path::new(SMOKE_DIR).join("canonical-rgb.png"),
                    &GenerationOptions {
                        max_dimension: receipt["max_image_size"].as_u64().unwrap() as u32,
                        min_dimension: receipt["min_image_size"].as_u64().unwrap() as u32,
                        ..options(receipt["max_new_tokens"].as_u64().unwrap() as usize)
                    },
                )
                .unwrap();
            assert_eq!(result.token_ids, expected, "packed exact GPU smoke tokens");
            assert_eq!(result.finish_reason, FinishReason::Eos);
            assert_eq!(result.mode, Some(Mode::Exact));
            assert_eq!(result.precision, "fp32");
        }
        let run = |config| {
            let mut probe = SpeculationProbe::default();
            let result = runner(model.clone(), PACKED_DIR, config)
                .recognize_with_trace(&image, &options(64), &mut probe)
                .unwrap();
            (result, probe)
        };
        let (plain, probe) = run(RunnerConfig {
            speculation: None,
            ..base.clone()
        });
        assert_eq!(plain.finish_reason, FinishReason::Length, "{mode}");
        assert_eq!(probe.verifies, 0, "{mode}: speculation disabled");
        assert_eq!(plain.output_tokens, probe.steps + 1, "{mode}: plain decode callbacks");
        for config in [
            base.clone(),
            head.clone(),
            RunnerConfig {
                drafter: Drafter::Both,
                ..head.clone()
            },
        ] {
            let drafter = config.drafter;
            let (result, probe) = run(config);
            assert_eq!(result.token_ids, plain.token_ids, "{mode} {drafter:?}");
            assert_eq!(result.finish_reason, plain.finish_reason, "{mode} {drafter:?}");
            assert!(
                probe.verifies > 0,
                "{mode} {drafter:?}: no draft verification: {probe:?}"
            );
            // Prefill supplies one token and each target step supplies one
            // more. Additional output tokens therefore require accepted drafts.
            assert!(
                result.output_tokens > probe.steps + 1,
                "{mode} {drafter:?}: no accepted drafts: {probe:?}"
            );
            eprintln!("{mode} {drafter:?}: {} output tokens, {probe:?}", result.output_tokens);
        }
    }
}

/// The repetition stop ends a looping page early without changing what was
/// generated before the stop.
#[test]
#[ignore = "needs artifacts/packed and a looping corpus page"]
fn repetition_stop_yields_a_prefix_of_the_unstopped_output() {
    let model = packed_model(Mode::NearExact);
    let stopped = tokens(&runner(model.clone(), PACKED_DIR, RunnerConfig::default()), LOOP, 4096);
    assert_eq!(stopped.1, FinishReason::Repetition);
    let free = tokens(
        &runner(
            model,
            PACKED_DIR,
            RunnerConfig {
                repetition_stop: false,
                ..RunnerConfig::default()
            },
        ),
        LOOP,
        4096,
    );
    assert_ne!(free.1, FinishReason::Repetition);
    assert!(free.0.len() > stopped.0.len());
    assert_eq!(&free.0[..stopped.0.len()], &stopped.0[..]);
}

/// The pinned trace hashes of this target, which must be one of the two that
/// have them.
fn pinned_trace_hashes() -> [&'static str; 3] {
    TRACE_SHA256.expect(
        "no tensor-trace hashes are pinned for this target: x86-64 Windows (MSVC) and x86-64 Linux (glibc) have them",
    )
}

/// The built `focr` writes the pinned exact-mode smoke trace: the check that
/// `tools/check.sh --smoke` and `tools/check.ps1 -Smoke` run, so the hash
/// lives only in [`TRACE_SHA256`].
#[test]
#[ignore = "needs artifacts/model and the smoke fixture"]
fn the_binary_writes_the_pinned_smoke_trace() {
    let [smoke_sha256, ..] = pinned_trace_hashes();
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("trace.safetensors");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_focr"))
        .args([
            "--no-config",
            "--model",
            MODEL_DIR,
            "--threads",
            "4",
            "--backend",
            "avx2",
            "trace",
        ])
        .arg("--fixture")
        .arg(Path::new(SMOKE_DIR).join("trace.safetensors"))
        .arg("--output")
        .arg(&out)
        .args(["--max-new-tokens", "17"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "focr trace: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(file_sha256(&out), smoke_sha256);
}

/// The tensor traces the receipts pin, under the reference configuration.
#[test]
#[ignore = "needs artifacts/model, the GPTQ overlay and the smoke fixture"]
fn tensor_traces_are_bitwise_pinned() {
    let [smoke_sha256, w16_sha256, w8_sha256] = pinned_trace_hashes();
    let fixture = Path::new(SMOKE_DIR).join("trace.safetensors");
    let dir = tempfile::tempdir().unwrap();
    let trace_hash = |model: Arc<Model>, config: RunnerConfig, name: &str| {
        let runner = runner(model, MODEL_DIR, config);
        let mut trace = TensorTrace::default();
        runner.trace_reference(&fixture, 17, &mut trace).unwrap();
        let out = dir.path().join(name);
        trace.save(&out).unwrap();
        file_sha256(&out)
    };
    // `falcon-ocr --threads 4 --backend avx2 trace`.
    let exact = trace_hash(
        Arc::new(Model::load(MODEL_DIR).unwrap()),
        RunnerConfig {
            threads: 4,
            backend: Backend::Avx2,
            ..RunnerConfig::reference()
        },
        "smoke.safetensors",
    );
    assert_eq!(exact, smoke_sha256);
    // `focr eval --threads 8 --profile <profile> trace`, and for the 8-bit
    // profile `--w8-artifact artifacts/model/w8-gptq.safetensors` as well:
    // without it `eval` quantizes round-to-nearest, which is another trace.
    let eval = RunnerConfig {
        threads: 8,
        ..RunnerConfig::reference()
    };
    let w16 = Arc::new(Model::load_profile(MODEL_DIR, Profile::W16_BODY_KV_Q16, None).unwrap());
    assert_eq!(trace_hash(w16, eval.clone(), "w16.safetensors"), w16_sha256);
    let overlay = Path::new(MODEL_DIR).join("w8-gptq.safetensors");
    let w8 = Arc::new(Model::load_profile(MODEL_DIR, Profile::W8_BODY_KV_Q8, Some(&overlay)).unwrap());
    assert_eq!(trace_hash(w8, eval, "w8.safetensors"), w8_sha256);
}

/// `--max-dimension auto`: a routed page is exactly the fixed run at the
/// size the router chose, and a routed page that stops by length is rerun at
/// the cap (the result is then the fixed 1536 run).
#[test]
#[ignore = "needs artifacts/packed and the corpus"]
fn routed_pages_are_the_fixed_run_at_the_chosen_size() {
    use falcon_ocr::router::CAP;
    let runner = runner(packed_model(Mode::Fast), MODEL_DIR, RunnerConfig::default());
    for (page, max_new_tokens) in [(SHORT, 4096), (JOURNAL, 48)] {
        let auto = GenerationOptions {
            route: true,
            ..options(max_new_tokens)
        };
        let routed = runner.recognize_file(page, &auto).unwrap();
        let route = routed.route.clone().unwrap();
        let size = match &route.safety_net {
            Some(attempt) => {
                assert!(route.max_dimension < CAP, "{page}");
                assert!(matches!(
                    attempt.finish_reason,
                    FinishReason::Repetition | FinishReason::Length
                ));
                CAP
            }
            None => {
                assert!(
                    route.max_dimension == CAP || routed.finish_reason == FinishReason::Eos,
                    "{page}"
                );
                route.max_dimension
            }
        };
        let fixed = runner.recognize_file(page, &auto.at(size)).unwrap();
        assert_eq!(routed.token_ids, fixed.token_ids, "{page} at {size}");
        assert_eq!((routed.width, routed.height), (fixed.width, fixed.height), "{page}");
        assert!(fixed.route.is_none());
    }
}
