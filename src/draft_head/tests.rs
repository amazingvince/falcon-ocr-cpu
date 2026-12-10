//! Unit and parity tests for [`super::DraftHead`].
use std::path::Path;

use safetensors::SafeTensors;

use super::{
    BatchDraftScratch, DIM, DraftHead, DraftOptions,
    DraftRows::{Batch, Single},
    DraftState, DraftTree, EXTRA_CHUNK_CONFIDENCE, FFN, GROUP, HEAD_DIM, HEADS, Head, KV_WIDTH, QKV, Scratch, Simd,
    attend::{attend, top_probability},
    tensor_f32,
};
use crate::{config::DraftKv, quant::linear::QuantLinear};

fn options(kv: DraftKv, window: usize) -> DraftOptions {
    DraftOptions {
        confidence: 0.0,
        backoff: 0,
        window,
        kv,
        path_gate: false,
    }
}

fn test_simds() -> Vec<Simd> {
    [
        Simd::Scalar,
        #[cfg(target_arch = "x86_64")]
        Simd::Avx2,
        #[cfg(target_arch = "aarch64")]
        Simd::Neon,
        Simd::Auto,
    ]
    .into_iter()
    .filter(|s| s.validate().is_ok())
    .collect()
}

/// The vectorized top-1 probability matches the scalar softmax.
#[test]
fn top_probability_matches_scalar_softmax() {
    for n in [1, 7, 8, 100, 16383] {
        let logits: Vec<f32> = (0..n).map(|i| ((i * 7919 % 1009) as f32 - 504.0) / 40.0).collect();
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let best = logits.iter().position(|&x| x == max).unwrap();
        let p = 1.0 / logits.iter().map(|&x| f64::from(x - max).exp()).sum::<f64>();
        for simd in test_simds() {
            let (b, q) = top_probability(&logits, simd);
            assert_eq!(b, best);
            assert!(
                (f64::from(q) - p).abs() < 1e-5 * p.max(1e-3),
                "{n} {simd:?}: {q} vs {p}"
            );
        }
    }
}

/// Int8 draft attention stays close to FP32 attention on every backend,
/// and a window attends to exactly the newest positions.
#[test]
fn int8_attention_and_window() {
    let rows = 300;
    let chain = 2;
    let x = |i: usize| ((i * 7919 % 1009) as f32 - 504.0) / 250.0;
    let keys: Vec<f32> = (0..rows * KV_WIDTH).map(|i| x(3 * i + 1)).collect();
    let values: Vec<f32> = (0..rows * KV_WIDTH).map(|i| x(5 * i + 2)).collect();
    let q: Vec<f32> = (0..QKV).map(|i| x(7 * i + 3)).collect();
    let chain_keys: Vec<f32> = (0..chain * KV_WIDTH).map(|i| x(11 * i + 4)).collect();
    let chain_values: Vec<f32> = (0..chain * KV_WIDTH).map(|i| x(13 * i + 5)).collect();
    let run = |kv, window, simd| {
        let mut st = DraftState::new(options(kv, window));
        for t in 0..rows {
            let at = t * KV_WIDTH..(t + 1) * KV_WIDTH;
            st.kv.push(&keys[at.clone()], &values[at]);
        }
        st.len = rows;
        st.buf.qkv = q.clone();
        st.buf.chain_keys = chain_keys.clone();
        st.buf.chain_values = chain_values.clone();
        attend(&mut st, rows, simd);
        st.buf.attn
    };
    let reference = |start: usize| {
        let mut out = vec![0.0_f32; HEADS * HEAD_DIM];
        for h in 0..HEADS {
            let g = h / 2;
            let row = |t: usize| -> (&[f32], &[f32]) {
                let (k, v, r) = if t < rows {
                    (&keys, &values, t)
                } else {
                    (&chain_keys, &chain_values, t - rows)
                };
                let at = r * KV_WIDTH + g * HEAD_DIM..r * KV_WIDTH + (g + 1) * HEAD_DIM;
                (&k[at.clone()], &v[at])
            };
            let positions: Vec<usize> = (start..rows + chain).collect();
            let scores: Vec<f64> = positions
                .iter()
                .map(|&t| {
                    let qh = &q[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                    qh.iter()
                        .zip(row(t).0)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum::<f64>()
                        / 8.0
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f64 = weights.iter().sum();
            for (w, &t) in weights.iter().zip(&positions) {
                for (o, v) in out[h * HEAD_DIM..(h + 1) * HEAD_DIM].iter_mut().zip(row(t).1) {
                    *o += (w / sum * f64::from(*v)) as f32;
                }
            }
        }
        out
    };
    let error = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0_f32, f32::max);
    for window in [0, 1, 64, rows, 1000] {
        let expected = reference(if window == 0 { 0 } else { rows.saturating_sub(window) });
        let exact = run(DraftKv::F32, window, Simd::Scalar);
        assert!(
            error(&exact, &expected) < 1e-4,
            "f32 window {window}: {}",
            error(&exact, &expected)
        );
        for simd in test_simds() {
            let int8 = run(DraftKv::Q8, window, simd);
            let e = error(&int8, &expected);
            assert!(e < 0.03, "int8 window {window} {simd:?}: {e}");
        }
    }
}

#[test]
#[ignore = "needs matching FALCON_OCR_DRAFT_HEAD and FALCON_OCR_DRAFT_PACKED files"]
fn prepacked_head_matches_w4_quantization_of_fp32_head() {
    let raw_path = std::env::var_os("FALCON_OCR_DRAFT_HEAD").expect("set FALCON_OCR_DRAFT_HEAD");
    let packed_path = std::env::var_os("FALCON_OCR_DRAFT_PACKED").expect("set FALCON_OCR_DRAFT_PACKED");
    let raw_bytes = std::fs::read(&raw_path).unwrap();
    let raw_tensors = SafeTensors::deserialize(&raw_bytes).unwrap();
    let fp32_loaded = DraftHead::load(Path::new(&raw_path)).unwrap();
    assert_eq!(fp32_loaded.fc.bits(), 8, "FP32 draft heads load as INT8 group-64");
    let b = DraftHead::load(Path::new(&packed_path)).unwrap();
    assert_eq!(b.fc.bits(), 4, "prepacked W4 draft heads load as W4G32");
    assert_eq!(fp32_loaded.layers, b.layers);
    assert_eq!(fp32_loaded.vocab, b.vocab);
    assert_eq!(fp32_loaded.norm, b.norm);
    let check_w4 = |name: &str, out_dim: usize, in_dim: usize, right: &QuantLinear| {
        let b0 = format!("blocks.0.{name}");
        let key = if raw_tensors.tensor(&b0).is_ok() {
            b0.as_str()
        } else {
            name
        };
        let w = tensor_f32(&raw_tensors, key, &[out_dim, in_dim]).unwrap();
        let left = QuantLinear::quantize_w4g32_asym(&w, out_dim, in_dim).unwrap();
        assert!(left.raw_parts() == right.raw_parts(), "{name} packed weights differ");
    };
    let n_feat = b.layers.len();
    check_w4("fc.weight", DIM, n_feat * DIM, &b.fc);
    check_w4("qkv.weight", QKV, 2 * DIM, &b.qkv);
    check_w4("o.weight", DIM, HEADS * HEAD_DIM, &b.o);
    check_w4("w13.weight", 2 * FFN, DIM, &b.w13);
    check_w4("w2.weight", DIM, FFN, &b.w2);
}

#[test]
#[ignore = "timing probe; needs FALCON_OCR_DRAFT_HEAD; run in release with --nocapture"]
fn draft_step_profile() {
    let path = std::path::PathBuf::from(std::env::var("FALCON_OCR_DRAFT_HEAD").expect("FALCON_OCR_DRAFT_HEAD"));
    let head = DraftHead::load(&path).unwrap();
    let team = crate::team::Team::new(12).unwrap();
    let _entered = team.enter(team.size());
    let simd = Simd::Auto;
    let embedding = vec![0.01_f32; DIM];
    let features: Vec<f32> = (0..3 * DIM).map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0).collect();
    let variants = [
        ("f32", DraftKv::F32, 0),
        ("int8", DraftKv::Q8, 0),
        ("int8 window 1024", DraftKv::Q8, 1024),
        ("int8 window 256", DraftKv::Q8, 256),
    ];
    let mut states: Vec<DraftState> = variants
        .iter()
        .map(|&(_, kv, window)| {
            let mut st = DraftState::new(options(kv, window));
            for _ in 0..1500 {
                head.push_rows(
                    Single(&mut st, &[42]),
                    |_, _| &features,
                    &|_, buf: &mut [f32; DIM]| buf.copy_from_slice(&embedding),
                    simd,
                )
                .unwrap();
            }
            st
        })
        .collect();
    let time = |label: &str, reps: usize, f: &mut dyn FnMut()| {
        f();
        let t = std::time::Instant::now();
        for _ in 0..reps {
            f();
        }
        println!("{label:28} {:.3} ms", t.elapsed().as_secs_f64() * 1e3 / reps as f64);
    };
    let mut scratch = Scratch::default();
    let (x768, x1536, x1024, x2304) = (
        vec![0.1_f32; DIM],
        vec![0.1_f32; 2 * DIM],
        vec![0.1_f32; 1024],
        vec![0.1_f32; FFN],
    );
    let mut out = vec![0.0_f32; 32768];
    time("fc      2304 -> 768", 300, &mut || {
        head.fc.linear(&x2304, 1, &mut out[..DIM], &mut scratch, simd).unwrap()
    });
    time("qkv     1536 -> 2048", 300, &mut || {
        head.qkv.linear(&x1536, 1, &mut out[..QKV], &mut scratch, simd).unwrap()
    });
    time("o       1024 -> 768", 300, &mut || {
        head.o.linear(&x1024, 1, &mut out[..DIM], &mut scratch, simd).unwrap()
    });
    time("w13      768 -> 4608", 300, &mut || {
        head.w13
            .linear(&x768, 1, &mut out[..2 * FFN], &mut scratch, simd)
            .unwrap()
    });
    time("w2      2304 -> 768", 300, &mut || {
        head.w2.linear(&x2304, 1, &mut out[..DIM], &mut scratch, simd).unwrap()
    });
    let v = head.vocab.len();
    let mut low = Vec::new();
    time("head     768 -> vocab", 300, &mut || {
        head.head
            .logits_rows(&x768, 1, &mut low, &mut out[..v], &mut scratch, simd)
            .unwrap()
    });
    time("softmax top-1 over vocab", 300, &mut || {
        std::hint::black_box(top_probability(&out[..v], simd));
    });
    let mut drafted = Vec::new();
    for ((label, ..), st) in variants.iter().zip(&mut states) {
        st.buf.qkv.resize(QKV, 0.1);
        time(&format!("attention {label}"), 300, &mut || attend(st, 1500, simd));
        time(&format!("draft step {label}"), 300, &mut || {
            head.draft(
                st,
                1,
                &|_, buf: &mut [f32; DIM]| buf.copy_from_slice(&embedding),
                &mut drafted,
                simd,
            )
            .unwrap()
        });
    }
    let mut st2 = DraftState::new(options(DraftKv::F32, 0));
    time("feed one position", 300, &mut || {
        head.push_rows(
            Single(&mut st2, &[42]),
            |_, _| &features,
            &|_, buf: &mut [f32; DIM]| buf.copy_from_slice(&embedding),
            simd,
        )
        .unwrap()
    });
}

#[test]
#[ignore = "needs an exported draft head (FALCON_OCR_DRAFT_HEAD) and artifacts/model"]
fn matches_the_pytorch_chain() {
    let path = std::path::PathBuf::from(std::env::var("FALCON_OCR_DRAFT_HEAD").expect("FALCON_OCR_DRAFT_HEAD"));
    let head = DraftHead::load(&path).unwrap();
    let fixture: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path.with_extension("fixture.json")).unwrap()).unwrap();
    let features: Vec<f32> = fixture["features"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect();
    let tokens: Vec<u32> = fixture["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    let bytes = std::fs::read("artifacts/model/model.safetensors").unwrap();
    let tensors = SafeTensors::deserialize(&bytes).unwrap();
    let embedding = tensor_f32(&tensors, "tok_embeddings.weight", &[65536, DIM]).unwrap();
    let embed =
        |t: u32, buf: &mut [f32; DIM]| buf.copy_from_slice(&embedding[t as usize * DIM..(t as usize + 1) * DIM]);
    let simd = Simd::Auto;
    let expected: Vec<(u32, f64)> = fixture["chain"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| {
            let top = c["top_logits"].as_array().unwrap();
            let margin = top[0].as_f64().unwrap() - top[1].as_f64().unwrap();
            (c["token"].as_u64().unwrap() as u32, margin)
        })
        .collect();
    for kv in [DraftKv::F32, DraftKv::Q8] {
        let mut st = DraftState::new(options(kv, 0));
        let row = |i: usize| &features[i * 3 * DIM..(i + 1) * 3 * DIM];
        head.push_rows(Single(&mut st, &tokens[..4]), |_, r| row(r), &embed, simd)
            .unwrap();
        head.push_rows(Single(&mut st, &tokens[4..]), |_, r| row(4 + r), &embed, simd)
            .unwrap();
        let mut out = Vec::new();
        head.draft(&mut st, 4, &embed, &mut out, simd).unwrap();
        assert_eq!(out.len(), expected.len(), "chain length ({kv:?} keys and values)");
        for (j, (&drafted, &(token, margin))) in out.iter().zip(&expected).enumerate() {
            if drafted != token {
                assert!(
                    margin < 0.25,
                    "step {j} ({kv:?} keys and values): drafted {drafted}, PyTorch {token} with margin {margin}"
                );
                break;
            }
        }
    }
}

#[test]
fn draft_head_validation_rejects_bad_vocab_and_layers() {
    let q = |o: usize, i: usize| QuantLinear::quantize(&vec![0.0_f32; o * i], o, i, GROUP).unwrap();
    let make = |layers: Vec<usize>, vocab: Vec<u32>| {
        let n_feat = layers.len();
        DraftHead {
            layers,
            fc: q(DIM, n_feat * DIM),
            qkv: q(QKV, 2 * DIM),
            o: q(DIM, HEADS * HEAD_DIM),
            w13: q(2 * FFN, DIM),
            w2: q(DIM, FFN),
            head: Head::Dense(q(vocab.len(), DIM)),
            norm: vec![1.0; DIM],
            vocab,
            inv_freq: [1.0; HEAD_DIM / 2],
            draft_window: 0,
            draft_sink_tokens: 0,
        }
    };
    let cfg: crate::config::ModelConfig =
        serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap();
    assert!(
        make(vec![0, 10, cfg.n_layers - 1], vec![1, 2])
            .check_model(&cfg)
            .is_ok()
    );
    assert!(
        make(vec![2, 11, 19, cfg.n_layers - 1], vec![1, 2])
            .check_model(&cfg)
            .is_ok()
    );
    assert!(make(vec![0, 10, cfg.n_layers], vec![1, 2]).check_model(&cfg).is_err());
    assert!(
        make(vec![0, 10, 10], vec![1, 2]).check_model(&cfg).is_err(),
        "duplicate feature layer indices must be rejected"
    );
    assert!(
        make(vec![0, 10, 21], vec![cfg.vocab_size as u32])
            .check_model(&cfg)
            .is_err()
    );

    // NaN logits and NaN K/V rows must stop drafting even with confidence == 0.0
    // on both F32 and Q8 KV caches.
    let head = make(vec![0, 10, 21], vec![1, 2]);
    let nan_features = vec![f32::NAN; 3 * DIM];
    let emb = vec![1.0_f32; DIM];
    let copy_emb = |_: u32, buf: &mut [f32; DIM]| buf.copy_from_slice(&emb);
    for kv_mode in [DraftKv::F32, DraftKv::Q8] {
        let mut st = DraftState::new(options(kv_mode, 0));
        head.push_rows(Single(&mut st, &[1]), |_, _| &nan_features, &copy_emb, Simd::Scalar)
            .unwrap();
        let mut drafted = Vec::new();
        head.draft(&mut st, 4, &copy_emb, &mut drafted, Simd::Scalar).unwrap();
        assert!(drafted.is_empty(), "NaN logits must not draft tokens ({kv_mode:?})");

        let mut tree = DraftTree::default();
        head.draft_tree(&mut st, 7, 7, &copy_emb, &mut tree, Simd::Scalar)
            .unwrap();
        assert_eq!(tree.drafted(), 0, "NaN logits must not draft a tree ({kv_mode:?})");
    }

    // Directly verify `DraftKv::Q8` propagates non-finite K or V rows cleanly
    // instead of turning `NaN` into `0.0`.
    let finite_kv = vec![0.25_f32; KV_WIDTH];
    let mut nan_kv = finite_kv.clone();
    nan_kv[0] = f32::NAN;
    for simd in test_simds() {
        for nan_in_key in [true, false] {
            let mut st_q8 = DraftState::new(options(DraftKv::Q8, 16));
            st_q8.kv.push(&finite_kv, &finite_kv);
            if nan_in_key {
                st_q8.kv.push(&nan_kv, &finite_kv);
            } else {
                st_q8.kv.push(&finite_kv, &nan_kv);
            }
            st_q8.len = 2;
            st_q8.buf.qkv = vec![0.125_f32; QKV];
            attend(&mut st_q8, 2, simd);
            assert!(
                st_q8.buf.attn[..2 * HEAD_DIM].iter().all(|v| v.is_nan()),
                "Q8 must propagate non-finite {} ({simd:?})",
                if nan_in_key { "key" } else { "value" }
            );
        }
    }

    // `draft_roots_batch` rejects batches exceeding `MAX_ROWS`.
    let too_many: Vec<DraftState> = (0..=crate::head_screen::MAX_ROWS)
        .map(|_| DraftState::new(options(DraftKv::Q8, 0)))
        .collect();
    let mut work = BatchDraftScratch::default();
    let batch_err = head.draft_roots_batch(&too_many, &mut work, Simd::Scalar).unwrap_err();
    assert!(
        batch_err.to_string().contains("MAX_ROWS"),
        "expected MAX_ROWS error, got {batch_err}"
    );
}

#[test]
fn draft_tree_preserves_topology_and_matches_root_of_chain() {
    let q = |o: usize, i: usize, seed: usize| {
        let w: Vec<f32> = (0..o * i)
            .map(|k| (((k * 17 + seed) % 29) as f32 - 14.0) * 0.02)
            .collect();
        QuantLinear::quantize(&w, o, i, GROUP).unwrap()
    };
    let head = DraftHead {
        layers: vec![0, 10, 21],
        fc: q(DIM, 3 * DIM, 1),
        qkv: q(QKV, 2 * DIM, 2),
        o: q(DIM, HEADS * HEAD_DIM, 3),
        w13: q(2 * FFN, DIM, 4),
        w2: q(DIM, FFN, 5),
        head: Head::Dense(q(16, DIM, 6)),
        norm: vec![1.0; DIM],
        vocab: (100..116).collect(),
        inv_freq: std::array::from_fn(|i| 10000_f32.powf(-(i as f32) / (HEAD_DIM / 2) as f32)),
        draft_window: 0,
        draft_sink_tokens: 0,
    };
    let mut opt = options(DraftKv::Q8, 0);
    opt.confidence = 0.0;
    let mut st = DraftState::new(opt);
    let features: Vec<f32> = (0..3 * DIM).map(|i| ((i * 13) % 31) as f32 * 0.03 - 0.4).collect();
    let emb: Vec<f32> = (0..DIM).map(|i| ((i * 7) % 23) as f32 * 0.04 - 0.4).collect();
    let copy_emb = |_: u32, buf: &mut [f32; DIM]| buf.copy_from_slice(&emb);
    head.push_rows(Single(&mut st, &[101]), |_, _| &features, &copy_emb, Simd::Auto)
        .unwrap();

    let mut chain = Vec::new();
    head.draft(&mut st, 4, &copy_emb, &mut chain, Simd::Auto).unwrap();
    let mut tree = DraftTree::default();
    head.draft_tree(&mut st, 7, 4, &copy_emb, &mut tree, Simd::Auto)
        .unwrap();
    assert_eq!(tree.len, 8, "confidence=0 should fill the full 8-node tree");
    assert_eq!(tree.tokens[1], chain[0], "highest-probability root child matches chain");
    assert_eq!(tree.mask[0], 1);
    for r in 1..tree.len {
        let p = tree.parent[r] as usize;
        assert!(p < r, "node {r} parent {p} must precede it");
        assert_eq!(tree.depth[r], tree.depth[p] + 1);
        assert!(tree.depth[r] <= 4);
        assert_eq!(tree.mask[r], tree.mask[p] | (1_u8 << r));
        assert!(head.vocab.contains(&tree.tokens[r]));
    }

    let features2: Vec<f32> = (0..3 * DIM).map(|i| ((i * 19 + 5) % 37) as f32 * 0.03 - 0.5).collect();
    let emb2: Vec<f32> = (0..DIM).map(|i| ((i * 11 + 3) % 29) as f32 * 0.04 - 0.5).collect();
    let copy_emb2 = |_: u32, buf: &mut [f32; DIM]| buf.copy_from_slice(&emb2);
    let copy_both = |t: u32, buf: &mut [f32; DIM]| buf.copy_from_slice(if t == 101 { &emb } else { &emb2 });
    let mut s1 = DraftState::new(opt);
    let mut s2 = DraftState::new(opt);
    head.push_rows(Single(&mut s1, &[101]), |_, _| &features, &copy_emb, Simd::Auto)
        .unwrap();
    head.push_rows(Single(&mut s2, &[102]), |_, _| &features2, &copy_emb2, Simd::Auto)
        .unwrap();
    let mut t1_ref = DraftTree::default();
    let mut t2_ref = DraftTree::default();
    head.draft_tree(&mut s1, 3, 3, &copy_emb, &mut t1_ref, Simd::Auto)
        .unwrap();
    head.draft_tree(&mut s2, 3, 3, &copy_emb2, &mut t2_ref, Simd::Auto)
        .unwrap();

    let mut b_states = [DraftState::new(opt), DraftState::new(opt)];
    let mut work = BatchDraftScratch::default();
    let toks: [&[u32]; 2] = [&[101], &[102]];
    head.push_rows(
        Batch(&mut b_states, &toks, &mut work),
        |p, _| if p == 0 { &features } else { &features2 },
        &copy_both,
        Simd::Auto,
    )
    .unwrap();
    head.draft_roots_batch(&b_states, &mut work, Simd::Auto).unwrap();
    let mut b_trees = [DraftTree::default(), DraftTree::default()];
    head.draft_trees_global_batch(
        &mut b_states,
        &mut work,
        &[3, 3],
        &[3, 3],
        2,
        6,
        EXTRA_CHUNK_CONFIDENCE,
        &copy_both,
        &mut b_trees,
        Simd::Auto,
    )
    .unwrap();
    let [t1_bat, t2_bat] = b_trees;
    assert_eq!(t1_bat.len, t1_ref.len);
    assert_eq!(t1_bat.tokens[1..t1_bat.len], t1_ref.tokens[1..t1_ref.len]);
    assert_eq!(t1_bat.mask[..t1_bat.len], t1_ref.mask[..t1_ref.len]);
    assert_eq!(t2_bat.len, t2_ref.len);
    assert_eq!(t2_bat.tokens[1..t2_bat.len], t2_ref.tokens[1..t2_ref.len]);
    assert_eq!(t2_bat.mask[..t2_bat.len], t2_ref.mask[..t2_ref.len]);
}

#[test]
fn four_layer_draft_head_push_and_tree_batch_match() {
    let q = |o: usize, i: usize, seed: usize| {
        let w: Vec<f32> = (0..o * i)
            .map(|k| (((k * 17 + seed) % 29) as f32 - 14.0) * 0.02)
            .collect();
        QuantLinear::quantize(&w, o, i, GROUP).unwrap()
    };
    let head = DraftHead {
        layers: vec![2, 11, 19, 21],
        fc: q(DIM, 4 * DIM, 7),
        qkv: q(QKV, 2 * DIM, 2),
        o: q(DIM, HEADS * HEAD_DIM, 3),
        w13: q(2 * FFN, DIM, 4),
        w2: q(DIM, FFN, 5),
        head: Head::Dense(q(16, DIM, 6)),
        norm: vec![1.0; DIM],
        vocab: (100..116).collect(),
        inv_freq: std::array::from_fn(|i| 10000_f32.powf(-(i as f32) / (HEAD_DIM / 2) as f32)),
        draft_window: 0,
        draft_sink_tokens: 0,
    };
    let mut opt = options(DraftKv::Q8, 0);
    opt.confidence = 0.0;
    let f1: Vec<f32> = (0..4 * DIM).map(|i| ((i * 13) % 31) as f32 * 0.03 - 0.4).collect();
    let f2: Vec<f32> = (0..4 * DIM).map(|i| ((i * 19 + 5) % 37) as f32 * 0.03 - 0.5).collect();
    let emb: Vec<f32> = (0..DIM).map(|i| ((i * 7) % 23) as f32 * 0.04 - 0.4).collect();
    let copy_emb = |_: u32, buf: &mut [f32; DIM]| buf.copy_from_slice(&emb);
    let mut s1 = DraftState::new(opt);
    let mut s2 = DraftState::new(opt);
    head.push_rows(Single(&mut s1, &[101]), |_, _| &f1, &copy_emb, Simd::Auto)
        .unwrap();
    head.push_rows(Single(&mut s2, &[102]), |_, _| &f2, &copy_emb, Simd::Auto)
        .unwrap();
    let mut t1_ref = DraftTree::default();
    let mut t2_ref = DraftTree::default();
    head.draft_tree(&mut s1, 3, 3, &copy_emb, &mut t1_ref, Simd::Auto)
        .unwrap();
    head.draft_tree(&mut s2, 3, 3, &copy_emb, &mut t2_ref, Simd::Auto)
        .unwrap();

    let mut b_states = [DraftState::new(opt), DraftState::new(opt)];
    let mut work = BatchDraftScratch::default();
    let toks: [&[u32]; 2] = [&[101], &[102]];
    head.push_rows(
        Batch(&mut b_states, &toks, &mut work),
        |p, _| if p == 0 { &f1 } else { &f2 },
        &copy_emb,
        Simd::Auto,
    )
    .unwrap();
    head.draft_roots_batch(&b_states, &mut work, Simd::Auto).unwrap();
    let mut b_trees = [DraftTree::default(), DraftTree::default()];
    head.draft_trees_global_batch(
        &mut b_states,
        &mut work,
        &[3, 3],
        &[3, 3],
        2,
        6,
        EXTRA_CHUNK_CONFIDENCE,
        &copy_emb,
        &mut b_trees,
        Simd::Auto,
    )
    .unwrap();
    let [t1_bat, t2_bat] = b_trees;
    assert_eq!(t1_bat.len, t1_ref.len);
    assert_eq!(t1_bat.tokens[1..t1_bat.len], t1_ref.tokens[1..t1_ref.len]);
    assert_eq!(t2_bat.len, t2_ref.len);
    assert_eq!(t2_bat.tokens[1..t2_bat.len], t2_ref.tokens[1..t2_ref.len]);
}

#[test]
fn push_rows_batch_and_draft_roots_batch_match_single_page_bitwise() {
    let q = |o: usize, i: usize, seed: usize| {
        let w: Vec<f32> = (0..o * i)
            .map(|k| (((k * 17 + seed) % 29) as f32 - 14.0) * 0.02)
            .collect();
        QuantLinear::quantize(&w, o, i, GROUP).unwrap()
    };
    for factored in [false, true] {
        let head_proj = if factored {
            Head::Factored {
                down: q(64, DIM, 8),
                up: q(24, 64, 9),
                rank: 64,
            }
        } else {
            Head::Dense(q(24, DIM, 6))
        };
        let head = DraftHead {
            layers: vec![0, 10, 21],
            fc: q(DIM, 3 * DIM, 1),
            qkv: q(QKV, 2 * DIM, 2),
            o: q(DIM, HEADS * HEAD_DIM, 3),
            w13: q(2 * FFN, DIM, 4),
            w2: q(DIM, FFN, 5),
            head: head_proj,
            norm: (0..DIM).map(|i| 0.8 + (i % 13) as f32 * 0.03).collect(),
            vocab: (200..224).collect(),
            inv_freq: std::array::from_fn(|i| 10000_f32.powf(-(i as f32) / (HEAD_DIM / 2) as f32)),
            draft_window: 0,
            draft_sink_tokens: 0,
        };
        let row_counts = [1_usize, 3, 2, 5];
        let feats: Vec<Vec<f32>> = row_counts
            .iter()
            .enumerate()
            .map(|(p, &n)| {
                (0..n * 3 * DIM)
                    .map(|i| ((i * (p + 11) + 7) % 41) as f32 * 0.025 - 0.5)
                    .collect()
            })
            .collect();
        let toks: Vec<Vec<u32>> = row_counts
            .iter()
            .enumerate()
            .map(|(p, &n)| (0..n).map(|r| 200 + ((p * 5 + r * 3) % 24) as u32).collect())
            .collect();
        let embs: Vec<Vec<f32>> = (0..24)
            .map(|v| (0..DIM).map(|i| ((i * (v + 7) + 3) % 37) as f32 * 0.03 - 0.5).collect())
            .collect();
        let emb_of = |t: u32, buf: &mut [f32; DIM]| buf.copy_from_slice(&embs[(t - 200) as usize]);

        for kv_mode in [DraftKv::F32, DraftKv::Q8] {
            for simd in [Simd::Scalar, Simd::Avx2, Simd::Neon, Simd::Auto]
                .into_iter()
                .filter(|s| s.validate().is_ok())
            {
                let opt = options(kv_mode, 4);
                let mut singles: Vec<DraftState> = (0..4).map(|_| head.new_state(opt, 16)).collect();
                for p in 0..4 {
                    head.push_rows(
                        Single(&mut singles[p], &toks[p]),
                        |_, r| &feats[p][r * 3 * DIM..(r + 1) * 3 * DIM],
                        &emb_of,
                        simd,
                    )
                    .unwrap();
                }

                let mut batched: Vec<DraftState> = (0..4).map(|_| head.new_state(opt, 16)).collect();
                let mut work = BatchDraftScratch::default();
                head.reserve_batch_scratch(&mut work, 4, 16);
                let tok_refs: Vec<&[u32]> = toks.iter().map(Vec::as_slice).collect();
                head.push_rows(
                    Batch(&mut batched, &tok_refs, &mut work),
                    |p, r| &feats[p][r * 3 * DIM..(r + 1) * 3 * DIM],
                    &emb_of,
                    simd,
                )
                .unwrap();

                for p in 0..4 {
                    assert_eq!(batched[p].len, singles[p].len);
                    assert_eq!(batched[p].token, singles[p].token);
                    assert_eq!(
                        batched[p].hidden.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        singles[p].hidden.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "hidden page {p} {kv_mode:?} {simd:?}"
                    );
                    assert_eq!(
                        batched[p].query.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        singles[p].query.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "query page {p} {kv_mode:?} {simd:?}"
                    );
                }

                head.draft_roots_batch(&batched, &mut work, simd).unwrap();
                let k_off = HEADS * HEAD_DIM;
                for (p, st) in singles.iter_mut().enumerate() {
                    st.buf.qkv.resize(QKV, 0.0);
                    st.buf.qkv[..k_off].copy_from_slice(&st.query);
                    st.buf.chain_keys.clear();
                    st.buf.chain_values.clear();
                    super::attend::attend(st, st.len, simd);
                    head.forward_block_rows(1, |_| &st.hidden, &mut st.buf, &mut st.scratch, simd)
                        .unwrap();
                    let (bat_h, bat_logits) = head.batch_root_outputs(&work, p);
                    assert_eq!(
                        bat_h.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        st.buf.h[..DIM].iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "root_h page {p} factored={factored} {kv_mode:?} {simd:?}"
                    );
                    assert_eq!(
                        bat_logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        st.buf.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "root_logits page {p} factored={factored} {kv_mode:?} {simd:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn loader_enforces_v1_layer_count_v2_header_count_no_duplicates_and_int8_vs_w4_quantization() {
    use super::{Dtype, FORMAT, FORMAT_V2, PACKED_FORMAT};
    use safetensors::tensor::TensorView;
    use std::collections::HashMap;

    let dir = tempfile::tempdir().unwrap();
    let vocab_bytes: Vec<u8> = (10_i32..74).flat_map(|v| v.to_le_bytes()).collect();
    let f32_bytes = |n: usize| -> Vec<u8> {
        (0..n)
            .flat_map(|i| (((i * 13 % 29) as f32 - 14.0) * 0.01).to_le_bytes())
            .collect()
    };
    let bf16_bytes = |n: usize, val: f32| -> Vec<u8> {
        let b = ((val.to_bits() >> 16) as u16).to_le_bytes();
        (0..n).flat_map(|_| b).collect()
    };

    let write_fp32_head = |name: &str, fmt: &str, layers: &str, extra_meta: &[(&str, &str)]| {
        let n_feat = layers.split(',').filter(|s| !s.is_empty()).count();
        let fc = f32_bytes(DIM * n_feat * DIM);
        let qkv = f32_bytes(QKV * 2 * DIM);
        let o = f32_bytes(DIM * HEADS * HEAD_DIM);
        let w13 = f32_bytes(2 * FFN * DIM);
        let w2 = f32_bytes(DIM * FFN);
        let head_w = f32_bytes(64 * DIM);
        let norm = f32_bytes(DIM);
        let views = vec![
            (
                "fc.weight",
                TensorView::new(Dtype::F32, vec![DIM, n_feat * DIM], &fc).unwrap(),
            ),
            (
                "qkv.weight",
                TensorView::new(Dtype::F32, vec![QKV, 2 * DIM], &qkv).unwrap(),
            ),
            (
                "o.weight",
                TensorView::new(Dtype::F32, vec![DIM, HEADS * HEAD_DIM], &o).unwrap(),
            ),
            (
                "w13.weight",
                TensorView::new(Dtype::F32, vec![2 * FFN, DIM], &w13).unwrap(),
            ),
            ("w2.weight", TensorView::new(Dtype::F32, vec![DIM, FFN], &w2).unwrap()),
            (
                "head.weight",
                TensorView::new(Dtype::F32, vec![64, DIM], &head_w).unwrap(),
            ),
            ("norm.weight", TensorView::new(Dtype::F32, vec![DIM], &norm).unwrap()),
            (
                "vocab_ids",
                TensorView::new(Dtype::I32, vec![64], &vocab_bytes).unwrap(),
            ),
        ];
        let mut meta = HashMap::from([
            ("format".to_owned(), fmt.to_owned()),
            ("image".to_owned(), "false".to_owned()),
            ("layers".to_owned(), layers.to_owned()),
        ]);
        for &(k, v) in extra_meta {
            meta.insert(k.to_owned(), v.to_owned());
        }
        let path = dir.path().join(name);
        safetensors::serialize_to_file(views, Some(meta), &path).unwrap();
        path
    };

    // 1. Published v1 FP32 head loads as INT8 group-64 (NOT 4-bit RTN).
    let v1_ok = write_fp32_head("v1_ok.safetensors", FORMAT, "0,10,21", &[]);
    let loaded_v1 = DraftHead::load(&v1_ok).unwrap();
    assert_eq!(loaded_v1.fc.bits(), 8, "FP32 draft head must stay INT8 group-64");
    assert_eq!(loaded_v1.fc.group_size(), 64);
    assert_eq!(loaded_v1.draft_window(), 0);
    assert_eq!(loaded_v1.draft_sink_tokens(), 0);
    assert_eq!(loaded_v1.resolve_window(None), 0);
    assert_eq!(loaded_v1.resolve_window(Some(128)), 128);

    // Metadata `draft_window` and `draft_sink_tokens` load and can be overridden.
    let v2_win = write_fp32_head(
        "v2_win.safetensors",
        FORMAT_V2,
        "2,11,19",
        &[
            ("n_feat_layers", "3"),
            ("draft_window", "512"),
            ("draft_sink_tokens", "4"),
        ],
    );
    let loaded_win = DraftHead::load(&v2_win).unwrap();
    assert_eq!(loaded_win.draft_window(), 512);
    assert_eq!(loaded_win.draft_sink_tokens(), 4);
    assert_eq!(
        loaded_win
            .new_state(options(DraftKv::Q8, loaded_win.resolve_window(None)), 64)
            .sink_tokens,
        4
    );
    assert_eq!(loaded_win.resolve_window(None), 512);
    assert_eq!(loaded_win.resolve_window(Some(0)), 0);
    assert_eq!(loaded_win.resolve_window(Some(64)), 64);
    let v2_bad_win = write_fp32_head(
        "v2_bad_win.safetensors",
        FORMAT_V2,
        "2,11,19",
        &[("n_feat_layers", "3"), ("draft_window", "nope")],
    );
    assert!(
        DraftHead::load(&v2_bad_win).is_err(),
        "non-numeric draft_window must fail"
    );
    let v2_bad_sink = write_fp32_head(
        "v2_bad_sink.safetensors",
        FORMAT_V2,
        "2,11,19",
        &[("n_feat_layers", "3"), ("draft_sink_tokens", "nope")],
    );
    assert!(
        DraftHead::load(&v2_bad_sink).is_err(),
        "non-numeric draft_sink_tokens must fail"
    );
    for (label, win, sink) in [
        ("sink_without_win", "0", "4"),
        ("sink_gt_half_win", "8", "5"),
        ("win_lt_two", "1", "0"),
    ] {
        let bad_pair = write_fp32_head(
            &format!("v2_{label}.safetensors"),
            FORMAT_V2,
            "2,11,19",
            &[
                ("n_feat_layers", "3"),
                ("draft_window", win),
                ("draft_sink_tokens", sink),
            ],
        );
        assert!(
            DraftHead::load(&bad_pair).is_err(),
            "invalid draft_window={win}, draft_sink_tokens={sink} must fail"
        );
    }

    // 2. v1 rejects != 3 layers and duplicate layers.
    let v1_four = write_fp32_head("v1_four.safetensors", FORMAT, "0,7,14,21", &[]);
    assert!(DraftHead::load(&v1_four).is_err(), "v1 must reject 4 layers");
    let v1_dup = write_fp32_head("v1_dup.safetensors", FORMAT, "0,10,10", &[]);
    assert!(DraftHead::load(&v1_dup).is_err(), "duplicate layers must fail");

    // 3. v2 requires n_feat_layers and rejects missing or mismatched values.
    let v2_ok = write_fp32_head("v2_ok.safetensors", FORMAT_V2, "2,11,19,21", &[("n_feat_layers", "4")]);
    let loaded_v2 = DraftHead::load(&v2_ok).unwrap();
    assert_eq!(loaded_v2.layers(), &[2, 11, 19, 21]);
    assert_eq!(loaded_v2.fc.bits(), 8);
    let v2_missing = write_fp32_head("v2_missing.safetensors", FORMAT_V2, "2,11,19,21", &[]);
    assert!(DraftHead::load(&v2_missing).is_err(), "missing n_feat_layers must fail");
    let v2_bad = write_fp32_head("v2_bad.safetensors", FORMAT_V2, "2,11,19,21", &[("n_feat_layers", "3")]);
    assert!(DraftHead::load(&v2_bad).is_err(), "mismatched n_feat_layers must fail");

    // 4. Prepacked W4 head loads at 4-bit group-32.
    let w4_qw = |rows: usize, cols: usize| vec![0x73_u8; rows * (cols / 2)];
    let norm = f32_bytes(DIM);
    let fc_qw = w4_qw(DIM, 3 * DIM);
    let fc_s = bf16_bytes(DIM * (3 * DIM / 32), 0.125);
    let fc_z = bf16_bytes(DIM * (3 * DIM / 32), -0.5);
    let qkv_qw = w4_qw(QKV, 2 * DIM);
    let qkv_s = bf16_bytes(QKV * (2 * DIM / 32), 0.125);
    let qkv_z = bf16_bytes(QKV * (2 * DIM / 32), -0.5);
    let o_qw = w4_qw(DIM, HEADS * HEAD_DIM);
    let o_s = bf16_bytes(DIM * (HEADS * HEAD_DIM / 32), 0.125);
    let o_z = bf16_bytes(DIM * (HEADS * HEAD_DIM / 32), -0.5);
    let w13_qw = w4_qw(2 * FFN, DIM);
    let w13_s = bf16_bytes(2 * FFN * (DIM / 32), 0.125);
    let w13_z = bf16_bytes(2 * FFN * (DIM / 32), -0.5);
    let w2_qw = w4_qw(DIM, FFN);
    let w2_s = bf16_bytes(DIM * (FFN / 32), 0.125);
    let w2_z = bf16_bytes(DIM * (FFN / 32), -0.5);
    let hd_qw = w4_qw(64, DIM);
    let hd_s = bf16_bytes(64 * (DIM / 32), 0.125);
    let hd_z = bf16_bytes(64 * (DIM / 32), -0.5);

    let packed_path = dir.path().join("packed_w4.safetensors");
    safetensors::serialize_to_file(
        vec![
            (
                "fc.qweight",
                TensorView::new(Dtype::U8, vec![DIM, 3 * DIM / 2], &fc_qw).unwrap(),
            ),
            (
                "fc.scales",
                TensorView::new(Dtype::BF16, vec![DIM, 3 * DIM / 32], &fc_s).unwrap(),
            ),
            (
                "fc.zeros",
                TensorView::new(Dtype::BF16, vec![DIM, 3 * DIM / 32], &fc_z).unwrap(),
            ),
            (
                "qkv.qweight",
                TensorView::new(Dtype::U8, vec![QKV, DIM], &qkv_qw).unwrap(),
            ),
            (
                "qkv.scales",
                TensorView::new(Dtype::BF16, vec![QKV, 2 * DIM / 32], &qkv_s).unwrap(),
            ),
            (
                "qkv.zeros",
                TensorView::new(Dtype::BF16, vec![QKV, 2 * DIM / 32], &qkv_z).unwrap(),
            ),
            (
                "o.qweight",
                TensorView::new(Dtype::U8, vec![DIM, HEADS * HEAD_DIM / 2], &o_qw).unwrap(),
            ),
            (
                "o.scales",
                TensorView::new(Dtype::BF16, vec![DIM, HEADS * HEAD_DIM / 32], &o_s).unwrap(),
            ),
            (
                "o.zeros",
                TensorView::new(Dtype::BF16, vec![DIM, HEADS * HEAD_DIM / 32], &o_z).unwrap(),
            ),
            (
                "w13.qweight",
                TensorView::new(Dtype::U8, vec![2 * FFN, DIM / 2], &w13_qw).unwrap(),
            ),
            (
                "w13.scales",
                TensorView::new(Dtype::BF16, vec![2 * FFN, DIM / 32], &w13_s).unwrap(),
            ),
            (
                "w13.zeros",
                TensorView::new(Dtype::BF16, vec![2 * FFN, DIM / 32], &w13_z).unwrap(),
            ),
            (
                "w2.qweight",
                TensorView::new(Dtype::U8, vec![DIM, FFN / 2], &w2_qw).unwrap(),
            ),
            (
                "w2.scales",
                TensorView::new(Dtype::BF16, vec![DIM, FFN / 32], &w2_s).unwrap(),
            ),
            (
                "w2.zeros",
                TensorView::new(Dtype::BF16, vec![DIM, FFN / 32], &w2_z).unwrap(),
            ),
            (
                "head.qweight",
                TensorView::new(Dtype::U8, vec![64, DIM / 2], &hd_qw).unwrap(),
            ),
            (
                "head.scales",
                TensorView::new(Dtype::BF16, vec![64, DIM / 32], &hd_s).unwrap(),
            ),
            (
                "head.zeros",
                TensorView::new(Dtype::BF16, vec![64, DIM / 32], &hd_z).unwrap(),
            ),
            ("norm.weight", TensorView::new(Dtype::F32, vec![DIM], &norm).unwrap()),
            (
                "vocab_ids",
                TensorView::new(Dtype::I32, vec![64], &vocab_bytes).unwrap(),
            ),
        ],
        Some(HashMap::from([
            ("format".to_owned(), PACKED_FORMAT.to_owned()),
            ("image".to_owned(), "false".to_owned()),
            ("layers".to_owned(), "0,10,21".to_owned()),
        ])),
        &packed_path,
    )
    .unwrap();
    let loaded_w4 = DraftHead::load(&packed_path).unwrap();
    assert_eq!(loaded_w4.fc.bits(), 4);
    assert_eq!(loaded_w4.fc.group_size(), 32);

    // v1 formats must reject `blocks.0.*` tensor names, while v2 accepts them.
    for (fmt, ok) in [(PACKED_FORMAT, false), (super::PACKED_FORMAT_V2, true)] {
        let b0_path = dir.path().join(format!("{fmt}.safetensors"));
        safetensors::serialize_to_file(
            [
                (
                    "fc.qweight",
                    TensorView::new(Dtype::U8, vec![DIM, 3 * DIM / 2], &fc_qw).unwrap(),
                ),
                (
                    "fc.scales",
                    TensorView::new(Dtype::BF16, vec![DIM, 3 * DIM / 32], &fc_s).unwrap(),
                ),
                (
                    "fc.zeros",
                    TensorView::new(Dtype::BF16, vec![DIM, 3 * DIM / 32], &fc_z).unwrap(),
                ),
                (
                    "blocks.0.qkv.qweight",
                    TensorView::new(Dtype::U8, vec![QKV, DIM], &qkv_qw).unwrap(),
                ),
                (
                    "blocks.0.qkv.scales",
                    TensorView::new(Dtype::BF16, vec![QKV, 2 * DIM / 32], &qkv_s).unwrap(),
                ),
                (
                    "blocks.0.qkv.zeros",
                    TensorView::new(Dtype::BF16, vec![QKV, 2 * DIM / 32], &qkv_z).unwrap(),
                ),
                (
                    "blocks.0.o.qweight",
                    TensorView::new(Dtype::U8, vec![DIM, HEADS * HEAD_DIM / 2], &o_qw).unwrap(),
                ),
                (
                    "blocks.0.o.scales",
                    TensorView::new(Dtype::BF16, vec![DIM, HEADS * HEAD_DIM / 32], &o_s).unwrap(),
                ),
                (
                    "blocks.0.o.zeros",
                    TensorView::new(Dtype::BF16, vec![DIM, HEADS * HEAD_DIM / 32], &o_z).unwrap(),
                ),
                (
                    "blocks.0.w13.qweight",
                    TensorView::new(Dtype::U8, vec![2 * FFN, DIM / 2], &w13_qw).unwrap(),
                ),
                (
                    "blocks.0.w13.scales",
                    TensorView::new(Dtype::BF16, vec![2 * FFN, DIM / 32], &w13_s).unwrap(),
                ),
                (
                    "blocks.0.w13.zeros",
                    TensorView::new(Dtype::BF16, vec![2 * FFN, DIM / 32], &w13_z).unwrap(),
                ),
                (
                    "blocks.0.w2.qweight",
                    TensorView::new(Dtype::U8, vec![DIM, FFN / 2], &w2_qw).unwrap(),
                ),
                (
                    "blocks.0.w2.scales",
                    TensorView::new(Dtype::BF16, vec![DIM, FFN / 32], &w2_s).unwrap(),
                ),
                (
                    "blocks.0.w2.zeros",
                    TensorView::new(Dtype::BF16, vec![DIM, FFN / 32], &w2_z).unwrap(),
                ),
                (
                    "head.qweight",
                    TensorView::new(Dtype::U8, vec![64, DIM / 2], &hd_qw).unwrap(),
                ),
                (
                    "head.scales",
                    TensorView::new(Dtype::BF16, vec![64, DIM / 32], &hd_s).unwrap(),
                ),
                (
                    "head.zeros",
                    TensorView::new(Dtype::BF16, vec![64, DIM / 32], &hd_z).unwrap(),
                ),
                ("norm.weight", TensorView::new(Dtype::F32, vec![DIM], &norm).unwrap()),
                (
                    "vocab_ids",
                    TensorView::new(Dtype::I32, vec![64], &vocab_bytes).unwrap(),
                ),
            ],
            Some(HashMap::from([
                ("format".to_owned(), fmt.to_owned()),
                ("image".to_owned(), "false".to_owned()),
                ("layers".to_owned(), "0,10,21".to_owned()),
                ("n_feat_layers".to_owned(), "3".to_owned()),
            ])),
            &b0_path,
        )
        .unwrap();
        assert_eq!(DraftHead::load(&b0_path).is_ok(), ok, "format {fmt}");
    }
}

#[test]
fn global_batch_tree_respects_skip_and_does_not_penalize_budget_starved_pages() {
    let q = |o: usize, i: usize, seed: usize| {
        let w: Vec<f32> = (0..o * i)
            .map(|k| (((k * 17 + seed) % 29) as f32 - 14.0) * 0.02)
            .collect();
        QuantLinear::quantize(&w, o, i, GROUP).unwrap()
    };
    let head = DraftHead {
        layers: vec![0, 10, 21],
        fc: q(DIM, 3 * DIM, 1),
        qkv: q(QKV, 2 * DIM, 2),
        o: q(DIM, HEADS * HEAD_DIM, 3),
        w13: q(2 * FFN, DIM, 4),
        w2: q(DIM, FFN, 5),
        head: Head::Dense(q(16, DIM, 6)),
        norm: vec![1.0; DIM],
        vocab: (100..116).collect(),
        inv_freq: std::array::from_fn(|i| 10000_f32.powf(-(i as f32) / (HEAD_DIM / 2) as f32)),
        draft_window: 0,
        draft_sink_tokens: 0,
    };
    let mut opt = options(DraftKv::Q8, 8);
    opt.confidence = 0.0;
    let f1: Vec<f32> = (0..3 * DIM).map(|i| ((i * 13) % 31) as f32 * 0.03 - 0.4).collect();
    let f2: Vec<f32> = (0..3 * DIM).map(|i| ((i * 19 + 5) % 37) as f32 * 0.03 - 0.5).collect();
    let emb: Vec<f32> = (0..DIM).map(|i| ((i * 7) % 23) as f32 * 0.04 - 0.4).collect();
    let copy_emb = |_: u32, buf: &mut [f32; DIM]| buf.copy_from_slice(&emb);

    let mut states = [DraftState::new(opt), DraftState::new(opt)];
    let mut work = BatchDraftScratch::default();
    head.push_rows(
        Batch(&mut states, &[&[101], &[102]], &mut work),
        |p, _| if p == 0 { &f1 } else { &f2 },
        &copy_emb,
        Simd::Auto,
    )
    .unwrap();
    // With global_budget == 1, only one page gets the single root slot; the
    // budget-starved second page must NOT suffer backoff failure!
    head.draft_roots_batch(&states, &mut work, Simd::Auto).unwrap();
    let mut trees = [DraftTree::default(), DraftTree::default()];
    head.draft_trees_global_batch(
        &mut states,
        &mut work,
        &[3, 3],
        &[3, 3],
        2,
        1,
        EXTRA_CHUNK_CONFIDENCE,
        &copy_emb,
        &mut trees,
        Simd::Auto,
    )
    .unwrap();
    assert_eq!(trees[0].drafted() + trees[1].drafted(), 1);
    assert_eq!((states[0].failures, states[0].skip), (0, 0));
    assert_eq!((states[1].failures, states[1].skip), (0, 0));

    // A page with active skip > 0 decrements skip without incrementing failures.
    states[0].skip = 2;
    states[0].failures = 1;
    head.draft_roots_batch(&states, &mut work, Simd::Auto).unwrap();
    head.draft_trees_global_batch(
        &mut states,
        &mut work,
        &[3, 3],
        &[3, 3],
        2,
        4,
        EXTRA_CHUNK_CONFIDENCE,
        &copy_emb,
        &mut trees,
        Simd::Auto,
    )
    .unwrap();
    assert_eq!(trees[0].drafted(), 0);
    assert_eq!((states[0].skip, states[0].failures), (1, 1));
    assert!(trees[1].drafted() > 0);

    // Phase B budget starvation: a 2-token uniform head gives exact probabilities
    // `[0.5, 0.5]`. With `confidence = 0.75` (`nf = 0.375`), `global_budget = 4`
    // places both roots per page (`0.5 + 0.5 = 1.0 >= 0.75`), while `global_budget = 2`
    // places only 1 root per page (`0.5 < 0.75`) and leaves each page's second root
    // in `frontier`; neither budget-starved page may be charged a backoff failure.
    let zero_q = |o: usize, i: usize| QuantLinear::quantize(&vec![0.0_f32; o * i], o, i, GROUP).unwrap();
    let uniform_head = DraftHead {
        layers: vec![0, 10, 21],
        fc: zero_q(DIM, 3 * DIM),
        qkv: zero_q(QKV, 2 * DIM),
        o: zero_q(DIM, HEADS * HEAD_DIM),
        w13: zero_q(2 * FFN, DIM),
        w2: zero_q(DIM, FFN),
        head: Head::Dense(zero_q(2, DIM)),
        norm: vec![1.0; DIM],
        vocab: vec![100, 101],
        inv_freq: [1.0; HEAD_DIM / 2],
        draft_window: 0,
        draft_sink_tokens: 0,
    };
    let mut phase_b_opt = options(DraftKv::Q8, 8);
    phase_b_opt.backoff = 4;
    phase_b_opt.confidence = 0.75;
    let mut pb_states = [DraftState::new(phase_b_opt), DraftState::new(phase_b_opt)];
    let emb_fn = |_: u32, dst: &mut [f32; DIM]| dst.copy_from_slice(&emb);
    uniform_head
        .push_rows(
            Batch(&mut pb_states, &[&[100], &[100]], &mut work),
            |_, _| &f1,
            &emb_fn,
            Simd::Auto,
        )
        .unwrap();
    uniform_head
        .draft_roots_batch(&pb_states, &mut work, Simd::Auto)
        .unwrap();
    uniform_head
        .draft_trees_global_batch(
            &mut pb_states,
            &mut work,
            &[4, 4],
            &[4, 4],
            2,
            4,
            EXTRA_CHUNK_CONFIDENCE,
            &emb_fn,
            &mut trees,
            Simd::Auto,
        )
        .unwrap();
    assert_eq!((trees[0].drafted(), trees[1].drafted()), (2, 2));
    uniform_head
        .draft_roots_batch(&pb_states, &mut work, Simd::Auto)
        .unwrap();
    uniform_head
        .draft_trees_global_batch(
            &mut pb_states,
            &mut work,
            &[4, 4],
            &[4, 4],
            2,
            2,
            EXTRA_CHUNK_CONFIDENCE,
            &emb_fn,
            &mut trees,
            Simd::Auto,
        )
        .unwrap();
    assert_eq!((trees[0].drafted(), trees[1].drafted()), (0, 0));
    assert_eq!((pb_states[0].failures, pb_states[0].skip), (0, 0));
    assert_eq!((pb_states[1].failures, pb_states[1].skip), (0, 0));

    // When a page receives a usable depth-1 draft (`0.5 >= 0.45`) and Phase B
    // runs out of global budget before expanding depth 2 (`global_budget = 2`
    // across two pages with `caps = [2, 2]`), `budget_starved` must NOT suppress
    // resetting a prior failure streak.
    pb_states[0].options.confidence = 0.45;
    pb_states[1].options.confidence = 0.45;
    pb_states[0].failures = 1;
    pb_states[1].failures = 1;
    pb_states[0].skip = 0;
    pb_states[1].skip = 0;
    uniform_head
        .draft_roots_batch(&pb_states, &mut work, Simd::Auto)
        .unwrap();
    uniform_head
        .draft_trees_global_batch(
            &mut pb_states,
            &mut work,
            &[2, 2],
            &[2, 2],
            2,
            2,
            EXTRA_CHUNK_CONFIDENCE,
            &|_, dst: &mut [f32; DIM]| dst.copy_from_slice(&emb),
            &mut trees,
            Simd::Auto,
        )
        .unwrap();
    assert_eq!((trees[0].drafted(), trees[1].drafted()), (1, 1));
    assert_eq!((pb_states[0].failures, pb_states[0].skip), (0, 0));
    assert_eq!((pb_states[1].failures, pb_states[1].skip), (0, 0));
}

#[test]
fn global_batch_tree_gates_tail_chunk_and_fills_twelve_rows() {
    let q_const = |o: usize, i: usize, val: f32| {
        let w = vec![val; o * i];
        QuantLinear::quantize(&w, o, i, GROUP).unwrap()
    };
    let head_low = DraftHead {
        layers: vec![0, 10, 21],
        fc: q_const(DIM, 3 * DIM, 0.0),
        qkv: q_const(QKV, 2 * DIM, 0.0),
        o: q_const(DIM, HEADS * HEAD_DIM, 0.0),
        w13: q_const(2 * FFN, DIM, 0.0),
        w2: q_const(DIM, FFN, 0.0),
        head: Head::Dense(q_const(16, DIM, 0.0)),
        norm: vec![1.0; DIM],
        vocab: (100..116).collect(),
        inv_freq: std::array::from_fn(|i| 10000_f32.powf(-(i as f32) / (HEAD_DIM / 2) as f32)),
        draft_window: 0,
        draft_sink_tokens: 0,
    };
    let mut opt = options(DraftKv::Q8, 8);
    opt.confidence = 0.05;
    let f_zero = vec![0.0_f32; 3 * DIM];
    let copy_emb = |_: u32, buf: &mut [f32; DIM]| buf.fill(0.0);

    // 4 pages with uniform logits (p = 1/16 = 0.0625 >= 0.05, < 0.72):
    // Phase A places 4 depth-1 roots (4 + 4 = 8 total rows), and the 0.72
    // tail gate prevents expanding into rows 9..=12.
    let mut states: Vec<DraftState> = (0..4).map(|_| DraftState::new(opt)).collect();
    let mut work = BatchDraftScratch::default();
    let tok_refs: [&[u32]; 4] = [&[100]; 4];
    head_low
        .push_rows(
            Batch(&mut states, &tok_refs, &mut work),
            |_, _| &f_zero,
            &copy_emb,
            Simd::Auto,
        )
        .unwrap();
    head_low.draft_roots_batch(&states, &mut work, Simd::Auto).unwrap();
    let mut trees = [
        DraftTree::default(),
        DraftTree::default(),
        DraftTree::default(),
        DraftTree::default(),
    ];
    head_low
        .draft_trees_global_batch(
            &mut states,
            &mut work,
            &[7; 4],
            &[7; 4],
            4,
            8,
            EXTRA_CHUNK_CONFIDENCE,
            &copy_emb,
            &mut trees,
            Simd::Auto,
        )
        .unwrap();
    let total_drafted_low: usize = trees.iter().map(DraftTree::drafted).sum();
    assert_eq!(total_drafted_low, 4);

    // Six pages with roughly 0.6 root confidence must use only the two
    // remaining rows in the first chunk. With two more occupied rows (for
    // plain roots or n-grams), none of those drafts should be admitted.
    opt.confidence = 0.45;
    let mut root_states: Vec<_> = (0..6).map(|_| DraftState::new(opt)).collect();
    head_low
        .push_rows(
            Batch(&mut root_states, &[&[100_u32][..]; 6], &mut work),
            |_, _| &f_zero,
            &copy_emb,
            Simd::Auto,
        )
        .unwrap();
    let mut root_trees: [DraftTree; 6] = Default::default();
    for (occupied, expected) in [(6, 2), (8, 0)] {
        head_low.draft_roots_batch(&root_states, &mut work, Simd::Auto).unwrap();
        for logits in work.buf.logits.chunks_exact_mut(16) {
            logits[0] = 22.5_f32.ln();
        }
        head_low
            .draft_trees_global_batch(
                &mut root_states,
                &mut work,
                &[2; 6],
                &[2; 6],
                occupied,
                crate::head_screen::MAX_ROWS - occupied,
                EXTRA_CHUNK_CONFIDENCE,
                &copy_emb,
                &mut root_trees,
                Simd::Auto,
            )
            .unwrap();
        assert_eq!(root_trees.iter().map(DraftTree::drafted).sum::<usize>(), expected);
    }

    // Now build a peaked head (token 0 logit >> others -> prob > 0.99 >= 0.72):
    // 4 pages with global_budget = 8 expand past 8 rows to fill all 12 rows.
    let mut head_w = vec![0.0_f32; 16 * DIM];
    head_w[..DIM].fill(0.5);
    let mut head_high = head_low;
    head_high.fc = q_const(DIM, 3 * DIM, 0.05);
    head_high.head = Head::Dense(QuantLinear::quantize(&head_w, 16, DIM, GROUP).unwrap());
    let f_pos = vec![1.0_f32; 3 * DIM];
    let mut states_hi: Vec<DraftState> = (0..4).map(|_| DraftState::new(opt)).collect();
    head_high
        .push_rows(
            Batch(&mut states_hi, &tok_refs, &mut work),
            |_, _| &f_pos,
            &copy_emb,
            Simd::Auto,
        )
        .unwrap();
    head_high.draft_roots_batch(&states_hi, &mut work, Simd::Auto).unwrap();
    head_high
        .draft_trees_global_batch(
            &mut states_hi,
            &mut work,
            &[7; 4],
            &[7; 4],
            4,
            8,
            EXTRA_CHUNK_CONFIDENCE,
            &copy_emb,
            &mut trees,
            Simd::Auto,
        )
        .unwrap();
    let total_drafted_hi: usize = trees.iter().map(DraftTree::drafted).sum();
    assert_eq!(total_drafted_hi, 8);
    assert!(trees.iter().all(|t| t.len <= super::MAX_TREE));

    // Two head-drafting pages fill the available rows through row eight.
    // Their high-confidence children still inherit the sub-0.72 root
    // probability, so neither tree should expand further.
    head_high
        .draft_roots_batch(&states_hi[..2], &mut work, Simd::Auto)
        .unwrap();
    for logits in work.buf.logits.chunks_exact_mut(16) {
        logits.fill(0.0);
        logits[0] = 22.5_f32.ln();
    }
    head_high
        .draft_trees_global_batch(
            &mut states_hi[..2],
            &mut work,
            &[7; 2],
            &[7; 2],
            6,
            6,
            EXTRA_CHUNK_CONFIDENCE,
            &copy_emb,
            &mut trees[..2],
            Simd::Auto,
        )
        .unwrap();
    assert!(trees[..2].iter().all(|t| t.drafted() == 1));
}

#[test]
fn draft_window_caps_base_kv_while_keeping_tree_ancestors() {
    let q = |o: usize, i: usize, seed: usize| {
        let w: Vec<f32> = (0..o * i)
            .map(|k| (((k * 17 + seed) % 29) as f32 - 14.0) * 0.02)
            .collect();
        QuantLinear::quantize(&w, o, i, GROUP).unwrap()
    };
    let head = DraftHead {
        layers: vec![0, 10, 21],
        fc: q(DIM, 3 * DIM, 1),
        qkv: q(QKV, 2 * DIM, 2),
        o: q(DIM, HEADS * HEAD_DIM, 3),
        w13: q(2 * FFN, DIM, 4),
        w2: q(DIM, FFN, 5),
        head: Head::Dense(q(16, DIM, 6)),
        norm: vec![1.0; DIM],
        vocab: (100..116).collect(),
        inv_freq: std::array::from_fn(|i| 10000_f32.powf(-(i as f32) / (HEAD_DIM / 2) as f32)),
        draft_window: 4,
        draft_sink_tokens: 0,
    };
    let emb: Vec<f32> = (0..DIM).map(|i| ((i * 7) % 23) as f32 * 0.04 - 0.4).collect();
    let copy_emb = |_: u32, buf: &mut [f32; DIM]| buf.copy_from_slice(&emb);
    let make_feat = |seed: usize| -> Vec<f32> {
        (0..3 * DIM)
            .map(|i| ((i * 13 + seed * 7) % 31) as f32 * 0.03 - 0.4)
            .collect()
    };

    // Two histories of 10 verified tokens that differ ONLY in base positions 0..6
    // (outside draft_window = 4) and match identically on positions 6..10.
    let mut opt = options(DraftKv::Q8, head.resolve_window(None));
    opt.confidence = 0.0;
    let mut st_a = head.new_state(opt, 16);
    let mut st_b = head.new_state(opt, 16);
    for pos in 0..10 {
        let fa = make_feat(pos);
        let fb = if pos < 6 { make_feat(pos + 100) } else { fa.clone() };
        let tok = 100 + (pos % 8) as u32;
        for (state, features) in [(&mut st_a, &fa), (&mut st_b, &fb)] {
            head.push_rows(Single(state, &[tok]), |_, _| features, &copy_emb, Simd::Scalar)
                .unwrap();
        }
    }

    let mut tree_a = DraftTree::default();
    let mut tree_b = DraftTree::default();
    head.draft_tree(&mut st_a, 7, 4, &copy_emb, &mut tree_a, Simd::Scalar)
        .unwrap();
    head.draft_tree(&mut st_b, 7, 4, &copy_emb, &mut tree_b, Simd::Scalar)
        .unwrap();
    assert_eq!(tree_a.len, 8);
    assert_eq!(tree_a.tokens[1..tree_a.len], tree_b.tokens[1..tree_b.len]);
    assert_eq!(tree_a.mask[..tree_a.len], tree_b.mask[..tree_b.len]);

    // Overriding with Some(0) disables the window, so positions 0..6 now influence drafting.
    let mut opt_unlim = options(DraftKv::Q8, head.resolve_window(Some(0)));
    opt_unlim.confidence = 0.0;
    assert_eq!(opt_unlim.window, 0);
}

#[test]
fn sink_pinned_window_attends_over_sinks_and_tail_on_single_and_tree_steps() {
    let bases = 24;
    let window = 16;
    let sink_tokens = 4;
    let chain = 2;

    // 1. Direct attention parity (`attend` + `attend_roots_batch`) over [0..4] + [12..24].
    let x = |i: usize| ((i * 7919 % 1009) as f32 - 504.0) / 250.0;
    let keys: Vec<f32> = (0..bases * KV_WIDTH).map(|i| x(3 * i + 1)).collect();
    let values: Vec<f32> = (0..bases * KV_WIDTH).map(|i| x(5 * i + 2)).collect();
    let q: Vec<f32> = (0..QKV).map(|i| x(7 * i + 3)).collect();
    let chain_keys: Vec<f32> = (0..chain * KV_WIDTH).map(|i| x(11 * i + 4)).collect();
    let chain_values: Vec<f32> = (0..chain * KV_WIDTH).map(|i| x(13 * i + 5)).collect();

    let expected_positions: Vec<usize> = (0..4).chain(12..24).collect();
    let ref_attend = |with_chain: bool| {
        let mut out = vec![0.0_f32; HEADS * HEAD_DIM];
        let mut pos = expected_positions.clone();
        if with_chain {
            pos.extend(bases..bases + chain);
        }
        for h in 0..HEADS {
            let g = h / 2;
            let row = |t: usize| -> (&[f32], &[f32]) {
                let (k, v, r) = if t < bases {
                    (&keys, &values, t)
                } else {
                    (&chain_keys, &chain_values, t - bases)
                };
                let at = r * KV_WIDTH + g * HEAD_DIM..r * KV_WIDTH + (g + 1) * HEAD_DIM;
                (&k[at.clone()], &v[at])
            };
            let scores: Vec<f64> = pos
                .iter()
                .map(|&t| {
                    let qh = &q[h * HEAD_DIM..(h + 1) * HEAD_DIM];
                    qh.iter()
                        .zip(row(t).0)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum::<f64>()
                        / 8.0
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f64 = weights.iter().sum();
            for (w, &t) in weights.iter().zip(&pos) {
                for (o, v) in out[h * HEAD_DIM..(h + 1) * HEAD_DIM].iter_mut().zip(row(t).1) {
                    *o += (w / sum * f64::from(*v)) as f32;
                }
            }
        }
        out
    };
    let expected_chain = ref_attend(true);
    let expected_root = ref_attend(false);
    let max_err = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(u, v)| (u - v).abs()).fold(0.0_f32, f32::max);

    for kv in [DraftKv::F32, DraftKv::Q8] {
        for simd in test_simds() {
            let mut st = DraftState::new(options(kv, window)).with_sink_tokens(sink_tokens);
            for t in 0..bases {
                let at = t * KV_WIDTH..(t + 1) * KV_WIDTH;
                st.kv.push(&keys[at.clone()], &values[at]);
            }
            st.len = bases;
            st.query.copy_from_slice(&q[..HEADS * HEAD_DIM]);
            st.buf.qkv = q.clone();
            st.buf.chain_keys = chain_keys.clone();
            st.buf.chain_values = chain_values.clone();
            attend(&mut st, bases, simd);
            let tol = if matches!(kv, DraftKv::F32) { 1e-4 } else { 0.03 };
            let err = max_err(&st.buf.attn, &expected_chain);
            assert!(err < tol, "sink attend ({kv:?} {simd:?}): err={err}");

            // Root batch attention matches single-page root attention bitwise and matches reference.
            st.buf.chain_keys.clear();
            st.buf.chain_values.clear();
            attend(&mut st, bases, simd);
            let single_root = st.buf.attn.clone();
            let mut work_buf = super::Buffers::default();
            work_buf.scores.reserve(HEADS * window);
            super::attend::attend_roots_batch(&[st], &mut work_buf, simd);
            assert_eq!(
                work_buf.attn.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                single_root.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "batch root sink attention must match single-page bitwise ({kv:?} {simd:?})"
            );
            let root_err = max_err(&work_buf.attn, &expected_root);
            assert!(root_err < tol, "sink batch root ({kv:?} {simd:?}): err={root_err}");
        }
    }

    // 2. End-to-end single chain + single tree + batch tree with sink_tokens = 4, window = 16, bases = 24.
    let q_lin = |o: usize, i: usize, seed: usize| {
        let w: Vec<f32> = (0..o * i)
            .map(|k| (((k * 17 + seed) % 29) as f32 - 14.0) * 0.02)
            .collect();
        QuantLinear::quantize(&w, o, i, GROUP).unwrap()
    };
    let head = DraftHead {
        layers: vec![0, 10, 21],
        fc: q_lin(DIM, 3 * DIM, 1),
        qkv: q_lin(QKV, 2 * DIM, 2),
        o: q_lin(DIM, HEADS * HEAD_DIM, 3),
        w13: q_lin(2 * FFN, DIM, 4),
        w2: q_lin(DIM, FFN, 5),
        head: Head::Dense(q_lin(16, DIM, 6)),
        norm: vec![1.0; DIM],
        vocab: (100..116).collect(),
        inv_freq: std::array::from_fn(|i| 10000_f32.powf(-(i as f32) / (HEAD_DIM / 2) as f32)),
        draft_window: window,
        draft_sink_tokens: sink_tokens,
    };
    let emb: Vec<f32> = (0..DIM).map(|i| ((i * 7) % 23) as f32 * 0.04 - 0.4).collect();
    let copy_emb = |_: u32, buf: &mut [f32; DIM]| buf.copy_from_slice(&emb);
    let make_feat = |seed: usize| -> Vec<f32> {
        (0..3 * DIM)
            .map(|i| ((i * 13 + seed * 7) % 31) as f32 * 0.03 - 0.4)
            .collect()
    };

    for kv in [DraftKv::F32, DraftKv::Q8] {
        let mut opt = options(kv, head.resolve_window(None));
        opt.confidence = 0.0;
        let mut st_a = head.new_state(opt, 32);
        let mut st_mid_changed = head.new_state(opt, 32);
        let mut st_sink_changed = head.new_state(opt, 32);
        for pos in 0..bases {
            let fa = make_feat(pos);
            let f_mid = if (4..12).contains(&pos) {
                make_feat(pos + 200)
            } else {
                fa.clone()
            };
            let f_sink = if pos < 4 { make_feat(pos + 400) } else { fa.clone() };
            let tok = 100 + (pos % 16) as u32;
            for (state, features) in [
                (&mut st_a, &fa),
                (&mut st_mid_changed, &f_mid),
                (&mut st_sink_changed, &f_sink),
            ] {
                head.push_rows(Single(state, &[tok]), |_, _| features, &copy_emb, Simd::Auto)
                    .unwrap();
            }
        }

        // Single-chain steps: evicted middle [4..12] has zero effect; pinned sinks [0..4] are attended.
        let mut chain_a = Vec::new();
        let mut chain_mid = Vec::new();
        head.draft(&mut st_a, 4, &copy_emb, &mut chain_a, Simd::Auto).unwrap();
        head.draft(&mut st_mid_changed, 4, &copy_emb, &mut chain_mid, Simd::Auto)
            .unwrap();
        assert_eq!(chain_a.len(), 4);
        assert_eq!(chain_a, chain_mid, "middle [4..12] must be evicted ({kv:?})");

        // Verify pinned sinks actually enter attention scores/outputs on both single and tree steps.
        st_a.buf.qkv.resize(QKV, 0.0);
        st_a.buf.qkv[..HEADS * HEAD_DIM].copy_from_slice(&st_a.query);
        st_a.buf.chain_keys.clear();
        st_a.buf.chain_values.clear();
        attend(&mut st_a, bases, Simd::Auto);

        st_sink_changed.buf.qkv.resize(QKV, 0.0);
        st_sink_changed.buf.qkv[..HEADS * HEAD_DIM].copy_from_slice(&st_sink_changed.query);
        st_sink_changed.buf.chain_keys.clear();
        st_sink_changed.buf.chain_values.clear();
        attend(&mut st_sink_changed, bases, Simd::Auto);

        assert_ne!(
            st_a.buf.attn.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            st_sink_changed.buf.attn.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "pinned sink tokens [0..4] must influence attention ({kv:?})"
        );

        // Tree steps: single-page draft_tree and batched draft_roots_batch + draft_trees_global_batch agree.
        let mut tree_a = DraftTree::default();
        let mut tree_mid = DraftTree::default();
        head.draft_tree(&mut st_a, 7, 4, &copy_emb, &mut tree_a, Simd::Auto)
            .unwrap();
        head.draft_tree(&mut st_mid_changed, 7, 4, &copy_emb, &mut tree_mid, Simd::Auto)
            .unwrap();
        assert_eq!(tree_a.len, 8);
        assert_eq!(tree_a.tokens[1..tree_a.len], tree_mid.tokens[1..tree_mid.len]);
        assert_eq!(tree_a.mask[..tree_a.len], tree_mid.mask[..tree_mid.len]);

        let mut work = BatchDraftScratch::default();
        head.reserve_batch_scratch(&mut work, 2, 32);
        let mut bat_states = [st_a, st_mid_changed];
        head.draft_roots_batch(&bat_states, &mut work, Simd::Auto).unwrap();
        let (r0_h, r0_lg) = head.batch_root_outputs(&work, 0);
        let (r1_h, r1_lg) = head.batch_root_outputs(&work, 1);
        assert_eq!(r0_h, r1_h, "batch root hidden must match when [4..12] differs ({kv:?})");
        assert_eq!(
            r0_lg, r1_lg,
            "batch root logits must match when [4..12] differs ({kv:?})"
        );

        let mut bat_trees = [DraftTree::default(), DraftTree::default()];
        head.draft_trees_global_batch(
            &mut bat_states,
            &mut work,
            &[3, 3],
            &[3, 3],
            2,
            6,
            EXTRA_CHUNK_CONFIDENCE,
            &copy_emb,
            &mut bat_trees,
            Simd::Auto,
        )
        .unwrap();
        assert!(bat_trees[0].len > 1);
        assert_eq!(
            bat_trees[0].tokens[1..bat_trees[0].len],
            bat_trees[1].tokens[1..bat_trees[1].len]
        );
        assert_eq!(
            bat_trees[0].mask[..bat_trees[0].len],
            bat_trees[1].mask[..bat_trees[1].len]
        );
        assert_eq!(bat_trees[0].tokens[1], tree_a.tokens[1]);
    }
}

#[test]
fn q8_window_1024_sink_4_bitwise_parity_across_scalar_avx2_and_auto() {
    let simds = test_simds();
    assert!(simds.contains(&Simd::Scalar) && simds.contains(&Simd::Auto));
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        assert!(
            simds.contains(&Simd::Avx2),
            "Simd::Avx2 must be included on AVX2+FMA x86_64 hosts"
        );
    }

    let window = 1024_usize;
    let sink_tokens = 4_usize;
    let bases_list = [1_usize, 4, 5, 13, 1023, 1024, 1025, 1037];
    let max_bases = *bases_list.last().unwrap();
    let max_chain = super::MAX_TREE - 1;

    let x = |i: usize| ((i.wrapping_mul(7919) % 1009) as f32 - 504.0) / 250.0;
    let keys: Vec<f32> = (0..max_bases * KV_WIDTH).map(|i| x(3 * i + 1)).collect();
    let values: Vec<f32> = (0..max_bases * KV_WIDTH).map(|i| x(5 * i + 2)).collect();
    let queries: Vec<f32> = (0..bases_list.len() * QKV).map(|i| x(7 * i + 3)).collect();
    let chain_keys_all: Vec<f32> = (0..max_chain * KV_WIDTH).map(|i| x(11 * i + 4)).collect();
    let chain_values_all: Vec<f32> = (0..max_chain * KV_WIDTH).map(|i| x(13 * i + 5)).collect();

    // 1. Direct `DraftKv::Q8` `attend` (root + speculative tree branch depths up
    //    to `MAX_TREE - 1`) and batched `attend_roots_batch`: exact `to_bits()`
    //    equality across `[Simd::Scalar, Simd::Avx2, Simd::Auto]`.
    let build_q8_state = |bases: usize, q_slice: &[f32]| -> DraftState {
        let mut st = DraftState::new(options(DraftKv::Q8, window)).with_sink_tokens(sink_tokens);
        for t in 0..bases {
            let at = t * KV_WIDTH..(t + 1) * KV_WIDTH;
            st.kv.push(&keys[at.clone()], &values[at]);
        }
        st.len = bases;
        st.query.copy_from_slice(&q_slice[..HEADS * HEAD_DIM]);
        st.buf.qkv = q_slice.to_vec();
        st
    };

    for (idx, &bases) in bases_list.iter().enumerate() {
        let q_slice = &queries[idx * QKV..(idx + 1) * QKV];
        for chain in [0_usize, 1, 3, max_chain] {
            let mut ref_bits: Option<Vec<u32>> = None;
            for &simd in &simds {
                let mut st = build_q8_state(bases, q_slice);
                st.buf.chain_keys.extend_from_slice(&chain_keys_all[..chain * KV_WIDTH]);
                st.buf
                    .chain_values
                    .extend_from_slice(&chain_values_all[..chain * KV_WIDTH]);
                attend(&mut st, bases, simd);
                let bits: Vec<u32> = st.buf.attn.iter().map(|v| v.to_bits()).collect();
                if let Some(expected) = &ref_bits {
                    assert_eq!(
                        &bits, expected,
                        "Q8 attend bitwise mismatch at bases={bases} chain={chain} simd={simd:?}"
                    );
                } else {
                    ref_bits = Some(bits);
                }
            }
        }
    }

    // Batched root attention across all 8 `bases` values simultaneously.
    let batch_states: Vec<DraftState> = bases_list
        .iter()
        .enumerate()
        .map(|(idx, &bases)| build_q8_state(bases, &queries[idx * QKV..(idx + 1) * QKV]))
        .collect();
    let mut ref_batch_bits: Option<Vec<u32>> = None;
    for &simd in &simds {
        let mut work_buf = super::Buffers::default();
        super::attend::attend_roots_batch(&batch_states, &mut work_buf, simd);
        let bits: Vec<u32> = work_buf.attn.iter().map(|v| v.to_bits()).collect();
        if let Some(expected) = &ref_batch_bits {
            assert_eq!(&bits, expected, "Q8 attend_roots_batch mismatch on {simd:?}");
        } else {
            ref_batch_bits = Some(bits);
        }
    }

    // 2. Full `DraftHead` tree-step parity (`push_rows` + `draft_roots_batch` +
    //    `draft_tree` + `draft_trees_global_batch`) across `bases` in
    //    `[1, 4, 5, 13, 1023, 1024, 1025, 1037]` and `[Scalar, Avx2, Auto]`.
    let q_lin = |o: usize, i: usize, seed: usize| {
        let w: Vec<f32> = (0..o * i)
            .map(|k| (((k * 17 + seed) % 29) as f32 - 14.0) * 0.02)
            .collect();
        QuantLinear::quantize(&w, o, i, GROUP).unwrap()
    };
    let head = DraftHead {
        layers: vec![0, 10, 21],
        fc: q_lin(DIM, 3 * DIM, 1),
        qkv: q_lin(QKV, 2 * DIM, 2),
        o: q_lin(DIM, HEADS * HEAD_DIM, 3),
        w13: q_lin(2 * FFN, DIM, 4),
        w2: q_lin(DIM, FFN, 5),
        head: Head::Dense(q_lin(16, DIM, 6)),
        norm: (0..DIM).map(|i| 0.85 + (i % 11) as f32 * 0.02).collect(),
        vocab: (100..116).collect(),
        inv_freq: std::array::from_fn(|i| 10000_f32.powf(-(i as f32) / (HEAD_DIM / 2) as f32)),
        draft_window: window,
        draft_sink_tokens: sink_tokens,
    };
    let embs: Vec<[f32; DIM]> = (0..16)
        .map(|v| std::array::from_fn(|i| ((i * (v + 5) + 3) % 29) as f32 * 0.03 - 0.42))
        .collect();
    let copy_emb = |t: u32, buf: &mut [f32; DIM]| buf.copy_from_slice(&embs[(t - 100) as usize]);
    let feat_for = |b: usize| -> Vec<f32> {
        (0..3 * DIM)
            .map(|i| ((i * 13 + b * 7) % 31) as f32 * 0.03 - 0.45)
            .collect()
    };

    let mut opt = options(DraftKv::Q8, head.resolve_window(None));
    opt.confidence = 0.0;

    for &bases in &bases_list {
        let feat = feat_for(bases);
        let tok = 100 + (bases % 16) as u32;
        let mut scalar_root: Option<(Vec<f32>, Vec<f32>)> = None;
        let mut ref_vec_root_h: Option<Vec<u32>> = None;
        let mut ref_vec_root_lg: Option<Vec<u32>> = None;
        let mut ref_vec_tree: Option<DraftTree> = None;
        let mut ref_vec_tree_h: Option<Vec<u32>> = None;
        let mut ref_vec_tree_lg: Option<Vec<u32>> = None;

        for &simd in &simds {
            let mut st = head.new_state(opt, bases + 8);
            for t in 0..(bases - 1) {
                let at = t * KV_WIDTH..(t + 1) * KV_WIDTH;
                st.kv.push(&keys[at.clone()], &values[at]);
            }
            st.len = bases - 1;
            head.push_rows(Single(&mut st, &[tok]), |_, _| &feat, &copy_emb, simd)
                .unwrap();
            assert_eq!(st.len, bases);

            let mut work = BatchDraftScratch::default();
            head.reserve_batch_scratch(&mut work, 1, bases + 8);
            head.draft_roots_batch(std::slice::from_ref(&st), &mut work, simd)
                .unwrap();
            let (rh, rlg) = head.batch_root_outputs(&work, 0);
            let rh_vec = rh.to_vec();
            let rlg_vec = rlg.to_vec();
            let rh_bits: Vec<u32> = rh.iter().map(|v| v.to_bits()).collect();
            let rlg_bits: Vec<u32> = rlg.iter().map(|v| v.to_bits()).collect();

            let mut tree = DraftTree::default();
            head.draft_tree(&mut st, 7, 4, &copy_emb, &mut tree, simd).unwrap();
            assert_eq!(tree.len, super::MAX_TREE, "bases={bases} simd={simd:?}");
            let th_bits: Vec<u32> = st.buf.tree_hidden.iter().map(|v| v.to_bits()).collect();
            let tlg_bits: Vec<u32> = st.buf.logits.iter().map(|v| v.to_bits()).collect();

            if simd == Simd::Scalar {
                scalar_root = Some((rh_vec, rlg_vec));
                continue;
            }
            if let Some((sc_h, sc_lg)) = &scalar_root {
                let scale_h = sc_h.iter().fold(1.0_f32, |m, v| m.max(v.abs()));
                let scale_lg = sc_lg.iter().fold(1.0_f32, |m, v| m.max(v.abs()));
                let max_rel_h = rh_vec
                    .iter()
                    .zip(sc_h)
                    .map(|(a, b)| (a - b).abs() / scale_h)
                    .fold(0.0_f32, f32::max);
                let max_rel_lg = rlg_vec
                    .iter()
                    .zip(sc_lg)
                    .map(|(a, b)| (a - b).abs() / scale_lg)
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_rel_h < 1e-4,
                    "Scalar vs {simd:?} root hidden rel diff {max_rel_h} at bases={bases}"
                );
                assert!(
                    max_rel_lg < 1e-4,
                    "Scalar vs {simd:?} root logits rel diff {max_rel_lg} at bases={bases}"
                );
            }
            if let Some(exp_rh) = &ref_vec_root_h {
                assert_eq!(&rh_bits, exp_rh, "root hidden mismatch at bases={bases} {simd:?}");
                assert_eq!(
                    &rlg_bits,
                    ref_vec_root_lg.as_ref().unwrap(),
                    "root logits mismatch at bases={bases} {simd:?}"
                );
                let exp_t = ref_vec_tree.as_ref().unwrap();
                assert_eq!(
                    tree.tokens, exp_t.tokens,
                    "tree tokens mismatch at bases={bases} {simd:?}"
                );
                assert_eq!(
                    tree.parent, exp_t.parent,
                    "tree parent mismatch at bases={bases} {simd:?}"
                );
                assert_eq!(tree.depth, exp_t.depth, "tree depth mismatch at bases={bases} {simd:?}");
                assert_eq!(tree.mask, exp_t.mask, "tree mask mismatch at bases={bases} {simd:?}");
                assert_eq!(
                    &th_bits,
                    ref_vec_tree_h.as_ref().unwrap(),
                    "tree_hidden bitwise mismatch at bases={bases} {simd:?}"
                );
                assert_eq!(
                    &tlg_bits,
                    ref_vec_tree_lg.as_ref().unwrap(),
                    "tree logits bitwise mismatch at bases={bases} {simd:?}"
                );
            } else {
                ref_vec_root_h = Some(rh_bits);
                ref_vec_root_lg = Some(rlg_bits);
                ref_vec_tree = Some(tree);
                ref_vec_tree_h = Some(th_bits);
                ref_vec_tree_lg = Some(tlg_bits);
            }
        }
    }

    // At `bases = 1037`, `[4..17)` is evicted while `[0..4)` and `[17..1037)` are active:
    // verify `draft_trees_global_batch` ignores `[4..17)` on every backend and matches
    // bitwise across all vector ISAs (`Avx2`, `Neon`, `Auto`).
    let mut scalar_global_lg: Option<Vec<f32>> = None;
    let mut ref_global: Option<([DraftTree; 2], Vec<u32>)> = None;
    for &simd in &simds {
        let make_page = |b: usize, perturb_evicted: bool| -> DraftState {
            let mut st = head.new_state(opt, b + 8);
            for t in 0..(b - 1) {
                let at = t * KV_WIDTH..(t + 1) * KV_WIDTH;
                if perturb_evicted && (4..17).contains(&t) {
                    let alt: Vec<f32> = (0..KV_WIDTH).map(|i| -keys[at.start + i] * 0.5).collect();
                    st.kv.push(&alt, &alt);
                } else {
                    st.kv.push(&keys[at.clone()], &values[at]);
                }
            }
            st.len = b - 1;
            let feat = feat_for(b);
            head.push_rows(Single(&mut st, &[100 + (b % 16) as u32]), |_, _| &feat, &copy_emb, simd)
                .unwrap();
            st
        };
        let mut states = [make_page(1037, false), make_page(1037, true)];
        let mut work = BatchDraftScratch::default();
        head.reserve_batch_scratch(&mut work, 2, 1045);
        head.draft_roots_batch(&states, &mut work, simd).unwrap();
        let (r0_h, r0_lg) = head.batch_root_outputs(&work, 0);
        let (r1_h, r1_lg) = head.batch_root_outputs(&work, 1);
        assert_eq!(
            r0_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            r1_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "evicted [4..17) must not change root hidden ({simd:?})"
        );
        assert_eq!(
            r0_lg.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            r1_lg.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "evicted [4..17) must not change root logits ({simd:?})"
        );
        let mut trees = [DraftTree::default(), DraftTree::default()];
        head.draft_trees_global_batch(
            &mut states,
            &mut work,
            &[4, 4],
            &[4, 4],
            2,
            8,
            EXTRA_CHUNK_CONFIDENCE,
            &copy_emb,
            &mut trees,
            simd,
        )
        .unwrap();
        assert_eq!(trees[0].len, 5);
        assert_eq!(trees[0].tokens[1..5], trees[1].tokens[1..5]);
        assert_eq!(trees[0].mask[..5], trees[1].mask[..5]);
        if simd == Simd::Scalar {
            scalar_global_lg = Some(work.buf.logits.clone());
            continue;
        }
        if let Some(sc_lg) = &scalar_global_lg {
            let scale_lg = sc_lg.iter().fold(1.0_f32, |m, v| m.max(v.abs()));
            let max_rel_lg = work
                .buf
                .logits
                .iter()
                .zip(sc_lg)
                .map(|(a, b)| (a - b).abs() / scale_lg)
                .fold(0.0_f32, f32::max);
            assert!(
                max_rel_lg < 1e-4,
                "Scalar vs {simd:?} global batch logits rel diff {max_rel_lg}"
            );
        }
        let work_lg_bits: Vec<u32> = work.buf.logits.iter().map(|v| v.to_bits()).collect();
        if let Some((exp_trees, exp_lg)) = &ref_global {
            assert_eq!(trees[0].tokens, exp_trees[0].tokens, "global batch tokens {simd:?}");
            assert_eq!(trees[1].tokens, exp_trees[1].tokens, "global batch tokens p1 {simd:?}");
            assert_eq!(&work_lg_bits, exp_lg, "global batch logits bitwise {simd:?}");
        } else {
            ref_global = Some((trees, work_lg_bits));
        }
    }
}
