//! One layer of the quantized prefill on pools of 1, 2, 3 and 7 threads.
//!
//! The page pipeline prefills a page on a second pool whose size differs
//! from the runner's, and its tokens are a sequential run's only because
//! every prefill stage computes each output the same way whatever its pool's
//! thread count, while the partitions (row blocks, panel splits, records)
//! change with it. This runs the product's stages of one layer, at a page's
//! row count (at least `PARALLEL_ROWS`, so the row-parallel and fused passes
//! run), for W8 with FP32 and INT16 panels and for W16, and compares
//! every output bit for bit: the QKV projection with the RMS norm folded
//! into row scales, the rotary factors, the fused QKV pass with its BF16
//! attention copies, prefill attention (FP32 with either softmax, and
//! BF16), the output projection and FFN (residual adds and the gate in the
//! epilogues), sealing in every split format (the rotated research ones
//! too), and the unfused split with its residual add.
//! `kernels::tests::prefill_kernels_are_bitwise_independent_of_the_pool_size`
//! covers the FP32 projections, attention, norms and first-token heads.
use std::sync::Arc;

use super::{
    Layer, PARALLEL_ROWS, PhaseClock, Weight, add_residual,
    cache::{LayerCache, Session, Workspace},
    fused_prefix_rows, panel_out_ffn, panel_qkv,
    rope::temporal_factors,
    rotary_factors, split_norm_rope,
};
use crate::{
    config::{CacheLayout, ExpMode, ModelConfig, PrefillSoftmax, Tuning},
    kernels::{self, Bf16Kv, Geometry, PrefillOptions, Simd, test_values as values},
    quant::{Kv, linear::QuantLinear},
};

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

fn weight(matrix: Option<QuantLinear>) -> Weight {
    Weight {
        range: 0..0,
        quantized: matrix.map(Arc::new),
        bf16: false,
    }
}

/// A layer of `bits`-bit matrices (group 64) with small random weights.
fn layer(c: &ModelConfig, bits: u32) -> Layer {
    let matrix = |out: usize, inputs: usize, seed: u32| {
        let w: Vec<f32> = values(out * inputs, seed).iter().map(|x| x * 0.05).collect();
        Some(QuantLinear::quantize_bits(&w, out, inputs, 64, bits).unwrap())
    };
    let (dim, qdim, kdim) = (c.dim, c.query_dim(), c.kv_dim());
    Layer {
        qkv: weight(matrix(qdim + 2 * kdim, dim, 11)),
        wo: weight(matrix(dim, qdim, 13)),
        w13: weight(matrix(2 * c.ffn_dim, dim, 17)),
        w2: weight(matrix(dim, c.ffn_dim, 19)),
        sinks: weight(None),
    }
}

#[test]
fn layer_prefill_is_bitwise_independent_of_the_pool_size() {
    if kernels::VectorIsa::for_simd(Simd::Auto).is_none() {
        return;
    }
    let mut c: ModelConfig = serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap();
    // One layer is enough to compare sealing across pool sizes.
    c.n_layers = 1;
    let rows = PARALLEL_ROWS + 6;
    let (image_start, image_end) = (5, rows - 4);
    let (dim, qdim) = (c.dim, c.query_dim());
    // Text rows advance the temporal position; image rows carry spatial
    // coordinates (the registers and image end neither).
    let (mut t, mut hw) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
    for row in 0..rows {
        let image = (image_start + 1..image_end).contains(&row);
        t.push(if row < image_start {
            row
        } else {
            image_start + row.saturating_sub(image_end)
        });
        hw.push(if image {
            let i = (row - image_start - 1) as f32;
            [(i / 8.0).floor() / 4.0 - 1.0, (i % 8.0) / 4.0 - 1.0]
        } else {
            [f32::NAN; 2]
        });
    }
    let temporal = temporal_factors(&c);
    let golden = values(c.n_heads * c.head_dim / 2, 3);
    let hidden = values(rows * dim, 5);
    let sinks = values(c.n_heads, 7);
    let geometry = Geometry::new(0, image_start, image_end);
    let fast = PrefillOptions {
        exp: ExpMode::Fast,
        ..PrefillOptions::EXACT
    };
    // BF16 attention copies where the CPU has AVX512-BF16, and the INT16
    // panels where the plan has them.
    let bf16 = kernels::prefill_bf16_rows_available();
    let fp32_panel = kernels::prefill_plan(Some(16), false, Simd::Auto, &Tuning::default()).projection;
    let i16 = kernels::prefill_plan(Some(8), false, Simd::Auto, &Tuning::default()).projection;
    let bodies = [(8, layer(&c, 8)), (16, layer(&c, 16))];
    let session = || {
        Session::new(
            &c,
            rows + 8,
            rows,
            image_start,
            image_end,
            Simd::Auto,
            CacheLayout::Compact,
            false,
            ExpMode::Fast,
            Tuning::default(),
        )
        .unwrap()
    };
    let run = |threads: usize| -> Vec<(String, Vec<u32>)> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| {
            let mut out = Vec::new();
            for (bits_per_code, layer) in &bodies {
                let code_only = (i16 != fp32_panel).then_some(i16);
                for kernel in std::iter::once(fp32_panel).chain(code_only) {
                    if kernel != fp32_panel && *bits_per_code != 8 {
                        continue;
                    }
                    let body = if kernel == fp32_panel {
                        format!("W{bits_per_code}")
                    } else {
                        format!("W{bits_per_code} {kernel}")
                    };
                    let mut push = |stage: &str, value: Vec<u32>| out.push((format!("{body}: {stage}"), value));
                    let mut work = Workspace::default();
                    work.resize(rows, &c);
                    let mut h = hidden.clone();
                    panel_qkv(&c, layer, &h, rows, &mut work, kernel);
                    push("QKV projection", bits(&work.qkv));
                    rotary_factors(&c, &t, &hw, &golden, &temporal, &mut work.rope);
                    push(
                        "rotary factors",
                        work.rope.iter().flatten().map(|x| x.to_bits()).collect(),
                    );
                    let mut cache = session();
                    let copies = bf16.then_some((&mut work.bf16_keys, &mut work.bf16_values));
                    fused_prefix_rows(
                        &c,
                        rows,
                        &work.qkv,
                        &work.rope,
                        &mut work.q,
                        &mut cache.layers[0],
                        copies,
                        Simd::Auto,
                    );
                    let LayerCache::Compact { prefix_k, v, .. } = &cache.layers[0] else {
                        unreachable!("a compact session");
                    };
                    let (keys, values) = (prefix_k.clone(), v.clone());
                    push("fused queries", bits(&work.q));
                    push("fused keys", bits(&keys));
                    push("fused values", bits(&values));
                    if bf16 {
                        push("BF16 key copies", work.bf16_keys.clone());
                        push("BF16 value copies", work.bf16_values.clone());
                        for softmax in [PrefillSoftmax::Online, PrefillSoftmax::Static] {
                            let mut attention = vec![f32::NAN; rows * qdim];
                            let converted = Some(Bf16Kv::Converted(&work.bf16_keys, &work.bf16_values));
                            cache.layers[0].attention(
                                &work.q,
                                rows,
                                rows,
                                &c,
                                geometry,
                                &sinks,
                                &mut attention,
                                Simd::Auto,
                                converted,
                                PrefillOptions { softmax, ..fast },
                            );
                            let stage = match softmax {
                                PrefillSoftmax::Online => "BF16 attention",
                                PrefillSoftmax::Static => "BF16 attention, static softmax",
                            };
                            push(stage, bits(&attention));
                        }
                    }
                    cache.layers[0].attention(
                        &work.q,
                        rows,
                        rows,
                        &c,
                        geometry,
                        &sinks,
                        &mut work.attn,
                        Simd::Auto,
                        None,
                        PrefillOptions::EXACT,
                    );
                    push("attention", bits(&work.attn));
                    let mut attention = vec![f32::NAN; rows * qdim];
                    let fp32_static = PrefillOptions {
                        fp32_softmax: PrefillSoftmax::Static,
                        ..PrefillOptions::EXACT
                    };
                    cache.layers[0].attention(
                        &work.q,
                        rows,
                        rows,
                        &c,
                        geometry,
                        &sinks,
                        &mut attention,
                        Simd::Auto,
                        None,
                        fp32_static,
                    );
                    push("attention, static softmax", bits(&attention));
                    panel_out_ffn(
                        &c,
                        layer,
                        &mut h,
                        rows,
                        &mut work,
                        kernel,
                        &mut PhaseClock::new(rows, false),
                    );
                    push("gated FFN", bits(&work.gated));
                    push("layer output", bits(&h));
                    for mode in [Kv::F32Split, Kv::Q16, Kv::Q8, Kv::Q8Rot, Kv::Q4Rot] {
                        let mut sealed = session();
                        sealed.layers[0] = LayerCache::Compact {
                            prefix_k: keys.clone(),
                            generated_k: Vec::new(),
                            v: values.clone(),
                            prefix_len: rows,
                        };
                        sealed.len = rows;
                        super::cache::seal_layer(
                            &mut sealed.layers,
                            0,
                            rows,
                            sealed.capacity,
                            &c,
                            mode,
                            ExpMode::Fast,
                            &sealed.tuning,
                            Simd::Auto,
                            None,
                        )
                        .unwrap();
                        let LayerCache::Split(split) = &sealed.layers[0] else {
                            unreachable!("sealed");
                        };
                        push(&format!("sealed {mode:?}"), split.record_bits());
                    }
                }
            }
            // The unfused split (expanded caches, traced runs) and the
            // residual add of unpanelled bodies, row-parallel at this size.
            let mut work = Workspace::default();
            work.resize(rows, &c);
            work.qkv = values(work.qkv.len(), 23);
            rotary_factors(&c, &t, &hw, &golden, &temporal, &mut work.rope);
            split_norm_rope(&c, rows, &mut work, true);
            for (stage, value) in [
                ("split queries", &work.q),
                ("split keys", &work.k),
                ("split values", &work.v),
            ] {
                out.push((stage.to_owned(), bits(value)));
            }
            let mut h = hidden.clone();
            add_residual(&mut h, &values(rows * dim, 29), dim);
            out.push(("residual add".to_owned(), bits(&h)));
            out
        })
    };
    let single = run(1);
    // The BF16 and INT16 stages ran where the CPU has them: their outputs
    // are not the FP32 ones.
    let output = |stage: &str| &single.iter().find(|(name, _)| name == stage).expect(stage).1;
    if i16 != fp32_panel {
        assert_ne!(
            output("W8: QKV projection"),
            output(&format!("W8 {i16}: QKV projection"))
        );
    }
    // Near-exact's default: the static tiles wherever the CPU has them.
    let planned = kernels::prefill_plan(Some(16), false, Simd::Auto, &Tuning::default()).attention;
    if planned.fp32_softmax() == PrefillSoftmax::Static {
        assert_ne!(output("W16: attention"), output("W16: attention, static softmax"));
    }
    if bf16 {
        assert_ne!(output("W8: attention"), output("W8: BF16 attention"));
        assert_ne!(
            output("W8: BF16 attention"),
            output("W8: BF16 attention, static softmax")
        );
    }
    for threads in [2, 3, 7] {
        let other = run(threads);
        assert_eq!(other.len(), single.len());
        for ((stage, one), (_, many)) in single.iter().zip(&other) {
            assert!(one == many, "{stage}: {threads} threads differ from one");
        }
    }
}

/// `kv-layers` seals the chosen layers exactly as a Q8 cache does and the rest
/// as a Q16 cache does, with Q16's exp on all of them.
#[test]
fn kv_layers_seal_the_chosen_layers_at_q8() {
    let mut c: ModelConfig = serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap();
    c.n_layers = 2;
    let rows = 16;
    let mut keys = values(rows * c.query_dim(), 1);
    // A GQA pair shares the temporal half of its key.
    for row in 0..rows {
        for group in 0..c.n_kv_heads {
            let start = (row * c.n_heads + 2 * group) * 64;
            keys.copy_within(start..start + 32, start + 64);
        }
    }
    let kv = values(rows * c.kv_dim(), 2);
    let seal = |mask: u32, layer: usize, mode: Kv| {
        let compact = || LayerCache::Compact {
            prefix_k: keys.clone(),
            generated_k: Vec::new(),
            v: kv.clone(),
            prefix_len: rows,
        };
        let mut layers = vec![compact(), compact()];
        let tuning = Tuning {
            kv_q8_layers: mask,
            ..Tuning::default()
        };
        super::cache::seal_layer(
            &mut layers,
            layer,
            rows,
            rows + 8,
            &c,
            mode,
            ExpMode::Fast,
            &tuning,
            Simd::Auto,
            None,
        )
        .unwrap();
        let LayerCache::Split(split) = &layers[layer] else {
            unreachable!("sealed");
        };
        (split.record_bits(), split.fast_exp())
    };
    let (q8, _) = seal(0, 1, Kv::Q8);
    let (q16, _) = seal(0, 0, Kv::Q16);
    assert_ne!(q8, q16);
    assert_eq!(seal(0b10, 1, Kv::Q4Rot).0, q8);
    assert_eq!(seal(0b10, 0, Kv::Q4Rot), seal(0, 0, Kv::Q4Rot));
    assert_ne!(seal(0, 0, Kv::Q4Rot).0, q8);
    assert_eq!(seal(0b10, 1, Kv::Q16), (q8, false));
    assert_eq!(seal(0b10, 0, Kv::Q16), (q16, false));
    // A whole Q8 cache under `ExpMode::Fast` takes the polynomial exp.
    assert!(seal(0, 0, Kv::Q8).1);
}

/// Run actual transformer layers with buffer hand-off, against independently
/// allocated compact prefixes sealed only after the complete forward.
#[test]
fn sealing_passes_the_prefix_buffers_through_every_layer() {
    use super::{Model, Store, WeightsSource};
    use crate::{quant::Profile, trace::NoTrace};

    let mut c: ModelConfig = serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap();
    c.dim = 64;
    c.ffn_dim = 64;
    c.n_heads = 2;
    c.n_kv_heads = 1;
    c.n_layers = 3;
    c.max_seq_len = 128;
    let rows = PARALLEL_ROWS + 6;
    let positions: Vec<_> = (0..rows).collect();
    let spatial = vec![[f32::NAN; 2]; rows];
    let mut stored = Vec::<u32>::new();
    let mut store = |data: Vec<f32>| {
        let start = 4 * stored.len();
        stored.extend(data.iter().map(|x| x.to_bits()));
        Weight {
            range: start..4 * stored.len(),
            quantized: None,
            bf16: false,
        }
    };
    let golden = store(values(c.n_heads * c.head_dim / 2, 3));
    let layers: Vec<_> = (0..c.n_layers)
        .map(|i| Layer {
            sinks: store(values(c.n_heads, 7 + i as u32)),
            ..layer(&c, 8)
        })
        .collect();
    let mut model = Model {
        config: c.clone(),
        map: Store::Owned(stored),
        embedding: super::EmbeddingWeight::Dense(weight(None)),
        projector: weight(None),
        norm: weight(None),
        output: weight(None),
        golden,
        temporal: temporal_factors(&c),
        layers,
        packed: Default::default(),
        screened: Default::default(),
        profile: Profile::W8_BODY_KV_Q8,
        quantize_ms: 0.0,
        qat_overlay: None,
        overlay_sha256: None,
        source: WeightsSource::Checkpoint {
            dir: "unused".into(),
            overlay: None,
            rtn: true,
        },
        weights_sha256: String::new(),
        unverified_weights: false,
        lastkv: None,
    };
    for (mode, mask) in [(Kv::F32Split, 0), (Kv::Q16, 0), (Kv::Q16, 0b010), (Kv::Q8, 0)] {
        model.profile.kv = mode;
        let tuning = Tuning {
            kv_q8_layers: mask,
            ..Tuning::default()
        };
        let session = |seal| {
            Session::new(
                &c,
                rows + 8,
                rows,
                1,
                rows - 2,
                Simd::Auto,
                CacheLayout::Compact,
                seal,
                ExpMode::Fast,
                tuning,
            )
            .unwrap()
        };
        let (mut handed, mut independent) = (session(true), session(false));
        // A partial first forward must fail before changing any layer.
        let mut partial = values((rows - 1) * c.dim, 5);
        let error = model
            .forward_layers(
                &mut partial,
                &positions[..rows - 1],
                &spatial[..rows - 1],
                None,
                &mut handed,
                &mut NoTrace,
                "partial",
            )
            .unwrap_err();
        assert!(error.to_string().contains("whole prefix first"));
        assert_eq!(handed.len, 0);
        for (i, cache) in handed.layers.iter().enumerate() {
            let LayerCache::Compact { prefix_k, v, .. } = cache else {
                panic!("not compact")
            };
            assert!(prefix_k.is_empty() && v.is_empty());
            if i > 0 {
                assert_eq!((prefix_k.capacity(), v.capacity()), (0, 0));
            }
        }
        let mut h = values(rows * c.dim, 5);
        let mut expected = h.clone();
        model
            .forward_layers(&mut h, &positions, &spatial, None, &mut handed, &mut NoTrace, "prefill")
            .unwrap();
        model
            .forward_layers(
                &mut expected,
                &positions,
                &spatial,
                None,
                &mut independent,
                &mut NoTrace,
                "prefill",
            )
            .unwrap();
        assert_eq!(bits(&h), bits(&expected), "{mode:?} mask={mask}: hidden");
        // Reverse order retains each independent layer's own filled buffers.
        for i in (0..c.n_layers).rev() {
            super::cache::seal_layer(
                &mut independent.layers,
                i,
                rows,
                rows + 8,
                &c,
                mode,
                ExpMode::Fast,
                &tuning,
                Simd::Auto,
                None,
            )
            .unwrap();
        }
        for (actual, expected) in handed.layers.iter().zip(&independent.layers) {
            let (LayerCache::Split(actual), LayerCache::Split(expected)) = (actual, expected) else {
                panic!("every layer must seal");
            };
            assert_eq!(
                actual.record_bits(),
                expected.record_bits(),
                "{mode:?} mask={mask}: records"
            );
        }
        // Decode must consume the same sealed prefixes after the buffers
        // have been reused by all three layers.
        let mut decode = values(c.dim, 29);
        let mut expected = decode.clone();
        model
            .forward_layers(
                &mut decode,
                &[rows],
                &[[f32::NAN; 2]],
                None,
                &mut handed,
                &mut NoTrace,
                "decode",
            )
            .unwrap();
        model
            .forward_layers(
                &mut expected,
                &[rows],
                &[[f32::NAN; 2]],
                None,
                &mut independent,
                &mut NoTrace,
                "decode",
            )
            .unwrap();
        assert_eq!(bits(&decode), bits(&expected), "{mode:?} mask={mask}: decode");
    }
}

/// Zero-copy `embed_row` (`EmbedRow` trait and inherent method) and `embed`
/// match exact reference values across `F32`, `BF16`, and `INT8 G=64` (both
/// `BF16` and `F32` scales) backed directly by `Store::Mapped`.
#[test]
fn embedding_lookup_matches_exact_f32_bf16_and_int8_g64_scales() {
    use super::{EmbeddingWeight, Model, Store, WeightsSource};
    use crate::{draft_head::EmbedRow, quant::Profile};

    let mut c: ModelConfig = serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap();
    c.vocab_size = 16;
    c.dim = 128;
    c.ffn_dim = 128;
    c.n_heads = 2;
    c.n_kv_heads = 1;
    c.n_layers = 1;
    c.img_id = 15;
    let d = c.dim;
    let groups = d / 64;
    let v = c.vocab_size;

    let emb_f32 = values(v * d, 31);
    let proj_f32 = values(d * c.patch_dim(), 37);
    let patch_f32 = values(2 * c.patch_dim(), 41);

    let make_model = |embedding: EmbeddingWeight, payload: Vec<u8>, proj_range: std::ops::Range<usize>| {
        let mut mmap = memmap2::MmapMut::map_anon(payload.len()).unwrap();
        mmap.copy_from_slice(&payload);
        let map = Arc::new(mmap.make_read_only().unwrap());
        Model {
            config: c.clone(),
            map: Store::Mapped(map),
            embedding,
            projector: Weight {
                range: proj_range,
                quantized: None,
                bf16: false,
            },
            norm: weight(None),
            output: weight(None),
            golden: weight(None),
            temporal: temporal_factors(&c),
            layers: Vec::new(),
            packed: Default::default(),
            screened: Default::default(),
            profile: Profile::new(crate::quant::Weights::Int4, Kv::Q4Rot),
            quantize_ms: 0.0,
            qat_overlay: None,
            overlay_sha256: None,
            source: WeightsSource::Checkpoint {
                dir: "unused".into(),
                overlay: None,
                rtn: false,
            },
            weights_sha256: String::new(),
            unverified_weights: false,
            lastkv: None,
        }
    };

    let proj_bytes: &[u8] = bytemuck::cast_slice(&proj_f32);
    let mut expected_proj = vec![0.0_f32; 2 * d];
    kernels::linear_with_simd(
        &patch_f32,
        2,
        c.patch_dim(),
        &proj_f32,
        d,
        &mut expected_proj,
        Simd::Auto,
    );

    let tokens = [0_u32, 3, c.img_id, 11, c.img_id, 7];

    // 1. FP32 dense embedding (zero-copy borrow on embed_row).
    {
        let mut payload = bytemuck::cast_slice::<f32, u8>(&emb_f32).to_vec();
        let emb_range = 0..payload.len();
        let proj_start = payload.len();
        payload.extend_from_slice(proj_bytes);
        let model = make_model(
            EmbeddingWeight::Dense(Weight {
                range: emb_range,
                quantized: None,
                bf16: false,
            }),
            payload,
            proj_start..proj_start + proj_bytes.len(),
        );
        let mut scratch = [0.0_f32; 768];
        let mut h = Vec::new();
        model.embed(&tokens, Some(&patch_f32), Simd::Auto, &mut h).unwrap();
        for &tok in &[0_u32, 3, 7, 11] {
            let expected_row = &emb_f32[tok as usize * d..(tok as usize + 1) * d];
            assert_eq!(<Model as EmbedRow>::embed_row(&model, tok, &mut scratch), expected_row);
        }
        assert_eq!(&h[0..d], &emb_f32[0..d]);
        assert_eq!(&h[2 * d..3 * d], &expected_proj[0..d]);
        assert_eq!(&h[4 * d..5 * d], &expected_proj[d..2 * d]);
    }

    // 2. BF16 dense embedding.
    {
        let emb_bf16: Vec<u16> = emb_f32
            .iter()
            .map(|&x| (super::load::round_bf16_bits(x.to_bits()) >> 16) as u16)
            .collect();
        let mut payload = bytemuck::cast_slice::<u16, u8>(&emb_bf16).to_vec();
        let emb_range = 0..payload.len();
        while !payload.len().is_multiple_of(4) {
            payload.push(0);
        }
        let proj_start = payload.len();
        payload.extend_from_slice(proj_bytes);
        let model = make_model(
            EmbeddingWeight::Dense(Weight {
                range: emb_range,
                quantized: None,
                bf16: true,
            }),
            payload,
            proj_start..proj_start + proj_bytes.len(),
        );
        let mut scratch = [0.0_f32; 768];
        let mut h = Vec::new();
        model.embed(&tokens, Some(&patch_f32), Simd::Auto, &mut h).unwrap();
        for (idx, &tok) in tokens.iter().enumerate() {
            if tok == c.img_id {
                continue;
            }
            let expected_row: Vec<f32> = emb_bf16[tok as usize * d..(tok as usize + 1) * d]
                .iter()
                .map(|&u| f32::from_bits((u as u32) << 16))
                .collect();
            assert_eq!(
                <Model as EmbedRow>::embed_row(&model, tok, &mut scratch),
                &expected_row[..]
            );
            assert_eq!(&h[idx * d..(idx + 1) * d], &expected_row[..]);
        }
    }

    // 3 & 4. INT8 G=64 with BF16 scales and F32 scales.
    let q_i8: Vec<i8> = (0..v * d).map(|i| ((i * 19 % 251) as i32 - 125) as i8).collect();
    let q_u8: Vec<u8> = q_i8.iter().map(|&q| q as u8).collect();
    let scales_f32: Vec<f32> = (0..v * groups).map(|i| 0.003 * ((i % 13) as f32 + 1.0)).collect();
    let scales_bf16: Vec<u16> = scales_f32
        .iter()
        .map(|&s| (super::load::round_bf16_bits(s.to_bits()) >> 16) as u16)
        .collect();

    for scale_bf16 in [true, false] {
        let mut payload = q_u8.clone();
        let q_range = 0..payload.len();
        let scale_bytes: &[u8] = if scale_bf16 {
            bytemuck::cast_slice(&scales_bf16)
        } else {
            bytemuck::cast_slice(&scales_f32)
        };
        let scale_start = payload.len();
        payload.extend_from_slice(scale_bytes);
        let scale_range = scale_start..payload.len();
        while !payload.len().is_multiple_of(4) {
            payload.push(0);
        }
        let proj_start = payload.len();
        payload.extend_from_slice(proj_bytes);

        let model = make_model(
            EmbeddingWeight::Int8G64 {
                q_range,
                scale_range,
                scale_bf16,
                prot: None,
            },
            payload,
            proj_start..proj_start + proj_bytes.len(),
        );
        let mut scratch = [0.0_f32; 768];
        let mut h = Vec::new();
        model.embed(&tokens, Some(&patch_f32), Simd::Auto, &mut h).unwrap();
        for (idx, &tok) in tokens.iter().enumerate() {
            if tok == c.img_id {
                continue;
            }
            let mut expected_row = vec![0.0_f32; d];
            for g in 0..groups {
                let s = if scale_bf16 {
                    f32::from_bits((scales_bf16[tok as usize * groups + g] as u32) << 16)
                } else {
                    scales_f32[tok as usize * groups + g]
                };
                for j in 0..64 {
                    expected_row[g * 64 + j] = q_i8[tok as usize * d + g * 64 + j] as f32 * s;
                }
            }
            assert_eq!(
                <Model as EmbedRow>::embed_row(&model, tok, &mut scratch),
                &expected_row[..]
            );
            assert_eq!(&h[idx * d..(idx + 1) * d], &expected_row[..]);
        }
        assert_eq!(&h[2 * d..3 * d], &expected_proj[0..d]);
        assert_eq!(&h[4 * d..5 * d], &expected_proj[d..2 * d]);
    }
}

/// W4 checkpoint loading rounds `tok_embeddings.weight` and `output.weight` to
/// BF16 precision (matching zero-copy BF16 `write_packed` + `load_packed`), and
/// `memory_report` reports exact BF16 scan bytes when `output.bf16` is set.
#[test]
fn w4_bf16_rounding_and_memory_report_match_packed_semantics() {
    use super::EmbeddingWeight;

    let mut c: ModelConfig = serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap();
    c.n_layers = 1;
    c.vocab_size = 64;
    c.dim = 64;
    c.n_heads = 2;
    c.n_kv_heads = 1;
    c.head_dim = 32;
    c.ffn_dim = 128;

    let n = c.vocab_size * c.dim;
    let raw_emb: Vec<f32> = (0..n)
        .map(|i| match i {
            0 => -0.0,
            1 => f32::from_bits(0x3F80_8000),
            2 => f32::from_bits(0x3F80_8001),
            _ => f32::from_bits(0x3E80_0000 + ((i as u32 * 7919 + 0x1234) & 0x0007_FFFF)),
        })
        .collect();
    let raw_out: Vec<f32> = (0..n)
        .map(|i| f32::from_bits(0xBF00_0000 + ((i as u32 * 6151 + 0x5678) & 0x0007_FFFF)))
        .collect();

    let mut words = Vec::with_capacity(2 * n);
    words.extend(raw_emb.iter().map(|x| x.to_bits()));
    words.extend(raw_out.iter().map(|x| x.to_bits()));

    let q4 = |out: usize, inp: usize| {
        let vals = values(out * inp, 17);
        weight(Some(QuantLinear::quantize_w4g32_asym(&vals, out, inp).unwrap()))
    };
    let make_layer = || Layer {
        qkv: q4(c.query_dim() + 2 * c.kv_dim(), c.dim),
        wo: q4(c.dim, c.query_dim()),
        w13: q4(2 * c.ffn_dim, c.dim),
        w2: q4(c.dim, c.ffn_dim),
        sinks: weight(None),
    };
    let layer = make_layer();
    let body_bytes = layer.qkv.quantized.as_ref().unwrap().payload_bytes()
        + layer.wo.quantized.as_ref().unwrap().payload_bytes()
        + layer.w13.quantized.as_ref().unwrap().payload_bytes()
        + layer.w2.quantized.as_ref().unwrap().payload_bytes();

    let mut direct = super::Model {
        config: c.clone(),
        map: super::Store::Owned(words),
        embedding: EmbeddingWeight::Dense(Weight {
            range: 0..n * 4,
            quantized: None,
            bf16: false,
        }),
        projector: weight(None),
        norm: weight(None),
        output: Weight {
            range: n * 4..2 * n * 4,
            quantized: None,
            bf16: false,
        },
        golden: weight(None),
        temporal: vec![[1.0, 0.0]; 8],
        layers: vec![layer],
        packed: std::sync::OnceLock::new(),
        screened: std::sync::OnceLock::new(),
        profile: crate::quant::Profile::W4_BODY_KV_Q4R,
        quantize_ms: 0.0,
        qat_overlay: None,
        overlay_sha256: None,
        source: super::WeightsSource::Checkpoint {
            dir: std::path::PathBuf::new(),
            overlay: None,
            rtn: false,
        },
        weights_sha256: String::new(),
        unverified_weights: false,
        lastkv: None,
    };
    let EmbeddingWeight::Dense(emb_w) = &direct.embedding else {
        unreachable!()
    };
    assert_ne!(
        bits(direct.w(emb_w))[2],
        super::load::round_bf16_bits(raw_emb[2].to_bits())
    );
    direct.round_w4_embedding_and_head_to_bf16();

    let pack_and_widen = |src: &[f32]| -> Vec<f32> {
        src.iter()
            .map(|&x| {
                let bf16 = (super::load::round_bf16_bits(x.to_bits()) >> 16) as u16;
                f32::from_bits((bf16 as u32) << 16)
            })
            .collect()
    };
    let EmbeddingWeight::Dense(emb_w) = &direct.embedding else {
        unreachable!()
    };
    assert_eq!(bits(direct.w(emb_w)), bits(&pack_and_widen(&raw_emb)));
    assert_eq!(bits(direct.w(&direct.output)), bits(&pack_and_widen(&raw_out)));

    let bf16_disk_words = vec![0u32; n];
    let packed_sim = super::Model {
        config: c.clone(),
        map: super::Store::Owned(bf16_disk_words),
        embedding: EmbeddingWeight::Dense(Weight {
            range: 0..n * 2,
            quantized: None,
            bf16: true,
        }),
        projector: weight(None),
        norm: weight(None),
        output: Weight {
            range: n * 2..n * 4,
            quantized: None,
            bf16: true,
        },
        golden: weight(None),
        temporal: vec![[1.0, 0.0]; 8],
        layers: vec![make_layer()],
        packed: std::sync::OnceLock::new(),
        screened: std::sync::OnceLock::new(),
        profile: crate::quant::Profile::W4_BODY_KV_Q4R,
        quantize_ms: 0.0,
        qat_overlay: None,
        overlay_sha256: None,
        source: super::WeightsSource::Packed {
            path: std::path::PathBuf::new(),
        },
        weights_sha256: String::new(),
        unverified_weights: false,
        lastkv: None,
    };
    let rep_direct = direct.memory_report();
    let rep_packed = packed_sim.memory_report();
    assert_eq!(rep_packed.source_mapping_bytes, n * 4);
    assert_eq!(rep_packed.quantized_weight_payload_bytes, body_bytes);
    assert_eq!(rep_packed.logical_decode_weight_scan_bytes, body_bytes + n * 2);
    assert_eq!(rep_direct.logical_decode_weight_scan_bytes, body_bytes + n * 4);
}

/// Replacing a tensor of a mapped checkpoint copies that tensor alone: the
/// mapping is left as it is and the tensor's range moves past its end, while
/// an owned copy is changed in place.
#[test]
fn a_tensor_replaced_in_a_mapped_store_is_kept_beside_the_mapping() {
    use super::Store;

    // 14 bytes: three words and a tail that pads to a fourth.
    let file_words = [1u32, 2, 3];
    let mut bytes = bytemuck::cast_slice::<u32, u8>(&file_words).to_vec();
    bytes.extend_from_slice(&[0xAA, 0xBB]);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("weights.bin");
    std::fs::write(&path, &bytes).unwrap();
    let map = Arc::new(unsafe { memmap2::Mmap::map(&std::fs::File::open(&path).unwrap()).unwrap() });
    let words = |store: &Store, range: std::ops::Range<usize>| -> Vec<u32> {
        bytemuck::cast_slice::<u8, u32>(store.slice(range)).to_vec()
    };

    let mut store = Store::Mapped(map.clone());
    assert_eq!(store.len(), 14);
    let mut second = 4..12;
    store.put(&mut second, &[20, 30]);
    assert_eq!(second, 16..24);
    assert_eq!(words(&store, second.clone()), [20, 30]);
    let mut first = 0..4;
    store.put(&mut first, &[10]);
    assert_eq!(first, 24..28);
    assert_eq!(words(&store, first.clone()), [10]);
    // The mapping still holds the file's own tensors.
    assert_eq!(words(&store, 0..12), file_words);
    assert_eq!(store.slice(12..14), [0xAA, 0xBB]);
    assert_eq!(&map[..], &bytes[..]);
    assert_eq!(store.len(), 28);
    // A whole copy keeps every range on its tensor.
    let copy = Store::Owned(store.to_words());
    assert_eq!(copy.len(), 28);
    assert_eq!(words(&copy, second.clone()), [20, 30]);
    assert_eq!(words(&copy, first), [10]);
    assert_eq!(words(&copy, 0..12), file_words);

    let mut owned = Store::Owned(file_words.to_vec());
    let mut range = 4..12;
    owned.put(&mut range, &[20, 30]);
    assert_eq!(range, 4..12);
    assert_eq!(words(&owned, 0..12), [1, 20, 30]);
}
