//! Unit tests for kernel-ready packed SafeTensors serialization, validation, and zero-copy loading.
use super::*;
use crate::{kernels::Simd, quant::linear::Scratch};

/// Body matrices written as `write_packed` writes them and mapped back
/// as `load_packed` maps them (without a whole model): the same bytes
/// and bitwise the same products, exception columns included.
#[test]
fn body_matrices_round_trip_with_and_without_exception_columns() {
    let (out, input) = (16, 128);
    let w: Vec<f32> = (0..out * input)
        .map(|i| ((i * 7919 % 2003) as f32 - 1001.0) / 977.0)
        .collect();
    let plain = QuantLinear::quantize(&w, out, input, 64).unwrap();
    let columns = [5, 64, 127];
    let (mut zeroed, mut values) = (w.clone(), Vec::new());
    for row in 0..out {
        for &column in &columns {
            values.push(100.0 * w[row * input + column as usize]);
            zeroed[row * input + column as usize] = 0.0;
        }
    }
    let exceptions = QuantLinear::quantize(&zeroed, out, input, 64)
        .unwrap()
        .with_exceptions(columns.to_vec(), values)
        .unwrap();
    let (w2, wo) = ("layers.0.feed_forward.w2", "layers.0.attention.wo");
    let mut tensors = matrix_tensors(w2, &exceptions);
    let names: Vec<&str> = tensors.iter().map(|t| t.0.as_str()).collect();
    assert_eq!(
        names,
        [
            "layers.0.feed_forward.w2.__codes",
            "layers.0.feed_forward.w2.__scales",
            "layers.0.feed_forward.w2.__exc_cols",
            "layers.0.feed_forward.w2.__exc_vals"
        ]
    );
    tensors.extend(matrix_tensors(wo, &plain));
    assert_eq!(tensors.len(), 6);
    let config = include_str!("../../../tests/fixtures/model-config.json");
    let metadata = HashMap::from([("config".to_owned(), config.to_owned())]);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("matrices.safetensors");
    let views = tensors
        .iter()
        .map(|(name, dtype, shape, data)| {
            (
                name.clone(),
                safetensors::tensor::TensorView::new(*dtype, shape.clone(), data).unwrap(),
            )
        })
        .collect::<Vec<_>>();
    safetensors::serialize_to_file(views, Some(metadata), &path).unwrap();
    let facts = packed_facts(&path).unwrap();
    assert_eq!(
        (facts.overlay_sha256, facts.exception_bytes),
        (None, exceptions.exception_bytes())
    );
    let file = File::open(&path).unwrap();
    // SAFETY: the temporary file is not modified while it is mapped.
    let map = Arc::new(unsafe { Mmap::map(&file).unwrap() });
    let parsed = SafeTensors::deserialize(&map).unwrap();
    let mapped = map_matrix(&parsed, &map, w2, (out, input), 8, true).unwrap();
    let mapped_plain = map_matrix(&parsed, &map, wo, (out, input), 8, false).unwrap();
    // Format v1 refuses exception columns; shapes are checked.
    let error = map_matrix(&parsed, &map, w2, (out, input), 8, false).unwrap_err();
    assert!(error.to_string().contains(PACKED_FORMAT_EXCEPTIONS), "{error}");
    assert!(map_matrix(&parsed, &map, w2, (out, 2 * input), 8, true).is_err());
    for (original, mapped) in [(&exceptions, &mapped), (&plain, &mapped_plain)] {
        assert_eq!(original.raw_parts(), mapped.raw_parts());
        assert_eq!(original.raw_exceptions(), mapped.raw_exceptions());
        assert_eq!(original.payload_bytes(), mapped.payload_bytes());
        for rows in [1, 3, 9] {
            let x: Vec<f32> = (0..rows * input)
                .map(|i| ((i * 31 % 151) as f32 - 75.0) / 97.0)
                .collect();
            let (mut a, mut b) = (vec![0.0; rows * out], vec![f32::NAN; rows * out]);
            original
                .linear(&x, rows, &mut a, &mut Scratch::default(), Simd::Auto)
                .unwrap();
            mapped
                .linear(&x, rows, &mut b, &mut Scratch::default(), Simd::Auto)
                .unwrap();
            assert!(a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()), "rows {rows}");
        }
    }
    assert_eq!(mapped.exception_columns(), &columns);
    assert!(mapped_plain.exception_columns().is_empty());
}

/// Malformed exception tensors in a packed file are refused with an
/// error (never mapped, never a panic), including values without columns.
#[test]
fn malformed_exception_columns_in_packed_files_are_refused() {
    let (out, input) = (16, 128);
    let w: Vec<f32> = (0..out * input)
        .map(|i| ((i * 7919 % 2003) as f32 - 1001.0) / 977.0)
        .collect();
    let plain = QuantLinear::quantize(&w, out, input, 64).unwrap();
    let prefix = "layers.0.feed_forward.w2";
    let i32s = |v: &[i32]| v.iter().flat_map(|c| c.to_le_bytes()).collect::<Vec<u8>>();
    let f32s = |n: usize| (0..n).flat_map(|i| (i as f32 * 0.5).to_le_bytes()).collect::<Vec<u8>>();
    let columns = |v: &[i32]| Some((Dtype::I32, vec![v.len()], i32s(v)));
    let values = |rows: usize, k: usize| Some((Dtype::F32, vec![rows, k], f32s(rows * k)));
    let i64s: Vec<u8> = [5i64, 64].iter().flat_map(|c| c.to_le_bytes()).collect();
    let cases = [
        ("valid", columns(&[5, 64]), values(out, 2), true),
        ("unsorted", columns(&[64, 5]), values(out, 2), false),
        ("duplicate", columns(&[5, 5]), values(out, 2), false),
        ("negative", columns(&[-1, 5]), values(out, 2), false),
        ("out of range", columns(&[5, 128]), values(out, 2), false),
        ("i32 max", columns(&[5, i32::MAX]), values(out, 2), false),
        ("empty", columns(&[]), values(out, 0), false),
        (
            "more than the inputs",
            columns(&(0..129).collect::<Vec<_>>()),
            values(out, 129),
            false,
        ),
        ("values k", columns(&[5, 64]), values(out, 3), false),
        ("values rows", columns(&[5, 64]), values(out + 1, 2), false),
        (
            "values 1-d",
            columns(&[5, 64]),
            Some((Dtype::F32, vec![out * 2], f32s(out * 2))),
            false,
        ),
        (
            "values F16",
            columns(&[5, 64]),
            Some((Dtype::F16, vec![out, 2], vec![0; out * 4])),
            false,
        ),
        ("values missing", columns(&[5, 64]), None, false),
        ("columns missing", None, values(out, 2), false),
        ("columns I64", Some((Dtype::I64, vec![2], i64s)), values(out, 2), false),
        (
            "columns 2-d",
            Some((Dtype::I32, vec![1, 2], i32s(&[5, 64]))),
            values(out, 2),
            false,
        ),
        (
            "columns 0-d",
            Some((Dtype::I32, vec![], i32s(&[5]))),
            values(out, 1),
            false,
        ),
    ];
    for (label, columns, values, ok) in cases {
        let mut tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = matrix_tensors(prefix, &plain)
            .into_iter()
            .map(|(name, dtype, shape, data)| (name, dtype, shape, data.to_vec()))
            .collect();
        for (suffix, tensor) in EXCEPTION_SUFFIXES.iter().zip([columns, values]) {
            if let Some((dtype, shape, data)) = tensor {
                tensors.push((format!("{prefix}{suffix}"), dtype, shape, data));
            }
        }
        let views = tensors.iter().map(|(name, dtype, shape, data)| {
            (
                name.clone(),
                safetensors::tensor::TensorView::new(*dtype, shape.clone(), data).unwrap(),
            )
        });
        let bytes = safetensors::serialize(views, None).unwrap();
        let mut map = memmap2::MmapMut::map_anon(bytes.len()).unwrap();
        map.copy_from_slice(&bytes);
        let map = Arc::new(map.make_read_only().unwrap());
        let parsed = SafeTensors::deserialize(&map).unwrap();
        let result = map_matrix(&parsed, &map, prefix, (out, input), 8, true);
        assert_eq!(result.is_ok(), ok, "{label}: {:?}", result.err());
    }
}

#[test]
fn formats_and_the_digest_order_follow_the_exception_columns() {
    let format = |value: &str| packed_format(&HashMap::from([("format".to_owned(), value.to_owned())]));
    assert_eq!(
        format(PACKED_FORMAT),
        Some(PackedFormat::Quantized { exceptions: false })
    );
    assert_eq!(
        format(PACKED_FORMAT_EXCEPTIONS),
        Some(PackedFormat::Quantized { exceptions: true })
    );
    assert_eq!(format(PACKED_FORMAT_FP32), Some(PackedFormat::Fp32));
    assert_eq!(format(PACKED_FORMAT_W4), Some(PackedFormat::MixedW4));
    assert_eq!(format("falcon-ocr-kernel-v3"), None);
    let c: ModelConfig = serde_json::from_str(include_str!("../../../tests/fixtures/model-config.json")).unwrap();
    // Without exception columns: the v1 order, unchanged.
    let v1 = packed_order(
        &c,
        PackedFormat::Quantized { exceptions: false },
        |_| false,
        |_| false,
        false,
        true,
    );
    assert_eq!(v1.len(), 5 + 22 * 9 + 2);
    assert_eq!(
        v1[5..8],
        [
            "layers.0.attention.sinks",
            "layers.0.attention.wqkv.__codes",
            "layers.0.attention.wqkv.__scales"
        ]
    );
    let v2 = packed_order(
        &c,
        PackedFormat::Quantized { exceptions: true },
        |matrix| matrix == "layers.3.feed_forward.w2",
        |_| false,
        false,
        true,
    );
    assert_eq!(v2.len(), v1.len() + 2);
    let at = v2
        .iter()
        .position(|n| n == "layers.3.feed_forward.w2.__scales")
        .unwrap();
    assert_eq!(
        v2[at + 1..at + 4],
        [
            "layers.3.feed_forward.w2.__exc_cols",
            "layers.3.feed_forward.w2.__exc_vals",
            "layers.4.attention.sinks"
        ]
    );
    let fp32 = packed_order(
        &c,
        PackedFormat::Fp32,
        |_| panic!("FP32 has no exception columns"),
        |_| false,
        false,
        true,
    );
    assert_eq!(fp32.len(), 5 + 22 * 5 + 2);
    let w4 = packed_order(
        &c,
        PackedFormat::MixedW4,
        |_| false,
        |m| !m.starts_with("layers.5."),
        false,
        true,
    );
    assert_eq!(w4.len(), v1.len());
    let w4_i8 = packed_order(
        &c,
        PackedFormat::MixedW4,
        |_| false,
        |m| !m.starts_with("layers.5."),
        true,
        true,
    );
    assert_eq!(w4_i8.len(), v1.len() + 1);
    let w4_i8_no_screen = packed_order(
        &c,
        PackedFormat::MixedW4,
        |_| false,
        |m| !m.starts_with("layers.5."),
        true,
        false,
    );
    assert_eq!(w4_i8_no_screen.len(), w4_i8.len() - 2);
    assert!(!w4_i8_no_screen.iter().any(|n| n.starts_with("output.__screen_")));
    assert_eq!(
        &w4_i8[..3],
        [
            "tok_embeddings.qweight",
            "tok_embeddings.scales",
            "img_projector.weight"
        ]
    );
    assert_eq!(
        w4[5..8],
        [
            "layers.0.attention.sinks",
            "layers.0.attention.wqkv.__qweight",
            "layers.0.attention.wqkv.__sz"
        ]
    );
    assert_eq!(
        fp32[5..11],
        [
            "layers.0.attention.sinks",
            "layers.0.attention.wqkv.weight",
            "layers.0.attention.wo.weight",
            "layers.0.feed_forward.w13.weight",
            "layers.0.feed_forward.w2.weight",
            "layers.1.attention.sinks"
        ]
    );
    assert_eq!(
        fp32[fp32.len() - 2..],
        ["output.__screen_codes", "output.__screen_scales"]
    );
}

/// Header-only inspection accepts FP32 storage with each supported cache
/// profile; full loading refuses contradictory body metadata.
#[test]
fn fp32_header_profiles_require_fp32_body_metadata() {
    use std::io::Write;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("header.safetensors");
    let config = include_str!("../../../tests/fixtures/model-config.json");
    for profile in Profile::ALL {
        let meta = HashMap::from([
            ("format", PACKED_FORMAT_FP32.to_owned()),
            ("profile", profile.label().to_owned()),
            ("weight_bits", profile.weight_bits().to_string()),
            ("config", config.to_owned()),
        ]);
        let header = serde_json::to_vec(&serde_json::json!({"__metadata__": meta})).unwrap();
        let mut file = File::create(&path).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&header).unwrap();
        let parsed = Model::packed_profile(&path);
        assert_eq!(parsed.is_ok(), profile.weights == Weights::F32, "{profile}");
        if let Ok(parsed) = parsed {
            assert_eq!(parsed, profile);
            assert_eq!(packed_facts(&path).unwrap().exception_bytes, 0);
        }
    }
    let meta = HashMap::from([
        ("profile".to_owned(), "reference".to_owned()),
        ("weight_bits".to_owned(), "32".to_owned()),
    ]);
    assert_eq!(packed_profile(&meta, PackedFormat::Fp32).unwrap(), Profile::REFERENCE);
    assert!(validate_weight_format(&meta, PackedFormat::Quantized { exceptions: false }, Profile::REFERENCE).is_err());
    let mut wrong_bits = meta.clone();
    wrong_bits.insert("weight_bits".to_owned(), "16".to_owned());
    assert!(validate_weight_format(&wrong_bits, PackedFormat::Fp32, Profile::REFERENCE).is_err());
    let mut grouped = meta;
    grouped.insert("group_size".to_owned(), "64".to_owned());
    assert!(validate_weight_format(&grouped, PackedFormat::Fp32, Profile::REFERENCE).is_err());
    let minimal = HashMap::from([("profile".to_owned(), "w16-body-kv-q16".to_owned())]);
    assert_eq!(
        packed_profile(&minimal, PackedFormat::Quantized { exceptions: false }).unwrap(),
        Profile::W16_BODY_KV_Q16
    );
}

/// Raw FP32 body tensors map without changing any bits, and their name,
/// payload and order all contribute to the packed tensor digest.
#[test]
fn fp32_body_tensor_mapping_preserves_bits_and_digest() {
    let name = "layers.0.attention.wo.weight";
    let data: Vec<u8> = [0, 0x8000_0000, 0x7fc0_0123, 0x7f80_0000, 0x3f80_0000, 0xbf80_0000]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let view = safetensors::tensor::TensorView::new(Dtype::F32, vec![2, 3], &data).unwrap();
    let bytes = safetensors::serialize([(name, view)], None).unwrap();
    let mut map = memmap2::MmapMut::map_anon(bytes.len()).unwrap();
    map.copy_from_slice(&bytes);
    let map = Arc::new(map.make_read_only().unwrap());
    let tensors = SafeTensors::deserialize(&map).unwrap();
    let range = tensor_range(&tensors, &map, name, Dtype::F32, &[2, 3]).unwrap();
    assert_eq!(&map[range.clone()], data);
    crate::buf::Buf::<f32>::mapped(&map, range.clone(), 6).unwrap();
    assert!(tensor_range(&tensors, &map, name, Dtype::I16, &[2, 3]).is_err());
    assert!(tensor_range(&tensors, &map, name, Dtype::F32, &[3, 2]).is_err());
    let digest = packed_digest([(name, data.as_slice())].into_iter());
    assert_eq!(digest, packed_digest([(name, &map[range])].into_iter()));
    assert_ne!(
        digest,
        packed_digest([("layers.0.attention.wo.__codes", data.as_slice())].into_iter())
    );
    let mut changed = data.clone();
    changed[0] ^= 1;
    assert_ne!(digest, packed_digest([(name, changed.as_slice())].into_iter()));
    assert_ne!(
        packed_digest([(name, data.as_slice()), ("norm.weight", changed.as_slice())].into_iter()),
        packed_digest([("norm.weight", changed.as_slice()), (name, data.as_slice())].into_iter())
    );
}

#[test]
fn mixed_w4_body_matrices_round_trip_bitwise() {
    let (out, input) = (32, 128);
    let w: Vec<f32> = (0..out * input)
        .map(|i| ((i * 7919 % 2003) as f32 - 1001.0) / 977.0)
        .collect();
    let q4 = QuantLinear::quantize_w4g32_asym(&w, out, input).unwrap();
    let q8 = QuantLinear::quantize(&w, out, input, 64).unwrap();
    let (p4, p8) = ("layers.0.attention.wqkv", "layers.5.attention.wqkv");
    let mut tensors = matrix_tensors(p4, &q4);
    tensors.extend(matrix_tensors(p8, &q8));
    let views: Vec<_> = tensors
        .iter()
        .map(|(n, dt, sh, d)| {
            (
                n.clone(),
                safetensors::tensor::TensorView::new(*dt, sh.clone(), d).unwrap(),
            )
        })
        .collect();
    let bytes = safetensors::serialize(views, None).unwrap();
    let mut map = memmap2::MmapMut::map_anon(bytes.len()).unwrap();
    map.copy_from_slice(&bytes);
    let map = Arc::new(map.make_read_only().unwrap());
    let parsed = SafeTensors::deserialize(&map).unwrap();
    let m4 = map_mixed_w4_matrix(&parsed, &map, p4, (out, input)).unwrap();
    let m8 = map_mixed_w4_matrix(&parsed, &map, p8, (out, input)).unwrap();
    assert_eq!(q4.raw_parts(), m4.raw_parts());
    assert_eq!(q8.raw_parts(), m8.raw_parts());
    let x: Vec<f32> = (0..2 * input).map(|i| ((i * 31 % 151) as f32 - 75.0) / 97.0).collect();
    for (orig, mapped) in [(&q4, &m4), (&q8, &m8)] {
        let (mut a, mut b) = (vec![0.0; 2 * out], vec![f32::NAN; 2 * out]);
        orig.linear(&x, 2, &mut a, &mut Scratch::default(), Simd::Auto).unwrap();
        mapped
            .linear(&x, 2, &mut b, &mut Scratch::default(), Simd::Auto)
            .unwrap();
        assert_eq!(a, b);
    }
}

#[test]
fn mixed_w4_write_packed_uses_bf16_head_and_embeddings_and_loads_both_bf16_and_f32() {
    let mut c: ModelConfig = serde_json::from_str(include_str!("../../../tests/fixtures/model-config.json")).unwrap();
    c.vocab_size = 128;
    c.n_layers = 1;
    c.n_heads = 2;
    c.n_kv_heads = 1;
    c.ffn_dim = 128;
    let dim = c.dim;
    let qdim = c.query_dim();
    let kdim = c.kv_dim();

    let mut stored = Vec::<u32>::new();
    let mut store_f32 = |data: &[f32]| -> Weight {
        let start = stored.len() * 4;
        stored.extend(data.iter().map(|v| v.to_bits()));
        Weight {
            range: start..stored.len() * 4,
            quantized: None,
            bf16: false,
        }
    };
    let fill = |len: usize, seed: usize| -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 7919 + seed) % 2003) as f32 - 1001.0) / 977.0)
            .collect()
    };
    let emb_data = fill(c.vocab_size * dim, 1);
    let out_data = fill(c.vocab_size * dim, 2);
    let proj_data = fill(dim * c.patch_dim(), 3);
    let norm_data = fill(dim, 4);
    let golden_data = fill(c.n_heads * (c.head_dim / 4) * 2, 5);
    let sinks_data = fill(c.n_heads, 6);

    let emb_w = store_f32(&emb_data);
    let proj_w = store_f32(&proj_data);
    let norm_w = store_f32(&norm_data);
    let out_w = store_f32(&out_data);
    let golden_w = store_f32(&golden_data);
    let sinks_w = store_f32(&sinks_data);

    let q4 = |o: usize, i: usize, seed: usize| Weight {
        range: 0..0,
        quantized: Some(Arc::new(
            QuantLinear::quantize_w4g32_asym(&fill(o * i, seed), o, i).unwrap(),
        )),
        bf16: false,
    };
    let layer = Layer {
        qkv: q4(qdim + 2 * kdim, dim, 10),
        wo: q4(dim, qdim, 11),
        w13: q4(2 * c.ffn_dim, dim, 12),
        w2: q4(dim, c.ffn_dim, 13),
        sinks: sinks_w,
    };
    let model = Model {
        config: c.clone(),
        map: Store::Owned(stored),
        embedding: crate::model::EmbeddingWeight::Dense(emb_w),
        projector: proj_w,
        norm: norm_w,
        output: out_w,
        golden: golden_w,
        temporal: temporal_factors(&c),
        layers: vec![layer],
        packed: OnceLock::new(),
        screened: Default::default(),
        profile: Profile::new(Weights::Int4, crate::quant::Kv::Q4Rot),
        quantize_ms: 0.0,
        qat_overlay: Some(super::super::QatOverlayFacts {
            kv_q8_layers: 1,
            body_bytes: 0,
            has_w8: false,
            embedding_bytes: None,
        }),
        overlay_sha256: None,
        source: super::super::WeightsSource::Checkpoint {
            dir: "unused".into(),
            overlay: None,
            rtn: false,
        },
        weights_sha256: WEIGHTS_SHA256.to_owned(),
        unverified_weights: false,
    };
    let dir = tempfile::tempdir().unwrap();
    let serialized = dir.path().join("refinement-only.safetensors");
    model.pack_with_screen(&serialized).unwrap();
    assert_eq!(model.screened_head_bytes(), 0);
    model.prepare_screened_head().unwrap();
    let bf16_path = dir.path().join("packed-w4-bf16.safetensors");
    model.write_packed(&bf16_path).unwrap();
    let a = std::fs::read(&serialized).unwrap();
    let b = std::fs::read(&bf16_path).unwrap();
    // The metadata map has no fixed key order. Compare tensor payloads.
    let tensors = |bytes: &[u8]| 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    assert_eq!(&a[tensors(&a)..], &b[tensors(&b)..]);

    let bf16_hdr = safetensors_header(&bf16_path).unwrap();
    assert_eq!(bf16_hdr["output.weight"]["dtype"], "BF16");
    assert_eq!(bf16_hdr["tok_embeddings.weight"]["dtype"], "BF16");

    // `packed_facts` validates the pinned v1.5 config and reports `output_bf16`
    // accurately for both BF16 and legacy F32 `PACKED_FORMAT_W4` headers.
    let v15_config = include_str!("../../../tests/fixtures/model-config.json");
    let write_hdr_probe = |name: &str, dtype: Dtype, data: &[u8]| {
        let p = dir.path().join(name);
        let meta = HashMap::from([
            ("format".to_owned(), PACKED_FORMAT_W4.to_owned()),
            ("profile".to_owned(), "w4-body-kv-q4r".to_owned()),
            ("weight_bits".to_owned(), "4".to_owned()),
            ("group_size".to_owned(), "32".to_owned()),
            ("config".to_owned(), v15_config.to_owned()),
        ]);
        safetensors::serialize_to_file(
            [(
                "output.weight",
                safetensors::tensor::TensorView::new(dtype, vec![1], data).unwrap(),
            )],
            Some(meta),
            &p,
        )
        .unwrap();
        p
    };
    assert!(
        packed_facts(&write_hdr_probe("hdr-bf16.safetensors", Dtype::BF16, &[0, 0]))
            .unwrap()
            .output_bf16
    );
    assert!(
        !packed_facts(&write_hdr_probe("hdr-f32.safetensors", Dtype::F32, &[0, 0, 0, 0]))
            .unwrap()
            .output_bf16
    );

    let file = File::open(&bf16_path).unwrap();
    // SAFETY: temporary file is read-only for the duration of this test.
    let map = Arc::new(unsafe { Mmap::map(&file).unwrap() });
    let parsed = SafeTensors::deserialize(&map).unwrap();
    let emb_t = parsed.tensor("tok_embeddings.weight").unwrap();
    let out_t = parsed.tensor("output.weight").unwrap();
    assert_eq!(emb_t.dtype(), Dtype::BF16);
    assert_eq!(out_t.dtype(), Dtype::BF16);

    let expected_emb_bf16: Vec<u16> = emb_data
        .iter()
        .map(|&v| (super::super::load::round_bf16_bits(v.to_bits()) >> 16) as u16)
        .collect();
    let expected_out_bf16: Vec<u16> = out_data
        .iter()
        .map(|&v| (super::super::load::round_bf16_bits(v.to_bits()) >> 16) as u16)
        .collect();
    assert_eq!(emb_t.data(), bytemuck::cast_slice::<u16, u8>(&expected_emb_bf16));
    assert_eq!(out_t.data(), bytemuck::cast_slice::<u16, u8>(&expected_out_bf16));

    let expected_screen = crate::head_screen::ScreenedHead::build_bf16(&expected_out_bf16, c.vocab_size, dim).unwrap();
    let (exp_codes, exp_scales, exp_max, exp_kappa) = expected_screen.raw_parts();
    assert_eq!(parsed.tensor("output.__screen_codes").unwrap().data(), exp_codes);
    assert_eq!(parsed.tensor("output.__screen_scales").unwrap().data(), exp_scales);
    let (_, header) = SafeTensors::read_metadata(&map).unwrap();
    let meta = header.metadata().as_ref().unwrap();
    assert_eq!(meta["screen_weight_abs_max"], format!("{:08x}", exp_max.to_bits()));
    assert_eq!(meta["screen_kappa"], format!("{:08x}", exp_kappa.to_bits()));

    // Mapping helper accepts both BF16 (when MixedW4) and F32 (backward-compat),
    // while non-MixedW4 refuses BF16.
    let mapped_emb = map_packed_weight(&parsed, &map, "tok_embeddings.weight", &[c.vocab_size, dim], true).unwrap();
    let mapped_out = map_packed_weight(&parsed, &map, "output.weight", &[c.vocab_size, dim], true).unwrap();
    assert!(mapped_emb.bf16 && mapped_out.bf16);
    assert_eq!(mapped_emb.range.len(), c.vocab_size * dim * 2);
    assert_eq!(mapped_out.range.len(), c.vocab_size * dim * 2);
    assert!(map_packed_weight(&parsed, &map, "output.weight", &[c.vocab_size, dim], false).is_err());

    // Legacy F32 W4 packed files remain 100% compatible.
    let f32_path = dir.path().join("packed-w4-f32.safetensors");
    let f32_meta = HashMap::from([
        ("format".to_owned(), PACKED_FORMAT_W4.to_owned()),
        ("profile".to_owned(), "w4-body-kv-q4r".to_owned()),
        ("weight_bits".to_owned(), "4".to_owned()),
        ("group_size".to_owned(), "32".to_owned()),
        ("config".to_owned(), serde_json::to_string(&c).unwrap()),
    ]);
    safetensors::serialize_to_file(
        [
            (
                "tok_embeddings.weight",
                safetensors::tensor::TensorView::new(
                    Dtype::F32,
                    vec![c.vocab_size, dim],
                    bytemuck::cast_slice(&emb_data),
                )
                .unwrap(),
            ),
            (
                "output.weight",
                safetensors::tensor::TensorView::new(
                    Dtype::F32,
                    vec![c.vocab_size, dim],
                    bytemuck::cast_slice(&out_data),
                )
                .unwrap(),
            ),
        ],
        Some(f32_meta),
        &f32_path,
    )
    .unwrap();
    let f32_file = File::open(&f32_path).unwrap();
    // SAFETY: temporary file is read-only for the duration of this test.
    let f32_map = Arc::new(unsafe { Mmap::map(&f32_file).unwrap() });
    let f32_parsed = SafeTensors::deserialize(&f32_map).unwrap();
    let legacy_emb = map_packed_weight(
        &f32_parsed,
        &f32_map,
        "tok_embeddings.weight",
        &[c.vocab_size, dim],
        true,
    )
    .unwrap();
    let legacy_out = map_packed_weight(&f32_parsed, &f32_map, "output.weight", &[c.vocab_size, dim], true).unwrap();
    assert!(!legacy_emb.bf16 && !legacy_out.bf16);
    assert_eq!(legacy_out.range.len(), c.vocab_size * dim * 4);

    // Exercise BF16 Model methods directly: embed_row, embed, linear,
    // prepare_screened_head, round_weights_to_bf16, memory_report, and
    // Screened vs Full argmax parity.
    let mapped_proj = map_packed_weight(&parsed, &map, "img_projector.weight", &[dim, c.patch_dim()], false).unwrap();
    let mapped_norm = map_packed_weight(&parsed, &map, "norm.weight", &[dim], false).unwrap();
    let mapped_golden = map_packed_weight(
        &parsed,
        &map,
        "freqs_cis_golden",
        &[c.n_heads, c.head_dim / 4, 2],
        false,
    )
    .unwrap();
    let mapped_sinks = map_packed_weight(&parsed, &map, "layers.0.attention.sinks", &[c.n_heads], false).unwrap();
    let mut model_bf16 = Model {
        config: c.clone(),
        map: Store::Mapped(map),
        embedding: crate::model::EmbeddingWeight::Dense(mapped_emb),
        projector: mapped_proj,
        norm: mapped_norm,
        output: mapped_out,
        golden: mapped_golden,
        temporal: temporal_factors(&c),
        layers: vec![Layer {
            qkv: q4(qdim + 2 * kdim, dim, 10),
            wo: q4(dim, qdim, 11),
            w13: q4(2 * c.ffn_dim, dim, 12),
            w2: q4(dim, c.ffn_dim, 13),
            sinks: mapped_sinks,
        }],
        packed: OnceLock::new(),
        screened: Default::default(),
        profile: Profile::new(Weights::Int4, crate::quant::Kv::Q4Rot),
        quantize_ms: 0.0,
        qat_overlay: None,
        overlay_sha256: None,
        source: super::super::WeightsSource::Packed {
            path: bf16_path.clone(),
        },
        weights_sha256: WEIGHTS_SHA256.to_owned(),
        unverified_weights: false,
    };
    assert!(model_bf16.output_bf16());
    let report = model_bf16.memory_report();
    let body_bytes = model_bf16.layers[0].qkv.quantized.as_ref().unwrap().payload_bytes()
        + model_bf16.layers[0].wo.quantized.as_ref().unwrap().payload_bytes()
        + model_bf16.layers[0].w13.quantized.as_ref().unwrap().payload_bytes()
        + model_bf16.layers[0].w2.quantized.as_ref().unwrap().payload_bytes();
    assert_eq!(
        report.logical_decode_weight_scan_bytes,
        body_bytes + c.vocab_size * dim * 2
    );

    let mut emb_scratch = [0.0_f32; 768];
    let row7 = model_bf16.embed_row(7, &mut emb_scratch);
    let expected_row7: Vec<f32> = expected_emb_bf16[7 * dim..8 * dim]
        .iter()
        .map(|&u| f32::from_bits((u as u32) << 16))
        .collect();
    assert_eq!(row7, &expected_row7[..]);
    let mut h = Vec::new();
    model_bf16.embed(&[7, 3], None, Simd::Auto, &mut h).unwrap();
    assert_eq!(&h[..dim], &expected_row7[..]);

    model_bf16.prepare_screened_head().unwrap();
    let screened_head = model_bf16.screened.get().unwrap();
    let mut head_scratch = crate::head_screen::HeadScratch::default();
    let mut quant_scratch = Scratch::default();
    let x = fill(2 * dim, 99);
    let mut full_logits = vec![0.0_f32; 2 * c.vocab_size];
    model_bf16
        .linear(
            &x,
            2,
            dim,
            &model_bf16.output,
            None,
            c.vocab_size,
            &mut full_logits,
            &mut quant_scratch,
            Simd::Auto,
        )
        .unwrap();
    let dot = crate::kernels::dot_kernel(Simd::Auto.resolved());
    for r in 0..2 {
        let row_logits = &full_logits[r * c.vocab_size..(r + 1) * c.vocab_size];
        let full_best = row_logits
            .iter()
            .enumerate()
            .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
            .unwrap()
            .0 as u32;
        match screened_head.select(
            &x[r * dim..(r + 1) * dim],
            model_bf16.head_weights(&model_bf16.output),
            Simd::Auto,
            dot,
            &mut head_scratch,
            false,
        ) {
            crate::head_screen::Screened::Token { token, .. } => assert_eq!(token, full_best),
            crate::head_screen::Screened::Fallback { .. } => panic!("unexpected fallback"),
        }
    }

    model_bf16.round_weights_to_bf16();
    assert_eq!(model_bf16.embed_row(7, &mut emb_scratch), &expected_row7[..]);
}

#[test]
fn mixed_w4_i8g64_embeddings_round_trip_and_validate() {
    let mut c: ModelConfig = serde_json::from_str(include_str!("../../../tests/fixtures/model-config.json")).unwrap();
    c.vocab_size = 64;
    c.n_layers = 1;
    c.n_heads = 2;
    c.n_kv_heads = 1;
    c.ffn_dim = 128;
    let dim = c.dim;
    let groups = dim / 64;
    let qdim = c.query_dim();
    let kdim = c.kv_dim();
    let fill = |len: usize, seed: usize| -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 7919 + seed) % 2003) as f32 - 1001.0) / 977.0)
            .collect()
    };
    let emb_f32 = fill(c.vocab_size * dim, 11);
    let q_bytes: Vec<i8> = (0..c.vocab_size * dim)
        .map(|i| ((i % 251) as i32 - 125) as i8)
        .collect();
    let q_raw: Vec<u8> = q_bytes.iter().map(|&v| v as u8).collect();
    let scales_f32: Vec<f32> = (0..c.vocab_size * groups)
        .map(|i| 0.0025 * ((i % 17) as f32 + 1.0))
        .collect();
    let scales_bf16_u16: Vec<u16> = scales_f32
        .iter()
        .map(|&v| (super::super::load::round_bf16_bits(v.to_bits()) >> 16) as u16)
        .collect();

    // Validation rejects neither, both, missing partner, non-MixedW4, and non-finite scales.
    let serialize_map = |entries: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)>| {
        let views = entries
            .iter()
            .map(|(n, dt, sh, d)| (*n, safetensors::tensor::TensorView::new(*dt, sh.clone(), d).unwrap()));
        let bytes = safetensors::serialize(views, None).unwrap();
        let mut map = memmap2::MmapMut::map_anon(bytes.len()).unwrap();
        map.copy_from_slice(&bytes);
        Arc::new(map.make_read_only().unwrap())
    };
    let w_bytes: Vec<u8> = bytemuck::cast_slice(&emb_f32).to_vec();
    let sf32_bytes: Vec<u8> = bytemuck::cast_slice(&scales_f32).to_vec();
    let sbf16_bytes: Vec<u8> = bytemuck::cast_slice(&scales_bf16_u16).to_vec();
    let mut nan_f32 = scales_f32.clone();
    nan_f32[3] = f32::NAN;
    let mut inf_bf16 = scales_bf16_u16.clone();
    inf_bf16[5] = 0x7F80;

    let bad_cases = [
        ("neither", vec![]),
        (
            "both",
            vec![
                (
                    "tok_embeddings.weight",
                    Dtype::F32,
                    vec![c.vocab_size, dim],
                    w_bytes.clone(),
                ),
                (
                    "tok_embeddings.qweight",
                    Dtype::I8,
                    vec![c.vocab_size, dim],
                    q_raw.clone(),
                ),
                (
                    "tok_embeddings.scales",
                    Dtype::F32,
                    vec![c.vocab_size, groups],
                    sf32_bytes.clone(),
                ),
            ],
        ),
        (
            "only qweight",
            vec![(
                "tok_embeddings.qweight",
                Dtype::I8,
                vec![c.vocab_size, dim],
                q_raw.clone(),
            )],
        ),
        (
            "only scales",
            vec![(
                "tok_embeddings.scales",
                Dtype::BF16,
                vec![c.vocab_size, groups],
                sbf16_bytes.clone(),
            )],
        ),
        (
            "non-finite f32 scale",
            vec![
                (
                    "tok_embeddings.qweight",
                    Dtype::I8,
                    vec![c.vocab_size, dim],
                    q_raw.clone(),
                ),
                (
                    "tok_embeddings.scales",
                    Dtype::F32,
                    vec![c.vocab_size, groups],
                    bytemuck::cast_slice(&nan_f32).to_vec(),
                ),
            ],
        ),
        (
            "non-finite bf16 scale",
            vec![
                (
                    "tok_embeddings.qweight",
                    Dtype::I8,
                    vec![c.vocab_size, dim],
                    q_raw.clone(),
                ),
                (
                    "tok_embeddings.scales",
                    Dtype::BF16,
                    vec![c.vocab_size, groups],
                    bytemuck::cast_slice(&inf_bf16).to_vec(),
                ),
            ],
        ),
    ];
    for (label, entries) in bad_cases {
        let map = serialize_map(entries);
        let st = SafeTensors::deserialize(&map).unwrap();
        assert!(
            map_packed_embedding(&st, &map, &c, PackedFormat::MixedW4).is_err(),
            "{label} must be rejected"
        );
    }
    // Non-MixedW4 rejects INT8 G=64 embeddings.
    let valid_i8_map = serialize_map(vec![
        (
            "tok_embeddings.qweight",
            Dtype::I8,
            vec![c.vocab_size, dim],
            q_raw.clone(),
        ),
        (
            "tok_embeddings.scales",
            Dtype::BF16,
            vec![c.vocab_size, groups],
            sbf16_bytes.clone(),
        ),
    ]);
    let valid_i8_st = SafeTensors::deserialize(&valid_i8_map).unwrap();
    assert!(
        map_packed_embedding(
            &valid_i8_st,
            &valid_i8_map,
            &c,
            PackedFormat::Quantized { exceptions: false }
        )
        .is_err()
    );

    // Full write_packed + load_packed(..., verify=true) round-trip for both BF16 and F32 scales.
    for scale_bf16 in [true, false] {
        let mut stored = Vec::<u8>::new();
        let push_bytes = |buf: &mut Vec<u8>, data: &[u8]| -> Range<usize> {
            while !buf.len().is_multiple_of(4) {
                buf.push(0);
            }
            let start = buf.len();
            buf.extend_from_slice(data);
            start..buf.len()
        };
        let q_range = push_bytes(&mut stored, &q_raw);
        let scale_range = push_bytes(&mut stored, if scale_bf16 { &sbf16_bytes } else { &sf32_bytes });
        let store_f32 = |buf: &mut Vec<u8>, data: &[f32]| -> Weight {
            Weight {
                range: push_bytes(buf, bytemuck::cast_slice(data)),
                quantized: None,
                bf16: false,
            }
        };
        let proj_w = store_f32(&mut stored, &fill(dim * c.patch_dim(), 3));
        let norm_w = store_f32(&mut stored, &fill(dim, 4));
        let out_w = store_f32(&mut stored, &fill(c.vocab_size * dim, 2));
        let golden_w = store_f32(&mut stored, &fill(c.n_heads * (c.head_dim / 4) * 2, 5));
        let sinks_w = store_f32(&mut stored, &fill(c.n_heads, 6));
        while !stored.len().is_multiple_of(4) {
            stored.push(0);
        }
        let words: Vec<u32> = bytemuck::cast_slice(&stored).to_vec();
        let q4 = |o: usize, i: usize, seed: usize| Weight {
            range: 0..0,
            quantized: Some(Arc::new(
                QuantLinear::quantize_w4g32_asym(&fill(o * i, seed), o, i).unwrap(),
            )),
            bf16: false,
        };
        let model = Model {
            config: c.clone(),
            map: Store::Owned(words),
            embedding: crate::model::EmbeddingWeight::Int8G64 {
                q_range,
                scale_range,
                scale_bf16,
            },
            projector: proj_w,
            norm: norm_w,
            output: out_w,
            golden: golden_w,
            temporal: temporal_factors(&c),
            layers: vec![Layer {
                qkv: q4(qdim + 2 * kdim, dim, 10),
                wo: q4(dim, qdim, 11),
                w13: q4(2 * c.ffn_dim, dim, 12),
                w2: q4(dim, c.ffn_dim, 13),
                sinks: sinks_w,
            }],
            packed: OnceLock::new(),
            screened: Default::default(),
            profile: Profile::new(Weights::Int4, crate::quant::Kv::Q4Rot),
            quantize_ms: 0.0,
            qat_overlay: Some(super::super::QatOverlayFacts {
                kv_q8_layers: 1,
                body_bytes: 0,
                has_w8: false,
                embedding_bytes: None,
            }),
            overlay_sha256: None,
            source: super::super::WeightsSource::Checkpoint {
                dir: "unused".into(),
                overlay: None,
                rtn: false,
            },
            weights_sha256: WEIGHTS_SHA256.to_owned(),
            unverified_weights: false,
        };
        model.prepare_screened_head().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let out_path = dir.path().join(format!("packed-i8-{scale_bf16}.safetensors"));
        model.write_packed(&out_path).unwrap();

        // Verify header-only `packed_facts` on pinned v1.5 config.
        let v15_config = include_str!("../../../tests/fixtures/model-config.json");
        let probe_path = dir.path().join(format!("probe-i8-{scale_bf16}.safetensors"));
        let meta = HashMap::from([
            ("format".to_owned(), PACKED_FORMAT_W4.to_owned()),
            ("profile".to_owned(), "w4-body-kv-q4r".to_owned()),
            ("weight_bits".to_owned(), "4".to_owned()),
            ("group_size".to_owned(), "32".to_owned()),
            ("config".to_owned(), v15_config.to_owned()),
        ]);
        safetensors::serialize_to_file(
            [
                (
                    "tok_embeddings.qweight",
                    safetensors::tensor::TensorView::new(Dtype::I8, vec![c.vocab_size, dim], &q_raw).unwrap(),
                ),
                (
                    "tok_embeddings.scales",
                    safetensors::tensor::TensorView::new(
                        if scale_bf16 { Dtype::BF16 } else { Dtype::F32 },
                        vec![c.vocab_size, groups],
                        if scale_bf16 { &sbf16_bytes } else { &sf32_bytes },
                    )
                    .unwrap(),
                ),
            ],
            Some(meta),
            &probe_path,
        )
        .unwrap();
        let facts = packed_facts(&probe_path).unwrap();
        let expected_emb_bytes = c.vocab_size * dim + c.vocab_size * groups * if scale_bf16 { 2 } else { 4 };
        assert_eq!(facts.qat_overlay.unwrap().embedding_bytes, Some(expected_emb_bytes));

        let file = File::open(&out_path).unwrap();
        // SAFETY: temporary file is read-only for the duration of this test.
        let map = Arc::new(unsafe { Mmap::map(&file).unwrap() });
        let parsed = SafeTensors::deserialize(&map).unwrap();
        let (_, header) = SafeTensors::read_metadata(&map).unwrap();
        let out_meta = header.metadata().as_ref().unwrap();
        let names = parsed.names();
        let order = packed_order(
            &c,
            PackedFormat::MixedW4,
            |_| false,
            |m| names.iter().any(|n| n.strip_suffix(".__qweight") == Some(m)),
            true,
            true,
        );
        assert_eq!(names.len(), order.len());
        let digest = packed_digest(order.iter().map(|n| (n.as_str(), parsed.tensor(n).unwrap().data())));
        assert_eq!(digest, out_meta["tensors_sha256"]);

        let mapped_emb = map_packed_embedding(&parsed, &map, &c, PackedFormat::MixedW4).unwrap();
        let mapped_proj =
            map_packed_weight(&parsed, &map, "img_projector.weight", &[dim, c.patch_dim()], false).unwrap();
        let mapped_norm = map_packed_weight(&parsed, &map, "norm.weight", &[dim], false).unwrap();
        let mapped_out = map_packed_weight(&parsed, &map, "output.weight", &[c.vocab_size, dim], true).unwrap();
        let mapped_golden = map_packed_weight(
            &parsed,
            &map,
            "freqs_cis_golden",
            &[c.n_heads, c.head_dim / 4, 2],
            false,
        )
        .unwrap();
        let mapped_sinks = map_packed_weight(&parsed, &map, "layers.0.attention.sinks", &[c.n_heads], false).unwrap();
        let mut reloaded = Model {
            config: c.clone(),
            map: Store::Mapped(map.clone()),
            embedding: mapped_emb,
            projector: mapped_proj,
            norm: mapped_norm,
            output: mapped_out,
            golden: mapped_golden,
            temporal: temporal_factors(&c),
            layers: vec![Layer {
                qkv: Weight {
                    range: 0..0,
                    quantized: Some(Arc::new(
                        map_mixed_w4_matrix(&parsed, &map, "layers.0.attention.wqkv", (qdim + 2 * kdim, dim)).unwrap(),
                    )),
                    bf16: false,
                },
                wo: Weight {
                    range: 0..0,
                    quantized: Some(Arc::new(
                        map_mixed_w4_matrix(&parsed, &map, "layers.0.attention.wo", (dim, qdim)).unwrap(),
                    )),
                    bf16: false,
                },
                w13: Weight {
                    range: 0..0,
                    quantized: Some(Arc::new(
                        map_mixed_w4_matrix(&parsed, &map, "layers.0.feed_forward.w13", (2 * c.ffn_dim, dim)).unwrap(),
                    )),
                    bf16: false,
                },
                w2: Weight {
                    range: 0..0,
                    quantized: Some(Arc::new(
                        map_mixed_w4_matrix(&parsed, &map, "layers.0.feed_forward.w2", (dim, c.ffn_dim)).unwrap(),
                    )),
                    bf16: false,
                },
                sinks: mapped_sinks,
            }],
            packed: OnceLock::new(),
            screened: Default::default(),
            profile: Profile::new(Weights::Int4, crate::quant::Kv::Q4Rot),
            quantize_ms: 0.0,
            qat_overlay: Some(super::super::QatOverlayFacts {
                kv_q8_layers: 1,
                body_bytes: 0,
                has_w8: false,
                embedding_bytes: Some(expected_emb_bytes),
            }),
            overlay_sha256: None,
            source: super::super::WeightsSource::Packed { path: out_path },
            weights_sha256: WEIGHTS_SHA256.to_owned(),
            unverified_weights: false,
        };

        let mut scratch = [0.0_f32; 768];
        let mut h = Vec::new();
        reloaded.embed(&[5, 19], None, Simd::Auto, &mut h).unwrap();
        for (row_idx, &tok) in [5_u32, 19].iter().enumerate() {
            let row = reloaded.embed_row(tok, &mut scratch);
            let mut expected = vec![0.0_f32; dim];
            for g in 0..groups {
                let s = if scale_bf16 {
                    f32::from_bits((scales_bf16_u16[tok as usize * groups + g] as u32) << 16)
                } else {
                    scales_f32[tok as usize * groups + g]
                };
                for j in 0..64 {
                    expected[g * 64 + j] = q_bytes[tok as usize * dim + g * 64 + j] as f32 * s;
                }
            }
            assert_eq!(row, &expected[..]);
            assert_eq!(&h[row_idx * dim..(row_idx + 1) * dim], &expected[..]);
        }
        // round_weights_to_bf16 preserves Int8G64 embedding bytes untouched.
        reloaded.round_weights_to_bf16();
        let row5 = reloaded.embed_row(5, &mut scratch);
        assert_eq!(row5, &h[..dim]);
    }
}

/// `MixedW4` (`BF16` `output.weight` + `I8 G=64` `tok_embeddings`) loads
/// both with and without `output.__screen_codes` / `output.__screen_scales`,
/// passes `verify = true` (`tensors_sha256`), rejects partial screen pairs
/// and non-`MixedW4` omissions, and lazily rebuilds a bit-for-bit identical
/// `ScreenedHead`.
#[test]
fn mixed_w4_optional_screen_cache_loads_verifies_and_rebuilds_bitwise_identical() {
    let mut c: ModelConfig = serde_json::from_str(include_str!("../../../tests/fixtures/model-config.json")).unwrap();
    c.vocab_size = 64;
    c.n_layers = 1;
    c.n_heads = 2;
    c.n_kv_heads = 1;
    c.ffn_dim = 128;
    let dim = c.dim;
    let groups = dim / 64;
    let qdim = c.query_dim();
    let kdim = c.kv_dim();
    let fill = |len: usize, seed: usize| -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 7919 + seed) % 2003) as f32 - 1001.0) / 977.0)
            .collect()
    };
    let q_raw: Vec<u8> = (0..c.vocab_size * dim)
        .map(|i| (((i % 251) as i32 - 125) as i8) as u8)
        .collect();
    let scales_bf16_u16: Vec<u16> = (0..c.vocab_size * groups)
        .map(|i| 0.0025 * ((i % 17) as f32 + 1.0))
        .map(|v| (super::super::load::round_bf16_bits(v.to_bits()) >> 16) as u16)
        .collect();
    let sbf16_bytes: Vec<u8> = bytemuck::cast_slice(&scales_bf16_u16).to_vec();

    let mut stored = Vec::<u8>::new();
    let push_bytes = |buf: &mut Vec<u8>, data: &[u8]| -> Range<usize> {
        while !buf.len().is_multiple_of(4) {
            buf.push(0);
        }
        let start = buf.len();
        buf.extend_from_slice(data);
        start..buf.len()
    };
    let q_range = push_bytes(&mut stored, &q_raw);
    let scale_range = push_bytes(&mut stored, &sbf16_bytes);
    let store_f32 = |buf: &mut Vec<u8>, data: &[f32]| -> Weight {
        Weight {
            range: push_bytes(buf, bytemuck::cast_slice(data)),
            quantized: None,
            bf16: false,
        }
    };
    let proj_w = store_f32(&mut stored, &fill(dim * c.patch_dim(), 3));
    let norm_w = store_f32(&mut stored, &fill(dim, 4));
    let out_w = store_f32(&mut stored, &fill(c.vocab_size * dim, 2));
    let golden_w = store_f32(&mut stored, &fill(c.n_heads * (c.head_dim / 4) * 2, 5));
    let sinks_w = store_f32(&mut stored, &fill(c.n_heads, 6));
    while !stored.len().is_multiple_of(4) {
        stored.push(0);
    }
    let words: Vec<u32> = bytemuck::cast_slice(&stored).to_vec();
    let q4 = |o: usize, i: usize, seed: usize| Weight {
        range: 0..0,
        quantized: Some(Arc::new(
            QuantLinear::quantize_w4g32_asym(&fill(o * i, seed), o, i).unwrap(),
        )),
        bf16: false,
    };
    let model = Model {
        config: c.clone(),
        map: Store::Owned(words),
        embedding: crate::model::EmbeddingWeight::Int8G64 {
            q_range,
            scale_range,
            scale_bf16: true,
        },
        projector: proj_w,
        norm: norm_w,
        output: out_w,
        golden: golden_w,
        temporal: temporal_factors(&c),
        layers: vec![Layer {
            qkv: q4(qdim + 2 * kdim, dim, 10),
            wo: q4(dim, qdim, 11),
            w13: q4(2 * c.ffn_dim, dim, 12),
            w2: q4(dim, c.ffn_dim, 13),
            sinks: sinks_w,
        }],
        packed: OnceLock::new(),
        screened: Default::default(),
        profile: Profile::new(Weights::Int4, crate::quant::Kv::Q4Rot),
        quantize_ms: 0.0,
        qat_overlay: Some(super::super::QatOverlayFacts {
            kv_q8_layers: 1,
            body_bytes: 0,
            has_w8: false,
            embedding_bytes: None,
        }),
        overlay_sha256: None,
        source: super::super::WeightsSource::Checkpoint {
            dir: "unused".into(),
            overlay: None,
            rtn: false,
        },
        weights_sha256: WEIGHTS_SHA256.to_owned(),
        unverified_weights: false,
    };
    model.prepare_screened_head().unwrap();

    let dir = tempfile::tempdir().unwrap();
    let cached_path = dir.path().join("cached-w4.safetensors");
    model.write_packed(&cached_path).unwrap();

    let cached_file = File::open(&cached_path).unwrap();
    // SAFETY: temporary file is read-only for the duration of this test.
    let cached_map = Arc::new(unsafe { Mmap::map(&cached_file).unwrap() });
    let cached_model = Model::load_packed_from_map(cached_map.clone(), &cached_path, true, true, false).unwrap();
    assert!(cached_model.output_bf16());
    let cached_screen = cached_model.screened.get().expect("pre-cached screen must be loaded");

    // Strip `output.__screen_codes`, `output.__screen_scales`,
    // `screen_weight_abs_max`, and `screen_kappa`, and recompute `tensors_sha256`.
    let parsed = SafeTensors::deserialize(&cached_map).unwrap();
    let (_, header) = SafeTensors::read_metadata(&cached_map).unwrap();
    let cached_meta = header.metadata().as_ref().unwrap();
    let names = parsed.names();
    let slim_order = packed_order(
        &c,
        PackedFormat::MixedW4,
        |_| false,
        |m| names.iter().any(|n| n.strip_suffix(".__qweight") == Some(m)),
        true,
        false,
    );
    let mut slim_meta = cached_meta.clone();
    slim_meta.remove("screen_weight_abs_max");
    slim_meta.remove("screen_kappa");
    slim_meta.insert(
        "tensors_sha256".to_owned(),
        packed_digest(
            slim_order
                .iter()
                .map(|n| (n.as_str(), parsed.tensor(n).unwrap().data())),
        ),
    );
    let slim_views: Vec<_> = slim_order
        .iter()
        .map(|n| {
            let t = parsed.tensor(n).unwrap();
            (
                n.clone(),
                safetensors::tensor::TensorView::new(t.dtype(), t.shape().to_vec(), t.data()).unwrap(),
            )
        })
        .collect();
    let slim_path = dir.path().join("slim-w4.safetensors");
    safetensors::serialize_to_file(slim_views, Some(slim_meta), &slim_path).unwrap();

    let slim_file = File::open(&slim_path).unwrap();
    // SAFETY: temporary file is read-only for the duration of this test.
    let slim_map = Arc::new(unsafe { Mmap::map(&slim_file).unwrap() });
    let slim_model = Model::load_packed_from_map(slim_map, &slim_path, true, true, false).unwrap();
    assert!(slim_model.output_bf16());
    assert!(slim_model.screened.get().is_none());
    assert_eq!(slim_model.screened_head_bytes(), 0);
    slim_model.prepare_screened_head().unwrap();
    let rebuilt_screen = slim_model.screened.get().expect("lazy screened head must be built");
    let (cached_codes, cached_scales, cached_max, cached_kappa) = cached_screen.raw_parts();
    let (rebuilt_codes, rebuilt_scales, rebuilt_max, rebuilt_kappa) = rebuilt_screen.raw_parts();
    assert_eq!(rebuilt_codes, cached_codes);
    assert_eq!(rebuilt_scales, cached_scales);
    assert_eq!(rebuilt_max.to_bits(), cached_max.to_bits());
    assert_eq!(rebuilt_kappa.to_bits(), cached_kappa.to_bits());

    // Partial screen tensor pairs (only codes or only scales) must be rejected.
    for only_tensor in ["output.__screen_codes", "output.__screen_scales"] {
        let mut partial_order = slim_order.clone();
        partial_order.push(only_tensor.to_owned());
        let mut partial_meta = cached_meta.clone();
        partial_meta.insert(
            "tensors_sha256".to_owned(),
            packed_digest(
                partial_order
                    .iter()
                    .map(|n| (n.as_str(), parsed.tensor(n).unwrap().data())),
            ),
        );
        let partial_views: Vec<_> = partial_order
            .iter()
            .map(|n| {
                let t = parsed.tensor(n).unwrap();
                (
                    n.clone(),
                    safetensors::tensor::TensorView::new(t.dtype(), t.shape().to_vec(), t.data()).unwrap(),
                )
            })
            .collect();
        let bytes = safetensors::serialize(partial_views, Some(partial_meta)).unwrap();
        let mut map = memmap2::MmapMut::map_anon(bytes.len()).unwrap();
        map.copy_from_slice(&bytes);
        let map = Arc::new(map.make_read_only().unwrap());
        let err = Model::load_packed_from_map(map, &slim_path, true, true, false)
            .err()
            .expect("partial screen pair must be rejected");
        assert!(
            err.to_string().contains("incomplete output screen"),
            "unexpected error for {only_tensor}: {err}"
        );
    }

    // Non-MixedW4 formats must still reject omitted screen tensors.
    let non_w4_bytes = safetensors::serialize(
        [
            (
                "tok_embeddings.weight",
                safetensors::tensor::TensorView::new(
                    Dtype::F32,
                    vec![c.vocab_size, dim],
                    bytemuck::cast_slice(&fill(c.vocab_size * dim, 7)),
                )
                .unwrap(),
            ),
            (
                "img_projector.weight",
                safetensors::tensor::TensorView::new(
                    Dtype::F32,
                    vec![dim, c.patch_dim()],
                    bytemuck::cast_slice(&fill(dim * c.patch_dim(), 8)),
                )
                .unwrap(),
            ),
            (
                "norm.weight",
                safetensors::tensor::TensorView::new(Dtype::F32, vec![dim], bytemuck::cast_slice(&fill(dim, 9)))
                    .unwrap(),
            ),
            (
                "output.weight",
                safetensors::tensor::TensorView::new(
                    Dtype::F32,
                    vec![c.vocab_size, dim],
                    bytemuck::cast_slice(&fill(c.vocab_size * dim, 10)),
                )
                .unwrap(),
            ),
            (
                "freqs_cis_golden",
                safetensors::tensor::TensorView::new(
                    Dtype::F32,
                    vec![c.n_heads, c.head_dim / 4, 2],
                    bytemuck::cast_slice(&fill(c.n_heads * (c.head_dim / 4) * 2, 11)),
                )
                .unwrap(),
            ),
            (
                "layers.0.attention.sinks",
                safetensors::tensor::TensorView::new(
                    Dtype::F32,
                    vec![c.n_heads],
                    bytemuck::cast_slice(&fill(c.n_heads, 12)),
                )
                .unwrap(),
            ),
            (
                "layers.0.attention.wqkv.weight",
                safetensors::tensor::TensorView::new(
                    Dtype::F32,
                    vec![qdim + 2 * kdim, dim],
                    bytemuck::cast_slice(&fill((qdim + 2 * kdim) * dim, 13)),
                )
                .unwrap(),
            ),
            (
                "layers.0.attention.wo.weight",
                safetensors::tensor::TensorView::new(
                    Dtype::F32,
                    vec![dim, qdim],
                    bytemuck::cast_slice(&fill(dim * qdim, 14)),
                )
                .unwrap(),
            ),
            (
                "layers.0.feed_forward.w13.weight",
                safetensors::tensor::TensorView::new(
                    Dtype::F32,
                    vec![2 * c.ffn_dim, dim],
                    bytemuck::cast_slice(&fill(2 * c.ffn_dim * dim, 15)),
                )
                .unwrap(),
            ),
            (
                "layers.0.feed_forward.w2.weight",
                safetensors::tensor::TensorView::new(
                    Dtype::F32,
                    vec![dim, c.ffn_dim],
                    bytemuck::cast_slice(&fill(dim * c.ffn_dim, 16)),
                )
                .unwrap(),
            ),
        ],
        Some(HashMap::from([
            ("format".to_owned(), PACKED_FORMAT_FP32.to_owned()),
            ("profile".to_owned(), "reference".to_owned()),
            ("weight_bits".to_owned(), "32".to_owned()),
            ("source_sha256".to_owned(), WEIGHTS_SHA256.to_owned()),
            ("model_revision".to_owned(), crate::config::MODEL_REVISION.to_owned()),
            ("config".to_owned(), serde_json::to_string(&c).unwrap()),
        ])),
    )
    .unwrap();
    let mut non_w4_map = memmap2::MmapMut::map_anon(non_w4_bytes.len()).unwrap();
    non_w4_map.copy_from_slice(&non_w4_bytes);
    let non_w4_map = Arc::new(non_w4_map.make_read_only().unwrap());
    let non_w4_err = Model::load_packed_from_map(non_w4_map, &slim_path, false, true, false)
        .err()
        .expect("Fp32 without screen tensors must be rejected");
    assert!(
        non_w4_err.to_string().contains("output.__screen_codes"),
        "unexpected non-MixedW4 error: {non_w4_err}"
    );
}

#[test]
fn packed_loader_rejects_nonfinite_bf16_and_f32_weights_and_overflowing_i8g64_scales() {
    let mut c: ModelConfig = serde_json::from_str(include_str!("../../../tests/fixtures/model-config.json")).unwrap();
    c.vocab_size = 4;
    c.dim = 64;
    let dim = c.dim;
    let groups = dim / 64;

    let make_map = |entries: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)>| {
        let views = entries
            .iter()
            .map(|(n, dt, sh, d)| (*n, safetensors::tensor::TensorView::new(*dt, sh.clone(), d).unwrap()));
        let bytes = safetensors::serialize(views, None).unwrap();
        let mut map = memmap2::MmapMut::map_anon(bytes.len()).unwrap();
        map.copy_from_slice(&bytes);
        Arc::new(map.make_read_only().unwrap())
    };

    // 1. Non-finite BF16 `output.weight` (NaN, +Inf, -Inf) is rejected naming `output.weight`.
    for bad_bf16 in [0x7FC0_u16, 0x7F80, 0xFF80] {
        let mut words = vec![0x3F80_u16; c.vocab_size * dim];
        words[c.vocab_size * dim - 1] = bad_bf16;
        let map = make_map(vec![(
            "output.weight",
            Dtype::BF16,
            vec![c.vocab_size, dim],
            bytemuck::cast_slice(&words).to_vec(),
        )]);
        let st = SafeTensors::deserialize(&map).unwrap();
        let err = map_packed_weight(&st, &map, "output.weight", &[c.vocab_size, dim], true)
            .err()
            .expect("non-finite BF16 output.weight must fail")
            .to_string();
        assert!(err.contains("output.weight"), "error must name tensor: {err}");
    }

    // 2. Non-finite F32 `output.weight` (NaN, +Inf, -Inf) is rejected naming `output.weight`.
    for bad_f32 in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut vals = vec![1.0_f32; c.vocab_size * dim];
        vals[3] = bad_f32;
        let map = make_map(vec![(
            "output.weight",
            Dtype::F32,
            vec![c.vocab_size, dim],
            bytemuck::cast_slice(&vals).to_vec(),
        )]);
        let st = SafeTensors::deserialize(&map).unwrap();
        let err = map_packed_weight(&st, &map, "output.weight", &[c.vocab_size, dim], true)
            .err()
            .expect("non-finite F32 output.weight must fail")
            .to_string();
        assert!(err.contains("output.weight"), "error must name tensor: {err}");
    }

    // 3. Int8G64 `tok_embeddings` allows `-128_i8` (`0x80`) with safe scales,
    //    but rejects finite scales whose `128.0 * scale.abs()` overflows `f32`.
    let mut q_raw = vec![0_u8; c.vocab_size * dim];
    q_raw[0] = 0x80; // -128_i8
    q_raw[1] = 0x7F; // +127_i8

    for bad_scale_bf16 in [0x7F7F_u16, 0xFF7F, 0x7C00] {
        let mut scales = vec![0x3F80_u16; c.vocab_size * groups];
        scales[0] = bad_scale_bf16;
        let map = make_map(vec![
            (
                "tok_embeddings.qweight",
                Dtype::I8,
                vec![c.vocab_size, dim],
                q_raw.clone(),
            ),
            (
                "tok_embeddings.scales",
                Dtype::BF16,
                vec![c.vocab_size, groups],
                bytemuck::cast_slice(&scales).to_vec(),
            ),
        ]);
        let st = SafeTensors::deserialize(&map).unwrap();
        assert!(
            map_packed_embedding(&st, &map, &c, PackedFormat::MixedW4).is_err(),
            "overflowing BF16 scale {bad_scale_bf16:#06x} must be rejected"
        );
    }

    for bad_scale_f32 in [f32::MAX, -f32::MAX, 2.0e37_f32] {
        let mut scales = vec![1.0_f32; c.vocab_size * groups];
        scales[0] = bad_scale_f32;
        let map = make_map(vec![
            (
                "tok_embeddings.qweight",
                Dtype::I8,
                vec![c.vocab_size, dim],
                q_raw.clone(),
            ),
            (
                "tok_embeddings.scales",
                Dtype::F32,
                vec![c.vocab_size, groups],
                bytemuck::cast_slice(&scales).to_vec(),
            ),
        ]);
        let st = SafeTensors::deserialize(&map).unwrap();
        assert!(
            map_packed_embedding(&st, &map, &c, PackedFormat::MixedW4).is_err(),
            "overflowing F32 scale {bad_scale_f32:e} must be rejected"
        );
    }

    // `-128_i8` with `scale = 2^120` (BF16 `0x7B80`) is accepted and dequantizes finitely to `-2^127`.
    let safe_scales = vec![0x7B80_u16; c.vocab_size * groups];
    let ok_map = make_map(vec![
        ("tok_embeddings.qweight", Dtype::I8, vec![c.vocab_size, dim], q_raw),
        (
            "tok_embeddings.scales",
            Dtype::BF16,
            vec![c.vocab_size, groups],
            bytemuck::cast_slice(&safe_scales).to_vec(),
        ),
    ]);
    let ok_st = SafeTensors::deserialize(&ok_map).unwrap();
    let emb = map_packed_embedding(&ok_st, &ok_map, &c, PackedFormat::MixedW4).unwrap();
    assert!(matches!(emb, super::super::EmbeddingWeight::Int8G64 { .. }));
}
