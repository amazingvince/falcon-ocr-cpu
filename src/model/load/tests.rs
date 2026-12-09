//! Unit tests for checkpoint, W8/W4 overlay, and unverified-finiteness loaders.
use super::*;

#[test]
fn rounds_like_bf16_conversion() {
    for x in [1.0f32, -2.5, 1.0e-3, 3.375, 65504.0, -1.0e-30, 0.0, -0.0, 7.1234e5] {
        let expected = half::bf16::from_f32(x).to_f32();
        assert_eq!(f32::from_bits(round_bf16_bits(x.to_bits())), expected, "{x}");
    }
    // Ties go to even: 1 + 2^-8 lies halfway between 1 and 1 + 2^-7.
    let tie = f32::from_bits(0x3F80_8000);
    assert_eq!(f32::from_bits(round_bf16_bits(tie.to_bits())), 1.0);
    assert!(f32::from_bits(round_bf16_bits(f32::NAN.to_bits())).is_nan());
}

/// A verified W4 load needs the overlay's `source_sha256`, and it must be
/// the pinned checkpoint's: an overlay that omits the key is refused
/// rather than waved through.
#[test]
fn w4_overlay_source_digest_is_required_and_must_match() {
    check_w4_overlay_source(Some(WEIGHTS_SHA256)).unwrap();
    let missing = check_w4_overlay_source(None).unwrap_err().to_string();
    assert!(missing.contains("lacks source_sha256"), "{missing}");
    assert!(missing.contains("--allow-unverified-weights"), "{missing}");
    let other = check_w4_overlay_source(Some("00")).unwrap_err().to_string();
    assert!(other.contains("source_sha256 mismatch"), "{other}");
}

#[test]
fn overlay_tensor_sets_are_checked_by_name() {
    let matrices = body_matrix_names(2);
    assert_eq!(matrices.len(), 8);
    assert_eq!(matrices[7], "layers.1.feed_forward.w2.weight");
    let full: Vec<String> = matrices
        .iter()
        .flat_map(|m| [format!("{m}.__w8_codes"), format!("{m}.__w8_scales")])
        .collect();
    let check = |names: &[String], partial: bool, exceptions: bool| {
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        check_overlay_tensors(&names, &matrices, partial, exceptions).map_err(|e| e.to_string())
    };
    assert!(check(&full, false, false).is_ok() && check(&full, false, true).is_ok());
    // Only a partial overlay may omit matrices, and only whole ones.
    assert!(
        check(&full[2..], false, false)
            .unwrap_err()
            .contains("not marked partial")
    );
    assert!(check(&full[2..], true, false).is_ok() && check(&[], true, false).is_ok());
    assert!(check(&full[1..], true, false).unwrap_err().contains("only one of"));
    for extra in [
        "layers.2.attention.wo.weight.__w8_codes",
        "output.weight",
        "layers.0.x.__w8_scales",
    ] {
        let names = [full.clone(), vec![extra.to_owned()]].concat();
        assert!(
            check(&names, false, true).unwrap_err().contains("unexpected tensor"),
            "{extra}"
        );
    }
    // Exception columns: format v2 only, with their values, beside codes.
    let w2 = &matrices[3];
    let exceptions = [format!("{w2}.__w8_exc_cols"), format!("{w2}.__w8_exc_vals")];
    let names = [full.clone(), exceptions.to_vec()].concat();
    assert!(check(&names, false, true).is_ok());
    assert!(check(&names, false, false).unwrap_err().contains(W8_FORMAT_EXCEPTIONS));
    assert!(
        check(&names[..names.len() - 1], false, true)
            .unwrap_err()
            .contains("need their values")
    );
    let orphan = [full[8..].to_vec(), exceptions.to_vec()].concat();
    assert!(check(&orphan, true, true).unwrap_err().contains("need their values"));
}

#[test]
fn overlay_exceptions_read_columns_and_values() {
    use safetensors::tensor::TensorView;
    let columns: Vec<u8> = [3i32, 9].iter().flat_map(|c| c.to_le_bytes()).collect();
    let values: Vec<u8> = [1.5f32, -2.0, 0.25, 8.0, 3.0, -0.5]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let bytes = safetensors::serialize(
        [
            (
                "m.__w8_exc_cols",
                TensorView::new(Dtype::I32, vec![2], &columns).unwrap(),
            ),
            (
                "m.__w8_exc_vals",
                TensorView::new(Dtype::F32, vec![3, 2], &values).unwrap(),
            ),
            (
                "f.__w8_exc_cols",
                TensorView::new(Dtype::F32, vec![2], &columns).unwrap(),
            ),
            (
                "f.__w8_exc_vals",
                TensorView::new(Dtype::F32, vec![3, 2], &values).unwrap(),
            ),
        ],
        None,
    )
    .unwrap();
    let tensors = SafeTensors::deserialize(&bytes).unwrap();
    let (columns, values) = overlay_exceptions(&tensors, "m", 3).unwrap().unwrap();
    assert_eq!(columns, [3, 9]);
    assert_eq!(values, [1.5, -2.0, 0.25, 8.0, 3.0, -0.5]);
    assert!(overlay_exceptions(&tensors, "absent", 3).unwrap().is_none());
    assert!(overlay_exceptions(&tensors, "m", 2).is_err(), "values shape");
    assert!(overlay_exceptions(&tensors, "f", 3).is_err(), "columns dtype");
}

/// One matrix imported from small v1 and v2 overlays: v2 carries its
/// exception columns into every weight the products read.
#[test]
fn overlay_matrices_import_codes_scales_and_exception_columns() {
    use safetensors::tensor::TensorView;
    let (output, input) = (4, 128);
    let mut codes: Vec<i8> = (0..output * input).map(|i| (i % 11) as i8 - 5).collect();
    for row in 0..output {
        codes[row * input + 3] = 0;
        codes[row * input + 70] = 0;
    }
    let f32_bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let values: Vec<f32> = (0..output * 2).map(|i| 100.0 + i as f32).collect();
    let overlay = |codes: &[i8], exceptions: bool| {
        let mut tensors = vec![
            (
                "m.__w8_codes",
                Dtype::I8,
                vec![output, input],
                codes.iter().map(|&c| c as u8).collect(),
            ),
            ("m.__w8_scales", Dtype::F32, vec![output, 2], f32_bytes(&[0.25; 8])),
        ];
        if exceptions {
            let columns = [3i32, 70].iter().flat_map(|c| c.to_le_bytes()).collect();
            tensors.push(("m.__w8_exc_cols", Dtype::I32, vec![2], columns));
            tensors.push(("m.__w8_exc_vals", Dtype::F32, vec![output, 2], f32_bytes(&values)));
        }
        let views = tensors
            .iter()
            .map(|(name, dtype, shape, data)| (*name, TensorView::new(*dtype, shape.clone(), data).unwrap()));
        safetensors::serialize(views, None).unwrap()
    };
    let import = |bytes: &[u8], name: &str, shape: (usize, usize), partial: bool| {
        overlay_matrix(&SafeTensors::deserialize(bytes).unwrap(), name, shape, 64, partial)
    };
    let (v1, v2) = (overlay(&codes, false), overlay(&codes, true));
    let plain = import(&v1, "m", (output, input), false).unwrap().unwrap();
    assert!(plain.exception_columns().is_empty());
    let exact = import(&v2, "m", (output, input), false).unwrap().unwrap();
    assert_eq!(exact.exception_columns(), &[3, 70]);
    let mut row = vec![0.0; input];
    for r in 0..output {
        exact.dequantize_row(r, &mut row);
        assert_eq!((row[3], row[70]), (values[2 * r], values[2 * r + 1]));
        assert_eq!(row[4], codes[r * input + 4] as f32 * 0.25);
        plain.dequantize_row(r, &mut row);
        assert_eq!((row[3], row[70]), (0.0, 0.0));
    }
    // Partial overlays may leave a matrix out; shapes and exceptions are checked.
    assert!(import(&v1, "absent", (output, input), true).unwrap().is_none());
    assert!(import(&v1, "absent", (output, input), false).is_err());
    assert!(import(&v1, "m", (output, 2 * input), false).is_err());
    codes[70] = 1;
    let error = import(&overlay(&codes, true), "m", (output, input), false).unwrap_err();
    assert!(format!("{error:#}").contains("exception columns of m"), "{error:#}");
}

#[test]
fn mixed_v2_overlay_loads_w8g64_and_w4g32_matrices() {
    use safetensors::tensor::TensorView;
    let (out_dim, in_dim) = (32, 64);
    let w8_codes: Vec<u8> = (0..out_dim * in_dim).map(|i| ((i % 15) as i8 - 7) as u8).collect();
    let w8_scales: Vec<u8> = vec![0.125f32; out_dim]
        .into_iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let w4_qweight: Vec<u8> = vec![0xA3u8; out_dim * (in_dim / 2)];
    let bf16_bytes = |v: f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
    let w4_scales: Vec<u8> = (0..out_dim * (in_dim / 32)).flat_map(|_| bf16_bytes(0.25)).collect();
    let w4_zeros: Vec<u8> = (0..out_dim * (in_dim / 32)).flat_map(|_| bf16_bytes(-1.0)).collect();
    let bytes = safetensors::serialize(
        [
            (
                "layers.5.attention.wqkv.w8_codes",
                TensorView::new(Dtype::I8, vec![out_dim, in_dim], &w8_codes).unwrap(),
            ),
            (
                "layers.5.attention.wqkv.w8_scales",
                TensorView::new(Dtype::F32, vec![out_dim, 1], &w8_scales).unwrap(),
            ),
            (
                "layers.0.attention.wqkv.qweight",
                TensorView::new(Dtype::U8, vec![out_dim, in_dim / 2], &w4_qweight).unwrap(),
            ),
            (
                "layers.0.attention.wqkv.scales",
                TensorView::new(Dtype::BF16, vec![out_dim, in_dim / 32], &w4_scales).unwrap(),
            ),
            (
                "layers.0.attention.wqkv.zeros",
                TensorView::new(Dtype::BF16, vec![out_dim, in_dim / 32], &w4_zeros).unwrap(),
            ),
        ],
        None,
    )
    .unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let q8 = overlay_w4g32_matrix(&st, "layers.5.attention.wqkv.weight", (out_dim, in_dim)).unwrap();
    assert_eq!(q8.bits(), 8);
    assert!(q8.fits_i16_panels());
    let q4 = overlay_w4g32_matrix(&st, "layers.0.attention.wqkv.weight", (out_dim, in_dim)).unwrap();
    assert_eq!(q4.bits(), 4);
    assert!(q4.fits_i16_panels());
    let mut row = vec![0.0f32; in_dim];
    q4.dequantize_row(0, &mut row);
    assert_eq!(row[0], 3.0 * 0.25 - 1.0);
    assert_eq!(row[16], 10.0 * 0.25 - 1.0);
}

#[test]
fn glob_matches_names() {
    let name = "layers.3.feed_forward.w2.weight";
    assert!(glob_match(name, name));
    assert!(glob_match("layers.3.*", name));
    assert!(glob_match("*.w2.weight", name));
    assert!(glob_match("layers.*.feed_forward.*", name));
    assert!(!glob_match("layers.30.*", name));
    assert!(!glob_match("*.w13.weight", name));
    assert!(!glob_match("layers.3", name));
}

#[test]
fn load_unverified_rejects_nonfinite_f32_and_bf16_weights() {
    use safetensors::tensor::TensorView;
    let config_json = include_str!("../../../tests/fixtures/model-config.json");
    let check_checkpoint = |entries: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)>| -> String {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), config_json).unwrap();
        let views = entries
            .iter()
            .map(|(n, dt, sh, d)| (*n, TensorView::new(*dt, sh.clone(), d).unwrap()));
        safetensors::serialize_to_file(views, None, &dir.path().join("model.safetensors")).unwrap();
        Model::load_unverified(dir.path())
            .err()
            .expect("incomplete or non-finite checkpoint must fail")
            .to_string()
    };

    // 1. All-F32 path: NaN, +Inf, and -Inf in `output.weight` are rejected naming `output.weight`.
    for bad_f32 in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut vals = vec![1.0_f32; 4 * 64];
        vals[7] = bad_f32;
        let err = check_checkpoint(vec![(
            "output.weight",
            Dtype::F32,
            vec![4, 64],
            bytemuck::cast_slice(&vals).to_vec(),
        )]);
        assert!(
            err.contains("output.weight") && err.contains("non-finite"),
            "all-F32 non-finite must name tensor: {err}"
        );
    }

    // 2. Mixed F32 + BF16 path (`!all_f32`): non-finite F32 tensor is rejected naming `output.weight`.
    for bad_f32 in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut vals = vec![1.0_f32; 4 * 64];
        vals[2] = bad_f32;
        let norm_bf16 = vec![0x3F80_u16; 64];
        let err = check_checkpoint(vec![
            (
                "norm.weight",
                Dtype::BF16,
                vec![64],
                bytemuck::cast_slice(&norm_bf16).to_vec(),
            ),
            (
                "output.weight",
                Dtype::F32,
                vec![4, 64],
                bytemuck::cast_slice(&vals).to_vec(),
            ),
        ]);
        assert!(
            err.contains("output.weight") && err.contains("non-finite"),
            "mixed F32 non-finite must name tensor: {err}"
        );
    }

    // 3. BF16 path: NaN (`0x7FC0`), +Inf (`0x7F80`), and -Inf (`0xFF80`) are rejected naming `output.weight`.
    for bad_bf16 in [0x7FC0_u16, 0x7F80, 0xFF80] {
        let mut words = vec![0x3F80_u16; 4 * 64];
        words[4 * 64 - 1] = bad_bf16;
        let err = check_checkpoint(vec![(
            "output.weight",
            Dtype::BF16,
            vec![4, 64],
            bytemuck::cast_slice(&words).to_vec(),
        )]);
        assert!(
            err.contains("output.weight") && err.contains("non-finite"),
            "BF16 non-finite must name tensor: {err}"
        );
    }

    // 4. Finite BF16 passes finiteness validation and reaches tensor-presence checking.
    let ok_words = vec![0x3F80_u16; 4 * 64];
    let finite_err = check_checkpoint(vec![(
        "output.weight",
        Dtype::BF16,
        vec![4, 64],
        bytemuck::cast_slice(&ok_words).to_vec(),
    )]);
    assert!(
        finite_err.contains("missing tensor tok_embeddings.weight"),
        "finite BF16 must pass finiteness check: {finite_err}"
    );
}
