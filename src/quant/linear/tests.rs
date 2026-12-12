//! Unit tests of the quantized layer: codes and scales, error bounds, and
//! finite checks.
use super::*;

#[test]
fn codes_ties_zero_and_signed_endpoints() {
    let mut weights = vec![0.; 128];
    weights[..8].copy_from_slice(&[254., -254., 1., 3., 5., -1., -3., -5.]);
    let q = QuantLinear::quantize(&weights, 1, 128, 64).unwrap();
    assert_eq!(q.scales(), &[2., 0.]);
    assert_eq!(&q.codes()[..8], &[127, -127, 0, 2, 2, 0, -2, -2]);
    let mut restored = vec![0.; 128];
    q.dequantize_row(0, &mut restored);
    assert_eq!(&restored[..8], &[254., -254., 0., 4., 4., 0., -4., -4.]);
    assert!(restored[8..].iter().all(|&x| x == 0.));
}

#[test]
fn odd_rows_partial_groups_and_error_bound() {
    for k in [1usize, 31, 65, 127, 129, 257] {
        for g in [64, 128] {
            let weights: Vec<_> = (0..3 * k).map(|i| ((i * 137 % 127) as f32 - 63.) / 19.).collect();
            let q = QuantLinear::quantize(&weights, 3, k, g).unwrap();
            assert_eq!(q.payload_bytes(), 3 * k + 12 * k.div_ceil(g));
            for row in 0..3 {
                let mut restored = vec![0.; k];
                q.dequantize_row(row, &mut restored);
                for (column, &w) in restored.iter().enumerate() {
                    let scale = q.scales()[row * k.div_ceil(g) + column / g] as f64;
                    let original = weights[row * k + column] as f64;
                    assert!((w as f64 - original).abs() <= scale / 2. + 2. * f32::EPSILON as f64 * original.abs());
                }
            }
        }
    }
}

#[test]
fn i16_panels_require_whole_groups_and_output_panels() {
    for (bits, group, out, inputs, fits) in [
        (8, 64, 32, 64, true),
        (16, 64, 32, 64, false),
        (8, 32, 32, 64, false),
        (8, 64, 31, 64, false),
        (8, 64, 32, 65, false),
    ] {
        let q = QuantLinear::quantize_bits(&vec![0.0; out * inputs], out, inputs, group, bits).unwrap();
        assert_eq!(q.fits_i16_panels(), fits, "{bits}-bit {out}x{inputs} g{group}");
        assert_eq!(fits_i16_panels(bits, group, out, inputs), fits);
    }
}

#[test]
fn real_reduction_widths_batches_and_f64_bound() {
    for k in [768usize, 1024, 2304] {
        for g in [64, 128] {
            let weights: Vec<_> = (0..7 * k).map(|i| ((i * 67 % 199) as f32 - 99.) / 31.).collect();
            let q = QuantLinear::quantize(&weights, 7, k, g).unwrap();
            for rows in [1, 2, 4, 8] {
                let x: Vec<_> = (0..rows * k).map(|i| ((i * 101 % 257) as f32 - 128.) / 37.).collect();
                let mut y = vec![0.; rows * 7];
                q.linear_f32(&x, rows, &mut y).unwrap();
                for channel in 0..7 {
                    let mut restored = vec![0.; k];
                    q.dequantize_row(channel, &mut restored);
                    for row in 0..rows {
                        let products: Vec<_> = x[row * k..(row + 1) * k]
                            .iter()
                            .zip(&restored)
                            .map(|(&a, &b)| a as f64 * b as f64)
                            .collect();
                        let sum: f64 = products.iter().sum();
                        let absolute_sum: f64 = products.iter().map(|x| x.abs()).sum();
                        let ku = k as f64 * f32::EPSILON as f64 / 2.;
                        assert!((y[row * 7 + channel] as f64 - sum).abs() <= ku / (1. - ku) * absolute_sum);
                    }
                }
            }
        }
    }
}

#[test]
fn finite_checks_subnormals_and_overflow() {
    let tiny = f32::from_bits(1);
    let q = QuantLinear::quantize(&[tiny, -tiny], 1, 2, 64).unwrap();
    let mut restored = [0.; 2];
    q.dequantize_row(0, &mut restored);
    assert_eq!(restored, [tiny, -tiny]);
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(QuantLinear::quantize(&[value], 1, 1, 64).is_err());
    }
    assert!(QuantLinear::quantize(&[], usize::MAX, 2, 64).is_err());
    assert!(QuantLinear::quantize(&[], 0, 0, 64).is_err());
    assert!(QuantLinear::quantize(&[1.], 1, 1, 16).is_err());
    let q = QuantLinear::quantize(&[2., 2.], 1, 2, 64).unwrap();
    assert!(q.linear_f32(&[f32::NAN, 1.], 1, &mut [0.]).is_err());
    assert!(q.linear_f32(&[f32::MAX, f32::MAX], 1, &mut [0.]).is_err());
    assert!(q.linear_f32(&[], usize::MAX, &mut []).is_err());
}

#[test]
fn exception_columns_are_validated_counted_and_restored_exactly() {
    // Two rows of 70 inputs; columns 3 and 66 are exceptions (codes zero there).
    let (n, k) = (2, 70);
    let mut codes: Vec<i8> = (0..n * k).map(|i| (i % 11) as i8 - 5).collect();
    for row in 0..n {
        codes[row * k + 3] = 0;
        codes[row * k + 66] = 0;
    }
    let scales = vec![0.5; n * 2];
    let make = || QuantLinear::from_parts(n, k, 64, codes.clone(), scales.clone()).unwrap();
    let values = vec![1.0e3, -2.5, 7.0, 1.0e-3];
    for (columns, values, error) in [
        (vec![], vec![], "empty"),
        (vec![66, 3], values.clone(), "sorted"),
        (vec![3, 3], values.clone(), "sorted"),
        (vec![-1, 3], values.clone(), "outside"),
        (vec![3, 70], values.clone(), "outside"),
        (vec![3, 66], vec![1.0; 3], "shape"),
        (vec![3, 66], vec![1.0, f32::NAN, 1.0, 1.0], "nonfinite"),
        (vec![3, 5], values.clone(), "nonzero code"),
    ] {
        let message = make().with_exceptions(columns, values).unwrap_err().to_string();
        assert!(message.contains(error), "{message}");
    }
    let plain = make().payload_bytes();
    let q = make().with_exceptions(vec![3, 66], values.clone()).unwrap();
    assert_eq!(q.exception_columns(), &[3, 66]);
    assert_eq!(q.exception_bytes(), 4 * (2 + n * 2));
    assert_eq!(q.payload_bytes(), plain + q.exception_bytes());
    assert!(q.with_exceptions(vec![4], vec![1.0; n]).is_err(), "set twice");
    let q = make().with_exceptions(vec![3, 66], values.clone()).unwrap();
    let mut restored = vec![0.0; k];
    for row in 0..n {
        q.dequantize_row(row, &mut restored);
        for column in 0..k {
            let expected = match column {
                3 => values[2 * row],
                66 => values[2 * row + 1],
                _ => codes[row * k + column] as f32 * 0.5,
            };
            assert_eq!(restored[column].to_bits(), expected.to_bits());
        }
    }
    // The scalar reference sums the reconstructed weights in place.
    let x: Vec<f32> = (0..k).map(|i| (i as f32 - 30.0) / 17.0).collect();
    let mut y = [0.0; 2];
    q.linear_f32(&x, 1, &mut y).unwrap();
    for (row, &value) in y.iter().enumerate() {
        q.dequantize_row(row, &mut restored);
        let expected = x.iter().zip(&restored).fold(0.0f32, |sum, (a, &w)| a.mul_add(w, sum));
        assert_eq!(value.to_bits(), expected.to_bits());
    }
}

#[test]
fn w4g32_asym_backends_match_reference_for_single_and_batch_decode() {
    let (out_dim, in_dim) = (32usize, 128usize);
    let weights: Vec<f32> = (0..out_dim * in_dim)
        .map(|i| (((i * 73 + 19) % 251) as f32 - 125.0) / 97.0)
        .collect();
    let q = QuantLinear::quantize_w4g32_asym(&weights, out_dim, in_dim).unwrap();
    assert_eq!(q.bits(), 4);
    assert_eq!(q.group_size(), 32);
    assert_eq!(q.payload_bytes(), out_dim * (in_dim / 2 + (in_dim / 32) * 4));
    assert!(q.fits_i16_panels());

    // VNNI / INT16 prefill panel projection matches FP32 reference closely.
    #[cfg(target_arch = "x86_64")]
    {
        let m = 16usize;
        let x_pre: Vec<f32> = (0..m * in_dim)
            .map(|i| (((i * 29 + 11) % 197) as f32 - 98.0) / 47.0)
            .collect();
        let mut expected_pre = vec![0.0f32; m * out_dim];
        q.linear_f32(&x_pre, m, &mut expected_pre).unwrap();
        let mut got_pre = vec![0.0f32; m * out_dim];
        let mut scratch_pre = Scratch::default();
        let kernel = crate::kernels::prefill_plan(
            Some(4),
            false,
            crate::kernels::Simd::Auto,
            &crate::config::Tuning::default(),
        )
        .projection;
        q.prefill(
            &x_pre,
            m,
            None,
            crate::kernels::panel_gemm::Epilogue::Store(&mut got_pre),
            &mut scratch_pre,
            kernel,
        );
        for (a, b) in got_pre.iter().zip(&expected_pre) {
            assert!((a - b).abs() < 2e-2, "W4G32 prefill mismatch: {a} vs {b}");
        }
    }

    // Reconstructed weights match `weight(idx)` bit-for-bit on every SIMD backend.
    let mut dense = vec![0.0f32; out_dim * in_dim];
    for backend in [
        crate::kernels::Simd::Scalar,
        crate::kernels::Simd::Avx2,
        crate::kernels::Simd::Neon,
        crate::kernels::Simd::Auto,
    ]
    .into_iter()
    .filter(|s| s.validate().is_ok())
    {
        let mut restored = vec![0.0f32; in_dim];
        for row in 0..out_dim {
            q.dequantize_row_with_simd(row, &mut restored, backend);
            for (col, &w) in restored.iter().enumerate() {
                assert_eq!(
                    w.to_bits(),
                    q.weight(row * in_dim + col).to_bits(),
                    "dequantize_row_with_simd({backend:?}) row={row} col={col}"
                );
            }
            dense[row * in_dim..(row + 1) * in_dim].copy_from_slice(&restored);
        }
    }

    // Check 1..=8 rows bitwise across Auto (AVX-512F), Avx2, Neon, Scalar,
    // Portable, and `kernels::linear_with_simd` on the dequantized matrix.
    let mut scratch = Scratch::default();
    for rows in 1usize..=8 {
        let x: Vec<f32> = (0..rows * in_dim)
            .map(|i| (((i * 41 + 7) % 199) as f32 - 99.0) / 53.0)
            .collect();
        let mut portable = vec![0.0f32; rows * out_dim];
        for r in 0..rows {
            let xr = &x[r * in_dim..(r + 1) * in_dim];
            for c in 0..out_dim {
                portable[r * out_dim + c] =
                    unsafe { crate::simd::dot::<crate::simd::Portable>(xr, &dense[c * in_dim..(c + 1) * in_dim]) };
            }
        }
        let mut y_auto = vec![0.0f32; rows * out_dim];
        q.linear(&x, rows, &mut y_auto, &mut scratch, crate::kernels::Simd::Auto)
            .unwrap();
        let mut y_auto_1 = vec![0.0f32; rows * out_dim];
        for r in 0..rows {
            q.linear(
                &x[r * in_dim..(r + 1) * in_dim],
                1,
                &mut y_auto_1[r * out_dim..(r + 1) * out_dim],
                &mut scratch,
                crate::kernels::Simd::Auto,
            )
            .unwrap();
        }
        let mut gated = vec![0.; rows * out_dim / 2];
        assert!(
            q.linear_glu(&x, rows, &mut gated, &mut scratch, crate::kernels::Simd::Auto)
                .unwrap()
        );
        for (&actual, pair) in gated.iter().zip(y_auto_1.chunks_exact(2)) {
            assert_eq!(
                actual.to_bits(),
                crate::kernels::squared_relu_glu(pair[0], pair[1]).to_bits()
            );
        }
        // Multi-row decode is bitwise identical to single-row decode.
        for (a, b) in y_auto.iter().zip(&y_auto_1) {
            assert_eq!(a.to_bits(), b.to_bits(), "rows={rows} multi vs single mismatch");
        }
        for simd in [
            crate::kernels::Simd::Scalar,
            crate::kernels::Simd::Avx2,
            crate::kernels::Simd::Neon,
            crate::kernels::Simd::Auto,
        ]
        .into_iter()
        .filter(|s| s.validate().is_ok())
        {
            let mut y = vec![0.0f32; rows * out_dim];
            q.linear(&x, rows, &mut y, &mut scratch, simd).unwrap();
            let mut fp32_ref = vec![0.0f32; rows * out_dim];
            crate::kernels::linear_with_simd(&x, rows, in_dim, &dense, out_dim, &mut fp32_ref, simd);
            for (idx, (&a, &b)) in y.iter().zip(&fp32_ref).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "simd={simd:?} rows={rows} idx={idx}: {a} vs fp32_ref {b}"
                );
            }
            if simd.resolved() != crate::kernels::Simd::Scalar {
                for (idx, (&a, &p)) in y.iter().zip(&portable).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        p.to_bits(),
                        "simd={simd:?} rows={rows} idx={idx}: {a} vs Portable {p}"
                    );
                }
            }
        }
        // Fused GLU path works and matches reference bitwise.
        let mut g_auto = vec![0.0f32; rows * (out_dim / 2)];
        assert!(
            q.linear_glu(&x, rows, &mut g_auto, &mut scratch, crate::kernels::Simd::Auto)
                .unwrap()
        );
        for r in 0..rows {
            for i in 0..out_dim / 2 {
                let want =
                    crate::kernels::squared_relu_glu(y_auto[r * out_dim + 2 * i], y_auto[r * out_dim + 2 * i + 1]);
                assert_eq!(g_auto[r * (out_dim / 2) + i].to_bits(), want.to_bits());
            }
        }
    }
}

#[test]
fn wide_16row_decode_matches_single_row_for_u4g32_and_i8() {
    let (out_dim, in_dim) = (32, 768);
    let w: Vec<f32> = (0..out_dim * in_dim)
        .map(|i| (((i * 4099 % 1999) as f32) - 999.0) / 1400.0)
        .collect();
    let q4 = QuantLinear::quantize_w4g32_asym(&w, out_dim, in_dim).unwrap();
    let q8 = QuantLinear::quantize_bits(&w, out_dim, in_dim, 64, 8).unwrap();
    let mut scratch = Scratch::default();
    for (label, q) in [("u4g32", &q4), ("i8g64", &q8)] {
        for backend in [
            crate::kernels::Simd::Scalar,
            crate::kernels::Simd::Avx2,
            crate::kernels::Simd::Neon,
            crate::kernels::Simd::Auto,
        ]
        .into_iter()
        .filter(|s| s.validate().is_ok())
        {
            for rows in [9, 10, 12, 15, 16, 20, 32] {
                let x: Vec<f32> = (0..rows * in_dim)
                    .map(|i| (((i * 257 % 997) as f32) - 498.0) / 512.0)
                    .collect();
                let mut single = vec![0.0f32; rows * out_dim];
                for r in 0..rows {
                    q.linear(
                        &x[r * in_dim..(r + 1) * in_dim],
                        1,
                        &mut single[r * out_dim..(r + 1) * out_dim],
                        &mut scratch,
                        backend,
                    )
                    .unwrap();
                }
                let mut wide = vec![0.0f32; rows * out_dim];
                q.linear(&x, rows, &mut wide, &mut scratch, backend).unwrap();
                for (idx, (&a, &b)) in wide.iter().zip(&single).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{label} {backend:?} rows={rows} idx={idx}: wide={a} vs single={b}"
                    );
                }
                let mut g_wide = vec![0.0f32; rows * (out_dim / 2)];
                assert!(q.linear_glu(&x, rows, &mut g_wide, &mut scratch, backend).unwrap());
                for r in 0..rows {
                    for i in 0..out_dim / 2 {
                        let want =
                            crate::kernels::squared_relu_glu(wide[r * out_dim + 2 * i], wide[r * out_dim + 2 * i + 1]);
                        assert_eq!(g_wide[r * (out_dim / 2) + i].to_bits(), want.to_bits());
                    }
                }
            }
        }
    }
}

#[test]
fn u4g32_scalar_preserves_negative_zero_and_mapped_loader_rejects_bad_sz() {
    let w = vec![-1.0f32; 32];
    let q = super::QuantLinear::quantize_w4g32_asym(&w, 1, 32).unwrap();
    let x = vec![0.0f32; 32];
    let mut deq = vec![0.0f32; 32];
    q.dequantize_row_with_simd(0, &mut deq, crate::kernels::Simd::Scalar);
    let mut want = [0.0f32; 1];
    crate::kernels::linear_with_simd(&x, 1, 32, &deq, 1, &mut want, crate::kernels::Simd::Scalar);
    let mut got = [0.0f32; 1];
    q.linear(
        &x,
        1,
        &mut got,
        &mut super::Scratch::default(),
        crate::kernels::Simd::Scalar,
    )
    .unwrap();
    assert_eq!(got[0].to_bits(), want[0].to_bits(), "expected -0.0 bit parity");
    assert!(got[0].is_sign_negative());

    // Mapped constructor must reject non-finite or negative BF16 scale/zero words.
    for bad_word in [
        0x7FC0_u32,         // NaN scale
        0xFF80_u32,         // -inf / negative scale (0xFF80 -> -inf)
        0xBF80_u32,         // -1.0 negative scale
        (0x7FC0_u32) << 16, // NaN zero
        (0x7F80_u32) << 16, // +inf zero
    ] {
        let mut raw = vec![0u8; 16 + 4];
        raw[16..20].copy_from_slice(&bad_word.to_le_bytes());
        let mut anon = memmap2::MmapMut::map_anon(raw.len()).unwrap();
        anon.copy_from_slice(&raw);
        let map = std::sync::Arc::new(anon.make_read_only().unwrap());
        assert!(
            super::QuantLinear::from_mapped_u4g32(1, 32, &map, 0..16, 16..20).is_err(),
            "bad sz word {bad_word:#010x} must be rejected at load"
        );
    }
}

/// A finite scale or zero can still dequantize to infinity (`15 * scale + zero`);
/// both W4G32 constructors reject such words at load instead of leaving the
/// INT16 panel pack to panic on the first prefill.
#[test]
fn u4g32_loaders_reject_scale_zero_words_that_overflow() {
    let word = |scale_bf16: u16, zero_bf16: u16| u32::from(scale_bf16) | u32::from(zero_bf16) << 16;
    let load = |sz_word: u32| {
        let owned = super::QuantLinear::from_u4g32_asym_parts(1, 32, vec![0u8; 16], vec![sz_word]);
        let mut raw = vec![0u8; 16 + 4];
        raw[16..20].copy_from_slice(&sz_word.to_le_bytes());
        let mut anon = memmap2::MmapMut::map_anon(raw.len()).unwrap();
        anon.copy_from_slice(&raw);
        let map = std::sync::Arc::new(anon.make_read_only().unwrap());
        let mapped = super::QuantLinear::from_mapped_u4g32(1, 32, &map, 0..16, 16..20);
        assert_eq!(
            owned.is_ok(),
            mapped.is_ok(),
            "{sz_word:#010x}: the two loaders disagree"
        );
        owned.map(|_| ()).map_err(|e| e.to_string())
    };
    // BF16 0x7D80 is 2^124, 0x7F00 is 2^127 and 0x7F7F the largest finite value.
    for (label, bad) in [
        ("15 * scale overflows", word(0x7F7F, 0)),
        ("15 * scale + zero overflows", word(0x7D80, 0x7F00)),
    ] {
        let error = load(bad).expect_err(label);
        assert!(error.contains("overflow"), "{label}: {error}");
    }
    // Large but representable weights still load.
    for (label, good) in [
        ("zero offset", word(0x7D80, 0)),
        ("negative offset", word(0x7D80, 0xFF00)),
        ("zero scale at the largest offset", word(0, 0x7F7F)),
    ] {
        load(good).unwrap_or_else(|e| panic!("{label}: {e}"));
    }
}
