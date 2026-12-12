//! Unit tests for the exact INT8 vocabulary screen, multi-row kernels, and margin bounds.
use super::kernels::*;
use super::*;
use crate::kernels::{Simd, dot_kernel};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn full_argmax(x: &[f32], head: &[f32], dim: usize, dot: Dot) -> u32 {
    let mut best = 0;
    let mut best_value = dot(x, &head[..dim]);
    for row in 1..head.len() / dim {
        let value = dot(x, &head[row * dim..(row + 1) * dim]);
        if value > best_value {
            best = row;
            best_value = value;
        }
    }
    best as u32
}

fn backends() -> Vec<Simd> {
    let mut result = vec![Simd::Scalar];
    #[cfg(target_arch = "aarch64")]
    result.push(Simd::Neon);
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            result.push(Simd::Avx2);
            if std::is_x86_feature_detected!("avx512f") {
                result.push(Simd::Auto);
            }
        }
    }
    result
}

#[test]
fn unique_certified_candidate_needs_no_reference_dot() {
    let head = ScreenedHead::build(&[0.0; 128], 2, 64).unwrap();
    let mut scratch = HeadScratch::default();
    scratch.reserve(&head);
    scratch.upper.copy_from_slice(&[0.5, 2.0]);
    scratch.lower_max[0] = 1.0;
    let outcome = head.finish(
        &[0.0; 64],
        HeadWeights::F32(&[0.0; 128]),
        None,
        |_, _| panic!("unnecessary reference dot"),
        &mut scratch,
        false,
    );
    assert_eq!(
        outcome,
        Screened::Token {
            token: 1,
            verified: 0,
            margin: None,
        }
    );
}

#[test]
fn screened_argmax_equals_full_argmax_including_ties() {
    let (vocab, dim) = (3000, 768);
    let mut rng = Lcg(11);
    let mut head: Vec<f32> = (0..vocab * dim).map(|_| rng.next() * 0.05).collect();
    // Planted exact duplicates: identical rows produce identical logits, so
    // the first index must win whichever copy the screen ranks higher.
    for (dst, src) in [(2000, 17), (2500, 17), (40, 1999)] {
        let row: Vec<f32> = head[src * dim..(src + 1) * dim].to_vec();
        head[dst * dim..(dst + 1) * dim].copy_from_slice(&row);
    }
    let screened = ScreenedHead::build(&head, vocab, dim).unwrap();
    let mut scratch = HeadScratch::default();
    for simd in backends() {
        let dot = dot_kernel(simd.resolved());
        for trial in 0..60 {
            let mut x: Vec<f32> = (0..dim).map(|_| rng.next() * 3.0).collect();
            if trial % 3 == 0 {
                // Aim at a duplicated row so ties decide the result.
                let target = if trial % 2 == 0 { 17 } else { 1999 };
                for (xi, w) in x.iter_mut().zip(&head[target * dim..(target + 1) * dim]) {
                    *xi = w * 40.0;
                }
            }
            let expected = full_argmax(&x, &head, dim, dot);
            match screened.select_isa(
                &x,
                HeadWeights::F32(&head),
                VectorIsa::for_simd(simd),
                dot,
                &mut scratch,
                false,
            ) {
                Screened::Token {
                    token,
                    verified,
                    margin,
                } => {
                    assert_eq!(token, expected, "{simd:?} trial {trial}");
                    assert!(verified <= CANDIDATE_LIMIT);
                    assert!(margin.is_none());
                }
                Screened::Fallback { .. } => panic!("unexpected fallback for {simd:?} trial {trial}"),
            }
        }
    }
}

#[test]
fn select_rows_equals_select_per_row() {
    let (vocab, dim) = (2100, 768);
    let mut rng = Lcg(29);
    let mut head: Vec<f32> = (0..vocab * dim).map(|_| rng.next() * 0.05).collect();
    for (dst, src) in [(1500, 3), (900, 1200)] {
        let row: Vec<f32> = head[src * dim..(src + 1) * dim].to_vec();
        head[dst * dim..(dst + 1) * dim].copy_from_slice(&row);
    }
    let screened = ScreenedHead::build(&head, vocab, dim).unwrap();
    for simd in backends() {
        let dot = dot_kernel(simd.resolved());
        for rows in 1..=MAX_ROWS {
            let mut xs: Vec<f32> = (0..rows * dim).map(|_| rng.next() * 3.0).collect();
            // Aim one input at a duplicated row (a tie), make one nonfinite.
            for (xi, w) in xs[..dim].iter_mut().zip(&head[3 * dim..4 * dim]) {
                *xi = w * 40.0;
            }
            if rows > 2 {
                xs[2 * dim + 5] = f32::NAN;
            }
            let mut scratch: Vec<HeadScratch> = (0..MAX_ROWS).map(|_| HeadScratch::default()).collect();
            let mut joint = [Screened::Fallback { verified: 0 }; MAX_ROWS];
            let isa = VectorIsa::for_simd(simd);
            screened.select_rows_isa(
                &xs,
                rows,
                0,
                HeadWeights::F32(&head),
                isa,
                dot,
                &mut scratch,
                &mut joint,
            );
            let mut single_scratch = HeadScratch::default();
            for r in 0..rows {
                let single = screened.select_isa(
                    &xs[r * dim..(r + 1) * dim],
                    HeadWeights::F32(&head),
                    isa,
                    dot,
                    &mut single_scratch,
                    false,
                );
                assert_eq!(joint[r], single, "{simd:?} rows {rows} row {r}");
            }
        }
    }
}

#[test]
fn bound_covers_adversarial_rounding_direction() {
    // x_i = sign(w_i - w_hat_i) makes every quantization error add up.
    let (vocab, dim) = (64, 768);
    let mut rng = Lcg(5);
    let head: Vec<f32> = (0..vocab * dim).map(|_| rng.next()).collect();
    let screened = ScreenedHead::build(&head, vocab, dim).unwrap();
    for row in 0..vocab {
        let codes = &screened.codes[row * dim..(row + 1) * dim];
        let scales = &screened.scales[row * screened.groups..(row + 1) * screened.groups];
        let x: Vec<f32> = (0..dim)
            .map(|i| {
                let w_hat = f32::from(codes[i]) * scales[i / GROUP];
                if head[row * dim + i] >= w_hat { 1.0 } else { -1.0 }
            })
            .collect();
        let exact: f64 = x
            .iter()
            .zip(&head[row * dim..(row + 1) * dim])
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum();
        let norms: Vec<f32> = x.chunks(GROUP).map(|g| g.iter().map(|v| v.abs()).sum()).collect();
        {
            // SAFETY: `Portable` needs no target features and slice lengths match `ScreenedHead::build`.
            let ([q], [s]) = unsafe { screen_row_multi::<crate::simd::Portable, 1>(&[&x], codes, scales, &[&norms]) };
            let bound = f64::from(screened.kappa) * f64::from(s);
            assert!((exact - f64::from(q)).abs() <= bound, "row {row}");
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("avx512f")
        {
            let mut upper = [0.0_f32; 1];
            let mut lower = [0.0_f32; 1];
            score_i8_candidates_dispatch(
                Some(VectorIsa::Avx512),
                &x,
                &norms,
                codes,
                scales,
                screened.kappa,
                &[0],
                &mut upper,
                &mut lower,
            );
            assert!(
                f64::from(lower[0]) <= exact && exact <= f64::from(upper[0]),
                "avx512 row {row}: lower={} exact={exact} upper={}",
                lower[0],
                upper[0]
            );
        }
    }
}

/// The public entry points screen only on a vector backend. On the
/// scalar backend (and on a host with none) every row is a `Fallback`,
/// so the caller evaluates the full FP32 head, which is the faster exact
/// path there; the tests above reach the portable kernel through
/// `select_isa` and `select_rows_isa`.
#[test]
fn scalar_backend_falls_back_to_the_full_head() {
    let (vocab, dim) = (2048, 128);
    let mut rng = Lcg(41);
    let head: Vec<f32> = (0..vocab * dim).map(|_| rng.next() * 0.05).collect();
    let screened = ScreenedHead::build(&head, vocab, dim).unwrap();
    let xs: Vec<f32> = (0..3 * dim).map(|_| rng.next() * 3.0).collect();
    for simd in backends() {
        let dot = dot_kernel(simd.resolved());
        let vector = VectorIsa::for_simd(simd).is_some();
        assert_eq!(vector, simd != Simd::Scalar, "{simd:?}");
        let mut scratch: Vec<HeadScratch> = (0..3).map(|_| HeadScratch::default()).collect();
        let single = screened.select(&xs[..dim], HeadWeights::F32(&head), simd, dot, &mut scratch[0], false);
        let single_probed = screened.select(&xs[..dim], HeadWeights::F32(&head), simd, dot, &mut scratch[0], true);
        let mut joint = [Screened::Token {
            token: 0,
            verified: 0,
            margin: None,
        }; 3];
        screened.select_rows(&xs, 3, 0, HeadWeights::F32(&head), simd, dot, &mut scratch, &mut joint);
        let mut joint_probed = [Screened::Token {
            token: 0,
            verified: 0,
            margin: None,
        }; 3];
        screened.select_rows(
            &xs,
            3,
            0b111,
            HeadWeights::F32(&head),
            simd,
            dot,
            &mut scratch,
            &mut joint_probed,
        );
        for (row, outcome) in std::iter::once(single).chain(joint).enumerate() {
            match outcome {
                Screened::Token { token, .. } => {
                    assert!(vector, "{simd:?} screened row {row}");
                    let x = &xs[row.saturating_sub(1) * dim..][..dim];
                    assert_eq!(token, full_argmax(x, &head, dim, dot), "{simd:?} row {row}");
                }
                Screened::Fallback { verified } => {
                    assert!(!vector, "{simd:?} fell back on row {row}");
                    assert_eq!(verified, 0);
                }
            }
        }
        for (row, outcome) in std::iter::once(single_probed).chain(joint_probed).enumerate() {
            match outcome {
                Screened::Token { token, margin, .. } => {
                    assert!(vector, "{simd:?} probed row {row}");
                    assert!(margin.is_some(), "{simd:?} probed row {row}");
                    let x = &xs[row.saturating_sub(1) * dim..][..dim];
                    assert_eq!(token, full_argmax(x, &head, dim, dot), "{simd:?} probed row {row}");
                }
                Screened::Fallback { verified } => {
                    assert!(!vector, "{simd:?} probed fell back on row {row}");
                    assert_eq!(verified, 0);
                }
            }
        }
    }
}

#[test]
fn nonfinite_or_degenerate_inputs_fall_back() {
    let (vocab, dim) = (2048, 64);
    let mut rng = Lcg(3);
    let head: Vec<f32> = (0..vocab * dim).map(|_| rng.next()).collect();
    let screened = ScreenedHead::build(&head, vocab, dim).unwrap();
    let mut scratch = HeadScratch::default();
    let dot = dot_kernel(Simd::Scalar);
    let mut x = vec![0.5_f32; dim];
    x[7] = f32::NAN;
    assert!(matches!(
        screened.select_isa(&x, HeadWeights::F32(&head), None, dot, &mut scratch, false),
        Screened::Fallback { .. }
    ));
    // All-zero input ties every row; the candidate limit forces fallback.
    let zero = vec![0.0_f32; dim];
    assert!(matches!(
        screened.select_isa(&zero, HeadWeights::F32(&head), None, dot, &mut scratch, false),
        Screened::Fallback { .. }
    ));
    let huge = vec![f32::MAX / 4.0; dim];
    assert!(matches!(
        screened.select_isa(&huge, HeadWeights::F32(&head), None, dot, &mut scratch, false),
        Screened::Fallback { .. }
    ));
}

#[test]
fn subnormal_row_scale_rounds_up_preserving_argmax() {
    let dim = 128;
    let mut head = vec![0.0_f32; 2 * dim];
    head[64] = 1.0;
    head[dim] = f32::from_bits(190);
    let screened = ScreenedHead::build(&head, 2, dim).unwrap();
    let mut x = vec![0.0_f32; dim];
    x[0] = 1.0e20;
    x[64] = 2.2e-23;
    let mut scratch = HeadScratch::default();
    for simd in backends() {
        let dot = dot_kernel(simd.resolved());
        let expected = full_argmax(&x, &head, dim, dot);
        assert_eq!(expected, 1);
        match screened.select_isa(
            &x,
            HeadWeights::F32(&head),
            VectorIsa::for_simd(simd),
            dot,
            &mut scratch,
            false,
        ) {
            Screened::Token { token, .. } => assert_eq!(token, 1, "{simd:?}"),
            Screened::Fallback { .. } => panic!("unexpected fallback for {simd:?}"),
        }
    }
}

#[test]
fn rejects_nonfinite_weights() {
    let mut head = vec![0.25_f32; 4 * 64];
    head[70] = f32::INFINITY;
    assert!(ScreenedHead::build(&head, 4, 64).is_err());
    let mut head_bf16 = vec![0x3E80_u16; 4 * 64];
    head_bf16[70] = 0x7F80;
    assert!(ScreenedHead::build_bf16(&head_bf16, 4, 64).is_err());
}

#[test]
fn bf16_screened_argmax_equals_full_bf16_argmax_including_ties() {
    let (vocab, dim) = (3000, 768);
    let mut rng = Lcg(43);
    let mut head_bf16: Vec<u16> = (0..vocab * dim)
        .map(|_| half::bf16::from_f32(rng.next() * 0.05).to_bits())
        .collect();
    for (dst, src) in [(2000, 17), (2500, 17), (40, 1999)] {
        let row = head_bf16[src * dim..(src + 1) * dim].to_vec();
        head_bf16[dst * dim..(dst + 1) * dim].copy_from_slice(&row);
    }
    let head_f32: Vec<f32> = head_bf16.iter().map(|&u| f32::from_bits((u as u32) << 16)).collect();
    let screened_bf16 = ScreenedHead::build_bf16(&head_bf16, vocab, dim).unwrap();
    let screened_f32 = ScreenedHead::build(&head_f32, vocab, dim).unwrap();
    assert_eq!(screened_bf16.raw_parts(), screened_f32.raw_parts());

    let mut scratch = HeadScratch::default();
    scratch.reserve(&screened_bf16);
    assert_eq!(scratch.row_buf.len(), dim);
    let row_buf_ptr = scratch.row_buf.as_ptr();
    let row_buf_cap = scratch.row_buf.capacity();
    for simd in backends() {
        let dot = dot_kernel(simd.resolved());
        let isa = VectorIsa::for_simd(simd);
        for trial in 0..40 {
            let mut x: Vec<f32> = (0..dim).map(|_| rng.next() * 3.0).collect();
            if trial % 3 == 0 {
                let target = if trial % 2 == 0 { 17 } else { 1999 };
                for (xi, &w) in x.iter_mut().zip(&head_f32[target * dim..(target + 1) * dim]) {
                    *xi = w * 40.0;
                }
            }
            let expected = full_argmax(&x, &head_f32, dim, dot);
            match screened_bf16.select_isa(&x, HeadWeights::Bf16(&head_bf16), isa, dot, &mut scratch, false) {
                Screened::Token {
                    token,
                    verified,
                    margin,
                } => {
                    assert_eq!(token, expected, "{simd:?} trial {trial}");
                    assert!(verified <= CANDIDATE_LIMIT);
                    assert!(margin.is_none());
                    assert_eq!(scratch.row_buf.as_ptr(), row_buf_ptr);
                    assert_eq!(scratch.row_buf.capacity(), row_buf_cap);
                }
                Screened::Fallback { .. } => panic!("unexpected fallback for {simd:?} trial {trial}"),
            }
        }
        let mut batch_scratch: Vec<HeadScratch> = (0..3).map(|_| HeadScratch::default()).collect();
        let xs: Vec<f32> = (0..3 * dim).map(|_| rng.next() * 2.0).collect();
        let mut joint = [Screened::Fallback { verified: 0 }; 3];
        screened_bf16.select_rows_isa(
            &xs,
            3,
            0,
            HeadWeights::Bf16(&head_bf16),
            isa,
            dot,
            &mut batch_scratch,
            &mut joint,
        );
        for r in 0..3 {
            let expected = full_argmax(&xs[r * dim..(r + 1) * dim], &head_f32, dim, dot);
            assert_eq!(
                joint[r],
                screened_bf16.select_isa(
                    &xs[r * dim..(r + 1) * dim],
                    HeadWeights::Bf16(&head_bf16),
                    isa,
                    dot,
                    &mut scratch,
                    false,
                )
            );
            if let Screened::Token { token, .. } = joint[r] {
                assert_eq!(token, expected);
            }
        }
    }
}

fn full_top2_margin(x: &[f32], head: &[f32], dim: usize, dot: Dot) -> (u32, f32) {
    let mut best_idx = 0_usize;
    let mut best_val = dot(x, &head[..dim]);
    let mut second_val = f32::NEG_INFINITY;
    for row in 1..head.len() / dim {
        let value = dot(x, &head[row * dim..(row + 1) * dim]);
        if value > best_val {
            second_val = best_val;
            best_idx = row;
            best_val = value;
        } else if value > second_val {
            second_val = value;
        }
    }
    (best_idx as u32, (best_val - second_val).max(0.0))
}

#[test]
fn select_rows_twelve_matches_full_argmax_all_backends() {
    let (vocab, dim) = (2048, 768);
    let mut rng = Lcg(77);
    let head: Vec<f32> = (0..vocab * dim).map(|_| rng.next() * 0.05).collect();
    let screened = ScreenedHead::build(&head, vocab, dim).unwrap();
    let mut xs: Vec<f32> = (0..MAX_ROWS * dim).map(|_| rng.next() * 3.0).collect();
    for (r, target) in [17_usize, 513, 1999].iter().enumerate() {
        for (xi, &w) in xs[r * dim..(r + 1) * dim]
            .iter_mut()
            .zip(&head[target * dim..(target + 1) * dim])
        {
            *xi = w * 40.0;
        }
    }
    for simd in backends() {
        let dot = dot_kernel(simd.resolved());
        let isa = VectorIsa::for_simd(simd);
        let mut scratch: Vec<HeadScratch> = (0..MAX_ROWS).map(|_| HeadScratch::default()).collect();
        let mut out = [Screened::Fallback { verified: 0 }; MAX_ROWS];
        screened.select_rows_isa(
            &xs,
            MAX_ROWS,
            0,
            HeadWeights::F32(&head),
            isa,
            dot,
            &mut scratch,
            &mut out,
        );
        for (r, res) in out.iter().enumerate() {
            let expected = full_argmax(&xs[r * dim..(r + 1) * dim], &head, dim, dot);
            match *res {
                Screened::Token { token, margin, .. } => {
                    assert_eq!(token, expected, "{simd:?} row {r}");
                    assert!(margin.is_none());
                }
                Screened::Fallback { .. } => panic!("unexpected fallback for {simd:?} row {r}"),
            }
        }
    }
}

#[test]
fn select_probed_returns_exact_margin_f32_and_bf16() {
    let (vocab, dim) = (1500, 768);
    let mut rng = Lcg(101);
    let head_bf16: Vec<u16> = (0..vocab * dim)
        .map(|_| half::bf16::from_f32(rng.next() * 0.05).to_bits())
        .collect();
    let head_f32: Vec<f32> = head_bf16.iter().map(|&u| f32::from_bits((u as u32) << 16)).collect();
    let screened_f32 = ScreenedHead::build(&head_f32, vocab, dim).unwrap();
    let screened_bf16 = ScreenedHead::build_bf16(&head_bf16, vocab, dim).unwrap();

    let mut xs: Vec<f32> = (0..MAX_ROWS * dim).map(|_| rng.next() * 2.5).collect();
    // Make row 0 strongly peak at token 19 (unique candidate), row 1 close between two tokens.
    for (xi, &w) in xs[..dim].iter_mut().zip(&head_f32[19 * dim..20 * dim]) {
        *xi = w * 60.0;
    }
    for (xi, (&w1, &w2)) in xs[dim..2 * dim]
        .iter_mut()
        .zip(head_f32[42 * dim..43 * dim].iter().zip(&head_f32[84 * dim..85 * dim]))
    {
        *xi = (w1 + w2 * 0.995) * 30.0;
    }

    let probe_mask: u16 = 0b1010_0101_0011;
    for simd in backends() {
        let dot = dot_kernel(simd.resolved());
        let isa = VectorIsa::for_simd(simd);
        let mut single_scratch = HeadScratch::default();
        for r in 0..4 {
            let x = &xs[r * dim..(r + 1) * dim];
            let (exp_tok, exp_margin) = full_top2_margin(x, &head_f32, dim, dot);
            match screened_f32.select_isa(x, HeadWeights::F32(&head_f32), isa, dot, &mut single_scratch, true) {
                Screened::Token { token, margin, .. } => {
                    assert_eq!(token, exp_tok);
                    let m = margin.expect("probed margin");
                    assert_eq!(m.to_bits(), exp_margin.to_bits(), "F32 {simd:?} row {r}");
                }
                Screened::Fallback { .. } => panic!("unexpected fallback F32 {simd:?} row {r}"),
            }
            match screened_bf16.select_isa(x, HeadWeights::Bf16(&head_bf16), isa, dot, &mut single_scratch, true) {
                Screened::Token { token, margin, .. } => {
                    assert_eq!(token, exp_tok);
                    let m = margin.expect("probed margin");
                    assert_eq!(m.to_bits(), exp_margin.to_bits(), "BF16 {simd:?} row {r}");
                }
                Screened::Fallback { .. } => panic!("unexpected fallback BF16 {simd:?} row {r}"),
            }
        }

        let mut batch_scratch: Vec<HeadScratch> = (0..MAX_ROWS).map(|_| HeadScratch::default()).collect();
        let mut out = [Screened::Fallback { verified: 0 }; MAX_ROWS];
        screened_f32.select_rows_isa(
            &xs,
            MAX_ROWS,
            probe_mask,
            HeadWeights::F32(&head_f32),
            isa,
            dot,
            &mut batch_scratch,
            &mut out,
        );
        for (r, res) in out.iter().enumerate() {
            let x = &xs[r * dim..(r + 1) * dim];
            let (exp_tok, exp_margin) = full_top2_margin(x, &head_f32, dim, dot);
            match *res {
                Screened::Token { token, margin, .. } => {
                    assert_eq!(token, exp_tok);
                    if (probe_mask >> r) & 1 != 0 {
                        assert_eq!(margin.unwrap().to_bits(), exp_margin.to_bits());
                    } else {
                        assert!(margin.is_none());
                    }
                }
                Screened::Fallback { .. } => panic!("unexpected batch fallback {simd:?} row {r}"),
            }
        }
    }
}

#[test]
fn parallel_build_and_build_bf16_are_bitwise_identical_across_thread_pools() {
    // Non-multiple of ROW_BLOCK (256) so both full and partial tail blocks run.
    let (vocab, dim) = (1025, 256);
    let mut rng = Lcg(2026);
    let head_bf16: Vec<u16> = (0..vocab * dim)
        .map(|_| half::bf16::from_f32(rng.next() * 0.25).to_bits())
        .collect();
    let head_f32: Vec<f32> = head_bf16.iter().map(|&u| f32::from_bits((u as u32) << 16)).collect();

    let single_pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let multi_pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();

    let assert_same = |a: &ScreenedHead, b: &ScreenedHead| {
        let (ac, asc, aw, ak) = a.raw_parts();
        let (bc, bsc, bw, bk) = b.raw_parts();
        assert_eq!(ac, bc);
        assert_eq!(asc, bsc);
        assert_eq!(aw.to_bits(), bw.to_bits());
        assert_eq!(ak.to_bits(), bk.to_bits());
        assert_eq!(a.perm, b.perm);
        let ca = a.compact.get().expect("compact initialized");
        let cb = b.compact.get().expect("compact initialized");
        assert_eq!(ca.data, cb.data);
        assert_eq!(ca.meta.len(), cb.meta.len());
        for (ma, mb) in ca.meta.iter().zip(&cb.meta) {
            for k in 0..3 {
                assert_eq!(ma[k].to_bits(), mb[k].to_bits());
            }
        }
        assert_eq!(ca.max_zero_abs.to_bits(), cb.max_zero_abs.to_bits());
    };

    let seq_f32 = single_pool
        .install(|| ScreenedHead::build(&head_f32, vocab, dim))
        .unwrap();
    let par_f32 = multi_pool
        .install(|| ScreenedHead::build(&head_f32, vocab, dim))
        .unwrap();
    let def_f32 = ScreenedHead::build(&head_f32, vocab, dim).unwrap();
    assert_same(&seq_f32, &par_f32);
    assert_same(&seq_f32, &def_f32);

    let seq_bf16 = single_pool
        .install(|| ScreenedHead::build_bf16(&head_bf16, vocab, dim))
        .unwrap();
    let par_bf16 = multi_pool
        .install(|| ScreenedHead::build_bf16(&head_bf16, vocab, dim))
        .unwrap();
    let def_bf16 = ScreenedHead::build_bf16(&head_bf16, vocab, dim).unwrap();
    assert_same(&seq_bf16, &par_bf16);
    assert_same(&seq_bf16, &def_bf16);
    assert_same(&seq_f32, &seq_bf16);

    // Non-finite weights in a later row block are rejected cleanly across pools.
    let mut bad_f32 = head_f32.clone();
    bad_f32[800 * dim + 19] = f32::NAN;
    assert!(
        single_pool
            .install(|| ScreenedHead::build(&bad_f32, vocab, dim))
            .is_err()
    );
    assert!(
        multi_pool
            .install(|| ScreenedHead::build(&bad_f32, vocab, dim))
            .is_err()
    );

    let mut bad_bf16 = head_bf16.clone();
    bad_bf16[900 * dim + 33] = 0xFF80; // -inf
    assert!(
        single_pool
            .install(|| ScreenedHead::build_bf16(&bad_bf16, vocab, dim))
            .is_err()
    );
    assert!(
        multi_pool
            .install(|| ScreenedHead::build_bf16(&bad_bf16, vocab, dim))
            .is_err()
    );
}

#[test]
fn margin_probe_overflow_above_limit_returns_exact_top2_margin() {
    // Construct a head where row 0 is the unique candidate, row 200 has the
    // highest non-candidate upper bound u_star, and >64 rows (2..150) exceed
    // L_{u_star} in upper bound, with row 100 holding the true L_top2.
    let (vocab, dim) = (300usize, 256usize);
    let mut head = vec![0.0_f32; vocab * dim];
    head[0..dim].fill(1.0); // L_0 = 256.0
    for row in 2..150usize {
        let r = &mut head[row * dim..(row + 1) * dim];
        r[0] = 20.0;
        r[1] = -20.0;
        r[2..dim].fill(if row == 100 { 233.5 / 254.0 } else { 231.5 / 254.0 });
    }
    head[200 * dim..201 * dim].fill(232.0 / 256.0);
    head[200 * dim] = 24.0;
    head[200 * dim + 1] = -24.0 + 2.0 * (232.0 / 256.0);

    let screened = ScreenedHead::build(&head, vocab, dim).unwrap();
    let x = vec![1.0_f32; dim];
    let xs: Vec<f32> = (0..MAX_ROWS).flat_map(|_| x.iter().copied()).collect();

    for simd in backends() {
        let dot = dot_kernel(simd.resolved());
        let (exp_tok, exp_margin) = full_top2_margin(&x, &head, dim, dot);
        assert_eq!(exp_tok, 0);

        let mut scratch = HeadScratch::default();
        scratch.reserve(&screened);
        assert!(screened.prepare(&x, &mut scratch));
        let isa = VectorIsa::for_simd(simd);
        let inputs = CompactInputs {
            xs: &[scratch.x_perm.as_slice()],
            group_sums: &[scratch.x_group_sums.as_slice()],
            hi_l2: &[scratch.x_hi_l2],
            lo_l2: &[scratch.x_lo_l2],
            eta: &[scratch.x_eta],
        };
        let compact = screened.compact.get().unwrap();
        let (lower, _) =
            screen_compact_block_dispatch(isa, &inputs, &compact.data, &compact.meta, 0, &mut [&mut scratch.upper]);
        scratch.lower_max[0] = lower[0];
        let u_val = dot(&x, &head[200 * dim..201 * dim]);
        let excess = scratch.upper.iter().skip(1).filter(|&&hi| hi > u_val).count();
        assert!(
            excess > STAGE2_THRESHOLD,
            "expected >{STAGE2_THRESHOLD} stage-1 margin rows, got {excess}"
        );

        match screened.select_isa(&x, HeadWeights::F32(&head), isa, dot, &mut scratch, true) {
            Screened::Token {
                token,
                verified,
                margin,
            } => {
                assert_eq!(token, 0);
                assert!(verified > 0);
                assert_eq!(
                    margin.expect("probed margin").to_bits(),
                    exp_margin.to_bits(),
                    "select_probed overflow margin mismatch for {simd:?}"
                );
            }
            Screened::Fallback { .. } => panic!("unexpected fallback for {simd:?}"),
        }

        let mut batch_scratch: Vec<HeadScratch> = (0..MAX_ROWS).map(|_| HeadScratch::default()).collect();
        let mut out = [Screened::Fallback { verified: 0 }; MAX_ROWS];
        screened.select_rows_isa(
            &xs,
            MAX_ROWS,
            (1u16 << MAX_ROWS) - 1,
            HeadWeights::F32(&head),
            isa,
            dot,
            &mut batch_scratch,
            &mut out,
        );
        for (r, res) in out.iter().enumerate() {
            match *res {
                Screened::Token { token, margin, .. } => {
                    assert_eq!(token, 0);
                    assert_eq!(
                        margin.unwrap().to_bits(),
                        exp_margin.to_bits(),
                        "select_rows_probed row {r} margin mismatch for {simd:?}"
                    );
                }
                Screened::Fallback { .. } => panic!("unexpected batch fallback {simd:?} row {r}"),
            }
        }
    }
}

/// Reconstruct the exact dequantized FP64 weights of one compact row for adversarial tests.
fn unpack_compact_row(head: &ScreenedHead, row: usize) -> Vec<f64> {
    let dim = head.dim;
    let groups = head.groups;
    let stride = compact_row_stride(dim);
    let sz_off = compact_sz_offset(dim);
    let compact = head.compact.get().expect("compact initialized");
    let bytes = &compact.data[row * stride..(row + 1) * stride];
    let hi_scale = compact.meta[row][0];
    let mut out = vec![0.0_f64; dim];
    for j in 0..HI_K {
        out[head.perm[j] as usize] = f64::from(bytes[j] as i8) * f64::from(hi_scale);
    }
    let lo_bytes = &bytes[HI_K..sz_off];
    let sz_bytes = &bytes[sz_off..];
    for g in 0..groups {
        let sz = u32::from_le_bytes(sz_bytes[g * 4..g * 4 + 4].try_into().unwrap());
        let scale = f32::from_bits(sz << 16);
        let zero = f32::from_bits(sz & 0xFFFF_0000);
        let start = HI_K + g * LO_GROUP;
        let len = (start + LO_GROUP).min(dim) - start;
        for half in 0..len / 32 {
            let chunk = &lo_bytes[g * 32 + half * 16..g * 32 + half * 16 + 16];
            let base = start + half * 32;
            for k in 0..16 {
                let q0 = chunk[k] & 0x0f;
                let q1 = chunk[k] >> 4;
                out[head.perm[base + k] as usize] = f64::from(q0) * f64::from(scale) + f64::from(zero);
                out[head.perm[base + k + 16] as usize] = f64::from(q1) * f64::from(scale) + f64::from(zero);
            }
        }
    }
    out
}

#[test]
fn compact_bound_covers_cauchy_schwarz_extremal_and_sign_directions() {
    let (vocab, dim) = (48, 768);
    let mut rng = Lcg(31337);
    let head: Vec<f32> = (0..vocab * dim).map(|_| rng.next() * 0.5).collect();
    let norm: Vec<f32> = (0..dim)
        .map(|i| if i % 23 == 5 { 30.0 } else { rng.next() * 2.0 })
        .collect();
    let screened = ScreenedHead::build_with_norm(&head, vocab, dim, &norm).unwrap();
    let stride = compact_row_stride(dim);
    assert_eq!(stride, 448);
    assert_eq!(screened.payload_bytes(), vocab * 460);

    let mut scratch = HeadScratch::default();
    for simd in backends() {
        let isa = VectorIsa::for_simd(simd);
        for row in 0..vocab {
            let w_hat = unpack_compact_row(&screened, row);
            let w_row = &head[row * dim..(row + 1) * dim];
            for extremal_l2 in [true, false] {
                let x: Vec<f32> = w_row
                    .iter()
                    .zip(&w_hat)
                    .map(|(&w, &wh)| {
                        let d = f64::from(w) - wh;
                        if extremal_l2 {
                            (d * 1000.0) as f32
                        } else if d >= 0.0 {
                            1.0
                        } else {
                            -1.0
                        }
                    })
                    .collect();
                assert!(screened.prepare(&x, &mut scratch));
                let exact: f64 = w_row.iter().zip(&x).map(|(&w, &xi)| f64::from(w) * f64::from(xi)).sum();
                let mut upper = [0.0_f32; 1];
                let inputs = CompactInputs {
                    xs: &[scratch.x_perm.as_slice()],
                    group_sums: &[scratch.x_group_sums.as_slice()],
                    hi_l2: &[scratch.x_hi_l2],
                    lo_l2: &[scratch.x_lo_l2],
                    eta: &[scratch.x_eta],
                };
                let compact = screened.compact.get().unwrap();
                let (lower, _) = screen_compact_block_dispatch(
                    isa,
                    &inputs,
                    &compact.data[row * stride..(row + 1) * stride],
                    &compact.meta[row..row + 1],
                    row,
                    &mut [&mut upper],
                );
                assert!(
                    f64::from(lower[0]) <= exact && exact <= f64::from(upper[0]),
                    "{simd:?} row {row} l2={extremal_l2}: lower={} exact={exact} upper={}",
                    lower[0],
                    upper[0]
                );
            }
        }
    }
}

#[test]
fn norm_permuted_screen_matches_full_argmax_and_margin_across_batch() {
    let (vocab, dim) = (1600, 768);
    let mut rng = Lcg(9001);
    let mut head_bf16: Vec<u16> = (0..vocab * dim)
        .map(|_| half::bf16::from_f32(rng.next() * 0.08).to_bits())
        .collect();
    for (dst, src) in [(1200, 11), (400, 11), (7, 999)] {
        let row = head_bf16[src * dim..(src + 1) * dim].to_vec();
        head_bf16[dst * dim..(dst + 1) * dim].copy_from_slice(&row);
    }
    let head_f32: Vec<f32> = head_bf16.iter().map(|&u| f32::from_bits((u as u32) << 16)).collect();
    let mut norm = vec![1.0_f32; dim];
    for (k, slot) in norm.iter_mut().step_by(24).enumerate() {
        *slot = 20.0 + k as f32 * 0.5;
    }
    let screened_f32 = ScreenedHead::build_with_norm(&head_f32, vocab, dim, &norm).unwrap();
    let screened_bf16 = ScreenedHead::build_bf16_with_norm(&head_bf16, vocab, dim, &norm).unwrap();
    assert_eq!(screened_f32.raw_parts(), screened_bf16.raw_parts());
    assert_eq!(screened_f32.perm, screened_bf16.perm);
    assert_eq!(
        screened_f32.compact.get().unwrap().data,
        screened_bf16.compact.get().unwrap().data
    );

    let mut xs: Vec<f32> = (0..MAX_ROWS * dim).map(|i| rng.next() * norm[i % dim]).collect();
    for (xi, &w) in xs[..dim].iter_mut().zip(&head_f32[11 * dim..12 * dim]) {
        *xi = w * 80.0;
    }
    xs[5 * dim + 17] = f32::NAN;
    let probe_mask = 0b1101_0010_1101_u16;
    for simd in backends() {
        let dot = dot_kernel(simd.resolved());
        let isa = VectorIsa::for_simd(simd);
        let mut batch_scratch: Vec<HeadScratch> = (0..MAX_ROWS).map(|_| HeadScratch::default()).collect();
        let mut single_scratch = HeadScratch::default();
        let mut out = [Screened::Fallback { verified: 0 }; MAX_ROWS];
        screened_bf16.select_rows_isa(
            &xs,
            MAX_ROWS,
            probe_mask,
            HeadWeights::Bf16(&head_bf16),
            isa,
            dot,
            &mut batch_scratch,
            &mut out,
        );
        for (r, &res) in out.iter().enumerate() {
            let x = &xs[r * dim..(r + 1) * dim];
            let probe = (probe_mask >> r) & 1 != 0;
            let single =
                screened_bf16.select_isa(x, HeadWeights::Bf16(&head_bf16), isa, dot, &mut single_scratch, probe);
            assert_eq!(res, single, "{simd:?} row {r} batch/single mismatch");
            if r == 5 {
                assert!(matches!(res, Screened::Fallback { verified: 0 }));
                continue;
            }
            let (exp_tok, exp_margin) = full_top2_margin(x, &head_f32, dim, dot);
            match res {
                Screened::Token { token, margin, .. } => {
                    assert_eq!(token, exp_tok, "{simd:?} row {r}");
                    if probe {
                        assert_eq!(margin.unwrap().to_bits(), exp_margin.to_bits(), "{simd:?} row {r}");
                    } else {
                        assert!(margin.is_none());
                    }
                }
                Screened::Fallback { .. } => panic!("unexpected fallback for {simd:?} row {r}"),
            }
        }
    }
}

#[test]
fn stage2_parallel_refinement_preserves_exact_argmax_ties_and_margin() {
    // Near-equal noisy rows force > STAGE2_PAR_THRESHOLD (512) stage-1 compact survivors
    // while stage-2 legacy I8G64 prunes tightly back down to exact argmax and margin.
    let (vocab, dim) = (700, 128);
    let mut rng = Lcg(4242);
    let mut head = vec![0.0_f32; vocab * dim];
    for row in 0..vocab {
        let dst = &mut head[row * dim..(row + 1) * dim];
        for v in dst.iter_mut() {
            *v = rng.next() * 0.4;
        }
        // Keep column sums across the trailing group clustered around ~0, biased only slightly.
        let mean = dst.iter().sum::<f32>() / dim as f32;
        let target = if row == 17 || row == 519 {
            0.005
        } else if row == 333 {
            0.003
        } else {
            0.0
        };
        for v in dst.iter_mut() {
            *v = *v - mean + target;
        }
    }
    let dup = head[17 * dim..18 * dim].to_vec();
    head[519 * dim..520 * dim].copy_from_slice(&dup);
    let screened = ScreenedHead::build(&head, vocab, dim).unwrap();
    let x = vec![1.0_f32; dim];

    for simd in backends() {
        let dot = dot_kernel(simd.resolved());
        let isa = VectorIsa::for_simd(simd);
        let (exp_tok, exp_margin) = full_top2_margin(&x, &head, dim, dot);
        assert_eq!(exp_tok, 17);
        assert_eq!(exp_margin, 0.0);

        let mut scratch = HeadScratch::default();
        match screened.select_isa(&x, HeadWeights::F32(&head), isa, dot, &mut scratch, true) {
            Screened::Token { token, margin, .. } => {
                assert_eq!(token, 17, "{simd:?}");
                assert_eq!(margin.unwrap().to_bits(), 0.0_f32.to_bits(), "{simd:?}");
                assert!(scratch.norms_ready, "expected stage-2 I8G64 refinement for {simd:?}");
                let top_val = dot(&x, &head[17 * dim..18 * dim]);
                let s1_count = scratch.upper.iter().filter(|&&hi| hi >= top_val).count();
                assert!(
                    s1_count > STAGE2_PAR_THRESHOLD,
                    "expected >{STAGE2_PAR_THRESHOLD} stage-1 rows for {simd:?}, got {s1_count}"
                );
            }
            Screened::Fallback { .. } => panic!("unexpected fallback for {simd:?}"),
        }
    }
}

#[test]
fn mapped_screen_defers_compact_allocation_until_prepared_or_selected() {
    use std::{fs::OpenOptions, io::Write, sync::Arc};

    let (vocab, dim) = (128, 768);
    let mut rng = Lcg(8080);
    let head: Vec<f32> = (0..vocab * dim).map(|_| rng.next() * 0.1).collect();
    let norm: Vec<f32> = (0..dim).map(|i| 1.0 + (i % 19) as f32 * 0.25).collect();
    let built = ScreenedHead::build_with_norm(&head, vocab, dim, &norm).unwrap();
    let (codes, scales, abs_max, kappa) = built.raw_parts();

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("screen.bin");
    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        f.write_all(codes).unwrap();
        let pad = (4 - (codes.len() % 4)) % 4;
        f.write_all(&vec![0_u8; pad]).unwrap();
        f.write_all(scales).unwrap();
    }
    let file = std::fs::File::open(&path).unwrap();
    // SAFETY: temporary file is read-only for the duration of this test.
    let map = Arc::new(unsafe { memmap2::Mmap::map(&file).unwrap() });
    let pad = (4 - (codes.len() % 4)) % 4;
    let codes_range = 0..codes.len();
    let scales_range = (codes.len() + pad)..(codes.len() + pad + scales.len());

    let mapped = ScreenedHead::from_mapped(vocab, dim, &map, codes_range, scales_range, abs_max, kappa, &norm).unwrap();
    // Zero compact-screen bytes allocated at map time; raw_parts() works immediately.
    assert_eq!(mapped.payload_bytes(), 0);
    assert_eq!(mapped.raw_parts(), built.raw_parts());

    let x: Vec<f32> = (0..dim).map(|_| rng.next() * 2.0).collect();
    let dot = dot_kernel(Simd::Auto.resolved());
    let isa = VectorIsa::for_simd(Simd::Auto);
    let mut s1 = HeadScratch::default();
    let mut s2 = HeadScratch::default();
    // Direct select lazily initializes the compact screen identically to `build_with_norm`.
    let got = mapped.select_isa(&x, HeadWeights::F32(&head), isa, dot, &mut s1, true);
    let exp = built.select_isa(&x, HeadWeights::F32(&head), isa, dot, &mut s2, true);
    assert_eq!(got, exp);
    assert_eq!(mapped.payload_bytes(), built.payload_bytes());
    assert_eq!(mapped.payload_bytes(), scan_bytes(vocab, dim));
}

#[test]
fn mixed_probes_keep_digit_decisions_at_adjacent_f32_thresholds() {
    let digit = crate::tokenizer::DIGIT_ZERO as usize;
    let (dim, vocab) = (64, digit + 20);
    let threshold = crate::runner::LOW_DIGIT_MARGIN;
    let dot = dot_kernel(Simd::Scalar);
    for gap in [threshold.next_down(), threshold, threshold.next_up(), 2.5] {
        let mut w = vec![0.; vocab * dim];
        w[digit * dim] = gap;
        w[1] = 3.;
        let mut x = vec![0.; 4 * dim];
        x[0] = 1.;
        x[dim] = 1.;
        x[2 * dim + 1] = 1.;
        x[3 * dim] = 1.;
        let head = ScreenedHead::build(&w, vocab, dim).unwrap();
        let mut scratch: Vec<_> = (0..4).map(|_| HeadScratch::default()).collect();
        let mut probes = Probes::default();
        probes.add(0, 1, Probe::Exact);
        probes.add(1, 2, Probe::Digits);
        let mut out = [Screened::Fallback { verified: 0 }; 4];
        head.select_rows_isa(&x, 4, probes, HeadWeights::F32(&w), None, dot, &mut scratch, &mut out);
        for (r, (token, margin)) in [
            (digit, Some(gap)),
            (digit, Some(gap.min(threshold))),
            (0, None),
            (digit, None),
        ]
        .into_iter()
        .enumerate()
        {
            let Screened::Token {
                token: got, margin: m, ..
            } = out[r]
            else {
                panic!("unexpected fallback")
            };
            assert_eq!((got, m), (token as u32, margin));
        }
    }
}
