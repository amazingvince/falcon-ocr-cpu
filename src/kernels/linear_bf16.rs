//! Shared weight passes for vocabulary projections stored in BF16.

use super::{Simd, dot_kernel, dot_rows_kernel, elements};

/// Project FP32 activations through BF16 weights, widening each weight row
/// once before applying the same dot products as the full FP32 head.
pub(crate) fn linear_bf16(
    input: &[f32],
    rows: usize,
    in_dim: usize,
    weights: &[u16],
    out_dim: usize,
    output: &mut [f32],
    simd: Simd,
) {
    assert_eq!(input.len(), elements(rows, in_dim), "linear input shape");
    assert_eq!(output.len(), elements(rows, out_dim), "linear output shape");
    assert_eq!(weights.len(), elements(out_dim, in_dim), "linear BF16 weight shape");
    if output.is_empty() {
        return;
    }
    if in_dim == 0 {
        output.fill(0.0);
        return;
    }
    let dot = dot_kernel(simd.resolved());
    let multi = (2..=12).contains(&rows).then(|| dot_rows_kernel(simd)).flatten();
    let shared = crate::team::SharedMut::new(output);
    let eval_chunk = |start: usize, end: usize| {
        let mut stack_buf = [0.0_f32; 768];
        let mut heap_buf;
        let widened = if in_dim <= stack_buf.len() {
            &mut stack_buf[..in_dim]
        } else {
            heap_buf = vec![0.0; in_dim];
            &mut heap_buf
        };
        let mut values = [0.0; 12];
        for channel in start..end {
            for (dst, &word) in widened.iter_mut().zip(&weights[channel * in_dim..][..in_dim]) {
                *dst = f32::from_bits(u32::from(word) << 16);
            }
            let out = shared.ptr();
            if let Some(multi) = multi {
                multi(input, in_dim, rows, widened, &mut values);
                for (r, &value) in values[..rows].iter().enumerate() {
                    // SAFETY: this task alone writes channel within each row.
                    unsafe { *out.add(r * out_dim + channel) = value };
                }
            } else {
                for (r, x) in input.chunks_exact(in_dim).enumerate() {
                    // SAFETY: this task alone writes channel within each row.
                    unsafe { *out.add(r * out_dim + channel) = dot(x, widened) };
                }
            }
        }
    };
    /// Vocabulary channels per parallel task.
    const CHUNK: usize = 512;
    if out_dim >= 4096 {
        crate::team::for_each(out_dim.div_ceil(CHUNK), |c| {
            let start = c * CHUNK;
            eval_chunk(start, (start + CHUNK).min(out_dim));
        });
    } else {
        eval_chunk(0, out_dim);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::test_values;

    #[test]
    fn shared_bf16_rows_match_separate_fp32_dots_bitwise() {
        for (in_dim, out_dim) in [(65, 4097), (768, 31), (769, 31)] {
            let weights = test_values(out_dim * in_dim, 53);
            let words: Vec<_> = weights.iter().map(|w| (w.to_bits() >> 16) as u16).collect();
            let widened: Vec<_> = words.iter().map(|&w| f32::from_bits(u32::from(w) << 16)).collect();
            for simd in [Simd::Scalar, Simd::Auto, Simd::Avx2, Simd::Neon] {
                if simd.validate().is_err() {
                    continue;
                }
                let dot = dot_kernel(simd.resolved());
                for rows in [1, 2, 8, 12] {
                    let input = test_values(rows * in_dim, 11);
                    let mut output = vec![f32::NAN; rows * out_dim];
                    linear_bf16(&input, rows, in_dim, &words, out_dim, &mut output, simd);
                    for (out, x) in output.chunks_exact(out_dim).zip(input.chunks_exact(in_dim)) {
                        for (&actual, w) in out.iter().zip(widened.chunks_exact(in_dim)) {
                            assert_eq!(actual.to_bits(), dot(x, w).to_bits(), "{simd:?}, rows={rows}");
                        }
                    }
                }
            }
        }
    }
}
