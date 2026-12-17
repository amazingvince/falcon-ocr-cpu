//! `focr eval capture-gram`: the mean `XᵀX` of every body projection input
//! over free-running calibration pages, the input of GPTQ.
use std::{
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use clap::Args;

use super::{
    super::{run::check_options, sink},
    Session, check_images, page_id,
};
use crate::{GenerationOptions, quant::Profile};

/// The flags of `eval capture-gram`.
#[derive(Args)]
pub(crate) struct CaptureGramArgs {
    /// Calibration page images.
    #[arg(required = true)]
    images: Vec<PathBuf>,
    /// Maximum generated output tokens per calibration page.
    #[arg(long, value_name = "N", default_value_t = 512)]
    max_new_tokens: usize,
    /// Maximum longer-side pixel bound.
    #[arg(long, value_name = "PX", default_value_t = 1536)]
    max_dimension: u32,
    /// Directory for `<tensor>.gram.npy`; must not already exist.
    #[arg(long, value_name = "DIR")]
    output: PathBuf,
}

impl CaptureGramArgs {
    /// The images it reads and the folder it writes.
    pub(super) fn files(&self) -> Vec<PathBuf> {
        self.images.iter().chain([&self.output]).cloned().collect()
    }

    /// The options of every page.
    fn options(&self) -> GenerationOptions {
        GenerationOptions {
            max_new_tokens: self.max_new_tokens,
            max_dimension: self.max_dimension,
            min_dimension: 64,
            ..GenerationOptions::default()
        }
    }

    /// Refuse an output directory that exists or cannot be made
    /// ([`sink::check_new_output`]), a profile other than the FP32
    /// reference, options a page cannot run with (a usage error for sizes
    /// that do not fit) and a missing image before the model loads.
    pub(super) fn check(&self, profile: Profile) -> Result<()> {
        sink::check_new_output("output directory", &self.output)?;
        ensure!(
            profile == Profile::REFERENCE,
            "capture the Gram with the FP32 reference profile"
        );
        check_options(&self.options())?;
        check_images(&self.images)
    }
}

/// `eval capture-gram`: run every page with the capture, then write the
/// Grams and print a summary line.
pub(super) fn run(session: &Session<'_>, gram: &CaptureGramArgs) -> Result<()> {
    let c = session.model.config();
    let mut capture = GramCapture::new(c.n_layers, c.dim, c.query_dim(), c.ffn_dim);
    let options = gram.options();
    for image in &gram.images {
        let t = Instant::now();
        let result = session
            .runner
            .recognize_file_with_trace(image, &options, &mut capture)?;
        note!(
            "{}: {} tokens in {:.1}s",
            page_id(image),
            result.output_tokens,
            t.elapsed().as_secs_f64()
        );
    }
    let written = capture.save(&gram.output)?;
    sink::print(format_args!(
        "{}\n",
        serde_json::json!({"output":gram.output,"pages":gram.images.len(),"matrices":written.len(),
            "rows_per_matrix":written.first().map(|w| w.1)})
    ))
}

/// Accumulates `XᵀX` of every projection input over free-running pages (GPTQ
/// calibration). Single decode rows are buffered and multiplied in blocks.
struct GramCapture {
    /// Projection site names and input widths per layer.
    widths: [(&'static str, usize); 4],
    /// Per `(layer, site)` `f64` sum of `XᵀX`.
    sums: Vec<Vec<f64>>,
    /// Per `(layer, site)` accumulated row count.
    rows: Vec<usize>,
    /// Per `(layer, site)` buffered decode rows awaiting batched GEMM flush.
    pending: Vec<Vec<f32>>,
}

impl GramCapture {
    /// Pending decode-row count that triggers an `XᵀX` GEMM flush.
    const FLUSH_ROWS: usize = 256;
    /// Allocate zeroed `XᵀX` accumulators across `layers` transformer blocks.
    fn new(layers: usize, dim: usize, query_dim: usize, ffn_dim: usize) -> Self {
        let widths = [("qkv", dim), ("wo", query_dim), ("w13", dim), ("w2", ffn_dim)];
        let mut sums = Vec::new();
        for _ in 0..layers {
            for (_, w) in widths {
                sums.push(vec![0.0f64; w * w]);
            }
        }
        let n = sums.len();
        Self {
            widths,
            sums,
            rows: vec![0; n],
            pending: vec![Vec::new(); n],
        }
    }
    /// Flat `(slot_index, input_width)` for `(layer, site)`.
    fn slot(&self, layer: usize, site: &str) -> (usize, usize) {
        let s = self
            .widths
            .iter()
            .position(|(n, _)| *n == site)
            .expect("known projection site");
        (layer * 4 + s, self.widths[s].1)
    }
    /// Accumulate `XᵀX` over `x` (`[rows, width]`) into `slot`.
    fn accumulate(&mut self, slot: usize, width: usize, x: &[f32]) {
        let rows = x.len() / width;
        if rows == 0 {
            return;
        }
        // XᵀX = Xt · Xtᵀ with Xt = [width, rows], through the gemm-backed linear.
        let mut xt = vec![0.0f32; width * rows];
        for r in 0..rows {
            for c in 0..width {
                xt[c * rows + r] = x[r * width + c];
            }
        }
        let mut gram = vec![0.0f32; width * width];
        crate::kernels::linear(&xt, width, rows, &xt, width, &mut gram);
        for (acc, g) in self.sums[slot].iter_mut().zip(&gram) {
            *acc += *g as f64;
        }
        self.rows[slot] += rows;
    }
    /// Flush all buffered single-row inputs into `sums`.
    fn flush(&mut self) {
        for slot in 0..self.pending.len() {
            let pending = std::mem::take(&mut self.pending[slot]);
            let width = self.widths[slot % 4].1;
            self.accumulate(slot, width, &pending);
        }
    }
    /// Mean `XᵀX / rows` per matrix as float32 `.npy` files in `dir`, which
    /// must not exist yet: its folders are made, then `dir` itself with
    /// `create_dir`, and every file is created new, so that a capture never
    /// replaces another's Grams whatever spelling `dir` has.
    fn save(&mut self, dir: &Path) -> Result<Vec<(String, usize)>> {
        self.flush();
        if let Some(parent) = dir.parent().filter(|parent| !parent.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::create_dir(dir).with_context(|| format!("creating {}", dir.display()))?;
        let names = ["attention.wqkv", "attention.wo", "feed_forward.w13", "feed_forward.w2"];
        let mut written = Vec::new();
        for slot in 0..self.sums.len() {
            let (layer, site) = (slot / 4, slot % 4);
            let width = self.widths[site].1;
            let name = format!("layers.{layer}.{}.weight", names[site]);
            let n = self.rows[slot].max(1) as f64;
            let mut bytes = Vec::with_capacity(128 + 4 * width * width);
            let header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({width}, {width}), }}");
            let total = 10 + header.len() + 1;
            let padded = total.div_ceil(64) * 64;
            bytes.extend_from_slice(b"\x93NUMPY\x01\x00");
            bytes.extend_from_slice(&((padded - 10) as u16).to_le_bytes());
            bytes.extend_from_slice(header.as_bytes());
            bytes.extend(std::iter::repeat_n(b' ', padded - total));
            bytes.push(b'\n');
            for v in &self.sums[slot] {
                bytes.extend_from_slice(&((*v / n) as f32).to_le_bytes());
            }
            let path = dir.join(format!("{name}.gram.npy"));
            let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&path)?;
            file.write_all(&bytes)?;
            written.push((name, self.rows[slot]));
        }
        Ok(written)
    }
}

impl crate::trace::Trace for GramCapture {
    fn enabled(&self) -> bool {
        false
    }
    fn captures_linear_inputs(&self) -> bool {
        true
    }
    fn linear_input(&mut self, layer: usize, site: &'static str, rows: usize, data: &[f32]) {
        let (slot, width) = self.slot(layer, site);
        let x = &data[..rows * width];
        if rows >= 64 {
            self.accumulate(slot, width, x);
        } else {
            self.pending[slot].extend_from_slice(x);
            if self.pending[slot].len() >= Self::FLUSH_ROWS * width {
                let pending = std::mem::take(&mut self.pending[slot]);
                self.accumulate(slot, width, &pending);
            }
        }
    }
    fn tensor(&mut self, _name: &str, _shape: &[usize], _data: &[f32]) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saving_makes_the_folder_and_never_replaces_the_grams_of_another_capture() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("new/grams");
        let mut capture = GramCapture::new(1, 2, 2, 2);
        let written = capture.save(&dir).unwrap();
        assert_eq!(written.len(), 4);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 4);
        // The folder is there now, however its name is spelled: nothing in
        // it is replaced.
        let file = dir.join("layers.0.attention.wqkv.weight.gram.npy");
        let kept = std::fs::read(&file).unwrap();
        std::fs::write(&file, b"another capture").unwrap();
        let again = root.path().join("missing/../new/grams");
        let error = GramCapture::new(1, 2, 2, 2).save(&again).unwrap_err();
        assert!(format!("{error:#}").contains("creating"), "{error:#}");
        assert_eq!(std::fs::read(&file).unwrap(), b"another capture");
        assert_ne!(kept, b"another capture");
    }
}
