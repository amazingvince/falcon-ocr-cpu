//! Single-page recognition: an image file, the same bytes held in
//! memory, a page decoded beforehand or an RGB buffer. Every source takes
//! the same route, crop, prefill and decode.
use std::{
    path::Path,
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use image::RgbImage;

use super::{OcrResult, PriorTranscript, RoutedStop, Runner};
use crate::{
    config::GenerationOptions,
    preprocess::{SourceImage, decode_bytes, decode_file, first_resize_rgb},
    trace::{NoTrace, Trace},
};

impl Runner {
    /// Recognize one image, including file decode in its timings.
    /// Returns image, option-validation or inference failures to the caller.
    pub fn recognize_file(&self, path: impl AsRef<Path>, options: &GenerationOptions) -> Result<OcrResult> {
        self.recognize_file_with_trace(path, options, &mut NoTrace)
    }
    /// [`Self::recognize_file`] seeded with a prior-rung transcript for lossless
    /// speculative verification.
    pub(crate) fn recognize_file_with_prior(
        &self,
        path: impl AsRef<Path>,
        options: &GenerationOptions,
        prior: Option<PriorTranscript<'_>>,
    ) -> Result<OcrResult> {
        options.validate()?;
        let start = Instant::now();
        let (source, decode_ms) = decode_file(path.as_ref())?;
        self.recognize_decoded_with_prior(source, decode_ms, options, prior, &mut NoTrace, start)
    }
    /// [`Self::recognize_file`] with tensor and phase callbacks to `trace`.
    /// A trace error aborts the page.
    pub fn recognize_file_with_trace(
        &self,
        path: impl AsRef<Path>,
        options: &GenerationOptions,
        trace: &mut dyn Trace,
    ) -> Result<OcrResult> {
        options.validate()?;
        let start = Instant::now();
        let (source, decode_ms) = decode_file(path.as_ref())?;
        self.recognize_decoded_with_prior(source, decode_ms, options, None, trace, start)
    }
    /// Recognize an image held in memory (standard input, a download)
    /// as [`Self::recognize_file`] recognizes a file holding these bytes,
    /// including the decode in its timings.
    pub fn recognize_bytes(&self, bytes: &[u8], options: &GenerationOptions) -> Result<OcrResult> {
        options.validate()?;
        let start = Instant::now();
        let (source, decode_ms) = decode_bytes(bytes)?;
        self.recognize_decoded(source, decode_ms, options, &mut NoTrace, start)
    }
    /// Recognize a page decoded beforehand
    /// ([`crate::preprocess::decode_bytes`], [`SourceImage::from_rgba8`]) as
    /// [`Self::recognize_file`] does after its own decode. `decode_ms` is
    /// what that decode took (`0.0` for pixels that needed none): the
    /// timings report it as `image_decode_ms` and count it in `total_ms` and
    /// `time_to_first_token_ms`, as if the decode had ended as this call
    /// began.
    pub fn recognize_source(
        &self,
        source: SourceImage,
        decode_ms: f64,
        options: &GenerationOptions,
    ) -> Result<OcrResult> {
        options.validate()?;
        Duration::try_from_secs_f64(decode_ms / 1000.).context("decode_ms must be finite and >= 0")?;
        // An external decode has no Instant on this process's clock. Count
        // it after recognition, as the batch and pipeline paths do.
        let mut result = self.recognize_decoded(source, 0., options, &mut NoTrace, Instant::now())?;
        result.timings.count_from_page_start(decode_ms, decode_ms);
        if let Some(attempt) = result.route.as_mut().and_then(|route| route.safety_net.as_mut()) {
            attempt.total_ms += decode_ms;
        }
        Ok(result)
    }
    /// The route (or the first resize at `max_dimension`), the crop, prefill
    /// and decode of a decoded page whose decode began at `start` and took
    /// `decode_ms`.
    fn recognize_decoded(
        &self,
        source: SourceImage,
        decode_ms: f64,
        options: &GenerationOptions,
        trace: &mut dyn Trace,
        start: Instant,
    ) -> Result<OcrResult> {
        self.recognize_decoded_with_prior(source, decode_ms, options, None, trace, start)
    }
    fn recognize_decoded_with_prior(
        &self,
        source: SourceImage,
        decode_ms: f64,
        options: &GenerationOptions,
        prior: Option<PriorTranscript<'_>>,
        trace: &mut dyn Trace,
        start: Instant,
    ) -> Result<OcrResult> {
        let transcript = self.build_transcript_drafter(prior);
        if self.has_unified_routing() {
            let prep_start = Instant::now();
            let first_at = |max| source.first_resize(options.min_dimension, max);
            let (prepared, route) = self.prepare_batch_page(&first_at, options)?;
            drop(source);
            let tokens = self.tokenizer.prompt(prepared.positions_hw.len())?;
            let page = super::cohort::PreparedPage {
                input: super::cohort::BatchInput {
                    prepared,
                    tokens,
                    image_decode_ms: decode_ms,
                    preprocessing_ms: prep_start.elapsed().as_secs_f64() * 1000.,
                },
                route,
            };
            return self.run_page_with_prior(page, options, transcript, trace);
        }
        let result = if options.route {
            let first_at = |max| source.first_resize(options.min_dimension, max);
            self.recognize_routed_with_prior(&first_at, decode_ms, options, transcript, trace, start)?
        } else {
            let first = source.first_resize(options.min_dimension, options.max_dimension)?;
            // Free the decoded page before generation; only its first resize is needed.
            drop(source);
            self.recognize_first_with_crop_and_prior(
                first,
                None,
                decode_ms,
                options,
                RoutedStop::Off,
                transcript,
                trace,
                start,
            )?
            .0
        };
        self.record_document_page(&result, trace);
        Ok(result)
    }
    /// Recognize a decoded RGB image, reporting zero file-decode time.
    /// Returns option-validation, preprocessing or inference failures.
    pub fn recognize(&self, image: &RgbImage, options: &GenerationOptions) -> Result<OcrResult> {
        self.recognize_with_trace(image, options, &mut NoTrace)
    }
    /// [`Self::recognize`] with tensor and phase callbacks sent to `trace`.
    /// A trace error aborts the page.
    pub fn recognize_with_trace(
        &self,
        image: &RgbImage,
        options: &GenerationOptions,
        trace: &mut dyn Trace,
    ) -> Result<OcrResult> {
        options.validate()?;
        let start = Instant::now();
        if self.has_unified_routing() {
            let first_at = |max| first_resize_rgb(image, options.min_dimension, max);
            let (prepared, route) = self.prepare_batch_page(&first_at, options)?;
            let tokens = self.tokenizer.prompt(prepared.positions_hw.len())?;
            let page = super::cohort::PreparedPage {
                input: super::cohort::BatchInput {
                    prepared,
                    tokens,
                    image_decode_ms: 0.,
                    preprocessing_ms: start.elapsed().as_secs_f64() * 1000.,
                },
                route,
            };
            return self.run_page(page, options, trace);
        }
        let result = if options.route {
            let first_at = |max| first_resize_rgb(image, options.min_dimension, max);
            self.recognize_routed(&first_at, 0., options, trace, start)?
        } else {
            let first = first_resize_rgb(image, options.min_dimension, options.max_dimension)?;
            self.recognize_first_with_crop(first, None, 0., options, RoutedStop::Off, trace, start)?
                .0
        };
        self.record_document_page(&result, trace);
        Ok(result)
    }
}
