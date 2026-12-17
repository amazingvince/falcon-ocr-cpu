//! A prepacked W4 draft head against the FP32 head it was packed from.
use sha2::{Digest, Sha256};

use super::*;

/// `research/qat/pack_draft_head.py` stamps the packed file with the
/// SHA-256 of the FP32 head it read, so a pair that does not belong together
/// is refused by name before any tensor is compared. For the published W4
/// head use `falcon-ocr-v1.5-draft-head-w4-source.safetensors`. The shared
/// FP32 head comes from another training run. See `docs/DEVELOPMENT.md`.
#[test]
#[ignore = "needs matching FALCON_OCR_DRAFT_HEAD and FALCON_OCR_DRAFT_PACKED files"]
fn prepacked_head_matches_w4_quantization_of_fp32_head() {
    let raw_path = std::env::var_os("FALCON_OCR_DRAFT_HEAD").expect("set FALCON_OCR_DRAFT_HEAD");
    let packed_path = std::env::var_os("FALCON_OCR_DRAFT_PACKED").expect("set FALCON_OCR_DRAFT_PACKED");
    let raw_bytes = std::fs::read(&raw_path).unwrap();
    let packed_bytes = std::fs::read(&packed_path).unwrap();
    let (_, header) = SafeTensors::read_metadata(&packed_bytes).unwrap();
    let source = header.metadata().as_ref().and_then(|meta| meta.get("source_sha256"));
    let raw_sha256 = format!("{:x}", Sha256::digest(&raw_bytes));
    if let Some(source) = source {
        assert_eq!(
            source, &raw_sha256,
            "FALCON_OCR_DRAFT_PACKED was packed from the FP32 head with SHA-256 {source}, and FALCON_OCR_DRAFT_HEAD \
             is another file ({raw_sha256})"
        );
    }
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
