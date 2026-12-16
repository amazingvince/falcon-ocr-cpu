use std::path::Path;

use super::{PACKED_FORMAT, PACKED_FORMAT_FP32, Profile};

/// The two tokenizer files in `dir`, as stand-ins that only exist: a command
/// that builds a runner asks for them before it loads any weights.
// Not every test binary that includes this file builds a folder that serves a run.
#[allow(dead_code)]
pub(crate) fn fabricate_tokenizer(dir: &Path) {
    for name in ["tokenizer.json", "tokenizer_config.json"] {
        std::fs::write(dir.join(name), b"{}").unwrap();
    }
}

/// A draft head file whose header the loader accepts (its tensors are not
/// there): what a run checks of a named `--draft-head` before it looks for
/// a model. `header` is the safetensors header JSON.
// Not every test binary that includes this file names a draft head.
#[allow(dead_code)]
pub(crate) fn fabricate_draft_head_with(path: &Path, header: &str) {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    std::fs::write(path, bytes).unwrap();
}

/// [`fabricate_draft_head_with`] the header of a v1 head.
#[allow(dead_code)]
pub(crate) fn fabricate_draft_head(path: &Path) {
    fabricate_draft_head_with(
        path,
        r#"{"__metadata__":{"format":"falcon-ocr-draft-head-v1","image":"false","layers":"0,1,2"}}"#,
    );
}

/// A kernel-ready header of `profile` for tests that do not load model tensors.
pub(crate) fn fabricate_packed(path: &Path, profile: &str) {
    let parsed = Profile::parse(profile).unwrap();
    let data = [0u8; 4];
    let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1], &data).unwrap();
    let mut metadata = std::collections::HashMap::new();
    let format = if parsed.quantizes_body() {
        PACKED_FORMAT
    } else {
        PACKED_FORMAT_FP32
    };
    metadata.insert("format".to_owned(), format.to_owned());
    metadata.insert("profile".to_owned(), profile.to_owned());
    metadata.insert(
        "config".to_owned(),
        include_str!("../fixtures/model-config.json").to_owned(),
    );
    safetensors::serialize_to_file(vec![("t", view)], Some(metadata), path).unwrap();
}
