use std::path::Path;

use super::{PACKED_FORMAT, PACKED_FORMAT_FP32, Profile};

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
