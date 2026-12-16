//! Which body matrices the checkpoint loader keeps in FP32 (`--keep-fp32`).
use super::load::body_matrix_names;

/// Whether the loader keeps the body matrix `name` in FP32 for `keep_fp32`
/// (`--keep-fp32`): a pattern matches it.
pub(super) fn kept_fp32(keep_fp32: &[String], name: &str) -> bool {
    keep_fp32.iter().any(|pattern| glob_match(pattern, name))
}

/// Whether the loader keeps any of the `layers` layers' body matrices in
/// FP32 for `keep_fp32`: the body is then not uniformly quantized
/// ([`super::Model::body_bits`] finds none), as a plan can tell from the names
/// alone.
pub(crate) fn keeps_body_fp32(keep_fp32: &[String], layers: usize) -> bool {
    body_matrix_names(layers).iter().any(|name| kept_fp32(keep_fp32, name))
}

/// Whether a checkpoint load of `profile` rounds any of the `layers` layers'
/// body matrices to nearest (`WeightsSource::Checkpoint`'s `rtn`): the
/// profile quantizes the body to at most 8 bits, no overlay supplies the
/// codes, and `keep_fp32` leaves at least one matrix to quantize. A load that
/// keeps every matrix in FP32 quantizes nothing; one that keeps only some
/// still rounds the rest. The loader and the plan `doctor` makes without
/// loading both ask here.
pub(crate) fn rounds_body_to_nearest(
    profile: crate::quant::Profile,
    overlay: bool,
    keep_fp32: &[String],
    layers: usize,
) -> bool {
    !overlay
        && profile.quantizes_body()
        && profile.weight_bits() <= 8
        && !body_matrix_names(layers).iter().all(|name| kept_fp32(keep_fp32, name))
}

/// `*` in `pattern` matches any run of characters; everything else literally.
fn glob_match(pattern: &str, name: &str) -> bool {
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return pattern == name;
    }
    let (first, last) = (parts[0], parts[parts.len() - 1]);
    if !name.starts_with(first) || !name[first.len()..].ends_with(last) {
        return false;
    }
    let mut rest = &name[first.len()..name.len() - last.len()];
    for part in &parts[1..parts.len() - 1] {
        match rest.find(part) {
            Some(at) => rest = &rest[at + part.len()..],
            None => return false,
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::{glob_match, rounds_body_to_nearest};
    use crate::quant::Profile;

    #[test]
    fn rounding_to_nearest_needs_a_body_matrix_that_is_not_kept() {
        let keep = |list: &[&str]| list.iter().map(|&pattern| pattern.to_owned()).collect::<Vec<_>>();
        let rounds = |profile, overlay, list: &[&str]| rounds_body_to_nearest(profile, overlay, &keep(list), 4);
        let w8 = Profile::W8_BODY_KV_Q8;
        assert!(rounds(w8, false, &[]));
        // Some matrices kept, in a layer or by kind: the rest are rounded.
        assert!(rounds(w8, false, &["layers.3.*"]));
        assert!(rounds(w8, false, &["*.wo.weight"]));
        assert!(rounds(w8, false, &["layers.0.*", "layers.1.*", "layers.2.*"]));
        // Every matrix kept, however the patterns say it.
        assert!(!rounds(w8, false, &["*"]));
        assert!(!rounds(w8, false, &["layers.*"]));
        assert!(!rounds(w8, false, &["*.weight"]));
        assert!(!rounds(
            w8,
            false,
            &["layers.0.*", "layers.1.*", "layers.2.*", "layers.3.*"]
        ));
        // Patterns that name no body matrix keep none.
        assert!(rounds(w8, false, &["output.weight", "layers.9.*"]));
        // An overlay supplies the codes, and only 8-bit-or-narrower profiles round.
        assert!(!rounds(w8, true, &[]));
        assert!(!rounds(Profile::W16_BODY_KV_Q16, false, &[]));
        assert!(!rounds(Profile::REFERENCE, false, &[]));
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
}
