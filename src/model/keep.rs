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
    use super::glob_match;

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
