//! Process-wide switches for paired performance runs. Read once, outside hot loops.
use std::sync::OnceLock;

/// Optional optimizations can be isolated without rebuilding a binary.
pub(crate) struct Options {
    /// Restrict unused panel buffers to decode size.
    pub panel_scratch: bool,
    /// Use the threshold-only digit probe after the route window.
    pub digits: bool,
    /// Adapt transcript verification depth to recently observed work.
    pub transcript: bool,
    /// Periodically compare profitable speculative arms with a plain step.
    pub plain_probe: bool,
    /// Retire a consistently unproductive draft head for the rest of a page.
    pub retire: bool,
    /// Use dedicated three- and four-query AVX-512 attention loops.
    #[cfg(target_arch = "x86_64")]
    pub attention: bool,
    /// Share input loads across the two W4 feed-forward projections.
    #[cfg(target_arch = "x86_64")]
    pub gate_up: bool,
}

/// Read the optional ablation lists once, before the first measured decode step.
pub(crate) fn options() -> &'static Options {
    static OPTIONS: OnceLock<Options> = OnceLock::new();
    OPTIONS.get_or_init(|| {
        let enabled = std::env::var("FALCON_OCR_ENABLE").unwrap_or_default();
        let disabled = std::env::var("FALCON_OCR_DISABLE").unwrap_or_default();
        let on = |name, default| {
            (default || enabled.split(',').any(|s| s.trim() == name)) && !disabled.split(',').any(|s| s.trim() == name)
        };
        Options {
            panel_scratch: on("panel-scratch", true),
            digits: on("digits", true),
            transcript: on("transcript", true),
            plain_probe: on("plain-probe", true),
            retire: on("retire", false),
            #[cfg(target_arch = "x86_64")]
            attention: on("attention", false),
            #[cfg(target_arch = "x86_64")]
            gate_up: on("gate-up", false),
        }
    })
}
