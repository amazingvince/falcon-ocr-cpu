//! Automatic configuration: what this host can run, where the weights come
//! from, and the plan a [`crate::Runner`] executes. The CLI, `focr eval`
//! included, and the library all resolve through here, so defaults cannot
//! drift, and `doctor` and every result report the same [`Resolved`] plan.

#[cfg(test)]
mod batch_tests;
mod doctor;
mod host;
#[cfg(test)]
mod keep_fp32_tests;
#[cfg(test)]
mod overlay_tests;
mod plan;
#[cfg(test)]
mod refusal_tests;
#[cfg(test)]
mod tests;
mod weights;

pub(crate) use doctor::doctor_with_weights;
pub use doctor::{Doctor, FileStatus, Files, LoadReport, ProbeReport, doctor, doctor_refused};
pub use host::{CpuFeatures, HostInfo, auto_batch_size, recommend_batch_size};
/// Fixed plans for tests outside `auto`.
#[cfg(test)]
pub(crate) use plan::tests as plan_fixtures;
pub use plan::{ByteBudget, DecodePlan, ModelFacts, PlanRow, Resolved, ThreadPlan};
/// Kernel-ready headers for tests outside `auto` that load no tensors.
#[cfg(test)]
pub(crate) use weights::tests::packed_fixture::fabricate_packed;
pub use weights::{
    DEFAULT_OVERLAY, DRAFT_HEAD_FILE, DRAFT_HEAD_W4_FILE, FolderFile, MissingModel, MissingTokenizer, Mode,
    ModelRequest, WeightsPlan, check_model_folder, check_tokenizer, checkpoint_serves, default_draft_head_path,
    draft_head_path, load_model, load_requested, model_files_dir, reads_default_overlay, request_mode,
    resolve_runner_weights, resolve_weights, with_default_draft_head,
};
pub(crate) use weights::{qat_profile_needs_weights, w4_requested_by_flags};

#[cfg(test)]
use crate::{
    config::{Drafter, HeadMode, ModelConfig, RunnerConfig, Tuning},
    model::WeightsSource,
    quant::{Kv, Profile, Weights},
};
#[cfg(test)]
use plan::byte_budget;
#[cfg(test)]
use std::path::Path;
