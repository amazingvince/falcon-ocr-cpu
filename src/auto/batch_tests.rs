//! Tests of the one batch-size resolution ([`auto_batch_size`]) that
//! `doctor`, the runs and the escalation rereads share.
use super::*;
use crate::config::BatchSize;

/// `doctor` (no pages) and a run of the same request size the batch alike
/// in every mode: the doctor's size is that of a run of at least
/// `MAX_ROWS` pages, which a shorter run caps at its page count, and it is
/// [`recommend_batch_size`]'s. `run --adaptive` without `--batch-size`
/// sizes automatically too; a fixed size, or none without `--adaptive`,
/// is left to the configuration.
#[test]
fn doctor_and_a_run_size_the_batch_alike() {
    let many = crate::head_screen::MAX_ROWS;
    for config in [RunnerConfig::default(), RunnerConfig::reference()] {
        for mode in [
            None,
            Some(Mode::Exact),
            Some(Mode::NearExact),
            Some(Mode::Fast),
            Some(Mode::W4),
        ] {
            let doctor = auto_batch_size(&config, Some(BatchSize::Auto), false, mode, None).unwrap();
            let recommended = recommend_batch_size(
                HostInfo::detect(),
                config.threads,
                mode,
                config.speculation.is_some(),
                crate::cpu::available_memory_bytes(),
                None,
            );
            assert_eq!(doctor, recommended, "{mode:?}");
            let run = auto_batch_size(&config, Some(BatchSize::Auto), false, mode, Some(many));
            assert_eq!(run, Some(doctor), "{mode:?}");
            let adaptive = auto_batch_size(&config, None, true, mode, Some(many));
            assert_eq!(adaptive, Some(doctor), "{mode:?}");
            assert_eq!(
                auto_batch_size(&config, Some(BatchSize::Auto), false, mode, Some(1)),
                Some(1)
            );
            assert_eq!(
                auto_batch_size(&config, Some(BatchSize::Fixed(3)), true, mode, None),
                None
            );
            assert_eq!(auto_batch_size(&config, None, false, mode, Some(many)), None);
        }
    }
}
