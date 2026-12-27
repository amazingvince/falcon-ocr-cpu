//! Tests of the generation options and runner configuration: their limits,
//! defaults and layout checks.
use super::*;
#[test]
fn max_dimension_auto_turns_on_the_router_at_its_cap() {
    let mut options = GenerationOptions::default();
    "auto".parse::<MaxDimension>().unwrap().apply(&mut options);
    assert!(options.route && options.max_dimension == crate::router::CAP);
    options.validate().unwrap();
    assert!(!options.at(768).route && options.at(768).max_dimension == 768);
    "1024".parse::<MaxDimension>().unwrap().apply(&mut options);
    assert!(!options.route && options.max_dimension == 1024);
    // A fixed cap parses where `validate` accepts it, and nowhere else.
    for pixels in [0, 8, 16, 17, 1000, 1024, 16384, 16400] {
        let parsed = pixels.to_string().parse::<MaxDimension>();
        let valid = GenerationOptions {
            min_dimension: 1,
            max_dimension: pixels,
            ..GenerationOptions::default()
        }
        .validate()
        .is_ok();
        assert_eq!(parsed.is_ok(), valid, "{pixels}");
        assert_eq!(parsed.is_ok(), [16, 1024, 16384].contains(&pixels), "{pixels}");
    }
    assert!("big".parse::<MaxDimension>().is_err());
    // The router's trees were trained from the 1536 cap only.
    let other = GenerationOptions {
        max_dimension: 1280,
        route: true,
        ..GenerationOptions::default()
    };
    assert!(other.validate().is_err());
}
#[test]
fn margin_crop_is_off_by_default_and_its_padding_is_checked() {
    let options = GenerationOptions::default();
    assert_eq!(options.crop_margins, None);
    for pad in [0, 24, 1535] {
        let cropped = GenerationOptions {
            crop_margins: Some(pad),
            ..options.clone()
        };
        cropped.validate().unwrap();
        // Routed pages crop the resize they run at.
        assert_eq!(cropped.at(768).crop_margins, Some(pad));
    }
    let error = GenerationOptions {
        crop_margins: Some(1536),
        ..options.clone()
    }
    .validate()
    .unwrap_err();
    assert!(error.to_string().contains("crop_margins padding 1536"), "{error}");
    // Routed pages may run at 768, so the padding must be below that.
    let routed = |pad| GenerationOptions {
        route: true,
        crop_margins: Some(pad),
        ..options.clone()
    };
    routed(767).validate().unwrap();
    let error = routed(768).validate().unwrap_err();
    assert!(error.to_string().contains("padding 768 must be below 768"), "{error}");
    // Options serialized before the field existed read as uncropped.
    let old: GenerationOptions =
        serde_json::from_str(r#"{"min_dimension":64,"max_dimension":1536,"max_new_tokens":8}"#).unwrap();
    assert_eq!(old.crop_margins, None);
}
/// The output count has the bound that no page can pass, the one the
/// context states: a page has an input token at the least, and the
/// checkpoint's own length is the constant (`ModelConfig::validate`).
#[test]
fn new_tokens_stop_one_below_the_context() {
    let config: ModelConfig = serde_json::from_str(include_str!("../../tests/fixtures/model-config.json")).unwrap();
    assert_eq!(config.max_seq_len, ModelConfig::CONTEXT);
    config.validate().unwrap();
    let with = |max_new_tokens| GenerationOptions {
        max_new_tokens,
        ..GenerationOptions::default()
    };
    assert_eq!(GenerationOptions::NEW_TOKENS, 1..=ModelConfig::CONTEXT - 1);
    with(1).validate().unwrap();
    with(ModelConfig::CONTEXT - 1).validate().unwrap();
    for count in [0, ModelConfig::CONTEXT, 20000] {
        let error = with(count).validate().unwrap_err();
        assert!(error.to_string().contains("must be in 1..=16383"), "{count}: {error}");
    }
    // One input token leaves the most a page can have; the page's own
    // input decides the rest.
    assert_eq!(with(16383).budget(1, ModelConfig::CONTEXT).unwrap(), 16383);
    assert!(with(16383).budget(2, ModelConfig::CONTEXT).is_err());
}
#[test]
fn token_budget_is_exact_and_checked() {
    let o = GenerationOptions::default();
    assert_eq!(o.budget(8192, 16384).unwrap(), 8192);
    assert!(o.budget(8193, 16384).is_err());
    assert!(o.budget(usize::MAX, 16384).is_err());
    let fit = GenerationOptions { fit_budget: true, ..o };
    assert_eq!(fit.budget(8192, 16384).unwrap(), 8192);
    assert_eq!(fit.budget(8193, 16384).unwrap(), 8191);
    assert_eq!(fit.budget(16383, 16384).unwrap(), 1);
    assert!(fit.budget(16384, 16384).is_err());
    assert!(fit.budget(usize::MAX, 16384).is_err());
}
#[test]
fn default_is_automatic_and_reference_is_bit_exact() {
    let auto = RunnerConfig::default();
    assert_eq!(auto.threads, 0);
    assert_eq!(auto.head, HeadMode::Screened);
    assert_eq!(auto.speculation, Some(Speculation::default()));
    assert!(auto.document_drafts && auto.repetition_stop);
    assert_eq!(auto.decode_threads, DecodeThreads::Auto);
    assert_eq!(auto.exp, ExpMode::Fast);
    auto.validate().unwrap();
    let reference = RunnerConfig::reference();
    assert_eq!(reference.threads, 16);
    assert_eq!(reference.head, HeadMode::Full);
    assert_eq!(reference.speculation, None);
    assert!(!reference.document_drafts && !reference.repetition_stop);
    assert_eq!(reference.decode_threads, DecodeThreads::Pool);
    assert_eq!(reference.exp, ExpMode::Exact);
    reference.validate().unwrap();
    for bad in [
        RunnerConfig {
            speculation: Some(Speculation {
                max_draft: 8,
                min_match: 2,
            }),
            ..Default::default()
        },
        RunnerConfig {
            speculation: Some(Speculation {
                max_draft: 4,
                min_match: 0,
            }),
            ..Default::default()
        },
        RunnerConfig {
            decode_threads: DecodeThreads::Fixed(0),
            ..Default::default()
        },
    ] {
        assert!(bad.validate().is_err());
    }
    assert_eq!("auto".parse::<DecodeThreads>().unwrap(), DecodeThreads::Auto);
    assert_eq!("pool".parse::<DecodeThreads>().unwrap(), DecodeThreads::Pool);
    assert_eq!("12".parse::<DecodeThreads>().unwrap(), DecodeThreads::Fixed(12));
    assert!("0".parse::<DecodeThreads>().is_err());
    RunnerConfig {
        batch_size: crate::head_screen::MAX_ROWS,
        ..Default::default()
    }
    .validate()
    .unwrap();
    let over_cap = RunnerConfig {
        batch_size: crate::head_screen::MAX_ROWS + 1,
        ..Default::default()
    }
    .validate()
    .unwrap_err();
    assert!(
        over_cap.to_string().contains("batch_size must be in 1..="),
        "{over_cap}"
    );
    // A batch size parses where `validate` accepts it, and nowhere else.
    for batch_size in [0, 1, crate::head_screen::MAX_ROWS, crate::head_screen::MAX_ROWS + 1] {
        let parsed = batch_size.to_string().parse::<BatchSize>();
        let valid = RunnerConfig {
            batch_size,
            ..Default::default()
        }
        .validate()
        .is_ok();
        assert_eq!(parsed.is_ok(), valid, "{batch_size}");
    }
    assert_eq!("auto".parse::<BatchSize>(), Ok(BatchSize::Auto));
    // So does a fixed decode team.
    for team in [0, 1, 2] {
        let parsed = team.to_string().parse::<DecodeThreads>();
        let valid = RunnerConfig {
            decode_threads: DecodeThreads::Fixed(team),
            ..Default::default()
        }
        .validate();
        assert_eq!(parsed.is_ok(), valid.is_ok(), "{team}");
    }
}
#[test]
fn a_fixed_decode_team_fits_its_pool() {
    assert_eq!(DecodeThreads::counts(4), 1..=4);
    assert!(DecodeThreads::counts(4).contains(&4));
    assert!(!DecodeThreads::counts(1).contains(&2));
    assert!(!DecodeThreads::counts(4).contains(&0));
}
#[test]
fn quantized_profiles_take_the_compact_layouts_and_kv_layers_a_sealing_cache() {
    use crate::quant::Profile;
    let default = RunnerConfig::default();
    let expanded = RunnerConfig {
        cache_layout: CacheLayout::Expanded,
        ..default.clone()
    };
    let packed = RunnerConfig {
        weight_layout: WeightLayout::PhasePacked,
        ..default.clone()
    };
    let layered = RunnerConfig {
        tuning: Tuning::from_pairs(["kv-layers=0"]).unwrap(),
        ..default.clone()
    };
    let check = |config: &RunnerConfig, profile| config.check_layouts(profile, ModelConfig::LAYERS);
    for profile in [
        Profile::REFERENCE,
        Profile::SPLIT_F32,
        Profile::W16_BODY_KV_Q16,
        Profile::W8_BODY_KV_Q8,
    ] {
        assert!(check(&default, profile).is_ok(), "{profile}");
    }
    // The reference profile alone takes the expanded cache and packed copies.
    assert!(check(&expanded, Profile::REFERENCE).is_ok());
    assert!(check(&packed, Profile::REFERENCE).is_ok());
    for profile in [Profile::SPLIT_F32, Profile::W16_BODY_KV_Q16, Profile::W8_BODY_KV_Q8] {
        assert!(check(&expanded, profile).is_err(), "{profile}");
        assert!(check(&packed, profile).is_err(), "{profile}");
    }
    // `kv-layers` needs a Q16 or Q4Rot cache, whatever the layouts.
    assert!(check(&layered, Profile::W16_BODY_KV_Q16).is_ok());
    for profile in [Profile::REFERENCE, Profile::SPLIT_F32, Profile::W8_BODY_KV_Q8] {
        assert!(check(&layered, profile).is_err(), "{profile}");
    }
}
#[test]
fn phase_packing_is_opt_in_and_rejects_incompatible_dispatch() {
    let legacy: RunnerConfig = serde_json::from_str(r#"{"threads":2,"batch_size":4}"#).unwrap();
    assert_eq!(legacy.weight_layout, WeightLayout::Unpacked);
    assert!(
        RunnerConfig {
            backend: Backend::Scalar,
            weight_layout: WeightLayout::PhasePacked,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    if crate::kernels::Simd::Avx2.validate().is_ok() {
        for backend in [Backend::Auto, Backend::Avx2] {
            for batch_size in [1, 2, 4, 8] {
                assert!(
                    RunnerConfig {
                        backend,
                        batch_size,
                        weight_layout: WeightLayout::PhasePacked,
                        ..Default::default()
                    }
                    .validate()
                    .is_ok()
                );
            }
        }
        assert!(
            RunnerConfig {
                batch_size: 9,
                weight_layout: WeightLayout::PhasePacked,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
    }
}
