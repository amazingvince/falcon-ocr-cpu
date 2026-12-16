//! Tests of the advice that fetches model files by hand.
use std::path::Path;

use super::*;
use crate::{
    Model,
    auto::{MissingModel, ModelRequest, resolve_weights},
};

/// Every error message about a missing model file that the library gives
/// without a model, for the folder `dir` (which holds nothing at first):
/// each mode's missing model, the checkpoint's missing config, the overlays
/// that apply to a checkpoint the folder lacks, and fast and w4 mode beside
/// a checkpoint without their quantized weights.
fn advice(dir: &Path) -> Vec<String> {
    let resolved = |request: ModelRequest<'_>| format!("{:#}", resolve_weights(&request).unwrap_err());
    let base = ModelRequest {
        model_dir: dir,
        ..ModelRequest::default()
    };
    let overlay = dir.join("overlay.safetensors");
    let mut messages: Vec<String> = [
        None,
        Some(Mode::Exact),
        Some(Mode::NearExact),
        Some(Mode::Fast),
        Some(Mode::W4),
    ]
    .into_iter()
    .map(|mode| {
        MissingModel {
            mode,
            dir: dir.to_path_buf(),
        }
        .to_string()
    })
    .collect();
    messages.push(resolved(ModelRequest {
        mode: Some(Mode::Fast),
        w8_artifact: Some(&overlay),
        ..base.clone()
    }));
    messages.push(resolved(ModelRequest {
        w4_artifact: Some(&overlay),
        ..base.clone()
    }));
    std::fs::write(dir.join(Model::CHECKPOINT), b"stub").unwrap();
    messages.push(resolved(base.clone()));
    std::fs::write(
        dir.join(Model::CHECKPOINT_CONFIG),
        include_str!("../../tests/fixtures/model-config.json"),
    )
    .unwrap();
    for mode in [Mode::Fast, Mode::W4] {
        messages.push(resolved(ModelRequest {
            mode: Some(mode),
            ..base.clone()
        }));
    }
    messages
}

/// No message gives an `hf download` command without the pinned revision,
/// or names the repository other than in such a command, and every command
/// quotes its folder for the shell.
#[test]
fn every_download_command_is_pinned_and_quoted() {
    let temporary = tempfile::tempdir().unwrap();
    let dir = temporary.path().join("a folder");
    std::fs::create_dir(&dir).unwrap();
    let messages = advice(&dir);
    assert_eq!(messages.len(), 10);
    let mut commands = 0;
    for message in &messages {
        let pinned = format!("hf download {REPO} ");
        assert_eq!(
            message.matches(REPO).count(),
            message.matches(&pinned).count(),
            "{message}"
        );
        for command in message.split(&pinned).skip(1) {
            commands += 1;
            let revision = format!(" --revision {REVISION} --local-dir {}", quoted(&dir));
            assert!(command.contains(&revision), "{message}");
        }
        for command in message.split("python scripts/fetch_reference.py").skip(1) {
            commands += 1;
            assert!(command.starts_with(&format!(" --output {}", quoted(&dir))), "{message}");
        }
    }
    // Every message gives at least one command.
    assert!(commands >= messages.len(), "{messages:#?}");
}

/// The checkpoint's command names the folder as a shell word, as the
/// `hf download` command does.
#[test]
fn the_checkpoint_command_quotes_its_folder() {
    assert_eq!(
        fetch_reference_command(Path::new("artifacts/model")),
        "python scripts/fetch_reference.py --output artifacts/model"
    );
    let spaced = Path::new("my models");
    assert!(fetch_reference_command(spaced).ends_with(&quoted(spaced)));
    assert_ne!(quoted(spaced), "my models");
}
