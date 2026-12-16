//! `doctor --load` and `eval doctor --load` load what the run would load:
//! the files of `artifacts/packed` (checked with `--verify-model-file`) and
//! the checkpoint of `artifacts/model` under the research loader options.
//! Every test needs those files, so all are ignored: run them with
//! `--ignored --test-threads=1`.
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

/// The published w4 file: small enough to copy, and a mode of its own.
const W4_FILE: &str = "falcon-ocr-v1.5-int4-qat-g32.safetensors";

fn cli() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_focr"));
    command
        .env("CUDA_VISIBLE_DEVICES", "-1")
        .args(["--no-config", "--offline"]);
    command
}

/// A folder holding `file`, the tokenizer and the config of
/// `artifacts/packed`, with the last byte of the file (a tensor byte) flipped
/// when `corrupt`.
fn packed_copy(folder: &Path, corrupt: bool) -> PathBuf {
    let source = Path::new("artifacts/packed");
    fs::create_dir_all(folder).unwrap();
    for name in ["tokenizer.json", "tokenizer_config.json", "config.json", W4_FILE] {
        fs::copy(source.join(name), folder.join(name)).unwrap();
    }
    let file = folder.join(W4_FILE);
    if corrupt {
        let mut bytes = fs::read(&file).unwrap();
        *bytes.last_mut().unwrap() ^= 0xFF;
        fs::write(&file, bytes).unwrap();
    }
    file
}

/// `focr` with `args`, which must start with its global flags.
fn run(args: &[&str]) -> Output {
    cli().args(args).output().unwrap()
}

#[test]
#[ignore = "needs artifacts/packed (the published w4 file)"]
fn both_doctors_check_the_model_file_s_tensor_digests_when_asked() {
    let temporary = tempfile::tempdir().unwrap();
    let intact = packed_copy(&temporary.path().join("intact"), false);
    let corrupt = packed_copy(&temporary.path().join("corrupt"), true);
    for (file, valid) in [(&intact, true), (&corrupt, false)] {
        let file = file.to_str().unwrap();
        for (doctor, flags) in [
            ("focr doctor", &["--mode", "w4", "--model-file", file][..]),
            ("focr eval doctor", &["eval", "--model-file", file][..]),
        ] {
            let command = |verify: bool| {
                let mut args = flags.to_vec();
                if verify {
                    args.push("--verify-model-file");
                }
                args.extend(["doctor", "--load", "--text"]);
                run(&args)
            };
            // Without the flag the file loads whatever its tensors hold.
            let unchecked = command(false);
            assert!(
                unchecked.status.success(),
                "{doctor}: {}",
                String::from_utf8_lossy(&unchecked.stderr)
            );
            let checked = command(true);
            let stderr = String::from_utf8_lossy(&checked.stderr);
            if valid {
                assert!(checked.status.success(), "{doctor}: {stderr}");
                assert!(String::from_utf8_lossy(&checked.stdout).contains("load: "));
            } else {
                assert!(!checked.status.success(), "{doctor} loaded a corrupt file");
                assert!(stderr.contains("packed tensor digest mismatch"), "{doctor}: {stderr}");
            }
        }
    }
}
