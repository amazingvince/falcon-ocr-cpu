"""Fixed crossover contract. Importing this module performs no I/O or execution."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from crossover_sources import (ROOT, SHARED_SOURCES, PRODUCTION_MODEL_SHA, PRODUCTION_KERNELS_SHA,
                               require, sha, resolve, read_bound, write_new,
                               check_source_inventory, check_bound_files)

KIND = "fp32-frozen-state-crossover-v1"
PINS = {
    "gpu_trace": ("artifacts/reference/smoke-fp32/trace.safetensors", "30dca24da26b6a42b5f6e65c0f0a3efd02f845c54710ddb626e624b32c4395d4"),
    "cpu_trace": ("artifacts/cpu/smoke-trace-sinks-pairwise.safetensors", "e2dad223ab7afc252a4a02e6294848ce17258ee0aad76dbd56f441af5fd85309"),
    "policy": ("reference/tolerances-smoke-fp32-v1.json", "8f6382a4386b15f76e6984679208a44d0fa644b9d55a21ce579bbb26e0bfbe1c"),
}
METADATA = {
    "gpu_metadata": "artifacts/reference/smoke-fp32/metadata.json",
    "cpu_metadata": "artifacts/cpu/smoke-trace-sinks-pairwise.json",
    "model_manifest": "artifacts/model/artifact-manifest.json",
    "baseline_comparison": "reference/windows-rust-smoke-fp32-sinks-pairwise.json",
}
MODEL_REVISION = "fe757d59ecd79d4d68760162306a70a015761ad9"
WEIGHTS_SHA = "3df91e403dc48794bf1c48511e75c3508b1cc52df599dcc15f1080d46101ab16"
RUNTIME = {
    "precision": "fp32", "rows": 144, "dim": 768, "heads": 16,
    "kv_heads": 8, "head_dim": 64, "ffn_dim": 2304,
    "layer": 8, "next_layer": 9, "gpu_cache_capacity": 256,
    "rust_cache_capacity": 161, "rust_threads": 4, "rust_backend": "avx2",
    "tf32": False, "flex_float32_precision": "ieee", "compiled_blocks": False,
}
STAGES = {
    "input": [144, 768],
    "layer.8.attention_norm": [144, 768], "layer.8.qkv": [144, 2048],
    "layer.8.q": [144, 16, 64], "layer.8.k": [144, 16, 64],
    "layer.8.v": [144, 16, 64], "layer.8.attention": [144, 1024],
    "layer.8.wo": [144, 768], "layer.8.attention_residual": [144, 768],
    "layer.8.ffn_norm": [144, 768], "layer.8.w13": [144, 4608],
    "layer.8.gate": [144, 2304], "layer.8.w2": [144, 768],
    "layer.8.hidden": [144, 768], "layer.9.attention_norm": [144, 768],
    "layer.9.qkv": [144, 2048], "layer.9.v": [144, 16, 64],
}
CONTROL_STAGES = ["layer.8.q", "layer.8.k", "layer.8.v", "layer.8.attention",
                  "layer.8.hidden", "layer.9.v"]
REQUIRED_SOURCES = {
    *SHARED_SOURCES,
    "Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "src/lib.rs", "src/model.rs",
    "src/kernels.rs", "src/config.rs", "src/trace.rs", "src/numerical_diagnostics.rs",
    "src/model_diagnostics.rs", "tools/build_windows.ps1", "scripts/export_reference.py",
    "scripts/reference_preflight.py", "scripts/fetch_reference.py", "requirements/reference-lock.txt",
    "reference/manifest.json",
    *{"experiments/fp32_crossover/" + name for name in (
        "contract.py", "adapter.py", "rust_arm.rs", "capture.py", "compare.py", "export_gpu.py",
        "test_source.py", "README.md", "SOURCE_REVIEW_NOTES.md")},
}


def validate_plan(plan, *, check_files=True):
    require(plan.get("kind") == KIND and plan.get("runtime") == RUNTIME, "Wrong crossover scope/runtime")
    require(plan.get("stages") == STAGES and plan.get("control_stages") == CONTROL_STAGES, "Stage/control scope changed")
    require(plan.get("model_directory") == "artifacts/model", "Wrong checkpoint directory")
    require(plan.get("original_state_key") == "layer.7.hidden"
            and plan.get("original_state_shape") == [144, 768]
            and plan.get("branches") == {"gpu": ["gpu_state", "cpu_state"], "rust": ["cpu_state"]},
            "Wrong entry-state or branch scope")
    require(set(plan.get("inputs", {})) == set(PINS) | set(METADATA), "Input role inventory differs")
    for role, (path, digest) in PINS.items():
        require(plan["inputs"][role] == {"path": path, "sha256": digest}, "Wrong fixed input: " + role)
    for role, path in METADATA.items():
        require(plan["inputs"][role]["path"] == path, "Wrong metadata path: " + role)
    check_source_inventory(plan, REQUIRED_SOURCES)
    if not check_files:
        return
    check_bound_files(plan)
    metadata = {role: read_bound(resolve(entry["path"]), entry["sha256"])
                for role, entry in plan["inputs"].items() if role in METADATA}
    gpu, cpu, baseline, manifest = (metadata[k] for k in ("gpu_metadata", "cpu_metadata", "baseline_comparison", "model_manifest"))
    require(gpu["trace_sha256"] == PINS["gpu_trace"][1] and gpu["precision"] == "fp32"
            and gpu["tf32"] is False and gpu["flex_float32_precision"] == "ieee"
            and gpu["prefix_length"] == 144 and gpu["cache_capacity"] == 256
            and gpu["compiled_blocks"] is False, "Historical GPU fixture contract differs")
    require(cpu["precision"] == "fp32" and cpu["teacher_forced"] is True
            and cpu["input_tokens"] == 144 and cpu["output_tokens"] == 17
            and cpu["backend"] == "rust-gemm/avx2", "Historical CPU fixture contract differs")
    require(baseline["reference_sha256"] == PINS["gpu_trace"][1]
            and baseline["candidate_sha256"] == PINS["cpu_trace"][1]
            and baseline["compared_tensors"] == 1904 and len(baseline["failures"]) == 10,
            "Wrong frozen original comparison")
    require(manifest["model_revision"] == gpu["model_revision"] == MODEL_REVISION
            and manifest["weights_sha256"] == gpu["weights_sha256"] == WEIGHTS_SHA,
            "Wrong pinned model")
    for name, item in manifest["files"].items():
        path = resolve("artifacts/model/" + name)
        require(path.stat().st_size == item["bytes"] and sha(path) == item["sha256"], "Changed model asset: " + name)
