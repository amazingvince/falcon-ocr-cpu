"""Source inventory and byte-identity checks for saved crossover plans."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PRODUCTION_MODEL_SHA = "a048d6d618fc800c8331cb1d8eae51ced65d813d93784391b65c77c02cfd2fe6"
PRODUCTION_KERNELS_SHA = "19f1f18e164fffcab63dd1d747aae76f3a4a75dfcc15edebacd46b5dc32f7f16"
SHARED_SOURCES = (
    "research/gpu-reference/scripts/crossover_sources.py",
    "research/gpu-reference/scripts/crossover_cli.py",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            digest.update(part)
    return digest.hexdigest()


def read_bound(path, digest):
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, "Changed JSON: " + str(path))
    return json.loads(raw)


def resolve(relative):
    path = (ROOT / relative).resolve()
    require(not Path(relative).is_absolute() and path.is_relative_to(ROOT), "Expected project-relative path")
    return path


def write_new(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def check_source_inventory(plan, required_sources):
    require(required_sources <= set(plan["source_sha256"]), "Incomplete source closure")
    require(plan["source_sha256"].get("src/model.rs") == PRODUCTION_MODEL_SHA, "Production model changed")
    require(plan["source_sha256"].get("src/kernels.rs") == PRODUCTION_KERNELS_SHA, "Production kernels changed")


def check_bound_files(plan):
    for entry in plan["inputs"].values():
        require(sha(resolve(entry["path"])) == entry["sha256"], "Changed input: " + entry["path"])
    for name, digest in plan["source_sha256"].items():
        require(sha(resolve(name)) == digest, "Changed source: " + name)
