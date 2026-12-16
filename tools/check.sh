#!/usr/bin/env bash
# Format, lint, unit + integration test, and link gate; `--smoke` also rebuilds the release binary
# and checks the exact-mode smoke trace hash (needs artifacts/model and the fixture).
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-}" == "--smoke" ]]; then
  # Exact mode takes powf, sin, cos, exp and ln from the C maths library, so
  # the trace is pinned per target (tests/modes.rs pins all three traces, for
  # exactly these two). The target is the one cargo builds for: the target
  # triple of CARGO_BUILD_TARGET, else the host of rustc, not what `uname`
  # says. A `build.target` in a Cargo config file is not seen here; it makes
  # cargo write to target/<triple>/release, which the executable check below
  # reports.
  triple="${CARGO_BUILD_TARGET:-$(rustc -vV | sed -n 's/^host: //p')}"
  case "$triple" in
    x86_64-unknown-linux-gnu) expected=659144c9 ;; # glibc
    x86_64-pc-windows-msvc) expected=e2dad223 ;; # the Windows UCRT
    *)
      echo "no smoke trace hash is pinned for $triple" >&2
      exit 1
      ;;
  esac
  exe=target/release/falcon-ocr
  [[ -z "${CARGO_BUILD_TARGET:-}" ]] || exe="target/$CARGO_BUILD_TARGET/release/falcon-ocr"
  [[ "$triple" != *-windows-* ]] || exe="$exe.exe"
fi
cargo fmt --all -- --check
if command -v rustdoc-checker >/dev/null 2>&1; then
  rustdoc-checker src --strict --mode docs
else
  echo "skipping rustdoc-checker (not installed)" >&2
fi
cargo clippy --release --all-targets --locked -- -D warnings
cargo test --release --tests --locked
py=python3
command -v "$py" >/dev/null 2>&1 || py=python
"$py" tools/check_links.py
if [[ "${1:-}" == "--smoke" ]]; then
  cargo build --release --locked --bins
  if [[ ! -x "$exe" ]]; then
    echo "no executable at $exe (does a Cargo config file set build.target? set CARGO_BUILD_TARGET instead)" >&2
    exit 1
  fi
  out="$(mktemp -d)"
  "$exe" --no-config --threads 4 --backend avx2 trace \
    --fixture artifacts/reference/smoke-fp32/trace.safetensors \
    --output "$out/trace.safetensors" --max-new-tokens 17 > /dev/null
  hash="$(sha256sum "$out/trace.safetensors" | cut -c1-8)"
  rm -rf "$out"
  if [[ "$hash" != "$expected" ]]; then
    echo "smoke trace hash $hash, expected $expected" >&2
    exit 1
  fi
  echo "smoke trace ok ($hash)"
fi
