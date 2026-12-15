#!/usr/bin/env bash
# Format, lint, unit + integration test, and link gate; `--smoke` also rebuilds the release binary
# and checks the exact-mode smoke trace hash (needs artifacts/model and the fixture).
set -euo pipefail
cd "$(dirname "$0")/.."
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
  # Exact mode takes powf, sin, cos, exp and ln from the C maths library, so
  # the trace is pinned per platform (tests/modes.rs pins all three traces).
  case "$(uname -s) $(uname -m)" in
    "Linux x86_64") expected=659144c9 ;; # glibc
    MINGW*" x86_64" | MSYS*" x86_64" | CYGWIN*" x86_64") expected=e2dad223 ;; # the Windows UCRT
    *)
      echo "no smoke trace hash is pinned for $(uname -s) $(uname -m)" >&2
      exit 1
      ;;
  esac
  cargo build --release --locked --bins
  out="$(mktemp -d)"
  target/release/falcon-ocr --no-config --threads 4 --backend avx2 trace \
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
