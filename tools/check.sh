#!/usr/bin/env bash
# Format, lint, unit + integration test, and link gate; `--smoke` also runs the exact-mode smoke
# trace test of tests/modes.rs on the built binary (needs artifacts/model and the fixture).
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
  cargo test --release --locked --test modes -- --ignored the_binary_writes_the_pinned_smoke_trace
fi
