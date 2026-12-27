# Format, lint, unit + integration test, and link gate; -Smoke also runs the exact-mode smoke
# trace test of tests/modes.rs on the built binary (needs artifacts/model and the fixture).
param([switch]$Smoke)
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
function Run($cmd) { Write-Host "> $cmd"; Invoke-Expression $cmd; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }
Run 'cargo fmt --all -- --check'
if (Get-Command rustdoc-checker -ErrorAction SilentlyContinue) {
    Run 'rustdoc-checker src --strict --mode docs'
} else {
    Write-Host "skipping rustdoc-checker (not installed)"
}
Run 'cargo clippy --release --all-targets --locked -- -D warnings'
Run 'cargo test --release --tests --locked'
Run 'python tools/check_links.py'
if ($Smoke) {
    Run 'cargo test --release --locked --test modes -- --ignored the_binary_writes_the_pinned_smoke_trace'
}
