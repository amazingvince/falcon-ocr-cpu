# Format, lint, unit + integration test, and link gate; -Smoke also rebuilds the release binary
# and checks the exact-mode smoke trace hash (needs artifacts/model and the fixture).
param([switch]$Smoke)
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
function Run($cmd) { Write-Host "> $cmd"; Invoke-Expression $cmd; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }
if ($Smoke) {
    # The trace is pinned per target (tests/modes.rs pins all three traces, for
    # exactly these two): the target triple of CARGO_BUILD_TARGET, else the host
    # of rustc, not the shell's OS. A `build.target` in a Cargo config file is not
    # seen here; it makes cargo write to target/<triple>/release, which the
    # executable check below reports.
    $triple = $env:CARGO_BUILD_TARGET
    if (-not $triple) { $triple = (rustc -vV | Select-String '^host: (.*)$').Matches[0].Groups[1].Value }
    $expected = switch ($triple) {
        'x86_64-unknown-linux-gnu' { '659144c9' }
        'x86_64-pc-windows-msvc' { 'e2dad223' }
        default { Write-Error "no smoke trace hash is pinned for $triple"; exit 1 }
    }
    $exe = if ($env:CARGO_BUILD_TARGET) { "target/$($env:CARGO_BUILD_TARGET)/release/falcon-ocr" } else { 'target/release/falcon-ocr' }
    if ($triple -like '*-windows-*') { $exe = "$exe.exe" }
}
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
    Run 'cargo build --release --locked --bins'
    if (-not (Test-Path $exe)) {
        Write-Error "no executable at $exe (does a Cargo config file set build.target? set CARGO_BUILD_TARGET instead)"
        exit 1
    }
    $out = Join-Path ([System.IO.Path]::GetTempPath()) ([System.IO.Path]::GetRandomFileName())
    New-Item -ItemType Directory -Path $out | Out-Null
    Run "$exe --no-config --threads 4 --backend avx2 trace --fixture artifacts/reference/smoke-fp32/trace.safetensors --output $out/trace.safetensors --max-new-tokens 17 > `$null"
    $hash = (Get-FileHash -Algorithm SHA256 "$out/trace.safetensors").Hash.Substring(0, 8).ToLower()
    Remove-Item -Recurse -Force $out
    if ($hash -ne $expected) { Write-Error "smoke trace hash $hash, expected $expected"; exit 1 }
    Write-Host "smoke trace ok ($hash)"
}
