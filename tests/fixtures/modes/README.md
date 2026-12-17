# Mode fixtures

The first 300 tokens each mode generates on the journal page
(`artifacts/corpus/v3/3f294b5e60a0c2d4/canonical-rgb.png`, 6,544 input
tokens) under the automatic configuration, recorded with the CLI:

```sh
focr --model artifacts/model --mode near-exact --json run <page> --max-new-tokens 300
focr --model artifacts/model --mode fast --json run <page> --max-new-tokens 300
focr --model artifacts/packed --mode w4 --verify-model-file --json run <page> --max-new-tokens 300
```

`token_ids` is the result's `token_ids`; `overlay_sha256` is the SHA-256 of
`artifacts/model/w8-gptq.safetensors` for `fast` or `w4_artifact_sha256` from
`artifacts/packed/falcon-ocr-v1.5-int4-qat-g32.safetensors` for experimental
`w4`; `prefill` records the kernels the recording host plans (near-exact
`avx512-wide-static` attention with `panel-avx2` projections; fast and `w4`
`bf16-static` with `panel-i16-vnni`). The near-exact tokens were recorded with
`avx512-wide`, the online softmax; when the static softmax became near-exact's
default, only the record of its kernels changed, since the static tiles give
the same 300 tokens. `tests/modes.rs` reproduces `near-exact` and `fast` from
the checkpoint loader and `w4` from its standalone packed file (including a
`write_packed` metadata/digest round-trip and W4 draft-head speculation
parity). The tokens hold only
for those prefill kernels, so the gate first compares this host's planned
prefill with the fixture's, by the kinds the library's book-resume API
compares (the AVX2 and AVX-512 FP32 tiles count as one, and so do the VNNI
and AVX2 INT16 panels). A mismatch fails the gate and reports both plans. Set
`FALCON_OCR_ALLOW_FIXTURE_KERNEL_SKIP=1` to explicitly allow skipping that
mode's token comparison. It still verifies the model profile and overlay
digest. Regenerate a fixture only when a mode's numerics change on purpose,
and say so in the commit.
