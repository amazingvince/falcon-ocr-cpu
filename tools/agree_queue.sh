#!/usr/bin/env bash
# Run `focr eval agree` arms one after another (one machine job at a time).
#   tools/agree_queue.sh <out-dir> <pages-file> <max-steps> <name>=<profile>[=<w8-artifact>] ...
# Every arm uses the fast prefill exp and the FP32 calibration reference tokens.
# AGREE_BIN names the focr executable [default: ./target/release/focr, else focr.exe].
# AGREE_EXTRA adds runner flags before `agree` (e.g. "--tune decode-exp=exact"); AGREE_ARGS adds `agree`
# arguments after its own (e.g. "--reference-topk fp32-topk.json" to score KL).
# Every arm runs even if an earlier one fails; the exit status is 1 if any arm exited non-zero.
# focr runs with --no-config, so a config file of the user's never reaches an arm.
set -u
out=$1 pages=$2 steps=$3
shift 3
if [[ -n "${AGREE_BIN:-}" ]]; then
  bin="$AGREE_BIN"
elif [[ -x ./target/release/focr ]]; then
  bin=./target/release/focr
else
  bin=./target/release/focr.exe
fi
ref=${AGREE_REFERENCE:-artifacts/phase4/checks/calibration-reference.json}
mkdir -p "$out"
mapfile -t PAGES < <(tr -d '\r' < "$pages")
status=0
for arm in "$@"; do
  IFS='=' read -r name profile artifact <<< "$arm"
  extra=()
  [ -n "${artifact:-}" ] && extra=(--w8-artifact "$artifact")
  rm -f "$out/$name.json"
  start=$(date +%s)
  # AGREE_EXTRA: more runner flags for every arm (e.g. "--tune decode-exp=fast"); AGREE_ARGS: more
  # `agree` arguments (e.g. "--reference-topk <file>").
  # shellcheck disable=SC2086
  "$bin" --no-config eval --exp fast --threads "${AGREE_THREADS:-16}" --backend avx2 --profile "$profile" "${extra[@]}" ${AGREE_EXTRA:-} \
    agree "${PAGES[@]}" --reference "$ref" --max-steps "$steps" --report "$out/$name.json" ${AGREE_ARGS:-} \
    > "$out/$name.stdout" 2> "$out/$name.stderr"
  code=$?
  [ "$code" -ne 0 ] && status=1
  echo "$name exit=$code seconds=$(( $(date +%s) - start )) $(tail -c 200 "$out/$name.stdout")"
done
exit "$status"
