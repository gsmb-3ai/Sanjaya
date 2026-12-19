#!/usr/bin/env bash
# Build Sanjaya submission bundles the official way and run every README pre-submission check.
#
#   bash scripts/release_sanjaya.sh            # small + main bundles
#   bash scripts/release_sanjaya.sh --small    # small only
#
# Produces dist/sanjaya-<track>-<YYYYMMDD-HHMM>UTC.zip (never overwrites) and appends a line per
# bundle to dist/RELEASES.md (timestamp, track, sha256, checks). A bundle is only kept if ALL
# local checks pass:
#   1. artifacts are final (no DUMMY/PRELIMINARY marker) and unit tests pass (if a tests/ dir exists);
#   2. built with the starter kit's own scripts/build.py from a temporary copy (kit untouched);
#   3. layout: solution.py at the root, small.txt only for the small track, nothing nested wrongly;
#   4. nothing forbidden: data/labels, weights, __pycache__/caches, credentials, network code;
#   5. only runtime libraries imported (torch, transformers, numpy, joblib, sklearn, pandas, stdlib);
#   6. starter-kit scripts/run_local.py on val-sample: coverage 1.0 and 0 invalid, identical on
#      two runs (determinism of the contract check).
# The GPU end-to-end test (real models, competition torch, repeated-run determinism) is separate:
# run the starter kit's ingestion on a GPU machine with the competition image (see README.md).
#
# Configuration (environment variables):
#   SANJAYA_STARTER_KIT  path to a checkout of the competition starter kit ("getting-started"),
#                        which provides scripts/build.py and scripts/run_local.py
#                        (default: third_party/getting-started under the release root; not redistributed here)
#   SANJAYA_DIST_DIR     where bundles and RELEASES.md are written (default: dist/ under the release root)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KIT="${SANJAYA_STARTER_KIT:-$ROOT/third_party/getting-started}"
DIST="${SANJAYA_DIST_DIR:-$ROOT/dist}"
[[ -f "$KIT/scripts/build.py" && -f "$KIT/scripts/run_local.py" ]] || { echo "starter kit not found at $KIT (set SANJAYA_STARTER_KIT)" >&2; exit 1; }
SRC="$ROOT/solutions/sanjaya"
STAMP="$(date -u +%Y%m%d-%H%M)UTC"
TRACKS=("small" "main"); [[ "${1:-}" == "--small" ]] && TRACKS=("small")
fail() { echo "RELEASE FAILED: $*" >&2; rm -rf "$KIT/solutions/sanjaya" "$KIT/dist"; exit 1; }

# 1. final artifacts + tests
[[ -e "$SRC/artifacts/DUMMY_ARTIFACTS_README.txt" ]] && fail "artifacts are marked dummy/preliminary"
ls "$SRC"/artifacts/*.joblib >/dev/null 2>&1 || fail "no artifacts"
if [[ -d "$ROOT/tests" ]]; then (cd "$ROOT" && python -m pytest -q tests >/dev/null 2>&1) || fail "unit tests"; fi

mkdir -p "$DIST"
[[ -f "$DIST/RELEASES.md" ]] || printf '| Built (UTC) | Track | File | SHA-256 | Local checks |\n|---|---|---|---|---|\n' > "$DIST/RELEASES.md"

for track in "${TRACKS[@]}"; do
  # 2. official build from a temporary copy
  rm -rf "$KIT/solutions/sanjaya" "$KIT/dist"
  cp -r "$SRC" "$KIT/solutions/sanjaya"; find "$KIT/solutions/sanjaya" -name __pycache__ -prune -exec rm -rf {} +
  flag=(); [[ $track == small ]] && flag=(--small)
  (cd "$KIT" && python scripts/build.py solutions "${flag[@]}" >/dev/null 2>&1) || fail "official build.py ($track)"
  built=$(ls "$KIT"/dist/solution-sanjaya*.zip | head -1)
  out="$DIST/sanjaya-$track-$STAMP.zip"
  [[ -e "$out" ]] && fail "$out exists (refusing to overwrite)"
  cp "$built" "$out"
  rm -rf "$KIT/solutions/sanjaya" "$KIT/dist"

  # 3. layout
  names=$(unzip -Z1 "$out")
  grep -qx "solution.py" <<<"$names" || fail "solution.py not at the archive root"
  if [[ $track == small ]]; then grep -qx "small.txt" <<<"$names" || fail "small.txt missing"
  else grep -qx "small.txt" <<<"$names" && fail "small.txt present in a main-track bundle"; fi
  grep -vE '^(solution\.py|small\.txt|features\.py|perturb\.py|probe_artifact\.py|artifacts/|artifacts/[A-Za-z0-9_.-]+\.joblib)$' <<<"$names" \
    && fail "unexpected files in the bundle (see above)"

  # 4. forbidden content
  grep -E '__pycache__|\.pyc$|\.parquet$|\.jsonl$|\.npz$|\.safetensors$|\.bin$|\.env$|labels' <<<"$names" && fail "forbidden files"
  code=$(unzip -p "$out" '*.py')
  grep -nE 'requests\.|urllib|http://|https://|socket\.|hf_hub_download|snapshot_download|boto3' <<<"$code" && fail "network code"
  grep -q 'local_files_only=True' <<<"$code" || fail "model loading without local_files_only=True"

  # 5. imports
  bad=$(grep -E '^\s*(import|from) ' <<<"$code" | sed -E 's/^\s*(import|from) +([A-Za-z_][A-Za-z0-9_]*).*/\2/' | sort -u |
        grep -vxE '__future__|features|perturb|probe_artifact|torch|transformers|numpy|joblib|sklearn|pandas|gc|hashlib|json|math|os|pathlib|random|re|sys|time|typing|dataclasses|collections|functools|itertools|warnings|traceback|logging|importlib|contextlib' || true)
  [[ -n "$bad" ]] && fail "imports outside the runtime: $bad"

  # 6. run_local contract check, twice
  tflag=(); [[ $track == small ]] && tflag=(--small)
  r1=$(cd "$KIT" && timeout 1800 python scripts/run_local.py "$out" "${tflag[@]}" 2>/dev/null | python -c "import json,sys; t=sys.stdin.read(); print(json.dumps(json.loads(t[t.index('{'):]), sort_keys=True))")
  r2=$(cd "$KIT" && timeout 1800 python scripts/run_local.py "$out" "${tflag[@]}" 2>/dev/null | python -c "import json,sys; t=sys.stdin.read(); print(json.dumps(json.loads(t[t.index('{'):]), sort_keys=True))")
  python - "$r1" <<'PY' || fail "run_local coverage/invalid check"
import json, sys
r = json.loads(sys.argv[1]); assert r["coverage"] == 1.0 and r["invalid_predictions"] == 0, r
PY
  [[ "$r1" == "$r2" ]] || fail "run_local results differ between runs: $r1 vs $r2"

  sha=$(sha256sum "$out" | cut -d' ' -f1)
  echo "| $STAMP | $track | $(basename "$out") | \`${sha:0:16}…\` | layout ✅ forbidden ✅ imports ✅ run_local ✅ $r1 (×2 identical) |" >> "$DIST/RELEASES.md"
  echo "OK  $out  sha256=${sha:0:16}…  run_local=$r1"
done
echo "All checks passed. Remaining before upload: the GPU end-to-end test (README.md, step 6)."
