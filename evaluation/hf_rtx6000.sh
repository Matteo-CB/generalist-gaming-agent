#!/usr/bin/env bash
set -euo pipefail

test "$#" -eq 5
dataset="$1"
bundle="$2"
digest="$3"
run="$4"
mode="$5"
work=/work/a20
mkdir -p "$work/bundle" "$work/output"
df -h / /work || true
PY=$(command -v python3 || command -v python)
PIP_BREAK_SYSTEM_PACKAGES=1 "$PY" -m pip install --disable-pip-version-check --quiet 'huggingface_hub==2.5.0' 'playwright==1.52.0' numpy pillow
# Phase 26 reads frames with OpenCV and the HUD with the recognition weights shipped in the RapidOCR wheel
# (its own dependencies are left out: only the weights are used, through onnxruntime).
PIP_BREAK_SYSTEM_PACKAGES=1 "$PY" -m pip install --disable-pip-version-check --quiet opencv-python-headless onnxruntime || true
PIP_BREAK_SYSTEM_PACKAGES=1 "$PY" -m pip install --disable-pip-version-check --quiet --no-deps 'rapidocr-onnxruntime==1.2.3' || true
if ! "$PY" -c "from pathlib import Path; from playwright.sync_api import sync_playwright; pw=sync_playwright().start(); p=Path(pw.chromium.executable_path); pw.stop(); assert p.is_file()" 2>/dev/null; then
  "$PY" -m playwright install chromium
fi
if ! command -v g++ >/dev/null || ! test -f /usr/include/python3.12/Python.h; then
  apt-get -qq update
  apt-get -qq install --no-install-recommends -y g++ python3.12-dev ninja-build
fi
test -f /usr/include/python3.12/Python.h
"$PY" - "$dataset" "$bundle" "$digest" <<'PY'
import hashlib, os, sys, tarfile
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

repo, name, expected = sys.argv[1:]
if not os.environ.get("HF_TOKEN") or HfApi().repo_info(repo, repo_type="dataset").private is not True:
    raise ValueError("The benchmark bundle must be read from its private dataset")
path = Path(hf_hub_download(repo, name, repo_type="dataset"))
if hashlib.file_digest(path.open("rb"), "sha256").hexdigest() != expected:
    raise ValueError("HF Job bundle digest mismatch")
with tarfile.open(path) as tar:
    tar.extractall("/work/a20/bundle", filter="data")
PY
args=()
if [[ "$mode" == smoke ]]; then
  args+=(--smoke)
elif [[ "$mode" != duel ]]; then
  exit 2
fi
exec "$PY" -u "$work/bundle/bench_hf_rtx6000.py" --private-repo "$dataset" --run-id "$run" "${args[@]}"
