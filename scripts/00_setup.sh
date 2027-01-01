#!/usr/bin/env bash
# Installs everything on the GPU machine (Linux). Safe to run again.
set -euo pipefail
cd "$(dirname "$0")/.."
VOXCPM_COMMIT=300e4260b509066151d623dc9c0aa922cf82232b   # the version these scripts were written for
PY=${PYTHON:-python3}

echo "== 1. Checking the machine"
command -v nvidia-smi >/dev/null || { echo "STOPPED: no NVIDIA GPU driver found."; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
"$PY" -c 'import sys; v=sys.version_info[:2]; sys.exit(0 if v in ((3,10),(3,11)) else "STOPPED: need Python 3.10 or 3.11, found %d.%d. Try: PYTHON=python3.11 bash scripts/00_setup.sh" % v)'
FREE=$(df -Pk . | awk 'NR==2{print int($4/1048576)}')
echo "Free disk: ${FREE} GB"
[ "$FREE" -ge 50 ] || echo "WARNING: less than 50 GB free. Run 1 may not fit."

echo "== 2. Installing packages"
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q torch torchaudio
mkdir -p third_party
[ -d third_party/VoxCPM ] || git clone -q https://github.com/OpenBMB/VoxCPM.git third_party/VoxCPM
git -C third_party/VoxCPM checkout -q "$VOXCPM_COMMIT"
pip install -q -e third_party/VoxCPM
pip install -q -r requirements.txt
python -c 'import torch,sys; ok=torch.cuda.is_available(); print("PyTorch", torch.__version__, "GPU:", torch.cuda.get_device_name(0) if ok else "NOT FOUND"); sys.exit(0 if ok else "STOPPED: PyTorch cannot use the GPU. Update the NVIDIA driver, or install the PyTorch build for your driver from pytorch.org")'

echo "== 3. Checking Hugging Face login"
python - <<'PY'
import sys
from huggingface_hub import HfApi
try:
    HfApi().whoami()
    print("Logged in.")
except Exception:
    sys.exit("STOPPED: not logged in. Run:  source .venv/bin/activate && hf auth login   and then run this again.")
PY

echo "== 4. Downloading models (about 8 GB)"
python - <<'PY'
import yaml
from pathlib import Path
from huggingface_hub import snapshot_download
cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
only = {"whisper": ["*.json", "*.txt", "model.safetensors"]}
for name, repo in cfg["models"].items():
    print(" ", repo)
    snapshot_download(repo, local_dir=Path(cfg["work_dir"]) / "models" / name, allow_patterns=only.get(name))
PY
echo
echo "READY. Next:  source .venv/bin/activate  and then follow README.md"
