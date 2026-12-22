#!/usr/bin/env bash
# Create the project's conda env on the cluster. Run on the LOGIN node (it has internet), from the
# project root:   bash cluster/setup_env.sh
#
# Downloads (~3 GB): Python 3.11 (conda-forge), torch 2.14.1+cu126 & torchvision 0.29.1+cu126
# (https://download.pytorch.org/whl/cu126, incl. NVIDIA CUDA libraries), packages in requirements-cluster.txt (PyPI).
# Why torch 2.14.1+cu126 and not 2.16.0 (laptop)? 2.16.0 is only built for CUDA 13.2 (needs driver >= 580);
# the GPU nodes have driver 570.86.10 (max CUDA 12.8). 2.14.1 is the newest build for this driver.
set -eo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BASE="$(dirname "$ROOT")"
ENV="$BASE/envs/vljepa"
CACHE="$BASE/vljepa-cache"
mkdir -p "$CACHE/huggingface" "$CACHE/pip" "$CACHE/torch" "$ROOT/results/logs" "$ROOT/results/raw"

module load anaconda3-2024
eval "$(conda shell.bash hook)"

if [ ! -d "$ENV" ]; then
  echo ">>> creating conda env at $ENV (conda-forge only)"
  conda create -y -p "$ENV" -c conda-forge --override-channels python=3.11
fi
# env-only variables: active only while this env is active
conda env config vars set -p "$ENV" HF_HOME="$CACHE/huggingface" PIP_CACHE_DIR="$CACHE/pip" TORCH_HOME="$CACHE/torch"
conda deactivate 2>/dev/null || true
conda activate "$ENV"

echo ">>> installing torch 2.14.1+cu126"
python -m pip install "torch==2.14.1" "torchvision==0.29.1" --index-url https://download.pytorch.org/whl/cu126
echo ">>> installing project packages (same versions as laptop)"
python -m pip install -r "$ROOT/requirements-cluster.txt"
python -m pip freeze > "$ROOT/requirements-cluster-frozen.txt"

python - <<'EOF'
import torch, transformers, sentence_transformers, os
print("torch", torch.__version__, "| built for CUDA", torch.version.cuda, "| cuda available here:", torch.cuda.is_available(),
      "(False is expected on the login node)")
print("transformers", transformers.__version__, "| sentence-transformers", sentence_transformers.__version__)
print("HF_HOME =", os.environ.get("HF_HOME"))
EOF
echo ">>> setup done. Exact versions saved to requirements-cluster-frozen.txt"
