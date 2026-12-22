#!/usr/bin/env bash
# Download the 4 pinned models into the project cache. Run on the LOGIN node (GPU nodes have no
# internet), AFTER `hf auth login`, from the project root:   bash cluster/download_models.sh
# Total ~5.7 GB. `original/*` (duplicate checkpoints in Meta's own format: 5.1 GB for V-JEPA 2,
# 2.5 GB for Llama) is excluded - our code never uses it.
# Revisions must match models/common.py (MODELS).
set -eo pipefail
source "$(dirname "$0")/env.sh"
hf auth whoami
hf download facebook/vjepa2-vitl-fpc64-256 --revision b3c1679b7c34d3255ef3547f27c7b226aefab26f --exclude "original/*"
hf download meta-llama/Llama-3.2-1B       --revision 4e20de362430cd3b72f300e6b0f18e50e7166e08 --exclude "original/*"
hf download google/embeddinggemma-300m    --revision 57c266a740f537b4dc058e1b0cda161fd15afa75
hf download HuggingFaceTB/SmolLM2-360M    --revision f8027fd0eaeea54caa13c31d31b9fdc459c38b49
du -sh "$HF_HOME"/hub/models--* 2>/dev/null
echo ">>> all models downloaded to $HF_HOME"
