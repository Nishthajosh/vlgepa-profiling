# Source this file (do not run it):   source cluster/env.sh
# Loads conda from the cluster module system and activates the project env.
# Layout (created by cluster/setup_env.sh), relative to the folder that CONTAINS the project:
#   <base>/vljepa-profiling      this repository
#   <base>/envs/vljepa           conda env (Python 3.11, torch 2.14.1+cu126)
#   <base>/vljepa-cache          Hugging Face / pip / torch caches (set as env-only variables)
VLJEPA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLJEPA_BASE="$(dirname "$VLJEPA_ROOT")"
VLJEPA_ENV="$VLJEPA_BASE/envs/vljepa"
module load anaconda3-2024
eval "$(conda shell.bash hook)"
conda activate "$VLJEPA_ENV"
export PYTHONPATH="$VLJEPA_ROOT${PYTHONPATH:+:$PYTHONPATH}"
