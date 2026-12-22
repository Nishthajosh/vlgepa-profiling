#!/bin/bash
# GPU Checkpoint P2.5: run ALL tests on one L40S + a short profile_once sanity check for both systems.
# Submit from the project root:   sbatch cluster/gpu_tests.sbatch
# Log: results/logs/gpu_tests_<jobid>.out
#SBATCH --job-name=vljepa-gputests
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=results/logs/gpu_tests_%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh
export HF_HUB_OFFLINE=1          # GPU nodes have no internet: use only the downloaded cache
export TOKENIZERS_PARALLELISM=false
bash cluster/record_node.sh

echo ">>> pytest on cuda (GPU-only tests included)"
python -m pytest -v -s --device cuda -p no:cacheprovider

echo ">>> profile_once sanity run (NOT a study result: 20 repeats, single config)"
python scripts/profile_once.py --system vljepa   --device cuda --frames 8 --queries 1 --decode-rate 1.0 --max-new-tokens 16 --warmup 5 --repeats 20
python scripts/profile_once.py --system baseline --device cuda --frames 8 --queries 1 --max-new-tokens 16 --warmup 5 --repeats 20
echo ">>> done"
