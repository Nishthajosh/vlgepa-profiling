#!/bin/bash
# Run VL-JEPA on a real video on one GPU. Submit from the project root. Arguments after the script name
# replace the default ones (same pattern as the reference script):
#   sbatch cluster/infer.sbatch                                            # classify the sample clip
#   sbatch cluster/infer.sbatch --mode classify --video examples/sample.webm \
#          --candidates "playing guitar" "cooking" "a train arriving" --timing
#   sbatch cluster/infer.sbatch --mode decode --query "Describe the video." --frames 16
# Site settings can be given at submission, so this file needs no editing:
#   sbatch --partition=gpu --cpus-per-task=8 --time=00:15:00 cluster/infer.sbatch ...
# Prerequisites (login node): cluster/setup_env.sh, cluster/download_models.sh, examples/fetch_sample.sh
#SBATCH --job-name=vljepa-infer
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=results/logs/infer-%x-%j.out
set -eo pipefail
cd "${VLJEPA_PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
export HF_HUB_OFFLINE=1          # GPU nodes have no internet
source cluster/env.sh           # conda env; OMP/MKL threads = SLURM_CPUS_PER_TASK; CUDA_VISIBLE_DEVICES untouched

if [ $# -eq 0 ]; then
    set -- --mode classify --video examples/sample.webm \
           --candidates "playing guitar" "playing basketball" "cooking" "a train arriving" --timing
fi
bash cluster/record_node.sh
srun python scripts/infer.py --device cuda "$@"
