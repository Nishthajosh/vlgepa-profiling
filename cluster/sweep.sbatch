#!/bin/bash
# Phase 8: full sweep (configs/experiments.yaml) on ONE L40S. Submit from the project root:
#   sbatch cluster/sweep.sbatch
#   sbatch cluster/sweep.sbatch --systems vljepa          # optional extra args go to run_experiment.py
# Estimated ~12 GPU-hours with adaptive repeats. If the job stops (time limit, node issue), submit the SAME
# command again: --resume skips configurations already in results/raw/sweep_cuda.csv (status ok/OOM).
# Run ONE sweep job at a time - two of our own jobs on the same node would disturb each other's timings.
#SBATCH --job-name=vljepa-sweep
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=results/logs/sweep_%j.out
set -eo pipefail
cd "${VLJEPA_PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
export HF_HUB_OFFLINE=1          # GPU nodes have no internet
source cluster/env.sh           # conda env; OMP/MKL threads = SLURM_CPUS_PER_TASK
bash cluster/record_node.sh

srun python scripts/run_experiment.py --config configs/experiments.yaml --device cuda \
     --out results/raw/sweep_cuda.csv --resume "$@"
bash cluster/record_node.sh      # node state at the end (clocks, co-located jobs)
