#!/bin/bash
# Phase 12.5c: re-measure the compiled/static generation blocks (configs/experiments_v2b.yaml, 80 configs, ~3-4 h).
# Submit from the project root, one job at a time:   sbatch cluster/sweep_v2.sbatch
# Resubmit the SAME command if it stops: --resume skips configurations already in results/raw/v2/sweep_v2b.csv.
# Preflight (stops the job before any measurement if it fails):
#   0. a gcc/clang C compiler in $CC (Triton cannot use nvhpc's nvc)
#   1. Triton importable (needed by torch.compile on GPU)
#   2. tests/test_optimized.py on the GPU: compiled / CUDA-graph encoder and compiled generation match eager
#SBATCH --job-name=vljepa-sweep-v2b
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=results/logs/sweep_v2b_%j.out
set -eo pipefail
cd "${VLJEPA_PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
export HF_HUB_OFFLINE=1
source cluster/env.sh
bash cluster/record_node.sh
nvidia-smi --query-gpu=clocks.applications.graphics,clocks.max.sm --format=csv   # locked clocks? (admin setting)

echo ">>> preflight 0: C compiler for Triton (must be gcc/clang, not nvc)"
case "$(basename "${CC:-none}")" in
  gcc*|clang*|cc) echo "CC=$CC"; "$CC" --version | head -n 1 ;;
  *) echo "ERROR: CC='${CC:-unset}' is not gcc/clang and no gcc was found on this node -> torch.compile cannot work."; exit 1 ;;
esac
echo ">>> preflight 1: triton"
python -c "import triton, torch; print('triton', triton.__version__, '| torch', torch.__version__)"
echo ">>> preflight 2: optimised-variant correctness on GPU"
srun python -m pytest tests/test_optimized.py -v -p no:cacheprovider --device cuda

mkdir -p results/raw/v2
srun python scripts/run_experiment.py --config configs/experiments_v2b.yaml --device cuda \
     --out results/raw/v2/sweep_v2b.csv --resume "$@"
bash cluster/record_node.sh
