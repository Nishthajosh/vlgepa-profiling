#!/bin/bash
# Phase 12.5: diagnose slow compiled generation (scripts/diagnose_compile.py). ~20-30 min on one L40S.
# Submit from the project root, once:   sbatch cluster/diag_compile.sbatch
#SBATCH --job-name=vljepa-diag-compile
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=results/logs/diag_compile_%j.out
set -eo pipefail
cd "${VLJEPA_PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
export HF_HUB_OFFLINE=1
source cluster/env.sh
bash cluster/record_node.sh

echo ">>> preflight: C compiler + triton"
case "$(basename "${CC:-none}")" in
  gcc*|clang*|cc) echo "CC=$CC"; "$CC" --version | head -n 1 ;;
  *) echo "ERROR: CC='${CC:-unset}' is not gcc/clang -> torch.compile cannot work."; exit 1 ;;
esac
python -c "import triton, torch; print('triton', triton.__version__, '| torch', torch.__version__)"
echo ">>> preflight: optimised-variant correctness on GPU (incl. persistent static cache, Phase 12.5b)"
srun python -m pytest tests/test_optimized.py -v -p no:cacheprovider --device cuda

# Compiler logging: why it recompiles, where the graph breaks, why CUDA graphs are skipped.
export TORCH_LOGS="recompiles,graph_breaks,cudagraphs"
mkdir -p results/raw/diag
srun python scripts/diagnose_compile.py --device cuda --out "results/raw/diag/compile_diag_${SLURM_JOB_ID}.csv" "$@"
bash cluster/record_node.sh
