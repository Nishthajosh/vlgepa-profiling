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

# CPU threads = CPUs SLURM reserved for this job (--cpus-per-task). Without this, PyTorch/NumPy start one
# thread per core they can SEE (64 on these nodes) on only the few cores we reserved -> threads fight,
# CPU-side work (tokenisation, kernel launches) slows down and timings get noisier.
# Outside a job (login node) SLURM_CPUS_PER_TASK is unset -> 4.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1        # print progress lines immediately (otherwise logs update in ~4 KB bursts)
# CUDA_VISIBLE_DEVICES is set by SLURM to the allocated GPU and is deliberately left untouched.

# C compiler for torch.compile / Triton: on first use Triton builds a small C helper with $CC.
# The nvhpc module (loaded for nsys, or left loaded in a login shell and copied into the job by sbatch)
# sets CC=nvc, which rejects gcc options (-Wno-psabi) -> every compiled mode fails. Prefer GNU gcc.
if command -v gcc >/dev/null 2>&1; then
    export CC="$(command -v gcc)"
    command -v g++ >/dev/null 2>&1 && export CXX="$(command -v g++)"
fi
