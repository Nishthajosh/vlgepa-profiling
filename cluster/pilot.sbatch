#!/bin/bash
# GPU Checkpoint P2.6: Phase 8 pilot (4 small configurations) on one L40S.
# Submit from the project root:   sbatch cluster/pilot.sbatch
# Output: results/raw/pilot_cuda.csv ; log: results/logs/pilot_<jobid>.out
#SBATCH --job-name=vljepa-pilot
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=results/logs/pilot_%j.out
set -eo pipefail
cd "${VLJEPA_PROJECT_DIR:-$SLURM_SUBMIT_DIR}"   # project root (override with VLJEPA_PROJECT_DIR)
export HF_HUB_OFFLINE=1          # GPU nodes have no internet: use only the downloaded cache
source cluster/env.sh           # conda env + OMP/MKL threads = SLURM_CPUS_PER_TASK
bash cluster/record_node.sh

srun python scripts/run_experiment.py --config configs/experiments.yaml --pilot --device cuda --out results/raw/pilot_cuda.csv
python - <<'EOF'
import pandas as pd
df = pd.read_csv("results/raw/pilot_cuda.csv")
cols = [c for c in ["system", "frames", "batch", "queries", "decode_rate", "task", "max_new_tokens", "status",
                    "end_to_end__median_ms", "encoder__median_ms", "predictor__median_ms", "y_encoder__median_ms",
                    "decoder__median_ms", "llm_generate__median_ms", "peak_allocated_mb", "energy_j_per_call",
                    "gpu_name", "driver_version", "torch", "node"] if c in df.columns]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
print(df[cols].to_string(index=False))
EOF
