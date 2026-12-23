#!/bin/bash
# Phase 9.6: can we read GPU performance counters with Nsight Compute (ncu)?
# The GPU nodes report RmProfilingAdminOnly: 1, which normally blocks ncu for non-admin users.
# This job profiles ONE tiny matmul kernel. Look at the last line of the log:
#   "NCU_PROBE: ALLOWED"  -> counters readable, ncu profiling can be planned
#   "NCU_PROBE: BLOCKED"  -> ERR_NVGPUCTRPERM; stop and report (fallback roofline from profiler FLOPs + times)
#SBATCH --job-name=vljepa-ncu-probe
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=results/logs/ncu_probe_%j.out
set -o pipefail
cd "${VLJEPA_PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
source cluster/env.sh
module load nvhpc-25.1
ncu --version
cat /proc/driver/nvidia/params 2>/dev/null | grep -i RmProfilingAdminOnly
srun ncu --set basic --launch-count 1 python -c "
import torch
a = torch.randn(1024, 1024, device='cuda')
torch.cuda.synchronize(); (a @ a); torch.cuda.synchronize(); print('matmul done')
" 2>&1 | tee results/logs/ncu_probe_output.txt
if grep -q "ERR_NVGPUCTRPERM" results/logs/ncu_probe_output.txt; then
  echo "NCU_PROBE: BLOCKED (ERR_NVGPUCTRPERM - performance counters restricted to admins)"
elif grep -qiE "Section: GPU Speed Of Light|SOL|Duration" results/logs/ncu_probe_output.txt; then
  echo "NCU_PROBE: ALLOWED"
else
  echo "NCU_PROBE: UNCLEAR - paste the full log"
fi
