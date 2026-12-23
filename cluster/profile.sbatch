#!/bin/bash
# Phase 9: deep profiling of presets P1-P6 on ONE L40S (PyTorch Profiler + Nsight Systems).
# Submit from the project root ONLY AFTER the sweep has finished (profiling next to the sweep would disturb it):
#   sbatch cluster/profile.sbatch                 # all presets
#   sbatch cluster/profile.sbatch P1 P3           # only some presets
# Output per preset: results/profiles/<P>/  (component_summary.csv, top_ops_*.csv, trace_end_to_end.json,
#   timeline.nsys-rep, stats_*.csv, stats.txt, meta_*.json). View timelines on the login node: nsys-ui <file>
#SBATCH --job-name=vljepa-profile
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/profile_%j.out
set -eo pipefail
cd "${VLJEPA_PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
export HF_HUB_OFFLINE=1
source cluster/env.sh
module load nvhpc-25.1           # provides nsys (Nsight Systems 2024.7)
bash cluster/record_node.sh
nsys --version

PRESETS=("$@"); [ ${#PRESETS[@]} -eq 0 ] && PRESETS=(P1 P2 P3 P4 P5 P6)
FAILED=()
for P in "${PRESETS[@]}"; do
  OUT="results/profiles/$P"; mkdir -p "$OUT"
  echo; echo "################ $P : PyTorch Profiler ################"
  srun python scripts/profile_deep.py --preset "$P" --mode torch --device cuda --out "$OUT" || FAILED+=("$P-torch")

  echo; echo "################ $P : Nsight Systems ################"
  # --sample=none / --cpuctxsw=none: CPU sampling often needs extra permissions on clusters; GPU/NVTX tracing does not.
  # --capture-range=cudaProfilerApi: record only between torch.cuda.profiler.start()/stop() (after warm-up).
  if srun nsys profile --trace=cuda,nvtx,cublas,cudnn --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true \
        -o "$OUT/timeline" python scripts/profile_deep.py --preset "$P" --mode nsys --device cuda --out "$OUT"; then
    nsys stats --force-export=true --report cuda_gpu_kern_sum,nvtx_sum,cuda_api_sum --format csv \
         --output "$OUT/stats" "$OUT/timeline.nsys-rep" || FAILED+=("$P-stats")
    nsys stats --report cuda_gpu_kern_sum,nvtx_sum "$OUT/timeline.nsys-rep" > "$OUT/stats.txt" 2>&1 || true
    head -40 "$OUT/stats.txt"
  else
    FAILED+=("$P-nsys")
  fi
done
bash cluster/record_node.sh
echo; echo "=== profile job finished; failed steps: ${FAILED[*]:-none} ==="
