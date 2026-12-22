#!/usr/bin/env bash
# Print the state of the node at the start of a job, for the measurement log:
# which GPU we got, its clocks/power/temperature, and WHICH OTHER JOBS share the node (noise source).
echo "===== node record: $(date -Is) ====="
echo "job=$SLURM_JOB_ID node=$SLURMD_NODENAME CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "cpus reserved (SLURM_CPUS_PER_TASK)=$SLURM_CPUS_PER_TASK  OMP_NUM_THREADS=$OMP_NUM_THREADS  cores usable by this job=$(nproc)"
nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.max.sm --format=csv
echo "--- other jobs on this node ---"
squeue -w "$SLURMD_NODENAME" -o "%.10i %.12u %.20j %.5C %.12b %.10M" 2>&1
echo "--- software ---"
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cudnn', torch.backends.cudnn.version(), '| transformers', transformers.__version__)"
echo "==================================="
