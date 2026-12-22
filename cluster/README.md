# Running on the GPU cluster ("singularity", SLURM, NVIDIA L40S)

Facts (checked 2026-12-22): partition `gpu`, 2 nodes × 4 L40S (48 GB), driver 570.86.10 (max CUDA 12.8),
per-user limit 32 CPUs / 2 GPUs / 5 days, GPUs not shared between jobs (`OverSubscribe=NO`) but nodes are.
GPU nodes have no internet → install and download on the login node. ncu counters are admin-only
(`RmProfilingAdminOnly: 1`).

Folder layout (inside e.g. `~/demoproject/`):
```
vljepa-profiling/   this repo
envs/vljepa/        conda env           (cluster/setup_env.sh)
vljepa-cache/       HF/pip/torch caches (cluster/setup_env.sh)
```

## Steps

1. **Copy the project** (laptop PowerShell; replace `<login-host>`):
   ```powershell
   scp "<archive>" bhatia.tirth@<login-host>:~/demoproject/
   ```
   then on the cluster: `cd ~/demoproject && tar -xzf vljepa-profiling.tgz && cd vljepa-profiling`
2. **Environment** (login node, ~3 GB download): `bash cluster/setup_env.sh`
   If conda asks to accept Anaconda Terms of Service: stop and report.
3. **Hugging Face login** (login node): `source cluster/env.sh && hf auth login` — paste the token only here; answer `n` to git credential.
4. **Models** (login node, ~5.7 GB): `bash cluster/download_models.sh`
5. **GPU tests**: `sbatch cluster/gpu_tests.sbatch` → `squeue -u $USER` → `cat results/logs/gpu_tests_<jobid>.out`
6. **Pilot**: `sbatch cluster/pilot.sbatch` → `cat results/logs/pilot_<jobid>.out`

Never run model code on the login node (no GPU, shared by everyone).

## Real-video inference (optional demo)

```bash
bash examples/fetch_sample.sh                       # login node (needs internet), ~1 MB, SHA-1 verified
sbatch cluster/infer.sbatch                         # default: classify the sample clip, with timing
sbatch cluster/infer.sbatch --mode classify --video examples/sample.webm \
       --candidates "playing guitar" "cooking" "a train arriving" --timing
sbatch cluster/infer.sbatch --mode decode --query "Describe the video." --frames 16
cat results/logs/infer-vljepa-infer-<jobid>.out
```
Projection layers are untrained, so scores/text are NOT meaningful; this shows the pipeline running on real
footage and what each stage costs.

## How resources are requested (sbatch)

- `#SBATCH` lines in each script are defaults; flags given at submission override them, e.g.
  `sbatch --cpus-per-task=16 --time=02:00:00 cluster/pilot.sbatch`.
- **CPUs:** `--cpus-per-task=N` reserves N cores and SLURM exports `SLURM_CPUS_PER_TASK=N`.
  `cluster/env.sh` sets `OMP_NUM_THREADS`/`MKL_NUM_THREADS`/`OPENBLAS_NUM_THREADS` to N, so PyTorch uses
  exactly the reserved cores (otherwise it would start one thread per visible core, 64 here, on N cores).
- **GPU:** `--gres=gpu:1`; SLURM sets `CUDA_VISIBLE_DEVICES` (left untouched; our GPU is always `cuda:0`).
- **Launch:** Python runs via `srun` inside the job, so it is a SLURM job step bound to the reserved cores.
- Each log starts with `cluster/record_node.sh` output (reserved CPUs, OMP threads, usable cores, GPU, co-located
  jobs) and every CSV row stores `slurm_cpus_per_task`, `omp_num_threads`, `torch_threads`, `cpus_usable`.
