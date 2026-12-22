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
