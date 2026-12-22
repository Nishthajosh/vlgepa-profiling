"""Hardware/software fingerprint recorded with every result row (reproducibility)."""
import os
import platform

import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu
import transformers  # source: PyPI "transformers" (Hugging Face), version 5.27.1

from profiling.energy import gpu_info


def env_info(device: torch.device | str = "cpu") -> dict:
    device = torch.device(device)
    info = {
        "device_type": device.type,
        "cpu": platform.processor() or platform.machine(),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "gpu_name": None,
        "driver_version": None,
        "gpu_uuid": None,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "torch_threads": torch.get_num_threads(),
        "cpus_usable": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        "node": os.environ.get("SLURMD_NODENAME"),
        "measurement_validity": "correctness_only (CPU)" if device.type == "cpu" else "gpu_measurement",
    }
    if device.type == "cuda":
        info.update(gpu_info(device.index or 0))
        if info["gpu_name"] is None:
            info["gpu_name"] = torch.cuda.get_device_name(device)
    return info
