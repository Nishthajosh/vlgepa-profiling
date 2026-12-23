# SOURCES

Every package, model, dataset and external repository used by this project, with its exact source.
Updated in every phase that adds a dependency.

Package licences below were read from each installed package's metadata (`importlib.metadata`), not guessed.
Model licences are taken from the Hugging Face model pages and must be re-checked when each model is first downloaded.

## Tools and runtime

| Name | Type | Exact source | Version | License | Why we use it |
|---|---|---|---|---|---|
| Miniconda3 | installer / tool | https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe (SHA-256 `c03f90fd8d6138cfce7435b037cf22f320da27c1829b9bd2603c7676059baa6b`, verified) | conda 26.10.0 (Miniconda3 py314_26.10.0-0) | Miniconda: BSD-3-Clause; packages from Anaconda's default channel: Anaconda Terms of Service | Creates the isolated `vljepa` environment. Installed at `D:\miniconda3`. |
| Python | runtime | conda-forge channel (https://conda-forge.org), `python=3.11` | 3.11.18 | PSF-2.0 | Interpreter for the `vljepa` env. Only conda-forge was used (`--override-channels`). |

## Python packages (installed in `vljepa` env)

| Name | Type | Exact source | Version | License | Why we use it |
|---|---|---|---|---|---|
| torch | package | https://download.pytorch.org/whl/cpu (CPU build) | 2.16.0+cpu | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib | Tensor library; runs all models. CPU build for laptop; cluster will use a CUDA build. |
| torchvision | package | https://download.pytorch.org/whl/cpu (CPU build) | 0.29.2+cpu | BSD | Video/image transforms. |
| transformers | package | PyPI "transformers" (Hugging Face) | 5.27.1 | Apache-2.0 | Loads V-JEPA 2, Llama-3.2-1B, Gemma. |
| accelerate | package | PyPI "accelerate" (Hugging Face) | 1.16.0 | Apache-2.0 | Memory-efficient model loading. |
| sentence-transformers | package | PyPI "sentence-transformers" | 6.3.0 | Apache-2.0 | Runs EmbeddingGemma-300M (Y-encoder). |
| av (PyAV) | package | PyPI "av" | 18.1.1 | BSD-3-Clause (bundles FFmpeg libraries) | Reads real video files (chosen over decord for Windows support). |
| nvidia-ml-py | package | PyPI "nvidia-ml-py" (NVIDIA official; provides `import pynvml`) | 13.620.70 | BSD | GPU power/energy via NVML (used on the cluster). |
| pandas | package | PyPI "pandas" | 3.1.2 | BSD-3-Clause | Results tables / CSV handling. |
| matplotlib | package | PyPI "matplotlib" | 3.11.2 | Matplotlib License (PSF-based) | Plots. |
| PyYAML | package | PyPI "pyyaml" | 6.0.5 | MIT | Reads `configs/experiments.yaml`. |
| pytest | package | PyPI "pytest" | 9.2.0 | MIT | Unit tests (added to the original list; approved in Phase 1 plan). |
| huggingface_hub | package (dependency of transformers) | PyPI "huggingface-hub" | 2.8.0 | Apache-2.0 | Model downloads, `hf auth login`, access checks. |

All other installed packages are transitive dependencies; their exact versions are in `requirements.txt`.

## GPU cluster environment (differs from laptop only in torch/torchvision)

| Name | Type | Exact source | Version | License | Why we use it |
|---|---|---|---|---|---|
| torch (CUDA build) | package | https://download.pytorch.org/whl/cu126 | 2.14.1+cu126 | same as torch above | Newest torch built for CUDA ≤ 12.8 (GPU driver 570.86.10). torch 2.16.0 exists only for cu132 (needs driver ≥ 580). |
| torchvision (CUDA build) | package | https://download.pytorch.org/whl/cu126 | 0.29.1+cu126 | BSD | Matches torch 2.14.1. |
| NVIDIA CUDA runtime libs (cuBLAS, cuDNN, …) | packages (torch dependencies) | PyPI `nvidia-*-cu12`, pulled by torch | exact versions in `requirements-cluster-frozen.txt` (written on the cluster) | NVIDIA licences | GPU kernels used by torch. |
| Anaconda module | tool | cluster module `anaconda3-2024` | 2024 | Anaconda ToS (only conda-forge channel used) | Provides conda on the cluster. |
| Nsight Systems / Nsight Compute | tools | cluster module `nvhpc-25.1` (NVIDIA HPC SDK) | nsys 2024.7.1, ncu 2024.3.2 | NVIDIA licence | Phase 9 profiling (ncu counters currently admin-only). |

All other cluster packages: same pinned versions as the laptop, listed in `requirements-cluster.txt`.

## Added in Phases 10 / 12

| Name | Type | Exact source | Version | License | Why we use it |
|---|---|---|---|---|---|
| notebook | package (laptop) | PyPI "notebook" | 7.7.0 | BSD-3-Clause | Jupyter notebooks for Phase 10 analysis |
| nbconvert | package (laptop) | PyPI "nbconvert" | 7.18.0 | BSD-3-Clause | Executes notebooks headless (`--execute --inplace`) |
| ipykernel | package (laptop) | PyPI "ipykernel" | 7.4.0 | BSD-3-Clause | Python kernel for the notebooks |
| nbformat | package (dependency of notebook) | PyPI "nbformat" | 5.11.1 | BSD-3-Clause | Builds notebooks from `notebooks/build_notebooks.py` |
| Triton | package (cluster, shipped as a dependency of the CUDA torch wheel) | https://download.pytorch.org/whl/cu126 (installed with torch 2.14.1+cu126) | 3.8.0 (recorded by sweep_v2 preflight, job 8015; in requirements-cluster-frozen.txt) | MIT | GPU code generation backend of `torch.compile` (Phase 12 compiled modes) |
| Reference data-viz palette + validator | method/tool (no code copied into the repo) | bundled Claude Code `dataviz` skill (`references/palette.md`, `scripts/validate_palette.js`) | as bundled 2026-12 | — | Colour-blind-validated figure colours (Phase 10, `analysis/style.py`) |

## Models (planned — NOT downloaded yet)

| Name | Type | Exact source | Version / revision | License | Why we use it | Status |
|---|---|---|---|---|---|---|
| facebook/vjepa2-vitl-fpc64-256 | model | https://huggingface.co/facebook/vjepa2-vitl-fpc64-256 | to be pinned (commit hash) in Phase 3 | MIT (per model page; re-verify in Phase 3) | X-encoder (frozen V-JEPA 2 ViT-L) | Access OK (not gated) |
| meta-llama/Llama-3.2-1B | model (gated) | https://huggingface.co/meta-llama/Llama-3.2-1B | to be pinned in Phase 4 | Llama 3.2 Community License (weights must not be redistributed) | Predictor (last 8 layers) + matched generative baseline | Access OK (approved 2026-12-22) |
| google/embeddinggemma-300m | model (gated) | https://huggingface.co/google/embeddinggemma-300m | to be pinned in Phase 5 | Gemma Terms of Use | Y-encoder | Access OK (approved 2026-12-22) |

## Datasets / media

| Name | Type | Exact source | Version | License | Why we use it |
|---|---|---|---|---|---|
| "Hybrid picking chitarra - guitar hybrid picking.webm" by **Elenaf** | video (demo clip, 19.3 s, 480×360, 30 fps, 1,100,867 bytes) | https://commons.wikimedia.org/wiki/File:Hybrid_picking_chitarra_-_guitar_hybrid_picking.webm (file: https://upload.wikimedia.org/wikipedia/commons/9/9d/Hybrid_picking_chitarra_-_guitar_hybrid_picking.webm) | uploaded 2013-05-14; SHA-1 `dbe77d154e7ec360128b6863bba798947eae48a8` (verified by `examples/fetch_sample.sh`) | **CC BY-SA 3.0** (https://creativecommons.org/licenses/by-sa/3.0) | Real-video demo for `scripts/infer.py` / `cluster/infer.sbatch`. Only read, never modified or redistributed; not stored in git (downloaded on demand). |

## Papers / references

| Name | Type | Exact source | Version | License | Why we use it |
|---|---|---|---|---|---|
| VL-JEPA | paper | https://arxiv.org/abs/2512.10942 | arXiv v-latest as of 2026-12 | arXiv license | Defines the architecture we reconstruct. No official code/weights found. |
| V-JEPA 2 code | repository (reference only, nothing copied) | https://github.com/facebookresearch/vjepa2 | commit to be recorded if referenced | see repo | Reference for encoder details (tubelet size, resolution). |
