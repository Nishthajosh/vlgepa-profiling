# VL-JEPA Profiling & Characterization Study

Where do time, memory and energy go in **VL-JEPA** (arXiv:2512.10942), and is it faster than a matched
token-generating model? No official VL-JEPA code or weights exist, so the pipeline is assembled from public
components (see `SOURCES.md`). Projection layers are **untrained** — fine for latency/memory, meaningless for accuracy.

## Components

| Component | Model | File |
|---|---|---|
| X-encoder | V-JEPA 2 ViT-L (`facebook/vjepa2-vitl-fpc64-256`), frozen | `models/encoder.py` |
| Predictor | Last 8 layers of Llama-3.2-1B, bidirectional, mean-pooled → 1536-d | `models/predictor.py` |
| Y-encoder | EmbeddingGemma-300M → 1536-d, label cache | `models/y_encoder.py` |
| Y-decoder | **Stand-in** (assumption): SmolLM2-360M with prefix embedding | `models/decoder.py` |
| Pipeline | encoder → predictor → (decoder / classification) | `models/pipeline.py` |
| Baseline | same encoder → full Llama-3.2-1B, autoregressive | `baseline/generative.py` |

## Environment

- Laptop (CPU, correctness only): conda env `vljepa` at `D:\miniconda3\envs\vljepa`, Python 3.11.18, torch 2.16.0+cpu.
  Exact versions: `requirements.txt`. Caches live in `D:\vljepa-cache\` (set as env-only variables).
- Measurements: GPU cluster only (see `LOG.md` for the GPU Connection Checkpoint).

## Running

```powershell
$conda = "D:\miniconda3\Scripts\conda.exe"
& $conda run -n vljepa python -m pytest -v                 # all tests (GPU tests auto-skip on CPU)
& $conda run -n vljepa python -m pytest -v -m "not slow"   # fast tests only
& $conda run -n vljepa python scripts/profile_once.py --device cpu --frames 8
& $conda run -n vljepa python scripts/run_experiment.py --config configs/experiments.yaml --pilot --device cpu
```

## Rules of this study

- Every number in a result comes from a measurement; CPU numbers are labelled "correctness only".
- Every import carries a `# source:` comment; every model/package is listed in `SOURCES.md`.
- Progress and decisions are logged in `LOG.md`.
