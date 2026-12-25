# LOG

Chronological record of each phase. Numbers measured on the laptop CPU are correctness checks only, never results.

---

## Phase 0 — Environment discovery (2026-12-22)

Read-only; nothing installed or changed.

| Item | Finding |
|---|---|
| OS | Windows 10 Home Single Language 10.0.19045, 64-bit |
| CPU | Intel Core i5-1135G7, 4 cores / 8 threads |
| RAM | 8.4 GB |
| Disk | C: 3.1 GB free (critical), D: 630.9 GB free |
| GPU | Intel Iris Xe (integrated). No NVIDIA GPU; `nvidia-smi`, `nvcc` not found |
| Python | Only global 3.13.3 (~250 unrelated packages, one broken entry `~penai`) |
| Tools | git 2.46.2 ✅; conda, nsys, ncu ❌; WSL2 present (only `docker-desktop` distro) |
| Hugging Face | Not logged in, no cache |

Decisions: everything on D:; CPU-only PyTorch locally; test components one at a time in bf16 because of 8 GB RAM;
all GPU measurements (Phases 8–9) on the institute cluster after a "GPU Connection Checkpoint" (to be planned
between Phase 7 and Phase 8; job-submission method to be asked first). Project folder:
`d:\ME IITGN\New folder\vljepa-profiling`.

---

## Phase 1 — Environment setup (2026-12-22)

Done:
- Miniconda3 py314_26.10.0-0 installed at `D:\miniconda3` (not on PATH, not default Python). Installer SHA-256
  verified against https://repo.anaconda.com/miniconda/ (match). Installer deleted afterwards.
- Env `vljepa`: Python 3.11.18 from conda-forge only.
- Env-only variables (active only inside `vljepa`): `HF_HOME=D:\vljepa-cache\huggingface`,
  `PIP_CACHE_DIR=D:\vljepa-cache\pip`, `TORCH_HOME=D:\vljepa-cache\torch`, `TMP=TEMP=D:\vljepa-cache\tmp`.
- Installed: torch 2.16.0+cpu, torchvision 0.29.2+cpu, transformers 5.27.1, accelerate 1.16.0,
  sentence-transformers 6.3.0, av 18.1.1, nvidia-ml-py 13.620.70, pandas 3.1.2, matplotlib 3.11.2,
  pyyaml 6.0.5, pytest 9.2.0, huggingface_hub 2.8.0. Full list in `requirements.txt` (65 packages).
- Hugging Face: logged in as `Nishtha-joshi`; token stored under `D:\vljepa-cache\huggingface` (outside project).
- Access check (no download): Llama-3.2-1B OK, EmbeddingGemma-300M OK, V-JEPA 2 ViT-L OK.

Checks: all imports succeed; `torch.cuda.is_available() == False` (expected); 64×64 matmul OK;
C: 7.0 GB free, D: 627.8 GB free after install.

Deviations from plan:
- Steps 1.1–1.2 (download, hash check, install) were done by the user via the GUI installer; hash then verified.
- Added `TMP`/`TEMP` → D: and deleted the installer, because C: dropped to 1.4 GB (cause: not Miniconda; unrelated
  activity on C:). Approved by user.
- Login used a browser (OAuth) token; one manually created token was accidentally exposed in chat and is to be
  deleted by the user on huggingface.co.

No commit (git starts in Phase 2).

---

## Phase 2 — Project scaffold (2026-12-22)

Done: folder structure (`models/ baseline/ profiling/ configs/ scripts/ results/ notebooks/ tests/`), placeholder
modules with docstrings, `models/common.py` (model IDs, seeding, device/dtype helpers), `tests/conftest.py`
(`--device`, `--dtype`, auto-skip of `gpu` tests, fixed seed), `pytest.ini`, `README.md`, `.gitignore`, git repo.

Checks: `git check-ignore` confirms `results/raw/*.csv`, `*.safetensors`, `.env` are ignored; pytest loads conftest
(no tests yet). Git identity: existing global config (no change).

Deviation: narrowed the planned `*token*` ignore rule to `token`, `stored_tokens`, `*.token`, `hf_token*` so source
files with "token" in the name (e.g. tokenizer tests) are not silently ignored.

---

## Phase 3 — X-encoder (2026-12-22)

Model: `facebook/vjepa2-vitl-fpc64-256` @ `b3c1679b7c34d3255ef3547f27c7b226aefab26f` (MIT), 1.30 GB, in `D:\vljepa-cache`.
`models/encoder.py` keeps only `VJEPA2Model.encoder` (V-JEPA 2's own pre-training predictor is deleted so timings
contain only the X-encoder). Source read: transformers 5.27.1 `models/vjepa2/modeling_vjepa2.py`
(Conv3d patch embedding kernel=stride=(2,16,16), lines 84-116; 3-D RoPE from token index, lines 225-290).

Checks (CPU, bf16, correctness only) — `pytest tests/test_encoder.py`: 4 passed (20 min on CPU)
- 8 frames  -> output (1, 1024, 1024); formula (8/2)*256 = 1024  ✅ matches
- 16 frames -> output (1, 2048, 1024); formula (16/2)*256 = 2048 ✅ matches
- Parameters: 303,885,312 (303.9M); paper: 304M ✅

Note: bf16 on this CPU (i5-1135G7, no native bf16) is slow; irrelevant on GPU.

---

## Phase 4 — Predictor (2026-12-22)

Model: `meta-llama/Llama-3.2-1B` @ `4e20de362430cd3b72f300e6b0f18e50e7166e08` (Llama 3.2 Community License), 2.48 GB.
Kept: `embed_tokens`, layers 8–15 (last 8 of 16), final RMSNorm, rotary embedding. Added untrained
Linear(1024→2048) for visual tokens and Linear(2048→1536) output. Mean-pool over non-padding tokens.

How bidirectionality is achieved (transformers 5.27.1, read from installed source):
- `models/llama/modeling_llama.py`: `LlamaAttention.is_causal = True` (l.217); the causal mask is built in
  `LlamaModel.forward` via `create_causal_mask` (l.383), which we bypass by calling `LlamaDecoderLayer`s directly
  with `position_embeddings=(cos, sin)` from `LlamaRotaryEmbedding` (l.391).
- `integrations/sdpa_attention.py` l.133/149: with mask=None the backend falls back to `module.is_causal`.
  So we set `self_attn.is_causal=False`, pass `is_causal=False`, and pass an additive key-padding mask when padded.

Checks (CPU, bf16, correctness only) — `pytest tests/test_predictor.py`: 4 passed (93 s)
- output (2, 1536) ✅
- bidirectional: max |Δ| at position 0 after changing last token = 0.8721; causal control = 0.0000 ✅
- padding: relative difference padded-vs-alone = 0.0077 (bf16) ✅
- params: layers 486.6M (paper ~490M) ✅; embed_tokens 262.7M; visual_proj 2.1M; out_proj 3.1M

Assumptions flagged: token order [visual | query]; predictor sees all visual tokens (configurable `pooled:K`).

Deviation: the V-JEPA 2 download also fetched `original/model.pth` (5.1 GB, Meta's original-format checkpoint,
unused) because `original/*` was excluded for Llama but not for V-JEPA 2. Unannounced >1 GB download; reported to
user; file lives only in D:\vljepa-cache. Deletion pending user decision.

---

## Phase 5 — Y-encoder, decoder stand-in, pipeline (2026-12-22)

Models: `google/embeddinggemma-300m` @ `57c266a740f537b4dc058e1b0cda161fd15afa75` (Gemma ToU, 1.27 GB);
decoder STAND-IN `HuggingFaceTB/SmolLM2-360M` @ `f8027fd0eaeea54caa13c31d31b9fdc459c38b49` (Apache-2.0, 0.73 GB).

Checks (CPU, bf16, correctness only) — `pytest tests/test_y_encoder_decoder.py tests/test_pipeline.py`: 7 passed (5 min 46 s)
- Y-encoder: (2, 1536); EmbeddingGemma 307.6M params + proj 1.2M; label cache hits/misses exact ✅
- Decoder stand-in: exactly 8 tokens (2, 8); LM 361.8M + prefix_proj 1.5M; text is meaningless (untrained proj) ✅
- Pipeline (8 frames): embedding (1, 2, 1536); classify scores (1, 1, 4); decode mode; decode-rate credit ✅

Assumptions: decoder = SmolLM2-360M with 1 prefix token (paper does not specify); decode_rate fixes the AMOUNT of
decoding, not WHEN it fires (Q4 still needs a real-video dataset + trigger rule).
Fix: `get_sentence_embedding_dimension` → `get_embedding_dimension` (renamed in sentence-transformers 6.x).

---

## GPU cluster — discovery & decisions (2026-12-22)

Cluster "singularity" (login node has no GPU): SLURM (`sbatch/srun`), partition `gpu`, 2 nodes × 4 NVIDIA L40S,
QOS `32c2g5dw` (likely 32 cores / 2 GPUs / 5 days per job, to be confirmed), nodes shared with other users' jobs.
No container runtime (no singularity/apptainer) — "Singularity" is the cluster's name. Modules: anaconda3-2024,
cuda-12.1, cuda-12.8, nvhpc-25.1 (expected to contain nsys/ncu). System Python 3.6.8. Login node has internet
(huggingface.co → HTTP 200). Storage: Lustre `/iitgn`, 104 TB free.

Decision (user, 2026-12-22): the cluster account `bhatia.tirth` may be used for this project, and storing the
user's Hugging Face token in that account is accepted.

Measurement caveat: other jobs run on the same node (different GPUs) → possible noise from shared CPU / memory
bandwidth / thermals. Mitigation: record co-located jobs per run, report median & P99, repeat at different times.

---

## Phase 6 — Matched generative baseline (2026-12-22)

`baseline/generative.py`: same V-JEPA 2 encoder → untrained Linear(1024→2048) → full Llama-3.2-1B (16 causal
layers, `LlamaForCausalLM`), prompt = [query | visual], greedy, fixed length (min_new_tokens = max_new_tokens).
Checks (CPU) — `pytest tests/test_baseline.py`: 1 passed (4 min) — output (2, 8); params encoder 303.9M,
Llama 1235.8M, visual_proj 2.1M ✅. vLLM / Qwen2-VL real-world baseline: not added (GPU-only; ask later).

## Phase 7 — Measurement harness (2026-12-22)

`profiling/timer.py` (CUDA events / perf_counter, warm-up, median/mean/P99/std, per-section timing, sections that
do not run every call padded with zeros + `_when_run` stats), `profiling/memory.py` (CUDA allocator peak / sampled
CPU RSS), `profiling/energy.py` (NVML total-energy counter, power-sampling fallback, None when unavailable),
`profiling/env_info.py`, `profiling/run_config.py` (single code path for all measurements), `scripts/profile_once.py`.
Checks: `pytest -m "not slow"`: 10 passed, 3 skipped (GPU-only) — sleep(20 ms) measured 20.72 ms; 256 MB alloc
seen as 256 MB; energy → None ("NVML Shared Library Not Found") ✅.
`profile_once` on CPU (3 repeats, bf16) ran for both systems — CORRECTNESS ONLY; CPU run-to-run noise is large
(encoder median 9.6 s in one run vs 18.8 s in the other), so these numbers are not results.
Fix: profile_once now blanks VL-JEPA-only fields for the baseline (decode_rate=None, task=generate).

## GPU node probe (C1.1, 2026-12-22)

node2: NVIDIA L40S, 49140 MiB, 350 W, driver 570.86.10 (max CUDA 12.8). nsys 2024.7.1 and ncu 2024.3.2 via
`module load nvhpc-25.1`. `RmProfilingAdminOnly: 1` → ncu hardware counters restricted to admins (reported;
user to ask admins). Compute-node internet: curl did not answer (assume none; download on login node).
PyTorch 2.16.0 exists only for cu132 (needs driver ≥ 580) → cluster must use torch 2.14.1+cu126
(newest build compatible with driver 570; accelerate needs ≥2.6, torchvision 0.29.1+cu126 available).

---

## Phase 8 — Runner + CPU pilot (2026-12-22)

`configs/experiments.yaml` (full grid: vljepa 4×6×4×3 = 288 configs, baseline 4×6×4 = 96; pilot: 4 configs,
warmup 1, repeats 3) and `scripts/run_experiment.py` (one model load per system, OOM/error rows recorded, union-of-
columns CSV append, `--resume`, env fingerprint per row).

CPU pilot — `results/raw/pilot_cpu.csv` (gitignored), 4/4 rows status=ok, 117 columns. CORRECTNESS ONLY; laptop
CPU timings are noisy (encoder median ranged 10.8–19.6 s across rows) and are not study results. Energy = None
(no NVML), as designed. Full sweep NOT run: waits for GPU + user approval after the GPU pilot.

GPU checkpoint Part 2 (P2.1) done: cluster scripts in `cluster/`, `requirements-cluster.txt`, NVML energy meter now
selects the GPU by UUID (previously NVML index 0 could be another user's GPU on a shared node) + GPU test for it.
Transfer: user chose a private GitHub repo instead of scp.

---

## README rewrite (2026-12-22)

README now explains the VL-JEPA architecture (Mermaid + ASCII diagrams), tensor shapes, parameter budget
(measured), and a systems analysis: roofline view, analytical FLOPs per stage for 8–64 frames, ideal L40S
lower-bound latencies, memory/KV-cache sizes, scaling dimensions, and hypotheses H1–H5. All analytical numbers
come from layer shapes (script-computed); no latency results are claimed. Notable analytical observations to
verify on GPU: predictor FLOPs > encoder FLOPs; attention exceeds linear-layer FLOPs in the encoder at 64 frames;
bidirectional predictor prevents reusing visual-token computation across queries.

---

## Cluster scripts: CPU allocation fix (2026-12-22)

Following the user's reference sbatch: `cluster/env.sh` now sets `OMP_NUM_THREADS`/`MKL_NUM_THREADS`/
`OPENBLAS_NUM_THREADS` = `SLURM_CPUS_PER_TASK` (default 4 outside a job) and `TOKENIZERS_PARALLELISM=false`;
sbatch scripts `cd "${VLJEPA_PROJECT_DIR:-$SLURM_SUBMIT_DIR}"` and launch Python with `srun` (job step bound to
the reserved cores); `CUDA_VISIBLE_DEVICES` left untouched. Why: without it PyTorch would start one thread per
visible core (64) on the 8 reserved cores → oversubscription and noisier CPU-side timing (tokenisation, kernel
launch). `record_node.sh` and every CSV row now record reserved CPUs, OMP threads, torch threads, usable cores.

---

## Real-video inference (2026-12-22)

User chose option c (public Creative Commons clip) and approved clip #1: "Hybrid picking chitarra - guitar
hybrid picking.webm" by Elenaf, CC BY-SA 3.0, Wikimedia Commons (SHA-1 dbe77d15…; details in SOURCES.md).
Downloaded on demand by `examples/fetch_sample.sh` (SHA-1 verified); not stored in git.

Added `data/video.py` (PyAV decode → T evenly spaced frames → short edge 292 → centre crop 256 → ImageNet
mean/std, values read from V-JEPA 2's `video_preprocessor_config.json`), `scripts/infer.py` (classify / embed /
decode on a real video, optional per-stage timing), `cluster/infer.sbatch` (modelled on the user's reference:
args after the script name replace defaults, site settings at submission, HF offline, srun, threads from
SLURM_CPUS_PER_TASK), `tests/test_video.py` (loader tests on a tiny video generated inside the test; demo clip
test when present).

Checks (CPU): `pytest tests/test_video.py`: 6 passed — demo clip 579 frames @ 30 fps, 480×360, 19.3 s →
(1, 8, 3, 256, 256). Two first-run failures were test-expectation bugs (wrong expected index list; synthetic
square outside the centre crop), fixed in the tests.
`infer.py --mode classify` on the clip (CPU, correctness only): runs end-to-end; ranking cooking > playing guitar >
train > basketball with cosines 0.0157 … 0.0002 — i.e. random, as expected with untrained projections (random
1536-d vectors are near-orthogonal).

---

## GPU checkpoint P2.5 — GPU tests, job 7990 (2026-12-22)

node1, NVIDIA L40S (GPU-eda2d8d7-…), driver 570.86.10, torch 2.14.1+cu126, cuDNN 91002, transformers 5.27.1.
Co-located jobs on node1: 7989 (internvl3_8b, 1 GPU) and 7972 (bash, 1 GPU) → possible noise.

`pytest --device cuda`: **28 passed, 1 skipped** (energy-unavailable test, correctly skipped on a GPU node).
All model tests pass on GPU; GPU-only tests pass: CUDA-event timer, CUDA peak memory, NVML energy, NVML handle =
our GPU (UUID). Bidirectional test on GPU: Δ = 1.8750 vs causal control 0.0000.
(First attempt, job 7985, failed only because models were not yet downloaded; `du` under-reports the HF cache
because weights live in a shared store reached via links — `ls -laL` shows full sizes.)

SANITY RUN — NOT a study result (1 config: 8 frames, batch 1, 1 query, 16 new tokens; warmup 5, 20 repeats; shared node):

| system | end-to-end median | encoder | predictor | decoder / llm_generate | peak alloc | energy/call |
|---|---|---|---|---|---|---|
| VL-JEPA, decode_rate 1.0 | 198.3 ms (p99 206.0) | 21.6 ms | 8.9 ms | decoder 167.6 ms | 2812 MB | 27.7 J |
| Baseline (Llama-3.2-1B gen) | 130.7 ms (p99 132.9) | 21.4 ms | — | llm_generate 109.2 ms | 3069 MB | 28.3 J |

Observations to verify in the sweep / Phase 9 (hypotheses, single sanity config):
- Without decoding, VL-JEPA's stages sum to ≈30.5 ms (encoder + predictor) vs 130.7 ms for the baseline.
- The decoder stand-in (SmolLM2-360M, 32 layers × 960) is SLOWER per answer (167.6 ms / 16 tokens) than the
  baseline Llama-3.2-1B (16 layers × 2048; 109.2 ms incl. prefill). At batch 1, decode time appears to track
  the number of layers (per-layer kernel-launch/Python overhead), not parameter count. Ideal memory-bound
  bound for SmolLM2 was ≥0.8 ms/token; measured ≈10.5 ms/token.
- Encoder (0.72 TFLOP analytical) takes 21.6 ms ≈ 33 TFLOP/s achieved; predictor (1.08 TFLOP) 8.9 ms ≈
  121 TFLOP/s. The encoder is far less efficient than its FLOPs suggest → profile it in Phase 9 (suspects: 3-D
  RoPE implemented with many small elementwise ops, attention backend).
- Implied crossover decode rate for THIS decoder stand-in ≈ (130.7 − 30.5) / 167.6 ≈ 0.6 (to be measured).

---

## GPU checkpoint P2.6 — GPU pilot (2026-12-22)

`pilot.sbatch` on node1 (L40S): 4/4 configs status ok (3 repeats each → indicative only). VL-JEPA embed 30.5 ms /
5.2 J per call; classify (cached labels) 30.3 ms; 2 queries both decoded (8 tokens) 121.8 ms / 17.0 J; baseline
(8 tokens) 81.8 ms / 22.4 J. Peak allocated 2.1–3.4 GB of 48 GB.
Real-video job 7991 (`infer.sbatch`): runs on GPU; CPU allocation verified (reserved 4 = OMP 4 = usable 4);
single-run encoder 45.0 ms vs 21.6 ms median in job 7990 — GPU started at idle clock 210 MHz (single-run numbers
are not used).

## Phase 8 (GPU) — sweep preparation (2026-12-22), approved by user

Estimate from measured speeds: full grid × 105 runs ≈ 41 GPU-hours; adaptive repeats ≈ 12 h → adopted.
- `repeats: {min: 20, max: 100, budget_s: 60}`; cost per call estimated from the last warm-up run
  (`profiling/run_config.choose_repeats`); actual n stored per row; P95 added (P99 = max when n < 100).
- 15 s bf16 matmul GPU warm-up before the first config; SM clock / temperature / power / utilisation logged
  before and after every config (`EnergyMeter.gpu_state`); co-located SLURM jobs + timestamp per row.
- Configs ordered cheap-first; `--resume`; end-of-run summary (status counts, repeats range).
- `cluster/sweep.sbatch`: 1 GPU, 8 CPUs, 48 GB, 24 h, one job at a time.
Tests (laptop): `tests/test_runner.py` + `tests/test_profiling.py`: 13 passed, 4 GPU-only skipped.

---

## Phase 8 sweep started + profiler GUI check (2026-12-22)

Sweep job 7998 running (first config: VL-JEPA 8 frames b1 q1 no-decode, e2e median 29.4 ms — consistent with
pilot 30.5 ms and sanity 30.5 ms). Other jobs on the same cluster account (7995 `demo-study` array, 7996
`demo-profile`) were queued/running at the same time — ownership asked; possible noise is recorded per row.

Phase 9 viewing: MobaXterm X11 forwarding works (`DISPLAY=localhost:11.0`); `nsys-ui` and `ncu-ui` available via
`module load nvhpc-25.1` (`/apps/codes/nvidia/hpc_sdk/Linux_x86_64/25.1/compilers/bin/`), full installs under
`.../25.1/profilers/{Nsight_Systems,Nsight_Compute}`. Plan: record with nsys/ncu inside sbatch on a GPU node;
view with the GUIs on the login node (or `nsys stats` text tables). ncu counters still admin-only.

---

## Phase 8 (GPU) sweep finished (2026-12-23)

`results/raw/sweep_cuda.csv` on the cluster: 385 lines = 384 configurations + header; `grep "] error"` = 0.
Detailed check (status counts, OOM, noise) pending once the CSV is copied to the laptop.

## Phase 9 — laptop preparation (2026-12-22/23), approved by user

- `profiling/nvtx.py`: labels OFF by default; `region(name)` → NVTX range and/or `torch.profiler.record_function`;
  `annotate_submodules` → NVTX hooks around every attention/MLP block ("encoder.attn", "predictor.mlp", ...).
  Pipeline/baseline `_section` now = timer section + region; predictor sub-regions (inputs / layers / pool);
  pipeline `predictor.tokenize`; baseline split into `forward` + `generate_from_visual` (same behaviour).
- `scripts/profile_deep.py`: presets P1–P6; `--mode torch` (per-component top-25 ops, profiler FLOPs, achieved
  TFLOP/s, Chrome trace) and `--mode nsys` (warm-up, cudaProfilerStart/Stop around measured iterations).
- `cluster/profile.sbatch` (P1–P6: torch + nsys + `nsys stats`), `cluster/ncu_probe.sbatch` (ERR_NVGPUCTRPERM check).
- `cluster/env.sh`: `PYTHONUNBUFFERED=1` (logs updated line by line; small addition beyond plan).
- `tests/test_nvtx.py` (4) — and `test_cpu_peak_memory_sees_allocation` now runs in a fresh process: inside a long
  test session it reported 41 MB instead of 256 MB because freed memory is reused without RSS growth (order-
  dependent; CPU-only measurement artifact). Fast tests: 17 passed, 4 GPU-only skipped.
- CPU correctness run of profile_deep (P3 torch + nsys path, P5 torch): OK. Attention backend = sdpa for all models
  (encoder slowness is NOT an eager-attention fallback). Profiler-counted matmul FLOPs match the analytical
  linear-layer estimates: encoder 618.7 GFLOP (est. 0.62 T), predictor 1016.5 GFLOP (est. 1.01 T), baseline
  generate 2036.6 GFLOP (est. prefill 2.02 T + 4 decode steps).
- Decision: no torch.compile / CUDA graphs (eager mode only); user declined a compiled-model follow-up.

---

## Phase 9 — first cluster run (jobs 8005 probe, 8006 profile; 2026-12-23)

Job 8006 (node1, L40S): PyTorch-Profiler step OK for P1–P6; **all six Nsight Systems steps failed**:
`AttributeError: 'int' object has no attribute 'shape'` inside V-JEPA 2 attention.
Cause (our bug): `profiling/nvtx.annotate_submodules` used lambdas returning `torch.cuda.nvtx.range_push/pop()`,
which return an int; a forward pre-hook that returns a value REPLACES the module's inputs (and a forward hook its
output). Not caught on the laptop because the hooks are only installed when CUDA is available.
Fix: named hook functions that always return None. New test `test_nvtx_hooks_do_not_change_inputs_or_outputs`
simulates a GPU (monkeypatched is_available + nvtx calls returning ints) and checks outputs are unchanged; verified
that the old hook behaviour fails this check (TypeError: input must be Tensor, not int).
Also: `nsys-ui` cannot start on the login node (missing system library libxcb-icccm.so.4 for the Qt GUI) - viewing
options: `nsys stats` text (already in the job), Nsight Systems desktop app on the laptop, or ask admins for
xcb-util-wm. Duplicate profiling job 8008 was submitted; ncu probe 8005 result still to be read.

---

## Phase 9 — ncu decision (2026-12-23)

ncu probe job 8005: `NCU_PROBE: BLOCKED (ERR_NVGPUCTRPERM - performance counters restricted to admins)`.
Stopped and reported as required. User decision (A + B):
- A: continue Phase 9 WITHOUT ncu - PyTorch Profiler (per-component ops + profiler FLOPs), Nsight Systems timelines
  (job 8010, re-submitted after the NVTX hook fix bf82537), sweep-based achieved TFLOP/s, analytical roofline.
  FINDINGS.md will list missing kernel-level hardware counters (Tensor Core use, achieved DRAM bandwidth) as a limitation.
- B: user asks the cluster admins to enable GPU performance counters for non-admin users (or an approved ncu route)
  and to install xcb-util-wm for nsys-ui; ncu runs are added later if access is granted (cluster/ncu.sbatch not yet written).

---

## Decision: action plan, measurement hardening first (2026-12-23)

User shared an action plan (Weeks 1-2: make measurements trustworthy; 2-3: explain costs; 3-6: first optimisation).
Decisions: **Option 1** - fix measurement problems before analysis; Phases 10 (plots) and 11 (findings) are
PAUSED (code kept). **torch.compile / CUDA graphs: YES** (reverses the earlier "no").
Phase 12 (Weeks 1-2) approved: decoder + baseline generation variants (eager / static KV cache / compiled with
CUDA graphs), encoder ablation at batch 1 (eager / rope cache / + compile / + CUDA graphs), protocol v2
(randomised order, >=100 repeats, continuous clock/power/throttle sampling, Y-encoder cost every row, campaign
folders), correctness tests, re-measure ~150 key configs. Admin request extended with "lock GPU clocks".
Phase 9 job 8010 (eager profiles) continues and becomes the "before" reference.

---

## Phase 12 — code complete, laptop-verified (2026-12-23)

12.1 Generation modes (`models.common.generation_kwargs`, used by BOTH the decoder stand-in and the baseline):
eager / static (cache_implementation="static", disable_compile) / compiled (static + CompileConfig(mode=
"reduce-overhead") = CUDA graphs on the decode step; prefill stays eager). Read from installed transformers 5.27.1:
generation/utils.py `_valid_auto_compile_criteria` l.2463, compiled call l.3201-3202, modeling_utils.py
`get_compiled_call` l.4889.
12.2 Encoder modes (`models/encoder.py`, `models/rope_cache.py`): eager / rope_cache / +compile / +cudagraphs.
V-JEPA 2 rebuilds RoPE tables in every attention layer on every call (modeling_vjepa2.py l.180-204, forward
l.296+); rope_cache computes them once per (token count, dims, dtype, device) with the same ops.
12.3 Protocol v2: shuffled reproducible order (seed 2026, `run_order` per row), 100 repeats, 10 warm-ups,
`first_call_ms` (compile/capture), GpuSampler (50 ms: SM clock min/mean/max, power, temperature, fraction of
samples with power cap / thermal / HW slowdown / locked clocks), Y-encoder cold+warm per VL-JEPA row (outside the
timed loop), one model load per (system, encoder_mode, gen_mode) group + torch._dynamo.reset() between groups,
campaign output results/raw/v2/. Config: configs/experiments_v2.yaml (158 configs: key_eager 72, key_compiled 72,
abl_rope 3, abl_compile 3, abl_static 8). Job: cluster/sweep_v2.sbatch with preflight (triton import + GPU tests).
12.4 Tests: tests/test_optimized.py on tiny random V-JEPA 2 / Llama models - rope cache BIT-IDENTICAL (fp32 and bf16,
4 and 8 frames), static cache = same greedy tokens as dynamic; GPU-only: compiled/CUDA-graph encoder within 2%
relative error, compiled generation same first tokens. Laptop: 37 passed, 7 GPU-only skipped. Real-model v2 smoke
run on CPU (2 configs): all new fields populated; sampler empty on CPU as designed.
Also committed: Phase 10A analysis code + notebooks (paused, not yet executed), tests/test_analysis.py (7 passed).

### Phase 12 — preflight failure, job 8013 (2026-12-23)
- Preflight 2 failed (3 compiled-mode tests): Triton builds its `cuda_utils.so` helper with `$CC`, which was
  `nvc` (nvhpc-25.1, inherited from the login shell by sbatch). `nvc` rejects `-Wno-psabi` -> InductorError.
  Eager / rope_cache / static-cache tests passed on the GPU. No measurements were taken.
- Fix: `cluster/env.sh` sets `CC`/`CXX` to gcc/g++ when present; `sweep_v2.sbatch` preflight 0 prints the
  compiler and stops if it is not gcc/clang. Job 8012 (8 CPUs) was cancelled before preflight finished; v2 now uses 16 CPUs.
- Profiling job 8010 finished: "failed steps: none".
- Job 8015: compiler fix worked (gcc 8.5.0), 7/8 preflight tests passed. `rope_cache+cudagraphs` failed:
  "accessing tensor output of CUDAGraphs that has been overwritten" - the RoPE tables were built inside the
  CUDA graph (graph-private memory) on the first call and overwritten by the next replay.
- Fix: `apply_encoder_mode` (compiled modes) runs the plain module once per new input shape before the compiled
  one, so tables are built in ordinary memory (warm-up only, never timed); tables marked static-address on CUDA;
  `rope_cache` raises if a table would be built while compiling. New CPU test for the wrapper; GPU test now does
  5 replays and checks the tables are unchanged. CPU: 6 passed, 3 GPU-only skipped.

### Phase 12.5 — compiled-generation diagnostic (code, 2026-12-23)
- v2 sweep (job 8017) finished: 158 configurations, 140 ok / 18 OOM (same OOM shapes as v1). Rows 143-144 measured
  while job 8022 was alive on the same node (other GPU) -> flagged, excluded from the main analysis.
- Finding to explain: compiled generation is slower than eager for the baseline, and the compiled VL-JEPA decoder is
  fast (45-57 ms) only for 1 video per call (~223 ms otherwise). Hypothesis: one model per group sees many shapes;
  dynamo recompile_limit = 8 is hit and it silently falls back to eager while the static-cache overhead remains.
- Added `scripts/diagnose_compile.py` (strategies eager_ref / shared (+8 filler shapes) / fresh / shared_limit64,
  latency + dynamo counters + recompile-limit hits), `cluster/diag_compile.sbatch` (TORCH_LOGS recompiles,
  graph_breaks, cudagraphs), `tests/test_diagnose_compile.py` (5 passed). Encoder stays eager in all runs.

### Phase 12.5 diagnostic result (job 8023) + Phase 12.5b fix (2026-12-24)
- Job 8023 (ms/call, 8 frames): eager_ref baseline b1/b32/b4q8 = 132/874/677, VL-JEPA decode b1/b4 = 195/222;
  shared = 150/855/656 and 238/265 (hit recompile_limit 8 -> ran uncompiled); fresh = 621/1075/980 and 749/769;
  shared_limit64 = 392/1084/1232 and 746/771. Compiled generation was 1.2-4.7x SLOWER than eager.
- Cause 1: dynamo recompile_limit (8) hit when one model sees many batch sizes (log: "hit config.recompile_limit (8)",
  guard "input_ids size mismatch at index 0").
- Cause 2 (main): "Re-recording ... reason=static input data pointer changed" ~5700x: cache_implementation="static"
  makes generate() allocate a NEW StaticCache per call; its tensors are CUDA-graph static inputs -> re-record every call.
  (My earlier guess - missing cudagraph_mark_step_begin - was wrong.)
- Fix: models.common.GenerationRunner: one persistent StaticCache per (batch, max_cache_len), reset() in place before
  each call, passed as `cache=` (no cache_implementation); compiled mode raises recompile_limit to 64. Used by the
  VL-JEPA decoder and the baseline (same treatment). Eager mode unchanged. New tests: same data pointers across
  calls, tokens identical to the dynamic cache on every call. CPU: 13 passed, 3 GPU-only skipped.
- All v2 `static`/`compiled` generation numbers are superseded (measured with a per-call cache).

### Phase 12.5b report — fix verified (job 8024, 2026-12-24)
- GPU preflight: 11 passed (incl. persistent-cache tests). CUDA-graph re-recordings: 0 (job 8023: ~5700).
  Recompile-limit hits: 0. No graph breaks. Duplicate job 8025 cancelled before measuring.
- ms/call, 8 frames (eager_ref | compiled, all three compiled strategies within 0.5 % of each other):
  baseline b1 q1 132.5 | 103.8 (1.28x faster); baseline b32 q1 875.0 | 1000 (14 % slower);
  baseline b4 q8 678.3 | 796 (17 % slower); VL-JEPA decode b1 194.5 | 74.3 (2.6x); VL-JEPA decode b4 222.6 | 107.6 (2.1x).
- Conclusions: (1) fix works - compiled decoding is now a real CUDA-graph replay; (2) one model per group + recompile
  limit 64 (shared_limit64) is as good as recompiling per configuration -> keep the sweep structure;
  (3) for the baseline at >= 32 sequences per call compiled is SLOWER than eager (GPU-bound there, CUDA graphs cannot
  help; cause of the extra 14-17 % not yet identified - hypothesis: the compiled/static-cache attention path is less
  efficient than eager flash attention at large batch). Success criterion "compiled <= eager everywhere" NOT met for the
  baseline at large batch -> report each system's BEST mode per configuration (min over gen modes) for the fair comparison.
- First call (compile + capture) costs 1.7-16 s per new shape: a deployment cost, reported separately.

### Phase 12.5c — re-measure compiled/static generation (code, 2026-12-24)
- `scripts/run_experiment.py`: `reset_generation_state()` before every configuration in static/compiled generation
  mode (clears persistent KV caches; compiled: torch._dynamo.reset() -> drops graphs + CUDA-graph pools). Keeps memory
  and peak_allocated_mb per configuration clean; model stays loaded. Unit test in tests/test_runner.py.
- `configs/experiments_v2b.yaml` (key_compiled + abl_static, 80 configs, same seed), `cluster/sweep_v2b.sbatch`
  (-> results/raw/v2/sweep_v2b.csv). Tests: 18 passed, 3 GPU-only skipped.

### CPU utilisation added to the sampler (2026-12-25)
- `profiling/energy.py`: `CpuUsage` (OS CPU-time counters at window start/end, no polling), recorded by `GpuSampler` as
  `sampled_cpu_cores_busy`, `sampled_cpu_util_frac`, `sampled_cpu_main_thread_frac`, `sampled_cpu_cores_available`.
  Reason: sacct TotalCPU is 0 on this cluster (no CPU accounting), so job 8017 has no CPU numbers.
- Caveat: synchronize() spin-waits, so a busy main thread is not evidence of a CPU bottleneck; use GPU idle time (nsys).
- Not in job 8044 (started with the previous code). Tests: 15 passed, 4 GPU-only skipped.
