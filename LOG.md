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
