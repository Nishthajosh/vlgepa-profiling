# VL-JEPA Profiling & Characterization Study

> **Where do time, memory and energy go in VL-JEPA — and when is "predicting an embedding" actually cheaper
> than "generating tokens"?**

This repository reconstructs the inference pipeline of **VL-JEPA** (Meta FAIR, [arXiv:2512.10942](https://arxiv.org/abs/2512.10942))
from public components and profiles it as a *system*: per-component latency, memory, energy, scaling behaviour,
and a head-to-head comparison against a matched token-generating vision-language model.

- No official VL-JEPA code or weights are public. Every component here is assembled from public checkpoints
  (see [SOURCES.md](SOURCES.md)). Projection layers are **untrained**: fine for cost, meaningless for accuracy.
- Every number in this README is either **measured** (labelled *measured*, from our tests) or an
  **analytical estimate** (labelled *analytical*, from layer shapes). No latency results are reported yet. GPU
  measurements on the NVIDIA L40S cluster are in progress (see [Status](#12-status--roadmap)).

---

## Contents

1. [VL-JEPA in one picture](#1-vl-jepa-in-one-picture)
2. [The core idea: predict meaning, not words](#2-the-core-idea-predict-meaning-not-words)
3. [Component deep-dive](#3-component-deep-dive)
4. [Training vs. inference](#4-training-vs-inference)
5. [Tensor walk-through (8 frames, 1 query)](#5-tensor-walk-through-8-frames-1-query)
6. [Parameter budget](#6-parameter-budget)
7. [Systems perspective](#7-systems-perspective)
8. [Research questions → experiments](#8-research-questions--experiments)
9. [Our reconstruction: assumptions & deviations](#9-our-reconstruction-assumptions--deviations)
10. [Measurement methodology](#10-measurement-methodology)
11. [Repository map & how to run](#11-repository-map--how-to-run)
12. [Status & roadmap](#12-status--roadmap)
13. [Glossary](#13-glossary)
14. [References](#14-references)

---

## 1. VL-JEPA in one picture

```mermaid
flowchart LR
    V["🎞️ Video<br/>T frames · 256×256"] --> XE["<b>X-encoder</b><br/>V-JEPA 2 ViT-L · frozen<br/>304M"]
    XE -->|"visual tokens<br/>[N=(T/2)·256, 1024]"| VP["Linear 1024→2048"]
    Q["❓ Query text"] --> TOK["Llama tokenizer<br/>+ embeddings"]
    VP --> PRED["<b>Predictor</b><br/>last 8 layers of Llama-3.2-1B<br/>bidirectional · ~490M"]
    TOK --> PRED
    PRED -->|"mean-pool + Linear"| EMB(("predicted<br/>embedding<br/>1536-d"))

    L["🏷️ Candidate texts / labels"] --> YE["<b>Y-encoder</b><br/>EmbeddingGemma-300M<br/>+ Linear → 1536"]
    YE --> CACHE[("label-embedding<br/>cache")]
    EMB --> COS{"cosine<br/>similarity"}
    CACHE --> COS
    COS --> ANS["answer / class / retrieval"]

    EMB -. "only when needed<br/>(selective decoding)" .-> YD["<b>Y-decoder</b><br/>lightweight LM"]
    YD -.-> TXT["📝 text"]

    classDef frozen fill:#dbeafe,stroke:#1e40af,color:#000;
    classDef pred fill:#fef3c7,stroke:#b45309,color:#000;
    classDef opt fill:#f3f4f6,stroke:#6b7280,stroke-dasharray: 4 3,color:#000;
    class XE,YE frozen;
    class PRED pred;
    class YD,TXT opt;
```

**Read it left to right:**
1. The X-encoder turns the video into visual tokens.
2. The predictor reads those tokens together with the question.
3. It outputs **one 1,536-number vector**: a guess of *what the answer means*.

Most of the time that vector is used directly: it is compared against pre-computed embeddings of candidate
answers or labels. Text is produced **only when someone actually needs to read it** (dashed path).

---

## 2. The core idea: predict meaning, not words

A conventional vision-language model (VLM) answers by **generating text token by token**. VL-JEPA instead
**predicts the embedding of the answer** in one shot.

```mermaid
flowchart TB
    subgraph GEN["Conventional generative VLM"]
        direction LR
        g1["video + question"] --> g2["LLM prefill<br/>(all tokens, 1 pass)"] --> g3["decode token 1"] --> g4["decode token 2"] --> g5["…"] --> g6["decode token K"] --> g7["text"]
    end
    subgraph JEPA["VL-JEPA"]
        direction LR
        j1["video + question"] --> j2["predictor<br/>(all tokens, 1 pass)"] --> j3["1 embedding"] --> j4["compare with<br/>cached answers"]
        j3 -. "rarely" .-> j5["small decoder → text"]
    end
```

Why this matters for **systems**:

| | Generative VLM | VL-JEPA |
|---|---|---|
| Output | K text tokens | 1 vector (1,536 numbers) |
| Sequential steps | 1 prefill + **K dependent decode steps** | **1 pass** (+ decode only when triggered) |
| Dominant bottleneck (expected) | decode is **memory-bandwidth-bound** (re-reads all weights per token) | single pass is **compute-bound** (large matrix multiplies) |
| State kept per request | KV cache that grows with K | none after the pass |
| Answer space | open-ended text | embedding space; text is optional |
| Multiple candidate answers | generate or score each | one cosine similarity against a cache |

The paper calls the "decode only when needed" strategy **selective decoding**. For streaming video, the model can
watch the stream of predicted embeddings and decode only when the meaning changes.

**JEPA** = *Joint-Embedding Predictive Architecture*: predict the *representation* of a target, not
the target itself (pixels or words). VL-JEPA applies this to vision → language.

---

## 3. Component deep-dive

### 3.1 X-encoder: V-JEPA 2 ViT-L (frozen)

`models/encoder.py` · [`facebook/vjepa2-vitl-fpc64-256`](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256)

The video is cut into **tubelets**: small 3-D blocks of **2 frames × 16 × 16 pixels**. Each tubelet becomes one
token (a 1,024-number vector) through a 3-D convolution, and a 24-layer Vision Transformer (ViT-L) then lets all
tokens attend to each other.

```
 T frames (256×256)                 tubelets (2 × 16 × 16)                    tokens
 ┌────┐┌────┐┌────┐┌────┐          ┌──┬──┬─ … ─┬──┐  16×16 = 256 per          ┌─────────────┐
 │ f1 ││ f2 ││ f3 ││ f4 │  ──►     │  │  │     │  │  pair of frames    ──►   │ N × 1024    │
 └────┘└────┘└────┘└────┘          └──┴──┴─ … ─┴──┘                          └─────────────┘
   └─pair 1─┘  └─pair 2─┘          T/2 pairs × 256 tubelets                   N = (T/2) · 256
```

| Frames T | Visual tokens N | Source |
|---:|---:|---|
| 8 | 1,024 | **measured** (`tests/test_encoder.py`) — matches formula |
| 16 | 2,048 | **measured** — matches formula |
| 32 | 4,096 | formula |
| 64 | 8,192 | formula |

- **Parameters (measured):** 303.9M (paper: 304M).
- **Position information** is a 3-D rotary embedding computed from each token's (time, height, width) index, so
  any even number of frames works, not only the 64 frames used in training.
- The Hugging Face checkpoint also contains V-JEPA 2's *own* pre-training predictor. VL-JEPA does not use it,
  so our wrapper deletes it.

### 3.2 Predictor: last 8 layers of Llama-3.2-1B, made bidirectional

`models/predictor.py` · [`meta-llama/Llama-3.2-1B`](https://huggingface.co/meta-llama/Llama-3.2-1B) (layers 8–15 of 16)

```mermaid
flowchart LR
    VT["visual tokens<br/>[N, 1024]"] --> P1["Linear<br/>1024→2048"]
    QT["query token ids<br/>[L]"] --> P2["Llama embedding<br/>table [128256, 2048]"]
    P1 --> CAT["concat<br/>[N+L, 2048]"]
    P2 --> CAT
    CAT --> LAY["8 × Llama decoder layer<br/>(RoPE, GQA 32q/8kv heads,<br/>SwiGLU MLP 8192)<br/><b>no causal mask</b>"]
    LAY --> NORM["RMSNorm"] --> POOL["mean over<br/>non-padding tokens"] --> OUT["Linear<br/>2048→1536"] --> E(("1536-d"))
```

**Causal vs. bidirectional attention.** In a text generator, token *i* may only look at tokens ≤ *i*. This is
the **causal mask**, and it is what allows token-by-token generation. VL-JEPA's predictor does not generate,
so the mask is removed and every token sees every other token:

```
 causal (Llama as text generator)        bidirectional (VL-JEPA predictor)
        k1 k2 k3 k4 k5                          k1 k2 k3 k4 k5
   q1 [ ■  ·  ·  ·  · ]                    q1 [ ■  ■  ■  ■  ■ ]
   q2 [ ■  ■  ·  ·  · ]                    q2 [ ■  ■  ■  ■  ■ ]
   q3 [ ■  ■  ■  ·  · ]                    q3 [ ■  ■  ■  ■  ■ ]
   q4 [ ■  ■  ■  ■  · ]                    q4 [ ■  ■  ■  ■  ■ ]
   q5 [ ■  ■  ■  ■  ■ ]                    q5 [ ■  ■  ■  ■  ■ ]
```

- **Proof that ours really is bidirectional (measured):** changing the *last* token changes the hidden state at
  position 0 by 0.87; in a causal control run the change is exactly 0.0000 (`tests/test_predictor.py`).
- **Implementation note** (transformers 5.27.1): Llama's attention falls back to causal when no mask is passed.
  We set `is_causal=False` on every layer and pass an explicit padding mask. Details are in the docstring of
  `models/predictor.py`.
- **Parameters (measured):** the 8 layers have 486.6M (paper ≈ 490M). The embedding table (262.7M) is needed
  only to look up query tokens.

### 3.3 Y-encoder: EmbeddingGemma-300M

`models/y_encoder.py` · [`google/embeddinggemma-300m`](https://huggingface.co/google/embeddinggemma-300m)

It maps text to the same 1,536-d space (768-d output → Linear → 1,536).
- **During training** it provides the *target*: the embedding of the correct answer.
- **During inference** it embeds candidate answers or class labels. These rarely change, so they are computed
  once and **cached**. Our cache counts hits and misses, so cold vs. warm cost can be measured separately.

**Parameters (measured):** 307.6M + 1.2M projection.

### 3.4 Y-decoder and selective decoding

`models/decoder.py` · **stand-in:** [`HuggingFaceTB/SmolLM2-360M`](https://huggingface.co/HuggingFaceTB/SmolLM2-360M)

The paper uses a lightweight text decoder but does not specify its architecture. We use a small open LM as a
**documented stand-in**. The 1,536-d embedding goes through a Linear (1536 → 960) and becomes one "soft
prompt" token, and the LM then generates a fixed number of tokens.

**Selective decoding on a video stream** (concept):

```
time  ─────────────────────────────────────────────────────────────────►
clip    c1    c2    c3    c4    c5    c6    c7    c8    c9    c10
embed   e1    e2    e3    e4    e5    e6    e7    e8    e9    e10       ← predictor runs on EVERY clip (cheap, 1 pass)
change  ·     ·     ▲     ·     ·     ·     ▲     ·     ·     ·         ← meaning shifted?
decode              ✎                       ✎                           ← decoder runs only here (bursty)
```

The decoder becomes a **bursty, data-dependent workload**. How often it fires on real video, and how much each
burst costs, is research question **Q4**. Our profiler currently fixes the *amount* of decoding with a
`decode_rate` knob (0, 0.35, 1.0). *When* decoding fires on real video still needs a dataset and a trigger
rule (open item).

---

## 4. Training vs. inference

```mermaid
flowchart TB
    subgraph TRAIN["Training (paper — NOT done in this repo)"]
        direction LR
        tv["video"] --> tx["X-encoder<br/>(frozen)"] --> tp["Predictor"] --> te(("ŷ"))
        tq["query"] --> tp
        ta["target answer text"] --> ty["Y-encoder"] --> tt(("y"))
        te --- loss{{"embedding-space loss<br/>pull ŷ towards y"}}
        tt --- loss
    end
    subgraph INFER["Inference (what we profile)"]
        direction LR
        iv["video"] --> ix["X-encoder"] --> ip["Predictor"] --> ie(("ŷ"))
        iq["query"] --> ip
        ie --> ic{"cosine vs<br/>cached labels"}
        ie -.-> id["Y-decoder<br/>(selective)"]
    end
```

- In training, the loss is computed **between embeddings**, never over words. See the paper for the exact
  objective and which parts are trained.
- We **only profile inference**. Latency and memory depend on shapes, not on trained weight values, which is
  why untrained projections are acceptable here.

---

## 5. Tensor walk-through (8 frames, 1 query)

| Step | Tensor | Shape | Where |
|---|---|---|---|
| input video | pixels | `[1, 8, 3, 256, 256]` | `random_video()` |
| tubelet embedding | patches | `[1, 1024, 1024]` | `XEncoder` (Conv3d 2×16×16) |
| after 24 ViT-L layers | visual tokens | `[1, 1024, 1024]` | `XEncoder` → **measured** |
| visual projection | | `[1, 1024, 2048]` | `Predictor.visual_proj` |
| query embedding | | `[1, L, 2048]` | `Predictor.embed_tokens` |
| predictor input | | `[1, 1024+L, 2048]` | concat `[visual ∣ query]` |
| after 8 bidirectional layers | hidden | `[1, 1024+L, 2048]` | `Predictor.run_layers` |
| pooled + projected | **prediction** | `[1, 1536]` | **measured** `(2, 1536)` for batch 2 |
| label embeddings (cached) | | `[K, 1536]` | `YEncoder.encode_labels` |
| classification scores | cosine | `[1, Q, K]` | `VLJEPAPipeline.classify` |
| optional decode | token ids | `[1, max_new_tokens]` | `YDecoder` |

With **Q queries per video** the encoder runs **once**, and the visual tokens are repeated Q times, so the
predictor processes `B·Q` sequences (see §7.5 for why this matters).

---

## 6. Parameter budget

| Component | Our assembly (*measured*) | Paper |
|---|---:|---:|
| X-encoder (V-JEPA 2 ViT-L) | 303.9M | 304M |
| Predictor — 8 Llama layers | 486.6M | ~490M |
| Predictor — token embedding table | 262.7M | (not stated separately) |
| Predictor — projections (1024→2048, 2048→1536) | 5.2M | — |
| Y-encoder (EmbeddingGemma + proj) | 308.8M | ~300M |
| Y-decoder **stand-in** (SmolLM2-360M + proj) | 363.3M | not specified |
| **Total** | **≈1.73B** | **~1.6B** |
| *Matched baseline: encoder + full Llama-3.2-1B* | *303.9M + 1,235.8M* | — |

The difference from the paper's ~1.6B comes mainly from our decoder stand-in and from counting the embedding
table. Weights in bf16 take **≈3.5 GB** (*analytical*), only a small fraction of an L40S's 48 GB.

---

## 7. Systems perspective

This is the heart of the study. The paper argues VL-JEPA is *efficient*. A systems researcher asks: **efficient
where, under which load, and what becomes the new bottleneck?**

### 7.1 Two kinds of work: compute-bound vs. memory-bound

A GPU has two limits: how many calculations it can do per second (**FLOP/s**) and how many bytes it can read
from memory per second (**bandwidth**). The **roofline model** says which limit applies, based on a kernel's
**arithmetic intensity** (FLOPs done per byte read):

```
 achieved
 FLOP/s  ▲
         │                        ┌──────────────────────── compute roof (≈362 TFLOP/s bf16, L40S)
         │                      ╱ │
         │                    ╱   │   ● predictor / encoder / prefill
         │                  ╱     │     (≈1000 tokens per weight read
         │                ╱       │      → intensity ≈ 1000 FLOP/B)
         │              ╱ memory  │
         │            ╱   roof    │
         │          ╱ (864 GB/s)  │
         │  ●     ╱               │
         │ autoregressive decode  │
         │ (batch 1 → ≈1 FLOP/B)  │
         └────────────────────────┴─────────────────────────►  arithmetic intensity (FLOP/byte)
                                 ≈419  ← ridge point
```

- For a linear layer in bf16, intensity ≈ **number of tokens processed per weight read**.
- **VL-JEPA's predictor**, the encoder and the baseline's prefill all process ~1,000+ tokens at once →
  **compute-bound** (right of the ridge).
- **Autoregressive decode at batch 1** processes one token per full read of the weights → ≈1 FLOP/byte →
  **deeply memory-bound** (*analytical*: 2.61 GFLOP and 2.47 GB per step for Llama-3.2-1B).

**Hypothesis H1:** VL-JEPA's main win is avoiding the memory-bound decode loop, not reducing FLOPs. To be tested
in Phase 8–9.

### 7.2 Analytical FLOPs per request (batch 1, query length 16)

*Analytical. Dense bf16; "lin" = linear layers, "attn" = attention score/value products.*

| Frames | N tokens | Encoder lin | Encoder attn | Predictor lin | Predictor attn | **VL-JEPA total** | Baseline prefill (16 layers) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1,024 | 0.62 T | 0.10 T | 1.01 T | 0.07 T | **1.80 T** | 2.17 T |
| 16 | 2,048 | 1.24 T | 0.41 T | 2.01 T | 0.28 T | **3.94 T** | 4.58 T |
| 32 | 4,096 | 2.47 T | 1.65 T | 4.00 T | 1.11 T | **9.23 T** | 10.22 T |
| 64 | 8,192 | 4.95 T | **6.60 T** | 7.99 T | 4.42 T | **23.95 T** | 24.80 T |

The baseline additionally runs the same encoder plus K decode steps (2.61 GFLOP each at 8 frames).

Three things stand out:
1. **The predictor costs more than the encoder.** It has only 8 layers, but each is twice as wide
   (2048 vs. 1024) and processes all visual tokens.
2. **Attention takes over at long clips.** At 64 frames, encoder attention (6.60 T) exceeds its linear layers
   (4.95 T), because attention grows with N². Long-video cost is then driven by sequence length, not model
   size. This motivates the `visual_tokens: pooled:K` option.
3. **In FLOPs, VL-JEPA vs. baseline prefill differ by only ~1.2×.** So any large end-to-end gap must come from
   decoding, not from the single pass (→ H1).

### 7.3 Ideal lower-bound latency (L40S, batch 1, 8 frames)

*Analytical, perfect hardware utilisation. Real numbers will be higher; the measured/ideal ratio is itself a
finding (efficiency).*

| Stage | Bound type | Ideal time |
|---|---|---:|
| X-encoder | compute | ≈2.0 ms |
| Predictor | compute | ≈3.0 ms |
| Baseline prefill (16 layers) | compute | ≈6.0 ms |
| Baseline decode, per token | memory (2.47 GB read) | ≥2.9 ms |
| Baseline, 16 output tokens | memory | ≥46 ms |
| Y-decoder stand-in, per token | memory (0.72 GB read) | ≥0.8 ms |

Even in this idealised view, the generative baseline spends most of its time in the **decode loop** at batch 1.
Batching amortises weight reads across requests, which is exactly why batch size is a sweep dimension.

### 7.4 Memory

| Item | Size (*analytical*) | Notes |
|---|---:|---|
| All VL-JEPA weights (bf16) | ≈3.5 GB | encoder 0.61, predictor 1.50, Y-encoder 0.62, decoder 0.72 |
| Baseline KV cache | 32 KiB per token | 16 layers × 8 KV heads × 64 dims × K,V × bf16 |
| Baseline KV cache, batch 32 × 64 frames | ≈8.6 GB | grows with frames × batch × output length |
| VL-JEPA per-request state after the pass | ~0 | only the 1,536-d vector is kept |

VL-JEPA holds **no growing per-request state**. That makes it easier to batch and schedule than a generative
model, whose KV cache limits concurrency.

### 7.5 Scaling dimensions and what we expect

| Dimension | Expected effect | Systems question |
|---|---|---|
| **Frames** (8→64) | tokens grow linearly, attention quadratically | where does attention overtake linear layers in *measured* time? |
| **Batch size** | compute-bound stages saturate early; decode benefits most | at what batch does the baseline close the gap? |
| **Queries per video** | encoder runs once; predictor runs Q times | how much is lost by recomputation? |
| **Concurrent streams** | many small requests compete for one GPU | can predictor passes be batched across streams? |
| **Decode rate** | adds bursty, memory-bound work | what decode rate erases VL-JEPA's advantage (crossover)? |

**An important structural point — bidirectionality blocks prefix caching.** In a causal LLM, the visual tokens
come first and never see the question, so their KV cache can be **reused across questions** about the same
video. In VL-JEPA's bidirectional predictor, visual tokens attend to the query tokens, so their hidden states
**depend on the question**. Nothing past the encoder can be reused across queries. Multi-query workloads
therefore pay the full predictor cost per query, unless the architecture changes (e.g. query-independent visual
layers, or cross-attention). This is a concrete opportunity for systems/architecture co-design.

### 7.6 Where optimisation opportunities may hide (hypotheses to test)

- **H2 — Encoder reuse in streaming:** consecutive clips overlap. Can encoder outputs be reused across frames?
- **H3 — Query batching:** multi-query requests should batch predictor passes (already done) and possibly share
  work via architectural changes (§7.5).
- **H4 — Selective-decode scheduling:** decodes are bursty and memory-bound. Batching decodes across streams, or
  running them on a separate GPU partition, may matter more than making the predictor faster.
- **H5 — Long clips:** beyond some frame count, attention dominates; token pooling/compression becomes the main
  lever.

These are **hypotheses**, not findings. Phase 11 (`FINDINGS.md`) will keep or reject each one with measured
evidence.

---

## 8. Research questions → experiments

| Question | Experiment | Output |
|---|---|---|
| **Q1** Where do time, memory, energy go per component? | per-component CUDA-event timing, peak memory, NVML energy (`scripts/profile_once.py`, sweep) | stacked component-time bars; memory table; J per request |
| **Q2** Is VL-JEPA faster end-to-end than a matched generator? When? | same encoder + full Llama-3.2-1B generating K tokens (`baseline/generative.py`) vs. VL-JEPA at decode rates 0 / 0.35 / 1.0 | latency/throughput/energy curves; **crossover point** |
| **Q3** How does cost scale? | sweep frames {8,16,32,64} × batch {1…32} × queries {1,2,4,8} (`configs/experiments.yaml`) | scaling curves; OOM boundary |
| **Q4** How often does selective decoding fire on real video, and what does each decode cost? | decode-cost measured now; firing frequency needs real video + trigger rule (**open**) | decode cost per event; firing rate (future) |

Deep profiling (Phase 9): the PyTorch Profiler (top operators), Nsight Systems (timeline: gaps, CPU launch
overhead), and Nsight Compute (Tensor Core utilisation, bandwidth, roofline position per kernel). Nsight Compute
counters are currently admin-only on the cluster.

---

## 9. Our reconstruction: assumptions & deviations

| # | Item | Paper | Ours | Impact on profiling |
|---|---|---|---|---|
| A1 | Code/weights | not public | assembled from public checkpoints | architecture-faithful shapes; no accuracy claims |
| A2 | Projections | trained | **untrained** (random) | none on latency/memory; outputs meaningless |
| A3 | Y-decoder | "lightweight", unspecified | **SmolLM2-360M** stand-in, 1 prefix token | decode cost depends on this choice → reported as such |
| A4 | Frames | not confirmed | configurable 8/16/32/64 | swept |
| A5 | Visual tokens to predictor | unconfirmed (all vs. pooled) | **all** by default; `pooled:K` option | big effect at long clips (§7.2) |
| A6 | Token order | not specified | `[visual ∣ query]` (configurable) | negligible for cost |
| A7 | Decode trigger | semantic change in stream | fixed `decode_rate` | Q4 frequency still open |
| A8 | GPU software | — | torch 2.14.1+cu126 on cluster (2.16.0+cpu on laptop) | recorded per result row |

---

## 10. Measurement methodology

- **Timing:** CUDA events (timestamps on the GPU's own timeline) with `synchronize()` after each repetition.
  5 warm-up runs are discarded, then 100 measured runs. We report median, mean, **P99**, and std. Stages that do
  not run on every call (selective decode) are reported both averaged per call and "when run".
- **Memory:** `torch.cuda.max_memory_allocated()` (peak tensor memory) and `max_memory_reserved()` (what the
  allocator took from the GPU).
- **Energy:** NVML total-energy counter (millijoules) over the whole measured window, divided by the number of
  repetitions; power-sampling fallback. The GPU is identified by **UUID**, so on shared nodes we never read
  another user's GPU.
- **Reproducibility:** fixed seeds; every CSV row records GPU, driver, CUDA, torch, transformers, SLURM job and
  node. Every job logs which other jobs share the node (a noise source).
- **Validity:** laptop CPU runs are labelled `correctness_only` and are never reported as results.
- **Execution mode:** the v1 sweep (Phase 8) used PyTorch **eager mode** with Hugging Face's standard
  implementations (attention backend `sdpa` for every model) — no `torch.compile`, no CUDA graphs. Phase 12
  (measurement hardening) adds optimised variants — static KV cache + `torch.compile`/CUDA graphs for the decoder
  and the baseline's generation, precomputed rotary tables + compile/CUDA graphs for the encoder — and re-measures
  key configurations under a stricter protocol (randomised order, ≥100 repeats, continuous clock/throttle
  sampling). Results always state which mode they come from.
- **Deep profiling (Phase 9):** `scripts/profile_deep.py` (PyTorch Profiler per component + Nsight Systems
  workload with NVTX labels) via `cluster/profile.sbatch`; `cluster/ncu_probe.sbatch` checks whether Nsight
  Compute may read GPU counters. Profiled runs explain *where* time goes; latency numbers come only from the sweep.

---

## 11. Repository map & how to run

```
models/        encoder.py · predictor.py · y_encoder.py · decoder.py · pipeline.py · common.py (model IDs + pinned revisions)
data/          video.py — real video → [1, T, 3, 256, 256] (V-JEPA 2 preprocessing)
examples/      fetch_sample.sh — downloads the CC BY-SA demo clip (video itself not in git)
baseline/      generative.py — matched token-generating baseline
profiling/     timer.py · memory.py · energy.py · env_info.py · run_config.py (single measurement code path)
scripts/       profile_once.py (one config, table) · run_experiment.py (sweep → CSV) · infer.py (real video)
configs/       experiments.yaml (sweep grid + pilot)
cluster/       SLURM scripts for the GPU cluster (setup, model download, tests, pilot) + README
tests/         per-component tests (GPU-only tests auto-skip on CPU)
results/       raw CSVs / logs / profiles (gitignored)
LOG.md         chronological log of every phase · SOURCES.md — every package/model with source & licence
```

**Laptop (CPU, correctness only)**
```powershell
$conda = "D:\miniconda3\Scripts\conda.exe"
& $conda run -n vljepa python -m pytest -v -m "not slow"     # fast tests
& $conda run -n vljepa python -m pytest -v                   # all tests (loads models; slow on CPU)
& $conda run -n vljepa python scripts/profile_once.py --device cpu --frames 8 --repeats 3 --warmup 1
```

**Real video (demo clip from Wikimedia Commons, CC BY-SA 3.0 — see SOURCES.md)**
```bash
bash examples/fetch_sample.sh          # downloads + verifies examples/sample.webm (not in git)
python scripts/infer.py --mode classify --video examples/sample.webm \
       --candidates "playing guitar" "cooking" "a train arriving" --timing
```
`data/video.py` uses V-JEPA 2's own preprocessing (short edge 292 → centre crop 256 → ImageNet mean/std),
sampling T frames evenly over the clip. Scores are not meaningful (untrained projections; see §9 A2).

**GPU cluster (SLURM, L40S)** — see [cluster/README.md](cluster/README.md)
```bash
bash cluster/setup_env.sh && bash cluster/download_models.sh   # login node
sbatch cluster/gpu_tests.sbatch                                # all tests on GPU
sbatch cluster/pilot.sbatch                                    # pilot sweep
```

---

## 12. Status & roadmap

| Phase | | Status |
|---|---|---|
| 0–1 | Environment discovery & setup | ✅ |
| 2 | Scaffold | ✅ |
| 3 | X-encoder | ✅ token count & params verified |
| 4 | Predictor | ✅ bidirectionality proven, 486.6M params |
| 5 | Y-encoder, decoder stand-in, pipeline | ✅ |
| 6 | Matched generative baseline | ✅ |
| 7 | Measurement harness | ✅ (GPU-only tests pending on cluster) |
| 8 | Sweep runner | ✅ CPU pilot · ⏳ GPU pilot → full sweep |
| 9 | Deep profiling (PyTorch Profiler, nsys, ncu) | ⏳ ncu needs admin permission |
| 10 | Analysis & plots | ⏳ needs GPU data |
| 11 | Findings (`FINDINGS.md`) | ⏳ |

---

## 13. Glossary

| Term | Meaning |
|---|---|
| **Tubelet** | 3-D video patch (2 frames × 16 × 16 px) that becomes one token |
| **Token** | one vector the transformer processes (here 1,024 or 2,048 numbers) |
| **Causal mask** | attention rule "look only at earlier tokens"; needed for text generation |
| **Bidirectional attention** | every token sees every token; used by VL-JEPA's predictor |
| **Prefill / decode** | generative models first process the prompt in one pass (prefill), then produce tokens one by one (decode) |
| **KV cache** | stored keys/values of past tokens so decode does not recompute them; grows with length |
| **Arithmetic intensity** | FLOPs per byte read from memory; decides compute- vs. memory-bound |
| **Roofline** | plot of achievable FLOP/s vs. arithmetic intensity, bounded by compute and bandwidth "roofs" |
| **CUDA event** | GPU-side timestamp; correct way to time asynchronous GPU work |
| **P99** | 99th-percentile latency: the slow tail users notice |
| **Selective decoding** | produce text only when needed (e.g. when meaning changes) |
| **NVML** | NVIDIA Management Library: GPU power/energy/clock readings |

---

## 14. References

- VL-JEPA — arXiv:2512.10942, <https://arxiv.org/abs/2512.10942>
- V-JEPA 2 — code <https://github.com/facebookresearch/vjepa2>, model <https://huggingface.co/facebook/vjepa2-vitl-fpc64-256>
- Llama-3.2-1B — <https://huggingface.co/meta-llama/Llama-3.2-1B>
- EmbeddingGemma-300M — <https://huggingface.co/google/embeddinggemma-300m>
- SmolLM2-360M (decoder stand-in) — <https://huggingface.co/HuggingFaceTB/SmolLM2-360M>
- Roofline model — Williams, Waterman, Patterson, *Roofline: An Insightful Visual Performance Model*, CACM 2009
- NVIDIA L40S datasheet (bf16 dense ≈362 TFLOP/s, 864 GB/s) — <https://www.nvidia.com/en-us/data-center/l40s/>

All packages, versions and licences: [SOURCES.md](SOURCES.md). Full history of decisions: [LOG.md](LOG.md).
