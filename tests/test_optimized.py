"""Phase 12: optimised variants must compute the same thing as eager.

Tiny randomly-initialised V-JEPA 2 / Llama models (same code paths as the real checkpoints, no download, seconds).
  * rope cache: BIT-IDENTICAL encoder output (CPU)
  * static KV cache: same greedy tokens as the dynamic cache (CPU)
  * GPU-only: compiled / CUDA-graph encoder and compiled generation match eager within bf16 tolerance
"""
import pytest  # source: PyPI "pytest", version 9.2.0
import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu
from transformers import LlamaConfig, LlamaForCausalLM, VJEPA2Config, VJEPA2Model  # source: PyPI "transformers" (Hugging Face), version 5.27.1

from models import rope_cache
from models.common import GenerationRunner, generation_kwargs
from models.encoder import apply_encoder_mode


def tiny_encoder(device="cpu", dtype=torch.float32):
    torch.manual_seed(0)
    cfg = VJEPA2Config(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, crop_size=32, patch_size=16,
                       frames_per_clip=8, tubelet_size=2, pred_hidden_size=32, pred_num_hidden_layers=1,
                       pred_num_attention_heads=4, pred_num_mask_tokens=2)
    return VJEPA2Model(cfg).encoder.to(device=device, dtype=dtype).eval()


def tiny_lm(device="cpu", dtype=torch.float32):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    return LlamaForCausalLM(cfg).to(device=device, dtype=dtype).eval()


def video(frames=8, device="cpu", dtype=torch.float32):
    torch.manual_seed(1)
    return torch.randn(2, frames, 3, 32, 32, device=device, dtype=dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rope_cache_is_bit_identical(dtype):
    rope_cache.clear()
    enc = tiny_encoder(dtype=dtype)
    x = video(dtype=dtype)
    with torch.inference_mode():
        ref = enc(pixel_values_videos=x).last_hidden_state.clone()
        assert rope_cache.enable_rope_cache(enc) == 2            # one attention module per layer
        got1 = enc(pixel_values_videos=x).last_hidden_state      # builds the tables
        got2 = enc(pixel_values_videos=x).last_hidden_state      # reuses them
    assert torch.equal(got1, ref) and torch.equal(got2, ref)
    assert len(rope_cache._TABLES) == 1


def test_rope_cache_other_frame_counts():
    """Tables are keyed by token count: 4 and 8 frames each get their own entry and stay exact."""
    rope_cache.clear()
    enc = tiny_encoder()
    with torch.inference_mode():
        refs = {f: enc(pixel_values_videos=video(f)).last_hidden_state.clone() for f in (4, 8)}
        rope_cache.enable_rope_cache(enc)
        for f in (4, 8):
            assert torch.equal(enc(pixel_values_videos=video(f)).last_hidden_state, refs[f])
    assert len(rope_cache._TABLES) == 2


def _gen(lm, mode, device="cpu", runner=None, batch=3, seed=2):
    """Same code path as the models: GenerationRunner (persistent StaticCache in static/compiled modes)."""
    runner = runner or GenerationRunner(lm, mode)
    torch.manual_seed(seed)
    emb = torch.randn(batch, 4, lm.config.hidden_size, device=device, dtype=lm.dtype)
    mask = torch.ones(batch, 4, dtype=torch.long, device=device)
    with torch.inference_mode():
        return runner.generate(emb, mask, 8, min_new_tokens=8, do_sample=False, pad_token_id=0)[:, -8:]


def test_static_cache_same_tokens_as_dynamic():
    lm = tiny_lm()
    eager, static = _gen(lm, "eager"), _gen(lm, "static")
    assert eager.shape == (3, 8) and torch.equal(eager, static)


def _cache_ptrs(cache):
    return [(l.keys.data_ptr(), l.values.data_ptr()) for l in cache.layers]


def test_persistent_static_cache_reused_and_reset_correctly():
    """Phase 12.5: the SAME cache tensors (same data pointers) serve consecutive calls of one shape, results stay
    identical to the dynamic cache on every call (reset() works), and a new shape gets its own cache."""
    lm = tiny_lm()
    runner = GenerationRunner(lm, "static")
    ref_a, ref_b = _gen(lm, "eager", seed=2), _gen(lm, "eager", seed=5)
    first = _gen(lm, "static", runner=runner, seed=2)
    ptrs = _cache_ptrs(next(iter(runner.caches.values())))
    second = _gen(lm, "static", runner=runner, seed=5)                  # different inputs, same shape
    third = _gen(lm, "static", runner=runner, seed=2)
    assert torch.equal(first, ref_a) and torch.equal(second, ref_b) and torch.equal(third, ref_a)
    assert len(runner.caches) == 1 and _cache_ptrs(next(iter(runner.caches.values()))) == ptrs
    _gen(lm, "static", runner=runner, batch=2)
    assert len(runner.caches) == 2


def test_eager_mode_passes_no_cache():
    runner = GenerationRunner(tiny_lm(), "eager")
    _gen(runner.lm, "eager", runner=runner)
    assert runner.caches == {} and "cache_implementation" not in runner._kwargs


def test_generation_modes_reject_unknown():
    with pytest.raises(ValueError):
        generation_kwargs("fast")


# ---------------- GPU-only (cluster) ----------------
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["rope_cache+compile", "rope_cache+cudagraphs"])
def test_compiled_encoder_matches_eager(mode):
    rope_cache.clear()
    ref_enc = tiny_encoder("cuda", torch.bfloat16)
    x = video(device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        ref = ref_enc(pixel_values_videos=x).last_hidden_state.float().clone()
    enc = tiny_encoder("cuda", torch.bfloat16)          # same seed -> same weights
    run = apply_encoder_mode(enc, mode)
    with torch.inference_mode():
        for _ in range(5):                               # prefill + compile + capture + several replays
            if mode.endswith("cudagraphs"):
                torch.compiler.cudagraph_mark_step_begin()
            out = run(pixel_values_videos=x).last_hidden_state.float().clone()
    rel = ((out - ref).norm() / ref.norm()).item()
    assert rel < 2e-2, f"{mode}: relative difference {rel:.4f}"
    # the cached tables must survive the replays unchanged (job 8015: CUDA-graph replays overwrote them)
    stored = {k: [t.clone() for pair in v for t in pair] for k, v in rope_cache._TABLES.items()}
    rope_cache.clear()
    with torch.inference_mode():
        enable_check = tiny_encoder("cuda", torch.bfloat16)
        rope_cache.enable_rope_cache(enable_check)
        enable_check(pixel_values_videos=x)
    for k, tabs in stored.items():
        fresh = [t for pair in rope_cache._TABLES[k] for t in pair]
        assert all(torch.equal(a, b) for a, b in zip(tabs, fresh)), f"{mode}: rope tables changed during replays"


def test_compiled_modes_build_rope_tables_outside_the_graph(monkeypatch):
    """CPU check of the wrapper logic: when the compiled callable is first reached, the tables already exist."""
    seen = []

    def fake_compile(module, **kw):
        def compiled(**kwargs):
            seen.append(len(rope_cache._TABLES))
            return module(**kwargs)
        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    rope_cache.clear()
    enc = tiny_encoder()
    run = apply_encoder_mode(enc, "rope_cache+cudagraphs")
    with torch.inference_mode():
        for frames in (8, 8, 4):
            run(pixel_values_videos=video(frames=frames))
    assert len(seen) == 3 and all(n > 0 for n in seen)
    assert len(rope_cache._TABLES) == 2          # one entry per token count (8 and 4 frames)


@pytest.mark.gpu
def test_compiled_generation_first_tokens_match():
    lm = tiny_lm("cuda", torch.bfloat16)
    eager = _gen(lm, "eager", "cuda")
    runner = GenerationRunner(lm, "compiled")             # one runner = one persistent cache, like the models
    for _ in range(3):                                    # compile on first call, replay afterwards
        comp = _gen(lm, "compiled", "cuda", runner=runner)
    assert comp.shape == eager.shape
    assert torch.equal(comp[:, :2], eager[:, :2])         # bf16: later tokens may legitimately diverge
