"""Analytical FLOPs and bytes per component and per call (dense bf16; ANALYTICAL, not measured).

Shapes (from the pinned model configs):
  V-JEPA 2 ViT-L encoder: 24 layers, width 1024, MLP 4096, tokens N = (frames/2)*256
  Llama-3.2-1B layer: width 2048, q/o 2048x2048, k/v 2048x512 (GQA 8 kv heads x 64), SwiGLU MLP 8192,
                      vocab 128256 (tied lm_head); predictor = 8 layers, baseline = 16 layers
  SmolLM2-360M (decoder stand-in): 32 layers, width 960, k/v 960x320 (5 kv heads x 64), MLP 2560, vocab 49152
FLOPs: 2 per multiply-add. Linear FLOPs per token per layer = 2 * (#weights of the layer's matmuls).
Attention score/value FLOPs per token per layer = 4 * context * (heads*head_dim).
Bytes (for arithmetic intensity): bf16 weights read once per call (per step for decoding) + activations
read+written by each matmul (2 bytes * tokens * (in+out) per matmul). This is a first-order estimate
(no cache effects, attention scores assumed fused, e.g. flash/SDPA).

The README §7.2 table is reproduced by tests/test_analysis.py.
"""
from dataclasses import dataclass

BF16 = 2  # bytes
QUERY_TOKENS = 16   # measured with the Llama tokenizer on profiling.run_config.make_queries (see LOG.md)
NEW_TOKENS = 16     # max_new_tokens used in the sweep


@dataclass(frozen=True)
class Layer:
    d: int        # hidden width
    kv: int       # k/v projection width (kv_heads * head_dim)
    ff: int       # MLP intermediate width
    gated: bool   # SwiGLU (3 MLP matmuls) vs plain MLP (2)

    @property
    def weights(self) -> int:
        mlp = (3 if self.gated else 2) * self.d * self.ff
        return 2 * self.d * self.d + 2 * self.d * self.kv + mlp

    @property
    def matmul_io(self) -> int:
        """Sum over the layer's matmuls of (in_features + out_features), per token."""
        attn = (self.d + self.d) * 2 + (self.d + self.kv) * 2
        mlp = (self.d + self.ff) * (3 if self.gated else 2)
        return attn + mlp


VIT_L = Layer(d=1024, kv=1024, ff=4096, gated=False)     # qkv as 3 separate d x d (kv = d)
LLAMA = Layer(d=2048, kv=512, ff=8192, gated=True)
SMOL = Layer(d=960, kv=320, ff=2560, gated=True)
LLAMA_VOCAB, SMOL_VOCAB = 128256, 49152


def visual_tokens(frames: int) -> int:
    return frames // 2 * 256


def _block(layer: Layer, n_layers: int, tokens_per_seq: int, n_seqs: int, context: int | None = None) -> dict:
    """FLOPs and bytes of n_layers transformer layers over n_seqs sequences of tokens_per_seq tokens."""
    ctx = tokens_per_seq if context is None else context
    tok = tokens_per_seq * n_seqs
    lin = 2 * layer.weights * tok * n_layers
    attn = 4 * tok * ctx * layer.d * n_layers
    w_bytes = layer.weights * BF16 * n_layers
    act_bytes = BF16 * tok * layer.matmul_io * n_layers
    return {"flops": lin + attn, "lin_flops": lin, "attn_flops": attn, "bytes": w_bytes + act_bytes}


def encoder(frames: int, batch: int) -> dict:
    return _block(VIT_L, 24, visual_tokens(frames), batch)


def predictor(frames: int, batch: int, queries: int, q_tokens: int = QUERY_TOKENS) -> dict:
    return _block(LLAMA, 8, visual_tokens(frames) + q_tokens, batch * queries)


def _decode_steps(layer, n_layers, vocab, n_seqs, steps, ctx0) -> dict:
    tot = {"flops": 0, "lin_flops": 0, "attn_flops": 0, "bytes": 0}
    for s in range(steps):
        b = _block(layer, n_layers, 1, n_seqs, context=ctx0 + s)
        head = 2 * layer.d * vocab * n_seqs
        tot["flops"] += b["flops"] + head
        tot["lin_flops"] += b["lin_flops"] + head
        tot["attn_flops"] += b["attn_flops"]
        tot["bytes"] += b["bytes"] + layer.d * vocab * BF16          # lm_head weights each step
    return tot


def decoder(n_decoded: float, new_tokens: int = NEW_TOKENS, prefix_tokens: int = 1) -> dict:
    """SmolLM2-360M stand-in generating new_tokens for n_decoded sequences (one batched call)."""
    n = max(int(round(n_decoded)), 0)
    if n == 0:
        return {"flops": 0, "lin_flops": 0, "attn_flops": 0, "bytes": 0}
    return _decode_steps(SMOL, 32, SMOL_VOCAB, n, new_tokens, prefix_tokens)


def baseline_generate(frames: int, batch: int, queries: int, new_tokens: int = NEW_TOKENS,
                      q_tokens: int = QUERY_TOKENS) -> dict:
    """Full Llama-3.2-1B: prefill over [query|visual] (produces token 1) + (new_tokens-1) decode steps."""
    S = visual_tokens(frames) + q_tokens
    pre = _block(LLAMA, 16, S, batch * queries)
    pre_head = 2 * LLAMA.d * LLAMA_VOCAB * batch * queries
    dec = _decode_steps(LLAMA, 16, LLAMA_VOCAB, batch * queries, new_tokens - 1, S + 1)
    return {"flops": pre["flops"] + pre_head + dec["flops"], "prefill_flops": pre["flops"] + pre_head,
            "decode_flops": dec["flops"], "bytes": pre["bytes"] + dec["bytes"],
            "prefill_bytes": pre["bytes"], "decode_bytes": dec["bytes"]}


# L40S datasheet values (labelled as such in every figure)
L40S_PEAK_BF16 = 362e12   # dense bf16 tensor FLOP/s
L40S_BW = 864e9           # bytes/s
RIDGE = L40S_PEAK_BF16 / L40S_BW
