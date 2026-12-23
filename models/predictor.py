"""Predictor: last 8 Transformer layers of Llama-3.2-1B, bidirectional, mean-pooled, projected to 1536-d.

Paper (VL-JEPA, arXiv:2512.10942): the predictor is initialised from the last 8 layers of
Llama-3.2-1B (~490M params), the causal mask is disabled, and the output is average-pooled
over non-padding tokens, then linearly projected into the 1,536-d shared space.

Input sequence (per video-query pair)
    [ visual tokens (V-JEPA 2, 1024-d -> Linear -> 2048-d) | query tokens (Llama embeddings) ]
    Order is configurable (`query_position`). ASSUMPTION: the paper does not fix the order.

Visual tokens fed to the predictor (`visual_tokens`)
    "all"       : every encoder token (default; e.g. 1024 tokens for 8 frames)
    "pooled:K"  : adaptive average pooling down to K tokens
    ASSUMPTION / UNCONFIRMED: the paper does not say whether tokens are compressed.

How causality is disabled (checked against the INSTALLED transformers 5.27.1)
    * transformers/models/llama/modeling_llama.py
        - LlamaAttention.__init__ sets `self.is_causal = True` (line 217)
        - LlamaDecoderLayer.forward(hidden_states, attention_mask, position_ids, ...,
          position_embeddings=(cos, sin)) passes the mask straight to the attention backend
          (lines 286-317); it does NOT build a causal mask itself - LlamaModel.forward does
          that with create_causal_mask (line 383), and we bypass LlamaModel.forward.
    * transformers/integrations/sdpa_attention.py
        - line 133: is_causal = kwarg if given else module.is_causal
        - line 149: is_causal = q_len > 1 and attention_mask is None and is_causal
          => with mask=None and module.is_causal=True the backend WOULD apply a causal mask.
    Therefore we (1) set `self_attn.is_causal = False` on all 8 layers, (2) pass `is_causal=False`
    explicitly, and (3) pass either no mask (no padding) or a key-padding mask
    [B, 1, 1, S] as an additive float mask (0 = attend, dtype-min = padding), which works for
    both the "sdpa" and "eager" backends. The bidirectionality test in tests/test_predictor.py proves it.

Rotary position embeddings
    Computed once with the model's own LlamaRotaryEmbedding (lines 73-150) for positions
    0..S-1 and passed to every layer as `position_embeddings=(cos, sin)`, exactly as
    LlamaModel.forward does (line 391).
"""
import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu
import torch.nn.functional as F  # source: same as torch
from torch import nn  # source: same as torch
from transformers import AutoTokenizer, LlamaModel  # source: PyPI "transformers" (Hugging Face), version 5.27.1

from models.common import MODELS, SHARED_DIM
from profiling.nvtx import region


class Predictor(nn.Module):
    def __init__(
        self,
        num_layers: int = 8,
        visual_dim: int = 1024,
        out_dim: int = SHARED_DIM,
        visual_tokens: str = "all",
        query_position: str = "after",
        use_final_norm: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        spec = MODELS["llama"]
        llama = LlamaModel.from_pretrained(spec["id"], revision=spec["revision"], dtype=dtype)
        cfg = llama.config
        total = cfg.num_hidden_layers  # 16 for Llama-3.2-1B
        self.layer_indices = list(range(total - num_layers, total))  # last 8: 8..15

        self.embed_tokens = llama.embed_tokens
        self.layers = nn.ModuleList([llama.layers[i] for i in self.layer_indices])
        self.norm = llama.norm if use_final_norm else nn.Identity()
        self.rotary_emb = llama.rotary_emb
        del llama  # drops layers 0..7 (not referenced anymore)

        for layer in self.layers:
            layer.self_attn.is_causal = False  # see module docstring

        hidden = cfg.hidden_size  # 2048
        # UNTRAINED projections (fine for latency/memory profiling; see README)
        self.visual_proj = nn.Linear(visual_dim, hidden, dtype=dtype)
        self.out_proj = nn.Linear(hidden, out_dim, dtype=dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"])
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        if visual_tokens != "all" and not visual_tokens.startswith("pooled:"):
            raise ValueError("visual_tokens must be 'all' or 'pooled:K'")
        if query_position not in ("after", "before"):
            raise ValueError("query_position must be 'after' or 'before'")
        self.visual_tokens = visual_tokens
        self.query_position = query_position
        self.hidden_size = hidden
        self.dtype = dtype
        self.to(device).eval().requires_grad_(False)

    # ------------------------------------------------------------------ utils
    @property
    def device(self) -> torch.device:
        return self.visual_proj.weight.device

    def num_parameters(self) -> dict:
        count = lambda m: sum(p.numel() for p in m.parameters())
        return {
            "layers": count(self.layers),
            "embed_tokens": count(self.embed_tokens),
            "visual_proj": count(self.visual_proj),
            "out_proj": count(self.out_proj),
            "norm": count(self.norm),
        }

    def tokenize(self, queries: list[str]) -> dict:
        return self.tokenizer(queries, return_tensors="pt", padding=True).to(self.device)

    def _compress(self, visual: torch.Tensor) -> torch.Tensor:
        if self.visual_tokens == "all":
            return visual
        k = int(self.visual_tokens.split(":")[1])
        return F.adaptive_avg_pool1d(visual.transpose(1, 2), k).transpose(1, 2)

    # ---------------------------------------------------------------- forward
    def build_inputs(self, visual: torch.Tensor, query_ids: torch.Tensor, query_mask: torch.Tensor):
        """Return (embeddings [B,S,2048], key mask [B,S] bool). visual: [B,N,1024]."""
        v = self.visual_proj(self._compress(visual.to(self.dtype)))
        q = self.embed_tokens(query_ids)
        v_mask = torch.ones(v.shape[:2], dtype=torch.bool, device=v.device)
        q_mask = query_mask.bool()
        if self.query_position == "after":
            return torch.cat([v, q], 1), torch.cat([v_mask, q_mask], 1)
        return torch.cat([q, v], 1), torch.cat([q_mask, v_mask], 1)

    def run_layers(self, x: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        """Run the 8 layers bidirectionally. Returns per-token hidden states [B,S,2048]."""
        B, S, _ = x.shape
        position_ids = torch.arange(S, device=x.device).unsqueeze(0).expand(B, -1)
        cos_sin = self.rotary_emb(x, position_ids=position_ids)
        attn_mask = None
        if not bool(key_mask.all()):  # additive key-padding mask [B,1,1,S]: 0 = attend, min = ignore
            attn_mask = torch.zeros(B, 1, 1, S, dtype=x.dtype, device=x.device)
            attn_mask = attn_mask.masked_fill(~key_mask[:, None, None, :], torch.finfo(x.dtype).min)
        for layer in self.layers:
            x = layer(x, attention_mask=attn_mask, position_ids=position_ids,
                      position_embeddings=cos_sin, is_causal=False)
        return self.norm(x)

    @torch.inference_mode()
    def forward(self, visual: torch.Tensor, query_ids: torch.Tensor, query_mask: torch.Tensor,
                return_hidden: bool = False):
        """visual [B,N,1024], query_ids/mask [B,L] -> predicted embedding [B,1536]."""
        with region("predictor.inputs"):        # visual projection + query embedding + concat
            x, key_mask = self.build_inputs(visual, query_ids, query_mask)
        with region("predictor.layers"):        # 8 bidirectional Llama layers
            h = self.run_layers(x, key_mask)
        with region("predictor.pool"):          # mean-pool + 2048->1536 projection
            m = key_mask.unsqueeze(-1).to(h.dtype)
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)  # mean over non-padding tokens
            out = self.out_proj(pooled)
        return (out, h) if return_hidden else out
