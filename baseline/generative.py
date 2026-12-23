"""Matched generative baseline: a conventional token-by-token VLM built from the SAME parts.

    video ──X-encoder (same V-JEPA 2)──> visual tokens ──Linear(1024->2048)──┐
    query ──Llama tokenizer/embeddings───────────────────────────────────────┴─> full Llama-3.2-1B
                                                                                (16 layers, CAUSAL)
                                                                                generates N tokens

Why "matched": same vision encoder, same LLM family/weights as the VL-JEPA predictor, same
precision and device. The only differences are the ones VL-JEPA claims matter:
  * VL-JEPA: 8 bidirectional layers, ONE forward pass, outputs an embedding.
  * Baseline: all 16 causal layers, a prefill pass + `max_new_tokens` sequential decode steps
    (with KV cache), outputs text.

Output length is FIXED (min_new_tokens = max_new_tokens, so EOS cannot stop early); this makes
cost depend only on the configured length. The visual projection is UNTRAINED (cost only).
"""
import contextlib

import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu
from torch import nn  # source: same as torch
from transformers import AutoTokenizer, LlamaForCausalLM  # source: PyPI "transformers" (Hugging Face), version 5.27.1

from models.common import MODELS, GenerationRunner, generation_kwargs
from models.encoder import XEncoder
from profiling.nvtx import region


class GenerativeBaseline(nn.Module):
    def __init__(self, encoder: XEncoder | None = None, dtype: torch.dtype = torch.bfloat16,
                 device: torch.device | str = "cpu", encoder_mode: str = "eager", gen_mode: str = "eager"):
        """encoder_mode: see models.encoder.ENCODER_MODES; gen_mode: eager | static | compiled
        (same generation modes as the VL-JEPA decoder stand-in, models.common.generation_kwargs)."""
        super().__init__()
        spec = MODELS["llama"]
        self.gen_mode = gen_mode
        self._gen_kwargs = generation_kwargs(gen_mode)
        self.encoder = encoder if encoder is not None else XEncoder(dtype=dtype, device=device, mode=encoder_mode)
        self.lm = LlamaForCausalLM.from_pretrained(spec["id"], revision=spec["revision"], dtype=dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"])
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"  # generation needs left padding
        self.visual_proj = nn.Linear(XEncoder.hidden_size, self.lm.config.hidden_size, dtype=dtype)  # UNTRAINED
        self.dtype = dtype
        self.lm.to(device).eval().requires_grad_(False)
        self.visual_proj.to(device).requires_grad_(False)
        self._gen = GenerationRunner(self.lm, gen_mode)   # persistent KV cache in static/compiled modes
        self.timer = None

    @property
    def device(self) -> torch.device:
        return self.visual_proj.weight.device

    def num_parameters(self) -> dict:
        return {"encoder": self.encoder.num_parameters(),
                "llama": sum(p.numel() for p in self.lm.parameters()),
                "visual_proj": sum(p.numel() for p in self.visual_proj.parameters())}

    def _section(self, name):
        """Timer section (if a timer is attached) + profiler labels (if enabled, see profiling/nvtx.py)."""
        stack = contextlib.ExitStack()
        stack.enter_context(region(name))
        if self.timer is not None:
            stack.enter_context(self.timer.section(name))
        return stack

    @torch.inference_mode()
    def forward(self, video: torch.Tensor, queries: list[str], max_new_tokens: int = 16) -> torch.Tensor:
        """video [B,T,3,256,256], Q queries -> generated ids [B*Q, max_new_tokens]."""
        with self._section("encoder"):
            visual = self.encoder(video)                                          # [B, N, 1024]
        return self.generate_from_visual(visual, queries, max_new_tokens)

    __call__ = forward

    @torch.inference_mode()
    def generate_from_visual(self, visual: torch.Tensor, queries: list[str], max_new_tokens: int = 16) -> torch.Tensor:
        """visual tokens [B, N, 1024] -> generated ids [B*Q, max_new_tokens] (prefill + decode loop)."""
        with self._section("llm_generate"):
            B, Q = visual.shape[0], len(queries)
            tok = self.tokenizer(queries, return_tensors="pt", padding=True).to(self.device)
            q_emb = self.lm.get_input_embeddings()(tok["input_ids"]).repeat(B, 1, 1)  # [B*Q, L, 2048]
            q_mask = tok["attention_mask"].repeat(B, 1)
            v_emb = self.visual_proj(visual.to(self.dtype)).repeat_interleave(Q, dim=0)  # [B*Q, N, 2048]
            # left padding lives inside the query block, so put [query | visual] to keep padding on the left
            inputs = torch.cat([q_emb, v_emb], 1)
            mask = torch.cat([q_mask, torch.ones(v_emb.shape[:2], dtype=q_mask.dtype, device=self.device)], 1)
            out = self._gen.generate(inputs, mask, max_new_tokens, min_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=self.tokenizer.pad_token_id)
            return out[:, -max_new_tokens:]
