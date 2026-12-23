"""Y-decoder STAND-IN.  *** ASSUMPTION — not the paper's decoder ***

The VL-JEPA paper uses a lightweight text decoder only when text is actually needed
("selective decoding"), but does not specify its architecture. For latency/memory profiling we
use a small, open, un-gated LM as a stand-in:

    HuggingFaceTB/SmolLM2-360M  (https://huggingface.co/HuggingFaceTB/SmolLM2-360M, Apache-2.0)

Conditioning: the 1,536-d predicted embedding -> Linear(1536 -> 960) -> ONE prefix token
(soft prompt) fed through `inputs_embeds`; the LM then greedily generates exactly
`max_new_tokens` tokens (EOS is suppressed via min_new_tokens so every run has the same
length, which makes timing comparable). The projection is UNTRAINED, so the text is
meaningless; only cost matters here.

Swap the model ID in models/common.py to profile a different stand-in size.
"""
import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu
from torch import nn  # source: same as torch
from transformers import AutoModelForCausalLM, AutoTokenizer  # source: PyPI "transformers" (Hugging Face), version 5.27.1

from models.common import MODELS, SHARED_DIM, GenerationRunner, generation_kwargs


class YDecoder(nn.Module):
    def __init__(self, in_dim: int = SHARED_DIM, num_prefix_tokens: int = 1,
                 dtype: torch.dtype = torch.bfloat16, device: torch.device | str = "cpu", mode: str = "eager"):
        """mode: eager | static | compiled (see models.common.generation_kwargs)."""
        super().__init__()
        self.mode = mode
        self._gen_kwargs = generation_kwargs(mode)
        spec = MODELS["decoder"]
        self.lm = AutoModelForCausalLM.from_pretrained(spec["id"], revision=spec["revision"], dtype=dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"])
        hidden = self.lm.config.hidden_size  # 960
        self.num_prefix_tokens = num_prefix_tokens
        self.prefix_proj = nn.Linear(in_dim, hidden * num_prefix_tokens, dtype=dtype)  # UNTRAINED
        self.dtype = dtype
        self.to(device).eval().requires_grad_(False)
        self._gen = GenerationRunner(self.lm, mode)   # persistent KV cache in static/compiled modes

    @property
    def device(self) -> torch.device:
        return self.prefix_proj.weight.device

    def num_parameters(self) -> dict:
        return {"lm": sum(p.numel() for p in self.lm.parameters()),
                "prefix_proj": sum(p.numel() for p in self.prefix_proj.parameters())}

    @torch.inference_mode()
    def forward(self, embedding: torch.Tensor, max_new_tokens: int = 16) -> torch.Tensor:
        """embedding [B, 1536] -> generated token ids [B, max_new_tokens]."""
        B = embedding.shape[0]
        prefix = self.prefix_proj(embedding.to(self.device, self.dtype)).view(B, self.num_prefix_tokens, -1)
        mask = torch.ones(B, self.num_prefix_tokens, dtype=torch.long, device=self.device)
        out = self._gen.generate(prefix, mask, max_new_tokens, min_new_tokens=max_new_tokens, do_sample=False,
                              pad_token_id=self.tokenizer.eos_token_id)
        return out[:, -max_new_tokens:]

    def to_text(self, ids: torch.Tensor) -> list[str]:
        return self.tokenizer.batch_decode(ids, skip_special_tokens=True)
