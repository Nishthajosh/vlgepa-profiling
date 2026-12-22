"""Y-encoder: EmbeddingGemma-300M (google/embeddinggemma-300m) + linear projection to 1,536-d.

In VL-JEPA the Y-encoder embeds *text targets* (captions, answers, class labels) into the same
1,536-d space as the predictor output. At inference it is used for classification / retrieval:
the predicted embedding is compared (cosine similarity) with embeddings of candidate labels.

Label-embedding cache
    Candidate labels are usually fixed (e.g. 400 action classes), so their embeddings can be
    computed once and reused. `encode_labels` keeps a dict text -> 1536-d vector and only runs
    EmbeddingGemma on labels it has not seen. `cache_stats` lets the profiler report hits/misses,
    so we can measure both the cold (first call) and warm (cached) cost.

The 768 -> 1536 projection is UNTRAINED (fine for latency/memory; see README).
"""
import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu
from torch import nn  # source: same as torch
from sentence_transformers import SentenceTransformer  # source: PyPI "sentence-transformers", version 6.3.0

from models.common import MODELS, SHARED_DIM


class YEncoder(nn.Module):
    def __init__(self, out_dim: int = SHARED_DIM, dtype: torch.dtype = torch.bfloat16,
                 device: torch.device | str = "cpu"):
        super().__init__()
        spec = MODELS["y_encoder"]
        # NOTE: EmbeddingGemma does not support float16 activations (per its model card); use bf16 or fp32.
        if dtype == torch.float16:
            raise ValueError("EmbeddingGemma does not support float16; use bf16 or fp32")
        self.st = SentenceTransformer(spec["id"], revision=spec["revision"], device=str(device),
                                      model_kwargs={"dtype": dtype})
        self.st.eval()
        self.in_dim = self.st.get_embedding_dimension()  # 768 (renamed in sentence-transformers 6.x)
        self.proj = nn.Linear(self.in_dim, out_dim, dtype=dtype, device=device)
        self.proj.requires_grad_(False)
        self.dtype = dtype
        self._cache: dict[str, torch.Tensor] = {}
        self.cache_stats = {"hits": 0, "misses": 0}

    @property
    def device(self) -> torch.device:
        return self.proj.weight.device

    def num_parameters(self) -> dict:
        return {"embeddinggemma": sum(p.numel() for p in self.st.parameters()),
                "proj": sum(p.numel() for p in self.proj.parameters())}

    @torch.inference_mode()
    def encode(self, texts: list[str], batch_size: int = 32) -> torch.Tensor:
        """Uncached: texts -> [N, 1536]."""
        e = self.st.encode(texts, batch_size=batch_size, convert_to_tensor=True, show_progress_bar=False)
        return self.proj(e.to(device=self.device, dtype=self.dtype))

    def encode_labels(self, labels: list[str]) -> torch.Tensor:
        """Cached: labels -> [N, 1536]; only unseen labels are run through EmbeddingGemma."""
        hits = sum(l in self._cache for l in labels)
        self.cache_stats["hits"] += hits
        self.cache_stats["misses"] += len(labels) - hits
        missing = [l for l in dict.fromkeys(labels) if l not in self._cache]
        if missing:
            for text, vec in zip(missing, self.encode(missing)):
                self._cache[text] = vec
        return torch.stack([self._cache[l] for l in labels])

    def clear_cache(self) -> None:
        self._cache.clear()
        self.cache_stats = {"hits": 0, "misses": 0}
