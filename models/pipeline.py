"""Full VL-JEPA inference pipeline assembled from the four components.

    video ──X-encoder──> visual tokens ──Predictor(+query)──> predicted embedding [1536]
                                                                 │
                         ┌───────────────────────────────────────┼─────────────────────┐
                 classify: cosine vs cached                 decode (selective):        embedding
                 Y-encoder label embeddings                 Y-decoder stand-in         only (default)

Modes
    forward(video, queries, decode=False)   -> predicted embeddings [B, Q, 1536]
    forward(..., decode=True | decode_rate)  -> + generated token ids for the decoded subset
    classify(video, queries, labels)         -> cosine scores [B, Q, num_labels] and argmax

Multiple queries per video
    With Q queries, the visual tokens are repeated Q times and the predictor runs on B*Q
    sequences. This is the straightforward (no reuse) cost; it is what Q3 measures.

Selective decoding for profiling
    `decode_rate` in [0, 1]: over many calls, exactly that fraction of predictions is decoded
    (fractional "decode credit" carried between calls; reset with reset_decode_credit()). This fixes
    the *amount* of decoding so its cost can be measured; it does not model *when* decoding fires on
    real video (that is research question Q4, still open - needs a real-video dataset + trigger).

Timing hooks
    Every stage runs inside `self._section(name)`, which is a no-op unless a profiler object with
    a `.section(name)` context manager is attached via `pipeline.timer = ...` (Phase 7).

Components load lazily (on first use) so CPU tests on an 8 GB laptop only hold what they need.
"""
import contextlib
import math

import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu
import torch.nn.functional as F  # source: same as torch

from models.decoder import YDecoder
from models.encoder import XEncoder
from models.predictor import Predictor
from models.y_encoder import YEncoder
from profiling.nvtx import region


class VLJEPAPipeline:
    STAGES = ("encoder", "predictor", "y_encoder", "decoder")

    def __init__(self, dtype=torch.bfloat16, device="cpu", predictor_kwargs: dict | None = None,
                 encoder_mode: str = "eager", decoder_mode: str = "eager"):
        """encoder_mode: models.encoder.ENCODER_MODES; decoder_mode: eager | static | compiled (Phase 12)."""
        self.encoder_mode, self.decoder_mode = encoder_mode, decoder_mode
        self.dtype, self.device = dtype, torch.device(device)
        self.predictor_kwargs = predictor_kwargs or {}
        self._encoder = self._predictor = self._y_encoder = self._decoder = None
        self.timer = None  # set by profiling code
        self._decode_credit = 0.0

    def reset_decode_credit(self) -> None:
        self._decode_credit = 0.0

    def num_to_decode(self, num_predictions: int, rate: float) -> int:
        """'Decode credit': carries the fractional part across calls so that over many calls exactly
        `rate` of all predictions get decoded (e.g. 1 prediction/call, rate 0.35 -> 35 of 100 calls)."""
        self._decode_credit += rate * num_predictions
        n = math.floor(self._decode_credit + 1e-9)
        self._decode_credit -= n
        return n

    # ---- lazy components ---------------------------------------------------
    @property
    def encoder(self) -> XEncoder:
        if self._encoder is None:
            self._encoder = XEncoder(dtype=self.dtype, device=self.device, mode=self.encoder_mode)
        return self._encoder

    @property
    def predictor(self) -> Predictor:
        if self._predictor is None:
            self._predictor = Predictor(dtype=self.dtype, device=self.device, **self.predictor_kwargs)
        return self._predictor

    @property
    def y_encoder(self) -> YEncoder:
        if self._y_encoder is None:
            self._y_encoder = YEncoder(dtype=self.dtype, device=self.device)
        return self._y_encoder

    @property
    def decoder(self) -> YDecoder:
        if self._decoder is None:
            self._decoder = YDecoder(dtype=self.dtype, device=self.device, mode=self.decoder_mode)
        return self._decoder

    def _section(self, name):
        """Timer section (if a timer is attached) + profiler labels (if enabled, see profiling/nvtx.py)."""
        stack = contextlib.ExitStack()
        stack.enter_context(region(name))
        if self.timer is not None:
            stack.enter_context(self.timer.section(name))
        return stack

    # ---- stages --------------------------------------------------------------
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        with self._section("encoder"):
            return self.encoder(video)

    def predict(self, visual: torch.Tensor, queries: list[str]) -> torch.Tensor:
        """visual [B,N,1024], Q queries (same for every video) -> [B, Q, 1536]."""
        B, Q = visual.shape[0], len(queries)
        with self._section("predictor"):
            with region("predictor.tokenize"):
                tok = self.predictor.tokenize(queries)                   # [Q, L]
                ids = tok["input_ids"].repeat(B, 1)                      # [B*Q, L]
                mask = tok["attention_mask"].repeat(B, 1)
                vis = visual.repeat_interleave(Q, dim=0)                 # [B*Q, N, 1024]
            return self.predictor(vis, ids, mask).view(B, Q, -1)

    def decode(self, emb: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        with self._section("decoder"):
            return self.decoder(emb, max_new_tokens=max_new_tokens)

    def label_embeddings(self, labels: list[str]) -> torch.Tensor:
        with self._section("y_encoder"):
            return self.y_encoder.encode_labels(labels)

    # ---- public API ----------------------------------------------------------
    @torch.inference_mode()
    def forward(self, video: torch.Tensor, queries: list[str], decode: bool = False,
                decode_rate: float | None = None, max_new_tokens: int = 16) -> dict:
        emb = self.predict(self.encode(video), queries)                  # [B, Q, 1536]
        out = {"embedding": emb, "decoded_ids": None, "num_decoded": 0}
        rate = 1.0 if decode and decode_rate is None else (decode_rate or 0.0)
        n = self.num_to_decode(emb.shape[0] * emb.shape[1], rate)
        if n > 0:
            out["decoded_ids"] = self.decode(emb.flatten(0, 1)[:n], max_new_tokens)
            out["num_decoded"] = n
        return out

    __call__ = forward

    @torch.inference_mode()
    def classify(self, video: torch.Tensor, queries: list[str], labels: list[str]) -> dict:
        emb = self.predict(self.encode(video), queries)                  # [B, Q, 1536]
        lab = self.label_embeddings(labels)                              # [K, 1536]
        scores = F.normalize(emb.float(), dim=-1) @ F.normalize(lab.float(), dim=-1).T  # [B, Q, K]
        return {"scores": scores, "pred": scores.argmax(-1)}
