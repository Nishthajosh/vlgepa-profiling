"""Phase 5 end-to-end test: full VL-JEPA pipeline on CPU with 8 frames, all three modes."""
import pytest  # source: PyPI "pytest", version 9.2.0

from models.encoder import random_video
from models.pipeline import VLJEPAPipeline

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def pipe(device, dtype):
    return VLJEPAPipeline(dtype=dtype, device=device)


def test_embedding_mode(pipe):
    out = pipe(random_video(1, 8), ["What is happening?", "Where is this?"])
    print(f"\nembedding: {tuple(out['embedding'].shape)}, decoded: {out['num_decoded']}")
    assert out["embedding"].shape == (1, 2, 1536)
    assert out["decoded_ids"] is None


def test_classify_mode(pipe):
    labels = ["cooking", "running", "reading", "swimming"]
    out = pipe.classify(random_video(1, 8), ["What action is shown?"], labels)
    print(f"\nscores: {tuple(out['scores'].shape)}, pred: {out['pred'].tolist()}")
    assert out["scores"].shape == (1, 1, 4)
    assert out["scores"].abs().max() <= 1.0 + 1e-4  # cosine similarity range


def test_decode_mode(pipe):
    out = pipe(random_video(1, 8), ["Describe the video."], decode=True, max_new_tokens=8)
    assert out["num_decoded"] == 1 and out["decoded_ids"].shape == (1, 8)


def test_decode_rate_credit():
    """Counting logic only (no models loaded): B*Q=1, rate 0.35 -> 7 of 20 calls decode;
    B*Q=4, rate 0.35 over 20 calls -> 28 decodes; rate 0 -> none; rate 1 -> all."""
    p = VLJEPAPipeline()
    assert sum(p.num_to_decode(1, 0.35) for _ in range(20)) == 7
    p.reset_decode_credit()
    assert sum(p.num_to_decode(4, 0.35) for _ in range(20)) == 28
    p.reset_decode_credit()
    assert sum(p.num_to_decode(4, 0.0) for _ in range(20)) == 0
    assert all(p.num_to_decode(4, 1.0) == 4 for _ in range(20))
