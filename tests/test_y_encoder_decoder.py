"""Phase 5 tests: Y-encoder (shape + label cache) and decoder stand-in (fixed-length generation)."""
import pytest  # source: PyPI "pytest", version 9.2.0
import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu

from models.decoder import YDecoder
from models.y_encoder import YEncoder

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def y_encoder(device, dtype):
    return YEncoder(dtype=dtype, device=device)


def test_y_encoder_shape(y_encoder):
    out = y_encoder.encode(["a person cooking", "a dog running"])
    print(f"\nY-encoder output: {tuple(out.shape)}; params: {y_encoder.num_parameters()}")
    assert out.shape == (2, 1536)
    assert torch.isfinite(out.float()).all()


def test_label_cache(y_encoder):
    y_encoder.clear_cache()
    labels = ["cooking", "running", "reading"]
    first = y_encoder.encode_labels(labels)
    assert y_encoder.cache_stats == {"hits": 0, "misses": 3}
    second = y_encoder.encode_labels(labels + ["swimming"])
    assert y_encoder.cache_stats == {"hits": 3, "misses": 4}
    assert torch.equal(first, second[:3])  # cached vectors are reused exactly


def test_decoder_fixed_length(device, dtype):
    dec = YDecoder(dtype=dtype, device=device)
    ids = dec(torch.randn(2, 1536), max_new_tokens=8)
    print(f"\ndecoder output ids: {tuple(ids.shape)}; params: {dec.num_parameters()}; text[0]={dec.to_text(ids)[0]!r}")
    assert ids.shape == (2, 8)
