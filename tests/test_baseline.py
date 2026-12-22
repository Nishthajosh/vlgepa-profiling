"""Phase 6 test: matched generative baseline runs end-to-end and produces exactly N tokens."""
import pytest  # source: PyPI "pytest", version 9.2.0

from baseline.generative import GenerativeBaseline
from models.encoder import random_video

pytestmark = pytest.mark.slow


def test_baseline_generates_fixed_length(device, dtype):
    base = GenerativeBaseline(dtype=dtype, device=device)
    ids = base(random_video(1, 8), ["What is happening?", "Where is this?"], max_new_tokens=8)
    n = base.num_parameters()
    print(f"\nbaseline output ids: {tuple(ids.shape)}; params: "
          + ", ".join(f"{k}={v / 1e6:.1f}M" for k, v in n.items()))
    assert ids.shape == (2, 8)
