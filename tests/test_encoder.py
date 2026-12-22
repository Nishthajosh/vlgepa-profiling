"""Phase 3 tests: X-encoder output shape, token count vs. formula, parameter count."""
import pytest  # source: PyPI "pytest", version 9.2.0
import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu

from models.encoder import XEncoder, expected_num_tokens, random_video


@pytest.fixture(scope="module")
def encoder(device, dtype):
    return XEncoder(dtype=dtype, device=device)


def test_formula():
    assert expected_num_tokens(8) == 1024
    assert expected_num_tokens(16) == 2048
    assert expected_num_tokens(64) == 8192


@pytest.mark.slow
@pytest.mark.parametrize("frames", [8, 16])
def test_output_shape_matches_formula(encoder, frames):
    out = encoder(random_video(1, frames))
    print(f"\nframes={frames} -> output {tuple(out.shape)}, formula {expected_num_tokens(frames)} tokens")
    assert out.shape == (1, expected_num_tokens(frames), 1024)
    assert torch.isfinite(out.float()).all()


@pytest.mark.slow
def test_parameter_count(encoder):
    n = encoder.num_parameters()
    print(f"\nX-encoder parameters: {n:,} ({n / 1e6:.1f}M); paper: 304M")
    assert 290e6 < n < 320e6
