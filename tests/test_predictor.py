"""Phase 4 tests: predictor shape, bidirectional attention, padding handling, parameter count.

Small visual inputs (16 random tokens) keep these fast on CPU; the layer math is identical
for 1024+ tokens.
"""
import pytest  # source: PyPI "pytest", version 9.2.0
import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu

from models.predictor import Predictor

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def predictor(device, dtype):
    return Predictor(dtype=dtype, device=device)


def _visual(predictor, b=1, n=16):
    return torch.randn(b, n, 1024, device=predictor.device)


def test_output_shape(predictor):
    tok = predictor.tokenize(["What is the person doing?", "Describe the scene."])
    out = predictor(_visual(predictor, b=2), tok["input_ids"], tok["attention_mask"])
    print(f"\npredictor output: {tuple(out.shape)}")
    assert out.shape == (2, 1536)
    assert torch.isfinite(out.float()).all()


def _hidden_pos0(predictor, visual, ids, mask):
    _, h = predictor(visual, ids, mask, return_hidden=True)
    return h[:, 0].float()


def test_attention_is_bidirectional(predictor):
    """Changing the LAST token must change the hidden state at position 0.

    In a causal model position 0 can only see itself, so it would not change. As a control we
    temporarily re-enable causal attention and check that position 0 then does NOT change.
    """
    visual = _visual(predictor)
    tok = predictor.tokenize(["what happens next"])
    ids, mask = tok["input_ids"], tok["attention_mask"]
    ids2 = ids.clone()
    ids2[0, -1] = (ids2[0, -1] + 1000) % predictor.embed_tokens.num_embeddings

    diff_bidir = (_hidden_pos0(predictor, visual, ids, mask) - _hidden_pos0(predictor, visual, ids2, mask)).abs().max().item()

    for layer in predictor.layers:  # control: causal
        layer.self_attn.is_causal = True
    orig = predictor.run_layers
    try:
        def causal_run(x, key_mask):
            B, S, _ = x.shape
            pos = torch.arange(S, device=x.device).unsqueeze(0).expand(B, -1)
            cs = predictor.rotary_emb(x, position_ids=pos)
            for layer in predictor.layers:
                x = layer(x, attention_mask=None, position_ids=pos, position_embeddings=cs, is_causal=True)
            return predictor.norm(x)
        predictor.run_layers = causal_run
        diff_causal = (_hidden_pos0(predictor, visual, ids, mask) - _hidden_pos0(predictor, visual, ids2, mask)).abs().max().item()
    finally:
        predictor.run_layers = orig
        for layer in predictor.layers:
            layer.self_attn.is_causal = False

    print(f"\nmax |change| at position 0 -- bidirectional: {diff_bidir:.4f}, causal control: {diff_causal:.4f}")
    assert diff_bidir > 1e-3, "position 0 did not react to the last token -> attention is NOT bidirectional"
    assert diff_causal == 0.0, "control failed: causal run should not let position 0 see later tokens"


def test_padding_is_ignored(predictor):
    """A short query padded inside a batch must give (almost) the same output as alone."""
    visual = _visual(predictor)
    alone = predictor.tokenize(["hi"])
    batch = predictor.tokenize(["hi", "a much longer query that forces padding of the first one"])
    out_alone = predictor(visual, alone["input_ids"], alone["attention_mask"]).float()
    out_batch = predictor(visual.expand(2, -1, -1), batch["input_ids"], batch["attention_mask"])[0:1].float()
    rel = ((out_alone - out_batch).norm() / out_alone.norm()).item()
    print(f"\nrelative difference padded vs alone: {rel:.4f}")
    assert rel < 0.05  # bf16 tolerance


def test_parameter_count(predictor):
    n = predictor.num_parameters()
    print("\npredictor parameters: " + ", ".join(f"{k}={v / 1e6:.1f}M" for k, v in n.items()))
    print(f"layers used: {predictor.layer_indices}")
    assert predictor.layer_indices == list(range(8, 16))
    assert 480e6 < n["layers"] < 500e6  # paper: ~490M
