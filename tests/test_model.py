from pathlib import Path

import pytest
import torch

from lewm.common import load_config
from lewm.model import build_model, build_sigreg, lewm_loss, load_weights

CFG = load_config("configs/paper.yaml")
OFFICIAL = Path("checkpoints/official_tworoom/weights.pt")


def test_parameter_count_matches_paper():
    model = build_model(CFG)
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert 5.0e6 < n(model.encoder) < 6.0e6  # paper: ~5M (ViT-Tiny)
    assert 10.0e6 < n(model.predictor) < 11.0e6  # paper: ~10M


@pytest.mark.skipif(not OFFICIAL.exists(), reason="official checkpoint not downloaded")
def test_official_checkpoint_loads_strict():
    model = build_model(CFG)
    load_weights(model, str(OFFICIAL))  # strict=True: raises on any key or shape mismatch


def test_sigreg_separates_gaussian_from_collapsed():
    torch.manual_seed(0)
    sigreg = build_sigreg(CFG)
    gaussian = sigreg(torch.randn(4, 128, 192))
    assert sigreg(torch.zeros(4, 128, 192)) > 10 * gaussian  # collapsed to a point
    assert sigreg(2 * torch.randn(4, 128, 192)) > 10 * gaussian  # wrong scale


def test_loss_shapes_and_gradients_reach_encoder():
    torch.manual_seed(0)
    cfg = {**CFG, "img_size": 28}
    model, sigreg = build_model(cfg), build_sigreg(cfg)
    pixels = torch.randn(8, 4, 3, 28, 28)
    action = torch.randn(8, 4, 10)
    out = lewm_loss(model, sigreg, pixels, action, cfg)
    assert out["emb"].shape == (8, 4, 192)
    out["loss"].backward()
    # end-to-end: no stop-gradient, so the encoder receives gradient from both terms
    assert model.encoder.embeddings.patch_embeddings.projection.weight.grad.abs().sum() > 0
