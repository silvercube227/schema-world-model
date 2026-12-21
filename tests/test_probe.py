import numpy as np
import pytest
import torch

from lewm.common import load_config
from lewm.model import build_model
from lewm.probe import fit_linear, fit_mlp, one_step_error, probe_split, score
from lewm.tworoom import Renderer, collect


def test_linear_probe_recovers_a_linear_map():
    torch.manual_seed(0)
    z = torch.randn(500, 16)
    y = z @ torch.randn(16, 2) + 0.3
    s = score(fit_linear(z, y)(z), y)
    assert s["mse"] < 1e-8 and s["r"] > 0.9999


def test_mlp_probe_fits_what_a_linear_probe_cannot():
    torch.manual_seed(0)
    z = torch.randn(2000, 4)
    y = z[:, :2].abs()  # not linear in z
    linear, mlp = score(fit_linear(z, y)(z), y), score(fit_mlp(z, y)(z), y)
    assert mlp["mse"] < 0.2 * linear["mse"]


def test_probe_split_keeps_test_rows_in_held_out_episodes():
    lengths = np.full(100, 50)
    data = {"lengths": lengths, "pos": np.arange(5000 * 2, dtype=np.float32).reshape(5000, 2)}
    train, test = probe_split(data, n_train=1000, n_test=200)
    assert train[:, 0].max() < 2 * 4500 <= test[:, 0].min()  # first 90 episodes vs last 10


def test_one_step_error_normalises_actions_with_the_statistics_it_is_given():
    torch.manual_seed(0)
    cfg = {**load_config("configs/paper.yaml"), "img_size": 28}
    model, renderer = build_model(cfg).eval(), Renderer("cpu")
    for block in model.predictor.transformer.layers:  # action conditioning starts at zero: switch it on
        torch.nn.init.normal_(block.adaLN_modulation[-1].weight, std=0.5)
    data = collect(episodes=3, seed=0)
    still = {**data, "action": np.zeros_like(data["action"])}
    unit = (torch.zeros(2), torch.ones(2))
    # a huge std sends every normalised action to zero, which is what a dataset of zero actions gives
    flattened = one_step_error(model, renderer, data, cfg, (torch.zeros(2), torch.full((2,), 1e9)), n=16)
    assert flattened == pytest.approx(one_step_error(model, renderer, still, cfg, unit, n=16), rel=1e-4)
    assert flattened != pytest.approx(one_step_error(model, renderer, data, cfg, unit, n=16), rel=1e-4)
