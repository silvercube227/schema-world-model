import numpy as np
import torch

from lewm.probe import fit_linear, fit_mlp, probe_split, score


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
