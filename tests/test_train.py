import os
import sys

import numpy as np
import torch
from torch import nn

from lewm import train
from lewm.common import load_config
from lewm.model import build_model, build_sigreg
from lewm.train import lr_factor
from lewm.tworoom import Windows, action_stats, collect


def test_lr_schedule_warms_up_then_decays_to_zero():
    total, warmup = 1000, 10
    assert lr_factor(0, total, warmup) == 0.0  # first step runs at lr 0, as released
    assert lr_factor(5, total, warmup) == 0.5
    assert lr_factor(10, total, warmup) == 1.0
    assert abs(lr_factor(505, total, warmup) - 0.5) < 1e-9
    assert lr_factor(1000, total, warmup) < 1e-12


def test_config_inherits_from_base():
    cfg = load_config("configs/smoke.yaml")
    assert cfg["img_size"] == 112 and cfg["data"]["episodes"] == 300
    assert cfg["train"]["lr"] == 5.0e-5 and cfg["data"]["action_noise"] == 2.0  # from paper.yaml
    assert "base" not in cfg


def _tiny_setup():
    cfg = {**load_config("configs/paper.yaml"), "img_size": 28}
    cfg["train"] = {**cfg["train"], "batch_size": 8}
    torch.manual_seed(0)
    model, sigreg = build_model(cfg), build_sigreg(cfg)
    windows = Windows(collect(episodes=4, seed=0), cfg, "cpu")
    for m in model.modules():  # stored statistics that are clearly not the data's, as in mid-training
        if isinstance(m, nn.BatchNorm1d):
            m.running_mean += 5.0
    return cfg, model, sigreg, windows


def test_refreshed_bn_holds_the_statistics_of_the_training_batches():
    cfg, model, sigreg, windows = _tiny_setup()
    bn = model.projector.net[1]  # its input does not pass through another BatchNorm
    seen = []
    hook = bn.register_forward_hook(lambda module, inputs, output: seen.append(inputs[0]))
    with train.refreshed_bn(model, sigreg, windows, cfg, batches=4):
        hook.remove()
        inputs = torch.cat(seen)
        assert len(inputs) == 4 * 8 * 4  # 4 batches of 8 clips of 4 frames
        assert torch.allclose(bn.running_mean, inputs.mean(0), atol=1e-5)
        assert not model.training  # what validation and planning run in


def test_refreshed_bn_puts_the_stored_statistics_back():
    cfg, model, sigreg, windows = _tiny_setup()
    model.train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    momentum = model.projector.net[1].momentum
    with train.refreshed_bn(model, sigreg, windows, cfg, batches=4):
        pass
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)  # running statistics included
    assert model.projector.net[1].momentum == momentum  # the running average updates as before
    assert model.training


def test_a_run_saves_action_statistics_and_seed_in_a_checkpoint_per_epoch(tmp_path, monkeypatch, capsys):
    (tmp_path / "tiny.yaml").write_text(
        f"base: {os.path.abspath('configs/paper.yaml')}\n"
        "name: tiny\n"
        "img_size: 28\n"
        "model: {encoder_depth: 1, projector_hidden_dim: 32, predictor: {depth: 1, heads: 2, dim_head: 8, mlp_dim: 32}}\n"
        "data: {episodes: 3}\n"
        "train: {epochs: 2, batch_size: 4, log_every: 1000, eval_every_epochs: 2, save_every_epochs: 1}\n"
        "plan: {num_samples: 4, topk: 2, n_steps: 1}\n"
        "eval: {budget: 5}\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(train, "pick_device", lambda: torch.device("cpu"))  # a model this small is faster there
    monkeypatch.setattr(sys, "argv", ["lewm.train", "--config", "tiny.yaml", "--seed", "7"])
    train.main()

    # the dataset is the config's (seed 3072), whatever --seed says; its statistics cover every row
    mean, std = action_stats(dict(np.load("data/tworoom_3ep_seed3072_otherroom.npz")))
    for epoch in (1, 2):
        ckpt = torch.load(f"checkpoints/tiny_seed7/epoch_{epoch}.pt", weights_only=True)
        assert ckpt["seed"] == 7
        assert torch.equal(ckpt["action_mean"], mean) and torch.equal(ckpt["action_std"], std)
    assert "seed=7" in capsys.readouterr().out
