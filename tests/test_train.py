from lewm.common import load_config
from lewm.train import lr_factor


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
