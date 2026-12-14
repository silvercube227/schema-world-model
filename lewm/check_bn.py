"""Is a checkpoint's eval-mode loss off because BatchNorm's running statistics lag the weights?

Validation loss three ways: with the stored running statistics (what eval mode and
planning use), with statistics re-estimated from training batches at the checkpoint's
weights, and with batch statistics (what training uses). If the first is far above
the other two, the stored statistics are stale and eval-mode numbers for this
checkpoint read too pessimistic.

    python -m lewm.check_bn --config configs/smoke.yaml --weights checkpoints/smoke/epoch_1.pt
"""

import argparse

import torch
from torch import nn

from lewm.common import load_config, pick_device, seed_everything
from lewm.model import build_model, build_sigreg, lewm_loss, load_weights
from lewm.train import validate
from lewm.tworoom import Windows, load_data


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Eval-mode loss vs BatchNorm running statistics.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--batches", type=int, default=32, help="training batches used to re-estimate")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = pick_device()
    seed_everything(cfg["seed"])
    windows = Windows(load_data(cfg), cfg, device)
    model = build_model(cfg)
    load_weights(model, args.weights)
    model.to(device)
    sigreg = build_sigreg(cfg).to(device)
    B = cfg["train"]["batch_size"]
    bns = {name: m for name, m in model.named_modules() if isinstance(m, nn.BatchNorm1d)}

    results = {"stored running statistics": validate(model, sigreg, windows, cfg)}
    stored_mean = {name: bn.running_mean.clone() for name, bn in bns.items()}

    # Re-estimate at these weights: a plain average over training batches (momentum=None).
    # validate() left the model in eval mode; only the BatchNorm layers go back to train mode.
    for bn in bns.values():
        bn.reset_running_stats()
        bn.momentum = None
        bn.train()
    for i in range(args.batches):
        lewm_loss(model, sigreg, *windows.batch(windows.train[i * B : (i + 1) * B]), cfg)
    results["re-estimated statistics"] = validate(model, sigreg, windows, cfg)
    lag = {name: (stored_mean[name] - bn.running_mean).abs() / bn.running_var.sqrt() for name, bn in bns.items()}

    for bn in bns.values():  # with no running statistics, eval mode normalises by the batch
        bn.running_mean = bn.running_var = None
    results["batch statistics"] = validate(model, sigreg, windows, cfg)

    for name, r in results.items():
        print(f"{name:26s} pred {r['pred_loss']:.4f}  sigreg {r['sigreg_loss']:.4f}")
    for name, v in lag.items():
        print(f"{name}: stored mean is off by {v.median():.2f} (median) / {v.max():.2f} (max) standard deviations")


if __name__ == "__main__":
    main()
