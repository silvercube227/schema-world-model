"""Does a trained checkpoint score well on our batches under our loss? No training.

With the authors' weights the prediction loss should sit far below "predict no
change", and feeding the actions any other way (shifted in time, shuffled, not
normalised, rescaled, offset) should make it worse. If our clip indexing or action
normalisation differed from what the model was trained on, "as trained" would not
be the best row.

    python -m lewm.check_loss --config configs/paper.yaml --weights checkpoints/official_tworoom/weights.pt
"""

import argparse

import torch

from lewm.common import load_config, pick_device, seed_everything
from lewm.model import build_model, build_sigreg, lewm_loss, load_weights
from lewm.tworoom import Windows, load_data


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Loss of a checkpoint on our training batches.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--batches", type=int, default=8)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = pick_device()
    seed_everything(cfg["seed"])
    windows = Windows(load_data(cfg), cfg, device)
    model = build_model(cfg)
    load_weights(model, args.weights)
    model.to(device).eval()
    sigreg = build_sigreg(cfg).to(device)
    B, ctx, n_preds = cfg["train"]["batch_size"], cfg["history_size"], cfg["num_preds"]
    mean = windows.action_mean.to(device, torch.float32)
    std = windows.action_std.to(device, torch.float32)

    def shifted(starts, rows):  # the clip's actions, taken `rows` dataset rows later
        idx = (starts[:, None] + windows.action_offsets + rows).clamp(0, len(windows.action) - 1)
        return windows.action[idx].reshape(len(starts), windows.num_steps, -1)

    variants = {f"actions shifted {k:+d} rows": (lambda s, a, k=k: shifted(s, k)) for k in (-5, -1, 1, 5)}
    variants["actions shuffled across clips"] = lambda s, a: a[torch.randperm(len(a)).to(device)]
    variants["actions not normalised"] = lambda s, a: (a.reshape(len(a), -1, 2) * std + mean).reshape(a.shape)
    for scale in (0.9, 1.1):
        variants[f"actions scaled by {scale}"] = lambda s, a, scale=scale: a * scale
    for axis, name in enumerate("xy"):  # a block is (x, y) repeated `frameskip` times
        on_axis = torch.arange(cfg["frameskip"] * cfg["action_dim"], device=device) % 2 == axis
        for b in (-0.1, 0.1):
            variants[f"action {name} offset by {b:+.1f}"] = lambda s, a, on_axis=on_axis, b=b: a + b * on_axis

    rows = ["as trained", *variants, "predict no change", "sigreg", "sigreg of a true Gaussian", "emb std"]
    sums = dict.fromkeys(rows, 0.0)
    for i in range(args.batches):
        starts = windows.train[i * B : (i + 1) * B]
        pixels, action = windows.batch(starts)
        out = lewm_loss(model, sigreg, pixels, action, cfg)
        emb = out["emb"]
        sums["as trained"] += out["pred_loss"].item()
        sums["sigreg"] += out["sigreg_loss"].item()
        sums["predict no change"] += (emb[:, :ctx] - emb[:, n_preds:]).pow(2).mean().item()
        sums["sigreg of a true Gaussian"] += sigreg(torch.randn_like(emb).transpose(0, 1)).item()
        sums["emb std"] += emb.std(dim=0).mean().item()
        for name, f in variants.items():
            sums[name] += lewm_loss(model, sigreg, pixels, f(starts, action), cfg)["pred_loss"].item()

    print(f"{args.batches} batches of {B} clips, eval mode")
    for name, v in sums.items():
        print(f"{name:30s} {v / args.batches:.4f}")


if __name__ == "__main__":
    main()
