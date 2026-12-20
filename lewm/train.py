"""Train LeWM on TwoRoom.

A plain-PyTorch port of the released training script (le-wm `train.py`, which runs
through Lightning + stable-pretraining): same loss, AdamW, gradient clipping and
per-step linear-warmup + cosine schedule. Logs to TensorBoard under runs/<name>.
"""

import argparse
import contextlib
import copy
import math
import os
import time

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from lewm.common import load_config, pick_device, seed_everything
from lewm.model import build_model, build_sigreg, lewm_loss, load_weights
from lewm.plan import evaluate
from lewm.tworoom import Windows, load_data


def lr_factor(step: int, total: int, warmup: int) -> float:
    """stable-pretraining's LinearWarmupCosineAnnealingLR: 0 -> 1 linearly, then cosine to 0."""
    if step < warmup:
        return step / warmup
    return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / (total - warmup)))


@torch.no_grad()
def validate(model, sigreg, windows, cfg) -> dict:
    model.eval()
    B = cfg["train"]["batch_size"]
    sums = {"loss": 0.0, "pred_loss": 0.0, "sigreg_loss": 0.0}
    n = 0
    for i in range(0, len(windows.val) - B + 1, B):
        out = lewm_loss(model, sigreg, *windows.batch(windows.val[i : i + B]), cfg)
        for k in sums:
            sums[k] += out[k].item()
        n += 1
    return {k: v / max(n, 1) for k, v in sums.items()}


@contextlib.contextmanager
def refreshed_bn(model, sigreg, windows, cfg, batches: int = 32):
    """Inside the block, BatchNorm running statistics are re-estimated at the current weights.

    The stored statistics trail the weights while the learning rate is high, so eval-mode
    numbers from mid-training read too pessimistic (README, "BatchNorm statistics"). Here
    they are replaced by a plain average over `batches` training batches. The stored ones
    return on exit, so training and the saved checkpoints stay as released.
    """
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]
    stored = [(copy.deepcopy(bn.state_dict()), bn.momentum) for bn in bns]
    was_training = model.training
    model.eval()
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None  # a plain average, not an exponential one
        bn.train()
    B = cfg["train"]["batch_size"]
    with torch.no_grad():
        for i in range(batches):
            lewm_loss(model, sigreg, *windows.batch(windows.train[i * B : (i + 1) * B]), cfg)
    model.eval()
    try:
        yield
    finally:
        for bn, (state, momentum) in zip(bns, stored):
            bn.load_state_dict(state)
            bn.momentum = momentum
        model.train(was_training)


def main():
    parser = argparse.ArgumentParser(description="Train LeWM on TwoRoom.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true", help="continue from checkpoints/<name>/last.pt")
    parser.add_argument("--init", help="start from these weights instead of a random initialisation")
    parser.add_argument(
        "--seed",
        type=int,
        help="seed for initialisation, batch order and dropout instead of the config's; "
        "outputs go to <name>_seed<N>. The dataset and the train/val split stay the config's",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = cfg["seed"]
    if args.seed is not None:
        seed = args.seed
        cfg["name"] += f"_seed{seed}"
    t = cfg["train"]
    device = pick_device()
    seed_everything(seed)
    run_dir, ckpt_dir = f"runs/{cfg['name']}", f"checkpoints/{cfg['name']}"
    os.makedirs(ckpt_dir, exist_ok=True)

    data = load_data(cfg)
    windows = Windows(data, cfg, device)
    model = build_model(cfg)
    if args.init:
        load_weights(model, args.init)
    model.to(device)
    sigreg = build_sigreg(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])

    B = t["batch_size"]
    steps_per_epoch = len(windows.train) // B  # drop_last, as released
    total_steps = steps_per_epoch * t["epochs"]
    warmup = max(1, int(t["warmup_frac"] * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total_steps, warmup))
    bf16 = t["bf16"] and device.type == "cuda"
    shuffle = torch.Generator().manual_seed(seed)

    start_epoch, step = 0, 0
    if args.resume:
        ckpt = torch.load(f"{ckpt_dir}/last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        shuffle.set_state(ckpt["shuffle"])
        start_epoch, step = ckpt["epoch"], ckpt["step"]

    writer = SummaryWriter(run_dir)
    writer.add_text("seed", str(seed))
    print(
        f"device={device} seed={seed} clips={len(windows.train)} train / {len(windows.val)} val, "
        f"{steps_per_epoch} steps/epoch x {t['epochs']} epochs = {total_steps} steps",
        flush=True,
    )

    tick = time.time()
    for epoch in range(start_epoch, t["epochs"]):
        model.train()
        order = windows.train[torch.randperm(len(windows.train), generator=shuffle).to(device)]
        for i in range(steps_per_epoch):
            pixels, action = windows.batch(order[i * B : (i + 1) * B])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                out = lewm_loss(model, sigreg, pixels, action, cfg)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            sched.step()
            step += 1

            if step % t["log_every"] == 0:
                frames_per_s = t["log_every"] * B * windows.num_steps / (time.time() - tick)
                tick = time.time()
                scalars = {
                    "train/loss": out["loss"].item(),
                    "train/pred_loss": out["pred_loss"].item(),
                    "train/sigreg_loss": out["sigreg_loss"].item(),
                    # collapse monitor: per-dimension std of the embeddings across the batch
                    "train/emb_std": out["emb"].float().std(dim=0).mean().item(),
                    "train/grad_norm": grad_norm.item(),
                    "train/lr": sched.get_last_lr()[0],
                    "train/frames_per_s": frames_per_s,
                }
                for k, v in scalars.items():
                    writer.add_scalar(k, v, step)
                print(
                    f"epoch {epoch + 1} step {step}/{total_steps} "
                    f"loss {scalars['train/loss']:.4f} pred {scalars['train/pred_loss']:.4f} "
                    f"sigreg {scalars['train/sigreg_loss']:.4f} emb_std {scalars['train/emb_std']:.3f} "
                    f"lr {scalars['train/lr']:.2e} {frames_per_s:.0f} frames/s",
                    flush=True,
                )

        last = epoch + 1 == t["epochs"]
        # Logs during training use refreshed BatchNorm statistics and are named for it. The saved
        # checkpoints keep the stored statistics: evaluate the final one with lewm.plan, as released.
        with refreshed_bn(model, sigreg, windows, cfg):
            for k, v in validate(model, sigreg, windows, cfg).items():
                writer.add_scalar(f"val_bn_refreshed/{k}", v, step)
            if (epoch + 1) % t["eval_every_epochs"] == 0 or last:
                result = evaluate(model, data, cfg, device, 50, (windows.action_mean, windows.action_std))
                writer.add_scalar("eval_bn_refreshed/success_rate", result["success_rate"], step)
                writer.add_scalar("eval_bn_refreshed/success_rate_by_epoch", result["success_rate"], epoch + 1)
                print(
                    f"epoch {epoch + 1} planning success {result['success_rate']:.0f}% "
                    "(50 episodes, BatchNorm statistics refreshed)",
                    flush=True,
                )

        ckpt = {
            "model": model.state_dict(),
            # what lewm.plan and lewm.probe need besides the weights; statistics of every row of the dataset
            "action_mean": windows.action_mean,
            "action_std": windows.action_std,
            "seed": seed,
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "shuffle": shuffle.get_state(),
            "epoch": epoch + 1,
            "step": step,
        }
        torch.save(ckpt, f"{ckpt_dir}/last.pt")
        if (epoch + 1) % t["save_every_epochs"] == 0 or last:
            keep = ("model", "action_mean", "action_std", "seed")
            torch.save({k: ckpt[k] for k in keep}, f"{ckpt_dir}/epoch_{epoch + 1}.pt")
        tick = time.time()  # do not count validation / planning in the throughput figure
    writer.close()


if __name__ == "__main__":
    main()
