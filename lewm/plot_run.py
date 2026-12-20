"""Plot a run's TensorBoard scalars to runs/<name>/curves.png (same data as `tensorboard --logdir runs`)."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def read_scalars(run_dir: str) -> dict:
    acc = EventAccumulator(run_dir, size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


PANELS = [
    ("prediction loss", ["train/pred_loss", "val_bn_refreshed/pred_loss"], True),
    ("SIGReg loss", ["train/sigreg_loss", "val_bn_refreshed/sigreg_loss"], True),
    ("embedding std per dimension (0 = collapsed)", ["train/emb_std"], False),
    ("learning rate", ["train/lr"], False),
]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    run_dir = parser.parse_args().run_dir
    scalars = read_scalars(run_dir)

    fig, axes = plt.subplots(1, len(PANELS), figsize=(4.5 * len(PANELS), 3.6))
    for ax, (title, tags, log) in zip(axes, PANELS):
        for tag in tags:
            if tag in scalars:
                steps, values = zip(*scalars[tag])
                ax.plot(steps, values, marker="o" if len(steps) < 20 else None, label=tag)
        ax.set_title(title)
        ax.set_xlabel("optimizer step")
        if log:
            ax.set_yscale("log")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{run_dir}/curves.png", dpi=130)
    print(f"wrote {run_dir}/curves.png")
    for tag in sorted(scalars):
        first, last = scalars[tag][0], scalars[tag][-1]
        print(f"{tag:26s} step {first[0]:>6}: {first[1]:.4g}  ->  step {last[0]:>6}: {last[1]:.4g}")
