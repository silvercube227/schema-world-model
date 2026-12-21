"""Probes of a trained LeWM encoder / predictor on TwoRoom.

  position  linear and MLP probes of agent position (paper Tab. 3)
  small     does the latent keep track of the agent as it gets smaller, and of small motions?
  colour    how the model reacts to appearance-only changes (paper Fig. 8 plus a direct latent measure)

Each writes a JSON and a PNG under runs/<name>/probes/.
"""

import argparse
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_worldmodel.envs.two_room import ExpertPolicy, TwoRoomEnv

from lewm.common import load_config, pick_device, seed_everything
from lewm.model import build_model, load_weights
from lewm.tworoom import AGENT_COLOR, AGENT_RADIUS, Renderer, load_data, preprocess, stored_action_stats

# "yellow (paper)" is read off the paper's Fig. 11 example frames (approximate).
COLOURS = {"red (trained)": (255, 0, 0), "orange": (255, 128, 0), "yellow (paper)": (255, 225, 0),
           "magenta": (255, 0, 255), "green": (0, 200, 0), "blue": (0, 0, 255), "black": (0, 0, 0)}  # fmt: skip


@torch.inference_mode()
def embed(model, renderer, pos, cfg, color=AGENT_COLOR, radius=AGENT_RADIUS, batch=256) -> torch.Tensor:
    """Agent positions (N, 2) -> embeddings (N, D) of the corresponding frames."""
    pos = torch.as_tensor(pos, dtype=torch.float32)
    out = []
    for i in range(0, len(pos), batch):
        x = preprocess(renderer(pos[i : i + batch], color, radius), cfg["img_size"])
        out.append(model.encode({"pixels": x[:, None]})["emb"][:, 0].float().cpu())
    return torch.cat(out)


def probe_split(data, n_train=20000, n_test=5000, seed=0):
    """Random rows from the first 90% of episodes (train) and the last 10% (test)."""
    rng = np.random.default_rng(seed)
    cut = int(np.cumsum(data["lengths"])[int(0.9 * len(data["lengths"])) - 1])
    train = rng.choice(cut, size=n_train, replace=False)
    test = cut + rng.choice(len(data["pos"]) - cut, size=n_test, replace=False)
    return data["pos"][train], data["pos"][test]


class Standardizer:
    def __init__(self, x):
        self.mean, self.std = x.mean(0, keepdim=True), x.std(0, keepdim=True)

    def __call__(self, x):
        return (x - self.mean) / self.std


def fit_linear(z, y):
    """Least-squares linear probe with bias. Returns a predict function."""
    A = torch.cat([z, torch.ones(len(z), 1)], dim=1).double()
    W = torch.linalg.lstsq(A, y.double()).solution.float()
    return lambda q: torch.cat([q, torch.ones(len(q), 1)], dim=1) @ W


def fit_mlp(z, y, epochs=30, seed=0):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(z.shape[1], 256), torch.nn.ReLU(),
        torch.nn.Linear(256, 256), torch.nn.ReLU(),
        torch.nn.Linear(256, y.shape[1]),
    )  # fmt: skip
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(epochs):
        for idx in torch.randperm(len(z)).split(256):
            opt.zero_grad()
            torch.nn.functional.mse_loss(net(z[idx]), y[idx]).backward()
            opt.step()
    net.eval()
    return lambda q: net(q).detach()


def score(pred, target) -> dict:
    """MSE on standardised targets (mean and std over test samples) and Pearson r, as in the paper."""
    se = (pred - target).pow(2).mean(dim=1)
    r = [torch.corrcoef(torch.stack([pred[:, d], target[:, d]]))[0, 1].item() for d in range(target.shape[1])]
    return {"mse": se.mean().item(), "mse_std": se.std().item(), "r": float(np.mean(r))}


def position_probes(model, renderer, data, cfg):
    """Fit both probes on default-appearance frames. Returns scores and the fitted pieces."""
    pos_train, pos_test = probe_split(data)
    z_train, z_test = (embed(model, renderer, p, cfg) for p in (pos_train, pos_test))
    zs, ys = Standardizer(z_train), Standardizer(torch.from_numpy(pos_train))
    y_train, y_test = ys(torch.from_numpy(pos_train)), ys(torch.from_numpy(pos_test))
    linear = fit_linear(zs(z_train), y_train)
    mlp = fit_mlp(zs(z_train), y_train)
    scores = {"linear": score(linear(zs(z_test)), y_test), "mlp": score(mlp(zs(z_test)), y_test)}
    return scores, {"zs": zs, "ys": ys, "linear": linear, "pos_test": pos_test, "y_test": y_test, "z_test": z_test}


# ---------------------------------------------------------------- small moving objects


def run_small(model, renderer, data, cfg, out_dir, stats):
    """Shrink the agent below its trained size (std 7 px) and see what the latent keeps.

    presence: latent distance between a frame and the empty room, relative to the typical
              distance between two frames with the agent at different places.
    position: error of the position probe, (a) fitted at the trained size and applied to the
              smaller agent, (b) refitted at that size (is the information there at all?).
    motion:   latent change when the agent moves by d pixels, relative to the predictor's own
              one-step error (changes below that are invisible to the world model).
    """
    scores, fit = position_probes(model, renderer, data, cfg)
    zs, ys, linear, pos_test, y_test, z_ref = (fit[k] for k in ("zs", "ys", "linear", "pos_test", "y_test", "z_test"))
    pos_train, _ = probe_split(data)
    y_train = ys(torch.from_numpy(pos_train))
    pair_dist = (z_ref - z_ref[torch.randperm(len(z_ref))]).norm(dim=1).mean().item()
    with torch.inference_mode():  # the room with no agent drawn
        empty = preprocess(renderer.bg.to(torch.uint8)[None], cfg["img_size"])
        empty = model.encode({"pixels": empty[:, None]})["emb"][:, 0].float().cpu()
    px_per_std = ys.std.mean().item()

    rows = []
    for radius in (7.0, 5.0, 3.5, 2.5, 1.5, 1.0):
        z = embed(model, renderer, pos_test, cfg, radius=radius)
        refit = fit_linear(zs(embed(model, renderer, pos_train, cfg, radius=radius)), y_train)
        rows.append({
            "radius_px": radius,
            "presence": (z - empty).norm(dim=1).mean().item() / pair_dist,
            "probe_rmse_px_trained_size_probe": math.sqrt(score(linear(zs(z)), y_test)["mse"]) * px_per_std,
            "probe_rmse_px_refit": math.sqrt(score(refit(zs(z)), y_test)["mse"]) * px_per_std,
            "probe_r_refit": score(refit(zs(z)), y_test)["r"],
        })  # fmt: skip

    pred_err = one_step_error(model, renderer, data, cfg, stats)
    motion = []
    direction = torch.tensor([[1.0, 0.0]])
    centre = torch.from_numpy(pos_test).clamp(40, 184)  # stay clear of the outer walls
    for d in (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0):
        moved = embed(model, renderer, centre + d * direction, cfg)
        base = embed(model, renderer, centre, cfg)
        motion.append({"shift_px": d, "latent_change": (moved - base).norm(dim=1).mean().item(),
                       "relative_to_one_step_error": (moved - base).norm(dim=1).mean().item() / pred_err})  # fmt: skip

    result = {"position_probe_at_trained_size": scores, "by_radius": rows, "motion": motion,
              "one_step_prediction_error_norm": pred_err, "typical_frame_pair_distance": pair_dist}  # fmt: skip
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    radii = [r["radius_px"] for r in rows]
    ax[0].plot(radii, [r["presence"] for r in rows], "o-")
    ax[0].set(title="Is the agent in the latent at all?", xlabel="agent size (Gaussian std, px; trained at 7)",
              ylabel="latent distance to empty room\n(1 = two random frames)")  # fmt: skip
    ax[1].plot(radii, [r["probe_rmse_px_trained_size_probe"] for r in rows], "o-", label="probe fitted at trained size")
    ax[1].plot(radii, [r["probe_rmse_px_refit"] for r in rows], "s--", label="probe refitted at this size")
    ax[1].set(title="Position read-out error", xlabel="agent size (px)", ylabel="linear probe RMSE (px)", yscale="log")
    ax[1].legend()
    ax[2].plot([m["shift_px"] for m in motion], [m["relative_to_one_step_error"] for m in motion], "o-")
    ax[2].axhline(1.0, color="gray", ls="--", label="predictor's one-step error")
    ax[2].set(title="Smallest motion the latent registers", xlabel="agent shift (px)", xscale="log", yscale="log",
              ylabel="latent change / one-step error")  # fmt: skip
    ax[2].legend()
    for a in ax:
        a.grid(alpha=0.3)
    save(fig, result, out_dir, "small")


@torch.inference_mode()
def one_step_error(model, renderer, data, cfg, stats, n=512, seed=0) -> float:
    """Mean L2 norm of (predicted next embedding - actual), on unperturbed dataset clips."""
    from lewm.tworoom import Windows

    windows = Windows(data, cfg, renderer.device, stats)
    g = torch.Generator().manual_seed(seed)
    starts = windows.val[torch.randperm(len(windows.val), generator=g)[:n].to(renderer.device)]
    pixels, action = windows.batch(starts)
    out = model.encode({"pixels": pixels, "action": action})
    h = cfg["history_size"]
    pred = model.predict(out["emb"][:, :h], out["act_emb"][:, :h])
    return (pred - out["emb"][:, cfg["num_preds"] :]).norm(dim=-1).mean().item()


# ---------------------------------------------------------------- colour / appearance


def rollout_positions(env, policy, start, goal, steps):
    """Positions s_0..s_steps and actions a_0..a_{steps-1}; keeps going past the goal."""
    env._set_state(start)
    env._set_goal_state(goal)
    pos, act = [np.asarray(start, dtype=np.float32)], []
    info = {"state": pos[0], "goal_state": np.asarray(goal, dtype=np.float32)}
    for _ in range(steps):
        a = policy.get_action(info)
        _, _, _, _, info = env.step(a)
        act.append(a)
        pos.append(info["state"].copy())
    return np.stack(pos), np.stack(act)


@torch.inference_mode()
def surprise(model, renderer, pos, act, cfg, a_mean, a_std, colours, device) -> np.ndarray:
    """Prediction error at each frame (every `frameskip` env steps), as in the paper's Fig. 8.

    colours: one RGB per frame. Returns sum-over-dimensions squared error between the
    predicted and the observed embedding for frames 1..K (frame k predicted from up to
    `history_size` previous frames and the actions between them).
    """
    fs, h = cfg["frameskip"], cfg["history_size"]
    k = (len(pos) - 1) // fs
    frames = torch.cat([renderer(pos[i * fs][None], colours[i]) for i in range(k + 1)])
    z = model.encode({"pixels": preprocess(frames, cfg["img_size"])[None]})["emb"][0]  # (k+1, D)
    blocks = ((torch.from_numpy(act[: k * fs]) - a_mean) / a_std).reshape(k, -1).to(device)
    a_emb = model.action_encoder(blocks[None])[0]  # (k, D)
    out = []
    for t in range(1, k + 1):
        lo = max(0, t - h)
        pred = model.predict(z[None, lo:t], a_emb[None, lo:t])[0, -1]
        out.append((pred - z[t]).pow(2).sum().item())
    return np.array(out)


def run_colour(model, renderer, data, cfg, out_dir, device, stats, n_traj=100, steps=90, perturb_step=50):
    """Appearance-only change vs. a physical violation.

    surprise: predictor error along expert trajectories that are (a) left alone, (b) recoloured
              from `perturb_step` on, (c) teleported at `perturb_step` (paper Fig. 8).
    latent:   how far a recolour moves the embedding of the same scene, expressed as the
              agent displacement (px) that moves it equally far; and whether the position
              probe fitted on the trained colour still reads the position.
    """
    fs = cfg["frameskip"]
    a_mean, a_std = stats
    rng = np.random.default_rng(0)
    env = TwoRoomEnv()
    policy = ExpertPolicy(action_noise=cfg["data"]["action_noise"], seed=0)
    policy.set_env(env)
    k, kp = steps // fs, perturb_step // fs
    red = AGENT_COLOR
    recolours = {f"agent turns {n.split()[0]}": COLOURS[n] for n in ("yellow (paper)", "blue")}
    curves = {"no perturbation": [], **{n: [] for n in recolours}, "agent teleport": []}
    reset_seed = 10_000_000  # away from the seeds the training data used
    for _ in range(n_traj):
        while True:  # target in the other room, so the episode is long enough to perturb
            _, info = env.reset(seed=reset_seed)
            reset_seed += 1
            if env._constrain_target_by_min_steps(info["goal_state"]):
                break
        start, goal = info["state"].copy(), info["goal_state"].copy()
        pos, act = rollout_positions(env, policy, start, goal, steps)
        curves["no perturbation"].append(surprise(model, renderer, pos, act, cfg, a_mean, a_std, [red] * (k + 1), device))
        for name, rgb in recolours.items():
            recoloured = [red] * kp + [rgb] * (k + 1 - kp)
            curves[name].append(surprise(model, renderer, pos, act, cfg, a_mean, a_std, recoloured, device))
        jump = data["pos"][rng.integers(len(data["pos"]))]  # a random reachable position
        pos2, act2 = rollout_positions(env, policy, jump, goal, steps - perturb_step)
        pos_t = np.concatenate([pos[:perturb_step], pos2])
        act_t = np.concatenate([act[:perturb_step], act2])
        curves["agent teleport"].append(surprise(model, renderer, pos_t, act_t, cfg, a_mean, a_std, [red] * (k + 1), device))
    curves = {name: np.stack(v) for name, v in curves.items()}

    def paired(name):  # paired t-test at the perturbation frame; normal approximation (n = 100)
        d = curves[name][:, kp - 1] - curves["no perturbation"][:, kp - 1]
        t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
        return {"mean_increase": float(d.mean()), "t": float(t), "p": float(math.erfc(abs(t) / math.sqrt(2)))}

    scores, fit = position_probes(model, renderer, data, cfg)
    zs, ys, linear, pos_test, y_test, z_ref = (fit[k_] for k_ in ("zs", "ys", "linear", "pos_test", "y_test", "z_test"))
    px_per_std = ys.std.mean().item()
    centre = torch.from_numpy(pos_test).clamp(40, 184)
    shifts = [0.5, 1, 2, 4, 8, 16, 32, 64]
    base = embed(model, renderer, centre, cfg)
    move = [(embed(model, renderer, centre + torch.tensor([[d, 0.0]]), cfg) - base).norm(dim=1).mean().item() for d in shifts]
    recolour = []
    for name, rgb in COLOURS.items():
        z = embed(model, renderer, pos_test, cfg, color=rgb)
        change = (z - z_ref).norm(dim=1).mean().item()
        recolour.append({
            "colour": name,
            "latent_change": change,
            "equivalent_agent_shift_px": float(np.interp(change, move, shifts)),
            "probe_rmse_px": math.sqrt(score(linear(zs(z)), y_test)["mse"]) * px_per_std,
        })  # fmt: skip

    steps_axis = [fs * (i + 1) for i in range(k)]
    result = {
        "surprise": {n: {"mean": v.mean(0).tolist(), "std": v.std(0).tolist()} for n, v in curves.items()},
        "surprise_env_steps": steps_axis,
        "perturbation_at_env_step": perturb_step,
        "test_at_perturbation": {n: paired(n) for n in curves if n != "no perturbation"},
        "recolour": recolour,
        "latent_change_by_agent_shift_px": dict(zip(map(str, shifts), move)),
        "trajectories": n_traj,
    }
    fig, ax = plt.subplots(1, 3, figsize=(16, 3.9))
    for (name, v), c in zip(curves.items(), ("gray", "goldenrod", "tab:blue", "tab:red")):
        ax[0].plot(steps_axis, v.mean(0), color=c, label=name)
        ax[0].fill_between(steps_axis, np.maximum(v.mean(0) - v.std(0), 1.0), v.mean(0) + v.std(0), color=c, alpha=0.15)
    ax[0].axvline(perturb_step, color="gray", ls="--")
    ax[0].set(title=f"Surprise ({n_traj} trajectories)", xlabel="environment step", ylabel="prediction error (sum sq.)", yscale="log")
    ax[0].legend()
    names = [r["colour"] for r in recolour]
    ax[1].bar(names, [r["equivalent_agent_shift_px"] for r in recolour], color=[np.array(COLOURS[n]) / 255 for n in names], edgecolor="k")
    ax[1].set(title="Recolour = moving the agent by ... px", ylabel="equivalent agent shift (px)")
    ax[2].bar(names, [r["probe_rmse_px"] for r in recolour], color=[np.array(COLOURS[n]) / 255 for n in names], edgecolor="k")
    ax[2].set(title="Position read-out after recolour", ylabel="linear probe RMSE (px)\n(probe fitted on red)")
    for a in ax[1:]:
        a.tick_params(axis="x", rotation=30)
    for a in ax:
        a.grid(alpha=0.3)
    save(fig, result, out_dir, "colour")


def run_position(model, renderer, data, cfg, out_dir):
    scores, _ = position_probes(model, renderer, data, cfg)
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/position.json", "w") as f:
        json.dump(scores, f, indent=2)
    print(json.dumps(scores, indent=2))


def save(fig, result, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/{name}.png", dpi=130)
    with open(f"{out_dir}/{name}.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"wrote {out_dir}/{name}.png and {name}.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Probe a LeWM checkpoint on TwoRoom.")
    parser.add_argument("probe", choices=["position", "small", "colour"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", help="output folder (default runs/<name>/probes)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    device = pick_device()
    model = build_model(cfg)
    data, renderer = load_data(cfg), Renderer(device)
    stats = stored_action_stats(load_weights(model, args.weights), data)
    model.to(device).eval()
    out_dir = args.out or f"runs/{cfg['name']}/probes"
    if args.probe == "position":
        run_position(model, renderer, data, cfg, out_dir)
    elif args.probe == "small":
        run_small(model, renderer, data, cfg, out_dir, stats)
    else:
        run_colour(model, renderer, data, cfg, out_dir, device, stats)
