"""Goal-reaching evaluation by CEM planning in latent space.

Follows the released pipeline (le-wm `eval.py`, stable-worldmodel `CEMSolver`,
`WorldModelPolicy` and `World.evaluate`): start from a dataset state, the goal is
the state `goal_offset` steps later in the same episode, and an episode succeeds
if the agent gets within 16 px of the goal inside the step budget. The cost of a
candidate plan is the model's own `get_cost` (official code, unchanged).
"""

import argparse
import json
import time

import numpy as np
import torch
from stable_worldmodel.envs.two_room import TwoRoomEnv

from lewm.common import load_config, pick_device
from lewm.model import build_model, load_weights
from lewm.tworoom import load_data, preprocess, stored_action_stats


@torch.inference_mode()
def cem_plan(model, pixels, goal, cfg: dict, generator) -> torch.Tensor:
    """One CEM solve for one environment.

    pixels, goal: (3, S, S) preprocessed frames. Returns the final mean plan,
    (horizon, action_block * action_dim), in normalised action units.
    """
    p = cfg["plan"]
    n, horizon, dim = p["num_samples"], p["horizon"], p["action_block"] * cfg["action_dim"]
    device = pixels.device
    info = {
        "pixels": pixels.expand(1, n, 1, *pixels.shape),
        "goal": goal.expand(1, n, 1, *goal.shape),
        "action": torch.zeros(1, n, 1, dim, device=device),
    }
    mean = torch.zeros(1, horizon, dim, device=device)
    std = p["var_scale"] * torch.ones(1, horizon, dim, device=device)
    for _ in range(p["n_steps"]):
        cand = torch.randn(1, n, horizon, dim, generator=generator, device=device)
        cand = cand * std[:, None] + mean[:, None]
        cand[:, 0] = mean  # the current mean is always a candidate
        cost = model.get_cost(dict(info), cand)  # (1, n)
        elite = cand[0, cost[0].topk(p["topk"], largest=False).indices]
        mean, std = elite.mean(0, keepdim=True), elite.std(0, keepdim=True)
    return mean[0]


def sample_eval_rows(data: dict, episodes: int, goal_offset: int, seed: int) -> np.ndarray:
    """Start rows, drawn as le-wm eval.py does: uniformly over rows with goal_offset steps left."""
    lengths = data["lengths"]
    step_idx = np.concatenate([np.arange(n) for n in lengths])
    max_start = np.repeat(lengths - goal_offset - 1, lengths)
    valid = np.flatnonzero(step_idx <= max_start)
    pick = np.random.default_rng(seed).choice(len(valid) - 1, size=episodes, replace=False)
    return np.sort(valid[pick])


@torch.inference_mode()
def evaluate(model, data: dict, cfg: dict, device, episodes: int, stats) -> dict:
    """Planning success rate (percent) over `episodes` dataset-seeded goals.

    stats: the action (mean, std) the model was trained with; plans are in those units.
    """
    model.eval()
    e, p = cfg["eval"], cfg["plan"]
    rows = sample_eval_rows(data, episodes, e["goal_offset"], e["seed"])
    a_mean, a_std = (t.to(device) for t in stats)
    generator = torch.Generator(device=device).manual_seed(e["seed"])
    env = TwoRoomEnv()
    env.reset(seed=0)

    def frame():
        img = torch.from_numpy(env.render()).permute(2, 0, 1)[None].to(device)
        return preprocess(img, cfg["img_size"])[0]

    successes, final_dist = [], []
    for row in rows:
        start, goal_pos = data["pos"][row], data["pos"][row + e["goal_offset"]]
        env._set_state(goal_pos)
        goal = frame()
        env._set_state(start)
        env._set_goal_state(goal_pos)
        success, steps = False, 0
        while steps < e["budget"] and not success:
            plan = cem_plan(model, frame(), goal, cfg, generator)[: p["receding_horizon"]]
            actions = plan.reshape(-1, cfg["action_dim"]) * a_std + a_mean
            for a in actions.cpu().numpy():
                _, _, success, _, info = env.step(a)
                steps += 1
                if success or steps >= e["budget"]:
                    break
        successes.append(bool(success))
        final_dist.append(info["distance_to_target"])
    return {
        "success_rate": 100.0 * float(np.mean(successes)),
        "episodes": episodes,
        "mean_final_distance_px": float(np.mean(final_dist)),
    }


def random_policy_success(data: dict, cfg: dict, episodes: int) -> float:
    """Success rate (percent) of uniformly random actions on the same episodes: the floor."""
    e = cfg["eval"]
    rng = np.random.default_rng(e["seed"])
    env = TwoRoomEnv()
    env.reset(seed=0)
    wins = 0
    for row in sample_eval_rows(data, episodes, e["goal_offset"], e["seed"]):
        env._set_state(data["pos"][row])
        env._set_goal_state(data["pos"][row + e["goal_offset"]])
        for _ in range(e["budget"]):
            if env.step(rng.uniform(-1, 1, cfg["action_dim"]).astype(np.float32))[2]:
                wins += 1
                break
    return 100.0 * wins / episodes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Planning success of a checkpoint on TwoRoom.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", help="checkpoint to evaluate; omit for the random-policy floor")
    parser.add_argument("--episodes", type=int, nargs="+", default=[50, 500])
    parser.add_argument("--cem-steps", type=int, help="override plan.n_steps")
    parser.add_argument("--seed", type=int, help="override eval.seed: which episodes, and the planner's noise")
    parser.add_argument("--out", help="write results to this JSON file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.cem_steps:
        cfg["plan"]["n_steps"] = args.cem_steps
    if args.seed is not None:
        cfg["eval"]["seed"] = args.seed
    data = load_data(cfg)
    if not args.weights:
        for n in args.episodes:
            print(f"random policy, {n} episodes: {random_policy_success(data, cfg, n):.1f}% success")
        raise SystemExit
    device = pick_device()
    model = build_model(cfg)
    stats = stored_action_stats(load_weights(model, args.weights), data)
    model.to(device)

    results = []
    for n in args.episodes:
        t = time.time()
        r = evaluate(model, data, cfg, device, n, stats)
        r.update(
            weights=args.weights,
            cem_steps=cfg["plan"]["n_steps"],
            seed=cfg["eval"]["seed"],
            seconds=round(time.time() - t, 1),
        )
        print(r, flush=True)
        results.append(r)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
