"""TwoRoom data: collected with the official environment and scripted policy.

We store only agent positions and actions (a few MB) and draw frames on demand.
In the default scene a frame is fully determined by the agent position, so
`Renderer` reproduces `TwoRoomEnv._render_frame` in batch on the training device.
"""

import numpy as np
import torch
import torch.nn.functional as F
from stable_worldmodel.envs.two_room import ExpertPolicy, TwoRoomEnv

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
AGENT_COLOR = (255, 0, 0)  # env default
AGENT_RADIUS = 7.0  # env default


def collect(
    episodes: int,
    seed: int,
    max_episode_steps: int = 100,
    action_noise: float = 2.0,
    target_other_room: bool = False,
) -> dict:
    """Roll out the noisy scripted policy, as stable-worldmodel's collect_tworooms.py does.

    Rows of one episode are states s_0..s_L with the action taken from each state;
    the last row has no action and stores NaN (the released training code maps NaN to 0).

    `target_other_room` resamples targets until the env's own
    `_constrain_target_by_min_steps` accepts them (other room, at least 25 steps away).
    The released env has that constraint commented out, and the released checkpoint
    fits data collected without it (63 steps per episode on average). With it,
    episodes average 92 steps, the figure the paper reports.
    """
    env = TwoRoomEnv()
    policy = ExpertPolicy(action_noise=action_noise, action_repeat_prob=0.05, seed=seed)
    policy.set_env(env)
    pos, action, lengths = [], [], []
    reset_seed = seed
    for _ in range(episodes):
        while True:
            _, info = env.reset(seed=reset_seed)
            reset_seed += 1
            if not target_other_room or env._constrain_target_by_min_steps(info["goal_state"]):
                break
        start = len(pos)
        pos.append(info["state"].copy())
        for _ in range(max_episode_steps):
            a = policy.get_action(info)
            _, _, terminated, _, info = env.step(a)
            action.append(a)
            pos.append(info["state"].copy())
            if terminated:
                break
        action.append(np.full(2, np.nan, dtype=np.float32))
        lengths.append(len(pos) - start)
    return {
        "pos": np.stack(pos).astype(np.float32),
        "action": np.stack(action).astype(np.float32),
        "lengths": np.asarray(lengths, dtype=np.int64),
    }


class Renderer:
    """Batched copy of TwoRoomEnv._render_frame; colour and radius are arguments for the probes."""

    def __init__(self, device="cpu"):
        env = TwoRoomEnv()
        env.reset(seed=0)
        wall, door = env._wall_and_door_masks()
        vs = env.variation_space
        bg = torch.empty(3, env.IMG_SIZE, env.IMG_SIZE)
        for c in range(3):
            bg[c] = float(vs["background"]["color"].value[c])
            bg[c][door] = float(vs["door"]["color"].value[c])
            bg[c][wall] = float(vs["wall"]["color"].value[c])
        self.device = device
        self.bg = bg.to(device)
        self.grid_x, self.grid_y = env.grid_x.to(device), env.grid_y.to(device)

    def __call__(self, pos, color=AGENT_COLOR, radius: float = AGENT_RADIUS) -> torch.Tensor:
        """pos: (N, 2) agent positions in pixels -> (N, 3, 224, 224) uint8 frames."""
        pos = torch.as_tensor(pos, dtype=torch.float32, device=self.device).reshape(-1, 2)
        dx = self.grid_x - pos[:, 0, None, None]
        dy = self.grid_y - pos[:, 1, None, None]
        dot = torch.exp(-(dx * dx + dy * dy) / (2.0 * radius * radius))
        alpha = (dot / dot.amax(dim=(1, 2), keepdim=True))[:, None]
        rgb = torch.tensor(color, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        return (self.bg * (1.0 - alpha) + rgb * alpha).to(torch.uint8)


def preprocess(frames_u8: torch.Tensor, img_size: int) -> torch.Tensor:
    """uint8 (N, 3, H, W) -> ImageNet-normalised float, as the released code does.

    At 224 this is exactly the released pipeline. Smaller sizes (our scaled-down
    configs only) are area-averaged down.
    """
    x = frames_u8.float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    x = (x - mean) / std
    if x.shape[-1] != img_size:
        x = F.interpolate(x, size=(img_size, img_size), mode="area")
    return x


def action_stats(data: dict):
    """Per-dimension mean and std of the raw actions (NaN rows dropped), for z-scoring."""
    action = torch.from_numpy(data["action"])
    action = action[~torch.isnan(action).any(dim=1)]
    return action.mean(0), action.std(0)


def stored_action_stats(ckpt: dict, data: dict):
    """The action mean and std a checkpoint was trained with (`ckpt` is what `load_weights` returns).

    Scoring a model with other statistics, even those of another sample of the same data,
    moves its loss (README, check 2). Weights saved without statistics, such as the authors'
    release, get those of `data`.
    """
    if "action_mean" in ckpt:
        return ckpt["action_mean"], ckpt["action_std"]
    print("no action statistics in these weights: using the dataset's", flush=True)
    return action_stats(data)


class Windows:
    """Training clips, indexed like stable_worldmodel.data.Dataset.

    Every (episode, start) with `num_steps * frameskip` rows left is one clip:
    frames at start, start+5, ... and all raw actions in between, grouped into
    blocks of `frameskip`. Clips are split 90/10 at random, as the released code does.
    Actions are z-scored with `stats` (mean, std), by default those of every row of `data`.
    """

    def __init__(self, data: dict, cfg: dict, device, stats=None):
        self.num_steps = cfg["history_size"] + cfg["num_preds"]
        self.frameskip = cfg["frameskip"]
        self.img_size = cfg["img_size"]
        span = self.num_steps * self.frameskip
        lengths = data["lengths"]
        offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        starts = np.concatenate(
            [off + np.arange(n - span + 1) for off, n in zip(offsets, lengths) if n >= span]
        )

        self.action_mean, self.action_std = stats or action_stats(data)
        action = (torch.from_numpy(data["action"]) - self.action_mean) / self.action_std
        self.action = torch.nan_to_num(action, 0.0).to(device)
        self.pos = torch.from_numpy(data["pos"]).to(device)

        g = torch.Generator().manual_seed(cfg["seed"])
        perm = torch.from_numpy(starts)[torch.randperm(len(starts), generator=g)]
        n_train = int(cfg["data"]["train_split"] * len(perm))
        self.train, self.val = perm[:n_train].to(device), perm[n_train:].to(device)

        self.renderer = Renderer(device)
        self.frame_offsets = torch.arange(self.num_steps, device=device) * self.frameskip
        self.action_offsets = torch.arange(span, device=device)

    def batch(self, starts: torch.Tensor):
        """starts: (B,) clip start rows -> pixels (B, T, 3, S, S), actions (B, T, frameskip * 2)."""
        B = len(starts)
        frames = self.renderer(self.pos[starts[:, None] + self.frame_offsets].reshape(-1, 2))
        pixels = preprocess(frames, self.img_size).view(B, self.num_steps, 3, self.img_size, self.img_size)
        action = self.action[starts[:, None] + self.action_offsets].reshape(B, self.num_steps, -1)
        return pixels, action


def load_data(cfg: dict) -> dict:
    """Collect the dataset for this config on first use and cache it under data/."""
    import os

    d = cfg["data"]
    suffix = "_otherroom" if d["target_other_room"] else ""
    path = f"data/tworoom_{d['episodes']}ep_seed{cfg['seed']}{suffix}.npz"
    if not os.path.exists(path):
        os.makedirs("data", exist_ok=True)
        data = collect(
            d["episodes"], cfg["seed"], d["max_episode_steps"], d["action_noise"], d["target_other_room"]
        )
        np.savez(path, **data)
    return dict(np.load(path))


if __name__ == "__main__":
    import argparse

    from lewm.common import load_config

    parser = argparse.ArgumentParser(description="Collect the TwoRoom dataset for a config.")
    parser.add_argument("--config", required=True)
    data = load_data(load_config(parser.parse_args().config))
    print(f"{len(data['lengths'])} episodes, {len(data['pos'])} rows, mean {data['lengths'].mean() - 1:.1f} steps")
