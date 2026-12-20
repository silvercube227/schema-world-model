import numpy as np
import torch
from stable_worldmodel.envs.two_room import TwoRoomEnv

from lewm.common import load_config
from lewm import tworoom
from lewm.tworoom import Renderer, Windows, action_stats, collect, preprocess

CFG = load_config("configs/paper.yaml")


def test_renderer_is_pixel_identical_to_env():
    env = TwoRoomEnv()
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    pos = rng.uniform(20, 200, size=(16, 2)).astype(np.float32)
    ours = Renderer("cpu")(pos)
    for i, p in enumerate(pos):
        env._set_state(p)
        theirs = torch.from_numpy(env.render()).permute(2, 0, 1)
        assert torch.equal(ours[i], theirs)


def test_renderer_colour_and_radius_match_env():
    env = TwoRoomEnv()
    env.reset(seed=0)
    env.variation_space["agent"]["color"].set_value(np.array([0, 0, 255], dtype=np.uint8))
    env.variation_space["agent"]["radius"].set_value(np.array([10.0], dtype=np.float32))
    env._set_state(np.array([150.0, 90.0], dtype=np.float32))
    theirs = torch.from_numpy(env.render()).permute(2, 0, 1)
    ours = Renderer("cpu")([[150.0, 90.0]], color=(0, 0, 255), radius=10.0)[0]
    assert torch.equal(ours, theirs)


def test_collect_is_seeded_and_ends_each_episode_with_nan_action():
    a = collect(episodes=3, seed=7)
    b = collect(episodes=3, seed=7)
    assert np.array_equal(a["pos"], b["pos"])
    assert a["lengths"].sum() == len(a["pos"]) == len(a["action"])
    ends = np.cumsum(a["lengths"]) - 1
    nan_rows = np.isnan(a["action"]).any(axis=1)
    assert np.array_equal(np.flatnonzero(nan_rows), ends)
    assert np.abs(a["action"][~nan_rows]).max() <= 1.0


def test_episode_length_with_and_without_the_target_constraint():
    released = collect(episodes=200, seed=0)["lengths"]
    assert 55 < released.mean() - 1 < 72  # released env: 63 steps on average (rows = steps + 1)
    constrained = collect(episodes=200, seed=0, target_other_room=True)["lengths"]
    assert 85 < constrained.mean() - 1 < 99  # paper: 92 steps on average


def test_windows_match_upstream_clip_indexing():
    data = collect(episodes=4, seed=1)
    cfg = {**CFG, "img_size": 56}
    w = Windows(data, cfg, "cpu")
    span = 4 * 5
    assert len(w.train) + len(w.val) == sum(max(0, n - span + 1) for n in data["lengths"])

    start = torch.tensor([0])  # first clip of the first episode
    pixels, action = w.batch(start)
    assert pixels.shape == (1, 4, 3, 56, 56) and action.shape == (1, 4, 10)
    # frames are rows 0, 5, 10, 15; actions are the 20 raw actions in between, normalised
    expect = preprocess(Renderer("cpu")(data["pos"][[0, 5, 10, 15]]), 56)
    assert torch.equal(pixels[0], expect)
    raw = (torch.from_numpy(data["action"][:20]) - w.action_mean) / w.action_std
    assert torch.allclose(action[0], raw.reshape(4, 10))


def test_windows_normalise_actions_with_the_statistics_they_are_given():
    data = collect(episodes=3, seed=0)
    raw = torch.nan_to_num(torch.from_numpy(data["action"]), 0.0)
    given = Windows(data, CFG, "cpu", stats=(torch.zeros(2), torch.ones(2)))
    assert torch.equal(given.action, raw)  # mean 0 and std 1 leave the raw actions
    assert not torch.equal(Windows(data, CFG, "cpu").action, raw)  # default: the dataset's own


def test_a_checkpoints_own_action_statistics_win_over_the_datasets():
    data = collect(episodes=3, seed=0)
    ckpt = {"action_mean": torch.tensor([0.5, -0.5]), "action_std": torch.tensor([2.0, 3.0])}
    mean, std = tworoom.stored_action_stats(ckpt, data)
    assert torch.equal(mean, ckpt["action_mean"]) and torch.equal(std, ckpt["action_std"])
    mean, std = tworoom.stored_action_stats({}, data)  # the authors' weights carry none
    assert torch.equal(mean, action_stats(data)[0]) and torch.equal(std, action_stats(data)[1])
