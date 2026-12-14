import numpy as np
import torch

from lewm.common import load_config
from lewm.plan import cem_plan, random_policy_success, sample_eval_rows

CFG = load_config("configs/paper.yaml")


class QuadraticCost:
    """Stand-in world model: cost is the squared distance of the plan to a known target."""

    def __init__(self, target):
        self.target = target

    def get_cost(self, info, candidates):  # candidates: (1, n, horizon, dim)
        return (candidates - self.target).pow(2).sum(dim=(2, 3))


def test_cem_converges_to_the_minimum_cost_plan():
    torch.manual_seed(0)
    target = torch.randn(5, 10)
    frame = torch.zeros(3, 8, 8)
    plan = cem_plan(QuadraticCost(target), frame, frame, CFG, torch.Generator().manual_seed(0))
    assert plan.shape == (5, 10)
    # CEM's variance shrinks before it is exact; require 99% of the zero-plan cost removed
    assert (plan - target).pow(2).sum() < 0.01 * target.pow(2).sum()


def test_eval_rows_leave_room_for_the_goal():
    data = {"lengths": np.array([30, 10, 101, 26])}
    rows = sample_eval_rows(data, episodes=20, goal_offset=25, seed=42)
    starts = np.concatenate([[0], np.cumsum(data["lengths"])[:-1]])
    ends = np.cumsum(data["lengths"])
    for r in rows:
        ep = np.searchsorted(ends, r, side="right")
        assert r + 25 < ends[ep] and r >= starts[ep]  # goal row is in the same episode


def test_random_policy_sometimes_reaches_nearby_goals():
    from lewm.tworoom import collect

    rate = random_policy_success(collect(episodes=40, seed=0), CFG, episodes=100)
    assert 5 < rate < 50  # goals are 25 expert steps away, often close enough to stumble on
