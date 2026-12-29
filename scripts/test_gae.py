"""Regression tests for the teaching scripts' backward advantage passes."""

import ast
from pathlib import Path
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1] / "code"


def load_function(script, name):
    # The visualization script plots on import. Load just the numerical function.
    path = ROOT / script
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    namespace = {"torch": torch}
    module = ast.Module(body=[function], type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name]


cartpole_gae = load_function("chapter01_cartpole/2-pytorch_ppo.py", "compute_gae")
ppo_gae = load_function("chapter07_ppo/ppo_from_scratch.py", "compute_gae")
demo_gae = load_function("chapter07_ppo/gae_visualization.py", "compute_gae")
mc_returns = load_function("chapter07_ppo/gae_visualization.py", "compute_mc_returns")


class AdvantageTest(unittest.TestCase):
    def test_visualization_matches_mc_and_td(self):
        rewards, values = [1, 2, 4], [0.5, 1, 2]
        dones = [False, False, True]
        self.assertEqual(mc_returns(rewards, gamma=0.5), [3, 4, 4])
        self.assertEqual(
            demo_gae(rewards, values, dones, gamma=0.5, lam=1),
            ([2.5, 3, 2], [3, 4, 4]),
        )
        self.assertEqual(
            demo_gae(rewards, values, dones, gamma=0.5, lam=0),
            ([1, 2, 2], [1.5, 3, 4]),
        )

    def test_episode_boundaries_and_bootstrapping(self):
        # The second transition is truncated, the third terminates, and the
        # fourth is the rollout tail. Only the true terminal has zero next value.
        transitions = [
            dict(reward=1, value=2, next_value=4, terminated=False, truncated=False),
            dict(reward=2, value=4, next_value=6, terminated=False, truncated=True),
            dict(reward=5, value=3, next_value=0, terminated=True, truncated=False),
            dict(reward=1, value=1, next_value=8, terminated=False, truncated=False),
        ]
        raw = torch.tensor([1.25, 1.0, 2.0, 4.0])
        expected = (raw - raw.mean()) / (raw.std(unbiased=False) + 1e-8)
        runs = (
            cartpole_gae(transitions, gamma=0.5, lam=0.5),
            ppo_gae(
                [1, 2, 5, 1], [2, 4, 3, 1], [4, 6, 0, 8],
                [False, True, True, False], gamma=0.5, lam=0.5,
            ),
        )
        for advantages, targets in runs:
            torch.testing.assert_close(advantages, expected)
            torch.testing.assert_close(targets, torch.tensor([3.25, 5.0, 5.0, 5.0]))


if __name__ == "__main__":
    unittest.main()
