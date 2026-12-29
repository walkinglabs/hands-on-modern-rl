"""Check paired CartPole gradients without training a full agent."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/chapter05_policy_gradient"))
import reinforce_with_baseline as experiment


class BaselineTest(unittest.TestCase):
    def test_returns(self):
        self.assertEqual(experiment.compute_returns([1, 2, 4], 0.5), [3, 4, 4])
        self.assertEqual(experiment.compute_returns([], 0.9), [])

    def test_equal_log_probs_have_different_gradients(self):
        policy = experiment.PolicyNetwork(hidden_dim=2)
        with torch.no_grad():
            for parameter in policy.parameters():
                parameter.zero_()
        state = torch.zeros((1, 4))
        weights = torch.ones(1, requires_grad=True)
        gradients = [
            experiment.episode_gradient(policy, state, torch.tensor([a]), weights)
            for a in (0, 1)
        ]
        # For equal probabilities, the two bias gradients are (+.5, -.5)
        # and (-.5, +.5). Their sample variances are .5 and .5.
        torch.testing.assert_close(gradients[0][-2:], torch.tensor([0.5, -0.5]))
        torch.testing.assert_close(gradients[0], -gradients[1])
        self.assertAlmostEqual(experiment.variance_trace(gradients), 1.0, places=6)
        self.assertIsNone(weights.grad)
        self.assertTrue(all(p.grad is None for p in policy.parameters()))
        with self.assertRaises(ValueError):
            experiment.variance_trace(gradients[:1])

    def test_zero_baseline_pairs_trajectories_and_preserves_sampling(self):
        policy = experiment.PolicyNetwork(hidden_dim=4)
        critic = experiment.ValueNetwork(hidden_dim=4)
        with torch.no_grad():
            for parameter in critic.parameters():
                parameter.zero_()
        rng = torch.get_rng_state()
        raw, centered = experiment.measure_gradient_variance(policy, critic, 0.99, 23, episodes=4)
        self.assertEqual(raw, centered)
        self.assertGreater(raw, 0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(all(p.grad is None for p in policy.parameters()))


if __name__ == "__main__":
    unittest.main()
