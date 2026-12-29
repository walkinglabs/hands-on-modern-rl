"""Small, model-free checks for the arithmetic RLVR training example."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code/chapter09_grpo_rlvr"))
from grpo_math_reasoning import compute_grpo_advantages, compute_reward
from rule_based_reward import check_answer_correctness


class AnswerTest(unittest.TestCase):
    def test_never_accept_a_numeric_prefix(self):
        for suffix in ["/2", ",000", "e2", "/0", ".5", " + 1", ",00", "%"]:
            for prefix in ["答案是 ", "The answer is ", "", "#### "]:
                response = prefix + "35" + suffix
                with self.subTest(response=response):
                    self.assertFalse(check_answer_correctness(response, "35")["correct"])
                    self.assertEqual(compute_reward(response, "35"), 0)

    def test_final_answer_and_equivalent_values(self):
        cases = [
            ("答案是：35 公里。", "35"),
            ("Therefore, 35", "35.0"),
            ("The answer is -3.5e1.", "-35"),
            ("答案是 35,000", "35000"),
            ("70/2", "35"),
            (r"\boxed{36} 改为 \boxed{35}", "35"),
            (r"\boxed{36} 最终答案为 35", "35"),
        ]
        for response, target in cases:
            with self.subTest(response=response):
                self.assertTrue(check_answer_correctness(response, target)["correct"])
                self.assertGreater(compute_reward(response, target), 0)
        for response in ["", r"\boxed{35} \boxed{34}", r"\boxed{35} \boxed{", "35\n答案是未知"]:
            self.assertEqual(compute_reward(response, "35"), 0)

    def test_only_a_correct_response_can_earn_the_format_bonus(self):
        responses = ["35", "Step 1. The answer is 35", "步骤1：答案是 35/2"]
        rewards = [compute_reward(response, "35") for response in responses]
        self.assertEqual(rewards, [0.9, 1.0, 0.0])
        np.testing.assert_allclose(compute_grpo_advantages(rewards[1:]), [1, -1])
        np.testing.assert_array_equal(compute_grpo_advantages([0, 0]), [0, 0])


if __name__ == "__main__":
    unittest.main()
