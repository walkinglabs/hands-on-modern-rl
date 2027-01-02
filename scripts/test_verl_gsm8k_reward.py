"""Model-free checks for the chapter 8 veRL + GSM8K reward functions."""

from pathlib import Path
import sys
import unittest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "code/chapter08_rlhf/verl_gsm8k")
)
import gsm8k_reward
import gsm8k_reward_advanced


def reward(module, solution_str, ground_truth):
    # The same keyword call that the veRL reward manager makes.
    return module.compute_score(
        data_source="openai/gsm8k",
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info={"split": "train", "index": 0},
    )


class GSM8KRewardTest(unittest.TestCase):
    def test_accepts_the_verl_call_and_returns_a_score(self):
        response = "16 - 3 - 4 = 9\n9 * 2 = 18\n#### 18"
        self.assertEqual(reward(gsm8k_reward, response, "18")["score"], 1.0)
        self.assertEqual(reward(gsm8k_reward, response, "19")["score"], 0.0)
        self.assertEqual(reward(gsm8k_reward_advanced, response, "18")["score"], 0.875)
        self.assertEqual(reward(gsm8k_reward_advanced, response, "19")["score"], 0.125)

    def test_thousands_commas_and_dollar_signs(self):
        for module in (gsm8k_reward, gsm8k_reward_advanced):
            for answer in ["1,200", "$1,200", "1,200.00", "1200", "1,200."]:
                with self.subTest(module=module.__name__, answer=answer):
                    marked = f"Total\n#### {answer}"
                    self.assertEqual(reward(module, marked, "1200")["accuracy"], 1.0)
                    self.assertEqual(reward(module, marked, "200")["accuracy"], 0.0)
                    plain = f"The total is {answer}"
                    self.assertEqual(reward(module, plain, "1200")["accuracy"], 1.0)
                    self.assertEqual(reward(module, plain, "200")["accuracy"], 0.0)


if __name__ == "__main__":
    unittest.main()
