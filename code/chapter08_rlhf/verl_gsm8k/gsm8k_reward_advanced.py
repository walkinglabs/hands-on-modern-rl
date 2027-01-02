import re
from typing import Any

REWARD_NAME = "gsm8k_advanced"
REWARD_TYPE = "sequential"

# A number with optional thousands commas and decimals, such as 1,200.50.
NUMBER = r"-?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?"


def format_reward(response: str) -> float:
    """Check whether the response contains a well-formed reasoning process."""
    lines = [line.strip() for line in response.strip().split("\n") if line.strip()]
    has_reasoning = len(lines) >= 2
    has_answer_marker = bool(re.search(r"####|\\boxed|<answer>", response))

    score = 0.0
    if has_reasoning:
        score += 0.3
    if has_answer_marker:
        score += 0.2
    return score


def accuracy_reward(response: str, ground_truth: str) -> float:
    """Check whether the final answer is correct."""
    answer_match = re.search(r"####\s*(.+)", response)
    if answer_match:
        predicted = answer_match.group(1).strip()
    else:
        numbers = re.findall(NUMBER, response)
        predicted = numbers[-1] if numbers else None

    if predicted is None:
        return 0.0

    try:
        predicted_value = float(predicted.replace(",", "").lstrip("$"))
        ground_truth_value = float(ground_truth.replace(",", ""))
        return 1.0 if abs(predicted_value - ground_truth_value) < 1e-6 else 0.0
    except (ValueError, TypeError):
        return 1.0 if predicted.strip() == ground_truth.strip() else 0.0


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
    **kwargs,
) -> dict[str, float]:
    """veRL custom reward entry point: accuracy weighted 75%, format weighted 25%.

    veRL trains on the "score" value.
    """
    accuracy = accuracy_reward(solution_str, ground_truth)
    format_score = format_reward(solution_str)
    overall = 0.75 * accuracy + 0.25 * format_score

    return {
        "score": overall,
        "overall": overall,
        "accuracy": accuracy,
        "format": format_score,
    }

