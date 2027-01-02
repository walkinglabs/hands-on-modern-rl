import re
from typing import Any

REWARD_NAME = "gsm8k"
REWARD_TYPE = "sequential"

# A number with optional thousands commas and decimals, such as 1,200.50.
NUMBER = r"-?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?"


def extract_answer(response: str) -> str | None:
    """Extract the final answer from the model output."""
    boxed = re.findall(r"\\boxed\{([^}]+)\}", response)
    if boxed:
        return boxed[-1].strip()

    answer_tag = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL)
    if answer_tag:
        return answer_tag.group(1).strip()

    lines = response.strip().split("\n")
    for line in reversed(lines):
        numbers = re.findall(NUMBER, line)
        if numbers:
            return numbers[-1]

    return None


def check_answer(predicted: str | None, ground_truth: str) -> float:
    """Compare the predicted answer against the ground truth."""
    if predicted is None:
        return 0.0

    try:
        predicted_value = float(predicted.replace(",", ""))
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
    """veRL custom reward entry point. veRL trains on the "score" value."""
    predicted = extract_answer(solution_str)
    accuracy = check_answer(predicted, ground_truth)

    return {
        "score": accuracy,
        "overall": accuracy,
        "accuracy": accuracy,
        "format": 1.0 if predicted is not None else 0.0,
    }

