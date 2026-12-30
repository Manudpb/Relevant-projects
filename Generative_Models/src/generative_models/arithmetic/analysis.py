"""Error analysis by operation type.

Overall accuracy hides the interesting question: *which* arithmetic does the
model get wrong? Each query is classified by operator, operand digit counts and
whether it involves a carry (addition) or borrow (subtraction), and errors are
counted per category.

This is what shows the networks are largely pattern-matching rather than
computing: errors concentrate in the operation types that are rare in the
training split, not in the ones that are intrinsically harder.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .dataset import decode_batch  # noqa: E402

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OperationType:
    """How one query is categorised."""

    operator: str
    left_digits: int
    right_digits: int
    carry: bool

    def __str__(self) -> str:
        name = "addition" if self.operator == "+" else "subtraction"
        carry_label = (
            ("carry" if self.operator == "+" else "borrow") if self.carry else "no carry"
        )
        return f"{self.left_digits} digit {self.right_digits} digit {name} {carry_label}"


def classify_operation(query: str) -> OperationType:
    """Classify one query string such as ``'51+21'``."""
    text = query.strip()
    operator = "+" if "+" in text else "-"
    left_text, right_text = text.split(operator)
    left, right = int(left_text), int(right_text)

    if operator == "+":
        # A carry happens when the units digits sum past 10.
        carry = (left % 10) + (right % 10) >= 10
    else:
        # A borrow happens when the units digit of the larger operand is
        # smaller than the one being subtracted from it.
        larger, smaller = (left, right) if left >= right else (right, left)
        carry = larger % 10 < smaller % 10

    return OperationType(
        operator=operator,
        left_digits=len(left_text),
        right_digits=len(right_text),
        carry=carry,
    )


def operation_distribution(queries) -> Counter:
    """Count how many queries of each operation type a split contains."""
    return Counter(str(classify_operation(query)) for query in queries)


def mistakes_by_operation(
    queries, predictions: np.ndarray, targets: np.ndarray
) -> tuple[Counter, Counter]:
    """Return ``(mistakes, totals)`` per operation type."""
    predicted_text = decode_batch(predictions)
    target_text = decode_batch(targets)

    mistakes: Counter = Counter()
    totals: Counter = Counter()

    for query, predicted, target in zip(queries, predicted_text, target_text, strict=True):
        category = str(classify_operation(query))
        totals[category] += 1
        if predicted != target:
            mistakes[category] += 1

    logger.info("%d mistakes out of %d", sum(mistakes.values()), sum(totals.values()))
    return mistakes, totals


def error_rates(mistakes: Counter, totals: Counter) -> dict[str, float]:
    """Error rate per operation type, highest first."""
    rates = {
        category: mistakes.get(category, 0) / count
        for category, count in totals.items()
        if count
    }
    return dict(sorted(rates.items(), key=lambda item: item[1], reverse=True))


def plot_error_rates(
    mistakes: Counter, totals: Counter, output_path: str | Path, title: str = ""
) -> Path:
    """Bar chart of error rate per operation type, annotated with counts."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rates = error_rates(mistakes, totals)
    categories = list(rates)
    values = [rates[category] for category in categories]

    figure, axis = plt.subplots(figsize=(12, max(4, 0.4 * len(categories))))
    axis.barh(categories, values, color="tab:red", alpha=0.8)
    axis.set_xlabel("Error rate")
    axis.set_title(title or "Error rate by operation type")
    axis.invert_yaxis()

    for index, category in enumerate(categories):
        axis.text(
            values[index],
            index,
            f"  {mistakes.get(category, 0)}/{totals[category]}",
            va="center",
            fontsize=8,
        )

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def plot_distribution(counts: Counter, output_path: str | Path, title: str = "") -> Path:
    """Bar chart of how many examples of each operation type a split holds."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ordered = counts.most_common()
    categories = [category for category, _ in ordered]
    values = [value for _, value in ordered]

    figure, axis = plt.subplots(figsize=(12, max(4, 0.4 * len(categories))))
    axis.barh(categories, values, color="tab:blue", alpha=0.8)
    axis.set_xlabel("Examples")
    axis.set_title(title or "Operation type distribution")
    axis.invert_yaxis()

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path
