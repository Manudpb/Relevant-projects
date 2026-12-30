"""Gap distributions of adjacency lists.

WebGraph encodes an adjacency list as the gaps between consecutive successors,
so the gap distribution is a direct, framework-independent proxy for how well a
given node ordering will compress. Web graphs ordered lexicographically by URL
show a power-law gap distribution with exponent below 2, which is exactly what
the zeta-k codes are tuned for; plotting the gap distribution of a relabelled
social graph shows how close the reordering gets to that shape.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib
import networkx as nx
import numpy as np

matplotlib.use("Agg")  # Figures are written to disk, never shown interactively.
import matplotlib.pyplot as plt  # noqa: E402


def compute_gap_distribution(graph: nx.DiGraph) -> Counter:
    """Count the gaps between consecutive successors over all adjacency lists."""
    distribution: Counter = Counter()
    for node in graph.nodes:
        successors = sorted(graph.successors(node))
        if len(successors) > 1:
            distribution.update(
                successors[i] - successors[i - 1] for i in range(1, len(successors))
            )
    return distribution


def plot_gap_distribution(distribution: Counter, output_path: str | Path, title: str = "") -> Path:
    """Write a log-log plot of the gap size distribution to ``output_path``."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    gap_sizes = np.array(list(distribution.keys()))
    frequencies = np.array(list(distribution.values()))
    probabilities = frequencies / frequencies.sum()

    order = np.argsort(gap_sizes)
    gap_sizes, probabilities = gap_sizes[order], probabilities[order]

    figure = plt.figure()
    plt.loglog(
        gap_sizes,
        probabilities,
        "o",
        color="black",
        markersize=3,
        alpha=0.7,
        label="Gap distribution",
    )
    plt.xlabel("Gap size (log scale)")
    plt.ylabel("Probability density (log scale)")
    plt.title(title or "Gap distribution")
    plt.legend()
    figure.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close(figure)
    return output_path


def power_law_exponent(distribution: Counter) -> float:
    """Maximum-likelihood estimate of the power-law exponent of the gaps.

    The WebGraph paper suggests a zeta-k code per exponent range (zeta-4 for
    roughly 1.11-1.16, zeta-5 for 1.08-1.11, zeta-6 for 1.06-1.08), so this is
    the number used to pick a code for a given ordering.
    """
    gaps = np.repeat(
        np.array(list(distribution.keys())), np.array(list(distribution.values()))
    )
    gaps = gaps[gaps >= 1]
    if gaps.size == 0:
        return float("nan")
    # Hill estimator with x_min = 1 (gaps are integers of at least 1).
    return 1.0 + gaps.size / np.sum(np.log(gaps / 0.5))
