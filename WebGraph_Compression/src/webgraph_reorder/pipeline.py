"""The relabelling pipeline and the full ordering sweep."""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from pathlib import Path

import networkx as nx

from .export import export_adjacency_list
from .gaps import compute_gap_distribution, plot_gap_distribution
from .ordering import COMMUNITY_SORTS, NODE_SORTS, describe_communities, detect_communities
from .traversal import TRAVERSALS

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Ordering:
    """One combination of community sort, node sort and traversal."""

    community_sort: str = "none"
    node_sort: str = "none"
    traversal: str = "none"

    def __str__(self) -> str:
        return f"{self.community_sort}-{self.node_sort}-{self.traversal}"

    def validate(self) -> None:
        for value, options, label in (
            (self.community_sort, COMMUNITY_SORTS, "community sort"),
            (self.node_sort, NODE_SORTS, "node sort"),
            (self.traversal, TRAVERSALS, "traversal"),
        ):
            if value not in options:
                raise ValueError(
                    f"Unknown {label} {value!r}; choose from {sorted(options)}"
                )


def build_relabel_map(
    communities: list[nx.DiGraph], ordering: Ordering
) -> dict:
    """Map every node to its new contiguous label.

    Communities are taken in the given order; within each one, nodes are ranked
    and then traversed, and labels are handed out in visit order. Because the
    counter never resets, each community occupies a contiguous label block --
    this is the locality the WebGraph codes exploit.
    """
    node_sort = NODE_SORTS[ordering.node_sort]
    traverse = TRAVERSALS[ordering.traversal]

    relabel_map: dict = {}
    next_label = 0
    for community in communities:
        ranked_nodes = node_sort(community)
        for node in traverse(community, ranked_nodes):
            relabel_map[node] = next_label
            next_label += 1
    return relabel_map


def relabel(graph: nx.DiGraph, communities: list[nx.DiGraph], ordering: Ordering) -> nx.DiGraph:
    """Return a copy of ``graph`` with nodes relabelled according to ``ordering``."""
    ordering.validate()
    ordered = COMMUNITY_SORTS[ordering.community_sort](communities)
    logger.info("Ordering %s: %s", ordering, describe_communities(ordered))
    return nx.relabel_nodes(graph, build_relabel_map(ordered, ordering))


def process_ordering(
    graph: nx.DiGraph,
    communities: list[nx.DiGraph],
    ordering: Ordering,
    graph_name: str,
    output_dir: str | Path,
    plot: bool = True,
) -> Path:
    """Relabel, export the adjacency list, and optionally plot the gaps."""
    output_dir = Path(output_dir)
    relabelled = relabel(graph, communities, ordering)
    stem = f"{graph_name}_{ordering}"

    if plot:
        distribution = compute_gap_distribution(relabelled)
        plot_gap_distribution(
            distribution,
            output_dir / f"{stem}_gaps.png",
            title=f"{graph_name}: {ordering}",
        )

    return export_adjacency_list(relabelled, output_dir / f"{stem}.graph-txt")


def sweep(
    graph: nx.DiGraph,
    graph_name: str,
    output_dir: str | Path,
    plot: bool = True,
) -> list[Path]:
    """Run every community sort x node sort x traversal combination.

    That is 5 x 3 x 3 = 45 orderings per graph, each producing an adjacency list
    ready for the Java compression step.
    """
    communities = detect_communities(graph)
    exported: list[Path] = []

    for community_sort, node_sort, traversal in itertools.product(
        COMMUNITY_SORTS, NODE_SORTS, TRAVERSALS
    ):
        ordering = Ordering(community_sort, node_sort, traversal)
        exported.append(
            process_ordering(graph, communities, ordering, graph_name, output_dir, plot)
        )
    return exported
