"""Community and node ordering strategies.

WebGraph compresses well when adjacency lists have small gaps, which happens
when neighbouring nodes get neighbouring labels. The relabelling pipeline
therefore (1) splits the graph into Louvain communities, (2) orders those
communities, (3) orders the nodes inside each community, and (4) traverses them.

This module covers steps 1-3; :mod:`webgraph_reorder.traversal` covers step 4.
Each strategy is registered under a name so experiments can be driven from the
command line.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

import networkx as nx

logger = logging.getLogger(__name__)

CommunitySort = Callable[[Sequence[nx.DiGraph]], list[nx.DiGraph]]
NodeSort = Callable[[nx.DiGraph], list]


def detect_communities(graph: nx.DiGraph) -> list[nx.DiGraph]:
    """Partition ``graph`` into Louvain communities, returned as subgraphs.

    Louvain maximises modularity, so nodes end up grouped with the neighbours
    they are most densely connected to -- the social-graph analogue of the
    *locality* that WebGraph exploits in web graphs.
    """
    communities = nx.community.louvain_communities(graph)
    logger.info("Louvain found %d communities", len(communities))
    # Pop as we go: holding the partition and every subgraph at once is the
    # memory peak of the whole pipeline on the larger graphs.
    subgraphs = []
    while communities:
        subgraphs.append(graph.subgraph(communities.pop(0)))
    return subgraphs


# --- Community ordering ---------------------------------------------------


def community_sort_none(subgraphs: Sequence[nx.DiGraph]) -> list[nx.DiGraph]:
    """Baseline: keep the order Louvain produced."""
    return list(subgraphs)


def community_sort_by_size(subgraphs: Sequence[nx.DiGraph]) -> list[nx.DiGraph]:
    """Largest communities first - they dominate the adjacency lists."""
    return sorted(subgraphs, key=len, reverse=True)


def community_sort_by_modularity(subgraphs: Sequence[nx.DiGraph]) -> list[nx.DiGraph]:
    """Highest modularity contribution first - strongest internal cohesion."""
    return sorted(
        subgraphs,
        key=lambda sub: nx.community.modularity(sub, [sub.nodes()]),
        reverse=True,
    )


def community_sort_by_edge_density(subgraphs: Sequence[nx.DiGraph]) -> list[nx.DiGraph]:
    """Densest communities first - denser lists give longer intervals."""
    return sorted(subgraphs, key=nx.density, reverse=True)


def community_sort_by_edge_count(subgraphs: Sequence[nx.DiGraph]) -> list[nx.DiGraph]:
    """Most edges first - more edges means more gaps to shrink."""
    return sorted(subgraphs, key=lambda sub: sub.number_of_edges(), reverse=True)


COMMUNITY_SORTS: dict[str, CommunitySort] = {
    "none": community_sort_none,
    "size": community_sort_by_size,
    "modularity": community_sort_by_modularity,
    "density": community_sort_by_edge_density,
    "edges": community_sort_by_edge_count,
}


# --- Node ordering --------------------------------------------------------


def node_sort_none(community: nx.DiGraph) -> list:
    """Baseline: keep the community's own node order."""
    return list(community.nodes)


def node_sort_by_outdegree(community: nx.DiGraph) -> list:
    """Hubs first, by number of outgoing edges."""
    return sorted(community.nodes, key=community.out_degree, reverse=True)


def node_sort_by_indegree(community: nx.DiGraph) -> list:
    """Authorities first, by number of incoming edges."""
    return sorted(community.nodes, key=community.in_degree, reverse=True)


NODE_SORTS: dict[str, NodeSort] = {
    "none": node_sort_none,
    "outdegree": node_sort_by_outdegree,
    "indegree": node_sort_by_indegree,
}


def describe_communities(subgraphs: Sequence[nx.DiGraph]) -> str:
    """One-line summary of a community ordering, for logs."""
    if not subgraphs:
        return "no communities"
    return (
        f"{len(subgraphs)} communities, "
        f"first has {len(subgraphs[0])} nodes, last has {len(subgraphs[-1])} nodes"
    )
