"""Priority-guided traversal of a community.

Both traversals visit every node of the community exactly once, following
successors in the order given by the node ranking. The visit order is what the
relabelling uses, and it is the single factor in this pipeline that measurably
improves compression: traversing a community makes neighbours receive nearby
labels, which shrinks the gaps in the adjacency lists.

Complexity is O(E + V * d log d) for d the average out-degree, since every edge
is followed once and each node's successors are sorted by rank.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence

import networkx as nx

Traversal = Callable[[nx.DiGraph, Sequence], list]


def no_traversal(community: nx.DiGraph, ranked_nodes: Sequence) -> list:
    """Baseline: use the ranking itself as the visit order."""
    return list(ranked_nodes)


def bfs(community: nx.DiGraph, ranked_nodes: Sequence) -> list:
    """Breadth-first visit order, preferring higher-ranked successors."""
    rank = {node: i for i, node in enumerate(ranked_nodes)}
    visited: set = set()
    order: list = []
    queue: deque = deque()

    # Looping over every node guarantees disconnected parts are covered too.
    for node in ranked_nodes:
        if node in visited:
            continue
        queue.append(node)
        while queue:
            current = queue.popleft()
            if current in visited:
                continue
            visited.add(current)
            order.append(current)
            queue.extend(sorted(community.successors(current), key=rank.__getitem__))
    return order


def dfs(community: nx.DiGraph, ranked_nodes: Sequence) -> list:
    """Depth-first visit order, preferring higher-ranked successors."""
    rank = {node: i for i, node in enumerate(ranked_nodes)}
    visited: set = set()
    order: list = []
    stack: list = []

    for node in ranked_nodes:
        if node in visited:
            continue
        stack.append(node)
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            order.append(current)
            stack.extend(sorted(community.successors(current), key=rank.__getitem__))
    return order


TRAVERSALS: dict[str, Traversal] = {
    "none": no_traversal,
    "bfs": bfs,
    "dfs": dfs,
}
