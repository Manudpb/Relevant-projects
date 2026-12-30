"""Export a relabelled graph in the ASCIIGraph ``.graph-txt`` format.

The WebGraph Java framework reads this format through
``it.unimi.dsi.webgraph.ASCIIGraph``:

* line 1: the number of nodes, ``n``
* lines 2..n+1: the successors of node ``i - 2``, in increasing order, space separated

Nodes are numbered ``0 .. n-1``, which is why relabelling has to be contiguous.
"""

from __future__ import annotations

import logging
from pathlib import Path

import networkx as nx

logger = logging.getLogger(__name__)


def export_adjacency_list(graph: nx.DiGraph, output_path: str | Path) -> Path:
    """Write ``graph`` to ``output_path`` as a ``.graph-txt`` adjacency list."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as handle:
        handle.write(f"{graph.number_of_nodes()}\n")
        for row in nx.generate_adjlist(graph):
            successors = sorted(int(node) for node in row.split()[1:])
            handle.write(" ".join(map(str, successors)))
            handle.write("\n")

    logger.info("Wrote adjacency list to %s", output_path)
    return output_path
