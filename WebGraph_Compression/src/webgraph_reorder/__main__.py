"""Command-line interface for the relabelling pipeline.

Examples::

    # One ordering on one dataset
    python -m webgraph_reorder --dataset slashdot \
        --community-sort size --node-sort outdegree --traversal bfs

    # The full 45-ordering sweep on every dataset
    python -m webgraph_reorder --dataset all --sweep
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .datasets import DATASETS, load_dataset, load_edge_list_file
from .ordering import COMMUNITY_SORTS, NODE_SORTS, detect_communities
from .pipeline import Ordering, process_ordering, sweep
from .traversal import TRAVERSALS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="webgraph_reorder",
        description=(
            "Relabel a social graph (Louvain communities -> ordering -> traversal) and "
            "export it as a .graph-txt adjacency list for the WebGraph framework."
        ),
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--dataset",
        choices=[*sorted(DATASETS), "all"],
        help="Public dataset to download and process.",
    )
    source.add_argument(
        "--edge-list", type=Path, help="Path to a local whitespace-separated edge list."
    )

    parser.add_argument(
        "--name", help="Name used in output filenames (defaults to the dataset name)."
    )
    parser.add_argument(
        "--community-sort", choices=sorted(COMMUNITY_SORTS), default="none"
    )
    parser.add_argument("--node-sort", choices=sorted(NODE_SORTS), default="none")
    parser.add_argument("--traversal", choices=sorted(TRAVERSALS), default="none")
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Ignore the single-ordering flags and run all 45 combinations.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs"), help="Where results are written."
    )
    parser.add_argument(
        "--no-plot", action="store_true", help="Skip the gap-distribution plots."
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(), format="%(asctime)s %(levelname)-7s %(message)s"
    )

    if args.edge_list:
        jobs = [(args.name or args.edge_list.stem, load_edge_list_file(args.edge_list))]
    elif args.dataset == "all":
        jobs = [(name, load_dataset(name)) for name in sorted(DATASETS)]
    else:
        jobs = [(args.name or args.dataset, load_dataset(args.dataset))]

    for name, graph in jobs:
        if args.sweep:
            paths = sweep(graph, name, args.output_dir, plot=not args.no_plot)
            print(f"{name}: exported {len(paths)} orderings to {args.output_dir}")
            continue

        ordering = Ordering(args.community_sort, args.node_sort, args.traversal)
        ordering.validate()
        communities = detect_communities(graph)
        path = process_ordering(
            graph, communities, ordering, name, args.output_dir, plot=not args.no_plot
        )
        print(f"{name}: wrote {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
