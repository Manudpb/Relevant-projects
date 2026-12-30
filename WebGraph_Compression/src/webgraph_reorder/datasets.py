"""Download and load the social graphs used in the experiments.

Three directed social graphs are used, each fetched straight from its public
source:

* ``slashdot`` - friend/foe links between Slashdot users (SNAP, gzipped edge list)
* ``prosper``  - loans between users of the Prosper.com lending marketplace
* ``flickr``   - Flickr follower graph

The SNAP files are gzipped whitespace-separated edge lists; the Netzschleuder
files are ZIP archives containing an ``edges.csv``.
"""

from __future__ import annotations

import gzip
import io
import logging
import zipfile
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import pandas as pd
import requests

logger = logging.getLogger(__name__)

#: Seconds to wait for the dataset host before giving up.
DOWNLOAD_TIMEOUT = 120


@dataclass(frozen=True)
class Dataset:
    """A public social graph plus the characteristics reported in the paper."""

    name: str
    url: str
    nodes: int
    edges: int
    mean_degree: float
    global_clustering: float


DATASETS: dict[str, Dataset] = {
    "slashdot": Dataset(
        name="slashdot",
        url="https://snap.stanford.edu/data/soc-Slashdot0902.txt.gz",
        nodes=82_168,
        edges=948_464,
        mean_degree=11.54,
        global_clustering=0.06,
    ),
    "prosper": Dataset(
        name="prosper",
        url="https://networks.skewed.de/net/prosper/files/prosper.csv.zip",
        nodes=89_269,
        edges=3_394_979,
        mean_degree=38.03,
        global_clustering=0.00,
    ),
    "flickr": Dataset(
        name="flickr",
        url="https://networks.skewed.de/net/flickr_aminer/files/flickr_aminer.csv.zip",
        nodes=214_626,
        edges=9_114_557,
        mean_degree=42.47,
        global_clustering=0.08,
    ),
}


def load_graph(url: str) -> nx.DiGraph:
    """Fetch ``url`` and parse it into a directed graph.

    Dispatches on the file extension: ``.gz`` is a plain edge list, ``.zip`` is
    a Netzschleuder archive whose ``edges.csv`` holds the source/target columns.
    """
    if url.endswith(".gz"):
        return _load_gzipped_edge_list(url)
    if url.endswith(".zip"):
        return _load_zipped_csv(url)
    raise ValueError(f"Unsupported dataset format for URL: {url}")


def load_dataset(name: str) -> nx.DiGraph:
    """Load one of the graphs in :data:`DATASETS` by name."""
    try:
        dataset = DATASETS[name]
    except KeyError:
        raise ValueError(
            f"Unknown dataset {name!r}; choose from {sorted(DATASETS)}"
        ) from None
    graph = load_graph(dataset.url)
    logger.info(
        "Loaded %s: %d nodes, %d edges",
        name,
        graph.number_of_nodes(),
        graph.number_of_edges(),
    )
    return graph


def load_edge_list_file(path: str | Path) -> nx.DiGraph:
    """Load a locally stored whitespace-separated edge list."""
    return nx.read_edgelist(str(path), create_using=nx.DiGraph, comments="#")


def _load_gzipped_edge_list(url: str) -> nx.DiGraph:
    logger.info("Downloading %s", url)
    # stream=True keeps the compressed payload out of memory in one piece.
    response = requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT)
    response.raise_for_status()

    graph = nx.DiGraph()
    with gzip.GzipFile(fileobj=response.raw) as archive:
        for line in archive.read().decode("utf-8").splitlines():
            if line.startswith("#"):
                continue
            source, target = map(int, line.split())
            graph.add_edge(source, target)
    return graph


def _load_zipped_csv(url: str) -> nx.DiGraph:
    logger.info("Downloading %s", url)
    response = requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        if "edges.csv" not in archive.namelist():
            raise ValueError(f"edges.csv not found in the archive at {url}")
        with archive.open("edges.csv") as handle:
            # Row 0 is a comment/header line; only the first two columns matter.
            frame = pd.read_csv(handle, skiprows=1, header=None, usecols=[0, 1])
    return nx.from_pandas_edgelist(frame, 0, 1, create_using=nx.DiGraph())
