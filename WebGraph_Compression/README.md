# Applying WebGraph Compression to Social Network Graphs

Can a compression method built for *web* graphs be made to work on *social*
graphs by reordering their nodes?

The WebGraph framework (Boldi & Vigna) compresses web graphs extremely well
because ordering pages lexicographically by URL puts linked pages close
together, which makes the gaps in adjacency lists small and highly compressible
with zeta-k codes. Social graphs have no URL ordering to exploit. This project
tests whether an artificial ordering — Louvain communities, sorted and then
traversed — can reproduce enough of that locality to compress social graphs the
same way.

Course paper: *Social Network Analysis for Computer Scientists* (SNACS '24),
LIACS, Leiden University.
Full write-up: [`docs/WebGraph-social-graphs-paper.pdf`](docs/WebGraph-social-graphs-paper.pdf).

## Approach

The pipeline runs in two stages — Python prepares the ordering, Java measures
the compression:

```
graph ──► Louvain communities ──► sort communities ──► sort nodes ──► traverse ──► relabel
                                                                                      │
                                              .graph-txt adjacency list ◄─────────────┘
                                                        │
                                   WebGraph BVGraph.store ──► .properties (bits/link, ratio)
```

Each stage is a named strategy, so any combination can be run from the CLI:

| Stage | Options | Rationale |
| --- | --- | --- |
| Community sort | `none`, `size`, `modularity`, `density`, `edges` | Larger / denser / more cohesive communities should dominate locality. |
| Node sort | `none`, `outdegree`, `indegree` | Hubs or authorities first as a traversal priority. |
| Traversal | `none`, `bfs`, `dfs` | Visiting neighbours consecutively is what actually assigns them nearby labels. |

That is 5 × 3 × 3 = **45 orderings per graph**, all reachable via `--sweep`.

## Datasets

| Dataset | Nodes | Edges | Mean degree | Global clustering |
| --- | --- | --- | --- | --- |
| Slashdot (friend/foe links, SNAP) | 82,168 | 948,464 | 11.54 | 0.06 |
| Prosper (peer-to-peer loans) | 89,269 | 3,394,979 | 38.03 | 0.00 |
| Flickr (follower graph) | 214,626 | 9,114,557 | 42.47 | 0.08 |

All three are downloaded directly from their public sources at runtime; nothing
is committed to the repository.

## Findings

- **Traversal is what matters.** BFS or DFS traversal measurably improves the
  compression ratio, because traversal itself introduces locality: neighbours
  get adjacent labels, which shrinks the gaps that WebGraph encodes.
- **The specific ordering does not.** Sorting communities by size, modularity
  contribution, edge count or density — and sorting nodes by in- or out-degree —
  had no concrete impact compared to the unsorted baseline.
- **Tuning the code barely helps.** Picking the zeta-k code suggested by the
  measured gap exponent (zeta-4 for 1.11–1.16, zeta-5 for 1.08–1.11, zeta-6 for
  1.06–1.08) made no meaningful difference either.
- **Social graphs resist this method.** Compression ratios stayed well above
  those reported for web graphs. The likely cause is reciprocity: if A follows B,
  B often follows A, so adjacency lists are scattered rather than hierarchical,
  and there is far less asymmetry for gap and reference encoding to exploit.

The conclusion is a negative result with a clear implication: getting good
compression on social graphs needs a method designed for reciprocal edges, not a
better node ordering fed into a web-graph method.

## Layout

```
WebGraph_Compression/
├── README.md
├── requirements.txt
├── docs/
│   └── WebGraph-social-graphs-paper.pdf
├── src/webgraph_reorder/
│   ├── datasets.py        # dataset registry + download/parse (gz edge lists, zipped CSV)
│   ├── ordering.py        # Louvain detection, community sorts, node sorts
│   ├── traversal.py       # priority-guided BFS / DFS / no traversal
│   ├── gaps.py            # gap distribution, log-log plot, power-law exponent
│   ├── export.py          # ASCIIGraph .graph-txt writer
│   ├── pipeline.py        # relabelling + the 45-ordering sweep
│   └── __main__.py        # command-line interface
└── tools/
    ├── CompressGraph.java     # ASCIIGraph.loadOnce -> BVGraph.store
    ├── compress.sh            # compile + run the Java step, print the statistics
    └── collect_properties.py  # gather every .properties file into one CSV
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For the compression step you also need a JDK and the
[WebGraph](https://webgraph.di.unimi.it) jars on the classpath.

## Usage

```bash
cd src

# One ordering on one graph
python -m webgraph_reorder --dataset slashdot \
    --community-sort size --node-sort outdegree --traversal bfs \
    --output-dir ../outputs

# Every ordering on every graph (45 x 3 adjacency lists + gap plots)
python -m webgraph_reorder --dataset all --sweep --output-dir ../outputs

# A graph of your own, as a whitespace-separated edge list
python -m webgraph_reorder --edge-list ../data/my_graph.txt --traversal dfs
```

Then compress and tabulate:

```bash
export WEBGRAPH_CP="target/dependency/*"
tools/compress.sh outputs/slashdot_size-outdegree-bfs
python tools/collect_properties.py outputs/ --output outputs/compression.csv
```

Each ordering produces `<graph>_<community>-<node>-<traversal>.graph-txt` plus a
log-log gap-distribution plot, so orderings can be compared before the Java step
is run at all.

## Authors

Chika Opdam, Manuel Pérez Belizón.
