#!/usr/bin/env bash
# Compress a .graph-txt adjacency list with the WebGraph Java framework.
#
# Prerequisites: a JDK, plus the WebGraph jars and their dependencies on the
# classpath (the paper pulled them in with Maven). Export WEBGRAPH_CP first:
#
#   export WEBGRAPH_CP="target/classes:target/dependency/*"
#
# Usage: tools/compress.sh outputs/slashdot_size-outdegree-bfs
# (pass the basename, without the .graph-txt extension)
set -euo pipefail

BASENAME="${1:?usage: compress.sh <basename-without-extension>}"
: "${WEBGRAPH_CP:?set WEBGRAPH_CP to the WebGraph jars, e.g. target/dependency/*}"

BUILD_DIR="${BUILD_DIR:-build}"
mkdir -p "$BUILD_DIR"

javac -cp "$WEBGRAPH_CP" -d "$BUILD_DIR" "$(dirname "$0")/CompressGraph.java"
java -cp "$WEBGRAPH_CP:$BUILD_DIR" CompressGraph "$BASENAME"

echo "Compression statistics:"
grep -E 'bitsperlink|bitspernode|compratio' "${BASENAME}.properties"
