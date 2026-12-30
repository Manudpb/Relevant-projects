import it.unimi.dsi.webgraph.ASCIIGraph;
import it.unimi.dsi.webgraph.BVGraph;
import it.unimi.dsi.webgraph.ImmutableGraph;

import java.io.FileInputStream;
import java.io.InputStream;

/**
 * Compresses a relabelled adjacency list with the WebGraph framework.
 *
 * The Python side writes {@code <basename>.graph-txt}; this loads it through
 * ASCIIGraph and stores it as a BVGraph, which produces {@code <basename>.graph},
 * {@code <basename>.offsets} and {@code <basename>.properties}. The properties
 * file holds the numbers the experiments compare: bits per link, bits per node
 * and the compression ratio.
 *
 * Build and run (WebGraph and its dependencies on the classpath):
 *
 *   javac -cp "$WEBGRAPH_CP" -d build tools/CompressGraph.java
 *   java  -cp "$WEBGRAPH_CP:build" CompressGraph outputs/slashdot_size-outdegree-bfs
 */
public class CompressGraph {

    public static void main(String[] args) throws Exception {
        if (args.length < 1) {
            System.err.println("usage: CompressGraph <basename-without-extension>");
            System.exit(2);
        }
        String basename = args[0];

        try (InputStream input = new FileInputStream(basename + ".graph-txt")) {
            // loadOnce streams the graph: it is only traversed once, so the
            // whole adjacency list never has to sit in memory.
            ImmutableGraph graph = ASCIIGraph.loadOnce(input);

            BVGraph.store(graph, basename);

            // To sweep the compression parameters instead, use the overload that
            // takes them explicitly -- window size, max reference count, minimum
            // interval length and zeta-k -- as documented at
            // https://webgraph.di.unimi.it/docs/it/unimi/dsi/webgraph/BVGraph.html
        }

        System.out.println("Stored " + basename + ".graph / .offsets / .properties");
    }
}
