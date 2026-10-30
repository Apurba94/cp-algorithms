# cp-algorithms

**A large, tested library of the algorithms and data structures competitive programmers use, in pure
Python: 69 catalogued implementations across data structures, graphs, flows and matching, trees, strings, number
theory, geometry and dynamic programming. Every one is verified against a brute force on random inputs,
and each can be exported as self-contained code to paste into a submission.**

Part of the *Competitive Programming Suite* (10 large automation tools for algorithmic problem solving).

## Why

Contest libraries are usually copied from blog posts, half-remembered and never tested on edge cases
(empty input, one vertex, collinear points, negative weights, self-loops). A library you rely on under
time pressure must be correct, iterative (Python's recursion limit kills deep trees), and easy to extract
into a single file. This library is written for that: every function has a brute-force cross-check in the
test suite, and `cp-algorithms export NAME` prints a dependency-free copy.

## Contents

| Category | Algorithms |
|----------|------------|
| Data structures | DSU, rollback DSU, Fenwick (with k-th / lower bound), range-update Fenwick, segment tree over any monoid (with `max_right`), lazy segment tree (range add, range sum/min/max), sparse table, SortedList, sliding-window minimum, XOR trie |
| Graphs | BFS, 0-1 BFS, Dijkstra (+ path reconstruction), Bellman–Ford (negative cycles), Floyd–Warshall, topological sort, Tarjan SCC (iterative), bridges and articulation points (multi-edges), Kruskal, Prim, bipartite colouring, Euler path/circuit (directed and undirected) |
| Flows & matching | Dinic max flow with min cut and per-edge flow, min-cost max-flow with potentials (negative costs allowed), Hopcroft–Karp, Hungarian assignment |
| Trees | rooting, subtree sizes, LCA by binary lifting (weighted distances, k-th ancestor), diameter, centroids, Euler tour, heavy-light decomposition with path and subtree sums |
| Strings | prefix function, KMP, Z-function, Manacher, longest palindrome, suffix array, LCP (Kasai), distinct substrings, Aho–Corasick, double rolling hash, Booth's minimal rotation, period |
| Number theory | extended gcd, modular inverse, CRT (non-coprime), linear sieve, Miller–Rabin (deterministic), Pollard's rho, divisors, Euler phi, binomials mod p, Catalan, Lucas, matrix power, Fibonacci, NTT convolution mod 998244353, discrete logarithm (BSGS, non-coprime safe), primitive roots |
| Geometry | orientation, segment intersection, line intersection, convex hull (optionally keeping collinear points), polygon area and centroid, point in polygon, closest pair, diameter by rotating calipers, Pick's theorem |
| DP & search | LIS with reconstruction, LCS, edit distance, 0/1 and unbounded knapsack with reconstruction, coin change (ways / minimum), Held–Karp TSP, matrix chain with parenthesisation, Li Chao tree, digit DP, binary search on integers and reals, ternary search, meet-in-the-middle subset sums |

All traversals are iterative; graphs use 0-based adjacency lists; ranges are half-open `[l, r)`.

## Usage

```python
from cp_algorithms import MaxFlow, LCA, SegmentTree
from cp_algorithms.graph import dijkstra
from cp_algorithms.numtheory import convolve, factorize

dist, parent = dijkstra(adj, 0)
st = SegmentTree(values, min, float("inf")); st.query(2, 7)
f = MaxFlow(n); f.add_edge(0, 1, 5); f.max_flow(0, n - 1)
factorize(10**18 + 3 * 7)
```

```bash
pip install .
cp-algorithms list                     # every algorithm with its complexity
cp-algorithms list -c strings
cp-algorithms show hungarian           # signature and documentation
cp-algorithms export kruskal > mst.py  # standalone code (DSU included) for a submission
cp-algorithms bench                    # timings on random inputs of growing size
```

## Testing

Each algorithm is compared with a naive implementation on hundreds of random small inputs (shortest paths
against each other, flows against brute-force cuts, matchings against flows, SCC against transitive
closure, suffix arrays against sorting, LIS/knapsack/TSP against enumeration ...):

```bash
python -m unittest discover -s tests -t .
```

## License

MIT (c) JANIN A APURBA
