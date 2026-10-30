"""Registry of every algorithm with its category, complexity and a benchmark, plus source export
(copy a single algorithm into a contest submission)."""
import inspect
import random
import re
import time

from . import dp, ds, flow, geometry, graph, numtheory, strings, trees

ENTRIES = [
    # name, object, category, complexity
    ("DSU", ds.DSU, "data structures", "alpha(n) amortised"),
    ("RollbackDSU", ds.RollbackDSU, "data structures", "O(log n) per op, undo O(1)"),
    ("Fenwick", ds.Fenwick, "data structures", "O(log n)"),
    ("RangeFenwick", ds.RangeFenwick, "data structures", "O(log n) range add / range sum"),
    ("SegmentTree", ds.SegmentTree, "data structures", "O(log n) any monoid"),
    ("LazySegmentTree", ds.LazySegmentTree, "data structures", "O(log n) range add, range sum/min/max"),
    ("SparseTable", ds.SparseTable, "data structures", "O(n log n) build, O(1) query"),
    ("SortedList", ds.SortedList, "data structures", "O(sqrt n) update, O(log n) search"),
    ("XorTrie", ds.XorTrie, "data structures", "O(bits)"),
    ("sliding_window_min", ds.sliding_window_min, "data structures", "O(n)"),
    ("bfs", graph.bfs, "graphs", "O(V + E)"),
    ("zero_one_bfs", graph.zero_one_bfs, "graphs", "O(V + E)"),
    ("dijkstra", graph.dijkstra, "graphs", "O((V + E) log V)"),
    ("bellman_ford", graph.bellman_ford, "graphs", "O(VE)"),
    ("floyd_warshall", graph.floyd_warshall, "graphs", "O(V^3)"),
    ("topological_sort", graph.topological_sort, "graphs", "O(V + E)"),
    ("scc", graph.scc, "graphs", "O(V + E)"),
    ("bridges_and_articulation", graph.bridges_and_articulation, "graphs", "O(V + E)"),
    ("kruskal", graph.kruskal, "graphs", "O(E log E)"),
    ("prim", graph.prim, "graphs", "O(E log V)"),
    ("bipartite_coloring", graph.bipartite_coloring, "graphs", "O(V + E)"),
    ("euler_path", graph.euler_path, "graphs", "O(V + E)"),
    ("MaxFlow", flow.MaxFlow, "flows & matching", "O(V^2 E), Dinic"),
    ("MinCostFlow", flow.MinCostFlow, "flows & matching", "O(F E log V)"),
    ("hopcroft_karp", flow.hopcroft_karp, "flows & matching", "O(E sqrt V)"),
    ("hungarian", flow.hungarian, "flows & matching", "O(n^2 m)"),
    ("LCA", trees.LCA, "trees", "O(n log n) build, O(log n) query"),
    ("diameter", trees.diameter, "trees", "O(n)"),
    ("centroids", trees.centroids, "trees", "O(n)"),
    ("euler_tour", trees.euler_tour, "trees", "O(n)"),
    ("HLD", trees.HLD, "trees", "O(log^2 n) path query"),
    ("prefix_function", strings.prefix_function, "strings", "O(n)"),
    ("kmp_search", strings.kmp_search, "strings", "O(n + m)"),
    ("z_function", strings.z_function, "strings", "O(n)"),
    ("manacher", strings.manacher, "strings", "O(n)"),
    ("suffix_array", strings.suffix_array, "strings", "O(n log^2 n)"),
    ("lcp_array", strings.lcp_array, "strings", "O(n)"),
    ("AhoCorasick", strings.AhoCorasick, "strings", "O(total + text + matches)"),
    ("RollingHash", strings.RollingHash, "strings", "O(n) build, O(1) query"),
    ("minimal_rotation", strings.minimal_rotation, "strings", "O(n)"),
    ("ext_gcd", numtheory.ext_gcd, "number theory", "O(log n)"),
    ("crt", numtheory.crt, "number theory", "O(k log M)"),
    ("linear_sieve", numtheory.linear_sieve, "number theory", "O(n)"),
    ("is_prime", numtheory.is_prime, "number theory", "O(k log^3 n)"),
    ("factorize", numtheory.factorize, "number theory", "O(n^(1/4)) expected"),
    ("Binomial", numtheory.Binomial, "number theory", "O(n) build, O(1) query"),
    ("lucas", numtheory.lucas, "number theory", "O(p log_p n)"),
    ("mat_pow", numtheory.mat_pow, "number theory", "O(k^3 log e)"),
    ("convolve", numtheory.convolve, "number theory", "O(n log n), NTT mod 998244353"),
    ("discrete_log", numtheory.discrete_log, "number theory", "O(sqrt m)"),
    ("primitive_root", numtheory.primitive_root, "number theory", "small"),
    ("convex_hull", geometry.convex_hull, "geometry", "O(n log n)"),
    ("segments_intersect", geometry.segments_intersect, "geometry", "O(1)"),
    ("point_in_polygon", geometry.point_in_polygon, "geometry", "O(n)"),
    ("closest_pair", geometry.closest_pair, "geometry", "O(n log n)"),
    ("diameter2", geometry.diameter2, "geometry", "O(n log n)"),
    ("pick_interior_points", geometry.pick_interior_points, "geometry", "O(n)"),
    ("lis", dp.lis, "dynamic programming", "O(n log n)"),
    ("lcs", dp.lcs, "dynamic programming", "O(nm)"),
    ("edit_distance", dp.edit_distance, "dynamic programming", "O(nm)"),
    ("knapsack_01", dp.knapsack_01, "dynamic programming", "O(nW)"),
    ("coin_change_ways", dp.coin_change_ways, "dynamic programming", "O(kA)"),
    ("tsp", dp.tsp, "dynamic programming", "O(2^n n^2)"),
    ("matrix_chain", dp.matrix_chain, "dynamic programming", "O(n^3)"),
    ("LiChao", dp.LiChao, "dynamic programming", "O(log C)"),
    ("count_digit_sum", dp.count_digit_sum, "dynamic programming", "O(digits * sum * 10)"),
    ("closest_subset_sum", dp.closest_subset_sum, "searching", "O(2^(n/2) n)"),
    ("first_true", dp.first_true, "searching", "O(log range)"),
    ("ternary_max", dp.ternary_max, "searching", "O(iterations)"),
]
BY_NAME = {e[0].lower(): e for e in ENTRIES}


def find(name):
    e = BY_NAME.get(name.lower())
    if not e:
        raise KeyError("unknown algorithm %r" % name)
    return e


def summary(obj):
    doc = inspect.getdoc(obj) or ""
    return doc.split("\n")[0]


def source(name):
    """Self-contained source for one algorithm: needed imports plus its code (and DSU/Fenwick helpers)."""
    _, obj, _, _ = find(name)
    code = inspect.getsource(obj)
    module = inspect.getmodule(obj)
    header = [l for l in inspect.getsource(module).split("\n") if l.startswith(("import ", "from ")) and "from ." not in l]
    extra = []
    if "DSU(" in code and obj is not ds.DSU:
        extra.append(inspect.getsource(ds.DSU))
        code = code.replace("    from .ds import DSU\n", "")
    if "Fenwick(" in code and obj not in (ds.Fenwick, ds.RangeFenwick):
        extra.append(inspect.getsource(ds.Fenwick))
    if obj is ds.RangeFenwick:
        extra.append(inspect.getsource(ds.Fenwick))
    consts = [l for l in inspect.getsource(module).split("\n")
              if re.match(r"^[A-Z_]+\s*=", l) and l.split("=")[0].strip() in code]
    return "\n".join(header + [""] + consts + [""] + extra + [code]).strip() + "\n"


def _bench_inputs(name, n, rng):
    if name in ("dijkstra", "bfs", "zero_one_bfs", "scc", "topological_sort"):
        adj = [[] for _ in range(n)]
        for _ in range(3 * n):
            a, b = rng.randrange(n), rng.randrange(n)
            if name == "topological_sort" and a >= b:
                continue
            adj[a].append((b, rng.randint(0, 1) if name == "zero_one_bfs" else rng.randint(1, 100))
                          if name in ("dijkstra", "zero_one_bfs") else b)
        return (adj, 0) if name in ("dijkstra", "bfs", "zero_one_bfs") else (adj,)
    if name in ("prefix_function", "z_function", "manacher", "suffix_array", "minimal_rotation"):
        return ("".join(rng.choice("ab") for _ in range(n)),)
    if name in ("lis", "sliding_window_min"):
        a = [rng.randint(1, 10 ** 9) for _ in range(n)]
        return (a,) if name == "lis" else (a, max(1, n // 10))
    if name == "convex_hull":
        return ([(rng.randint(-10 ** 9, 10 ** 9), rng.randint(-10 ** 9, 10 ** 9)) for _ in range(n)],)
    if name == "convolve":
        return ([rng.randrange(998244353) for _ in range(n)], [rng.randrange(998244353) for _ in range(n)])
    if name == "linear_sieve":
        return (n,)
    if name == "factorize":
        return (rng.randint(10 ** 17, 10 ** 18),)
    raise KeyError("no benchmark for %s" % name)


BENCHMARKS = ["bfs", "zero_one_bfs", "dijkstra", "scc", "topological_sort", "prefix_function", "z_function", "manacher",
              "suffix_array", "minimal_rotation", "lis", "sliding_window_min", "convex_hull", "convolve", "linear_sieve",
              "factorize"]


def benchmark(name, sizes=(1000, 10000, 100000), seed=1, repeat=1):
    """Return [(n, seconds)] for an algorithm on random inputs of each size."""
    _, obj, _, _ = find(name)
    rng = random.Random(seed)
    out = []
    for n in sizes:
        args = _bench_inputs(find(name)[0], n, rng)
        best = float("inf")
        for _ in range(repeat):
            t0 = time.perf_counter()
            obj(*args)
            best = min(best, time.perf_counter() - t0)
        out.append((n, best))
    return out
