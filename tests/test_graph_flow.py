"""Graph and flow algorithms checked against brute force on random graphs."""
import itertools
import random
import unittest

from cp_algorithms import flow, graph

INF = float("inf")


def random_weighted(rng, n, m, lo=1, hi=20, directed=True):
    edges = [(rng.randrange(n), rng.randrange(n), rng.randint(lo, hi)) for _ in range(m)]
    adj = [[] for _ in range(n)]
    for a, b, w in edges:
        adj[a].append((b, w))
        if not directed:
            adj[b].append((a, w))
    return edges, adj


class ShortestPathTests(unittest.TestCase):
    def test_dijkstra_bellman_floyd_agree(self):
        rng = random.Random(1)
        for _ in range(30):
            n = rng.randint(1, 9)
            edges, adj = random_weighted(rng, n, rng.randint(0, 25))
            d1, par = graph.dijkstra(adj, 0)
            d2, neg = graph.bellman_ford(n, edges, 0)
            d3 = graph.floyd_warshall(n, edges)
            self.assertFalse(neg)
            self.assertEqual(d1, d2)
            self.assertEqual(d1, d3[0])
            for v in range(n):                         # parent pointers reconstruct a shortest path
                if d1[v] < INF:
                    p = graph.path_from_parents(par, v)
                    self.assertEqual(p[0], 0)
                    cost = sum(min(w for a, b, w in edges if a == x and b == y) for x, y in zip(p, p[1:]))
                    self.assertEqual(cost, d1[v])

    def test_negative_cycle(self):
        self.assertTrue(graph.bellman_ford(3, [(0, 1, 1), (1, 2, -3), (2, 1, 1)], 0)[1])
        self.assertLess(graph.floyd_warshall(3, [(0, 1, 1), (1, 2, -3), (2, 1, 1)])[1][1], 0)

    def test_bfs_and_01(self):
        rng = random.Random(2)
        for _ in range(20):
            n = rng.randint(2, 10)
            edges, adj = random_weighted(rng, n, 20, 0, 1)
            self.assertEqual(graph.zero_one_bfs(adj, 0), graph.dijkstra(adj, 0)[0])
            unw = [[b for b, _ in nb] for nb in adj]
            bd, _ = graph.bfs(unw, 0)
            dd, _ = graph.dijkstra([[(b, 1) for b in nb] for nb in unw], 0)
            self.assertEqual([d if d >= 0 else INF for d in bd], dd)


class StructureTests(unittest.TestCase):
    def test_toposort_and_scc(self):
        rng = random.Random(3)
        for _ in range(40):
            n = rng.randint(1, 9)
            adj = [[] for _ in range(n)]
            for _ in range(rng.randint(0, 15)):
                adj[rng.randrange(n)].append(rng.randrange(n))
            reach = [[False] * n for _ in range(n)]          # transitive closure as the oracle
            for v in range(n):
                stack, reach[v][v] = [v], True
                while stack:
                    x = stack.pop()
                    for w in adj[x]:
                        if not reach[v][w]:
                            reach[v][w] = True
                            stack.append(w)
            comp, k = graph.scc(adj)
            for a in range(n):
                for b in range(n):
                    self.assertEqual(comp[a] == comp[b], reach[a][b] and reach[b][a])
            for a in range(n):                                 # reverse topological order of components
                for b in adj[a]:
                    self.assertGreaterEqual(comp[a], comp[b])
            order = graph.topological_sort(adj)
            acyclic = k == n and all(a not in adj[a] for a in range(n))
            self.assertEqual(order is not None, acyclic)
            if order:
                pos = {v: i for i, v in enumerate(order)}
                self.assertTrue(all(pos[a] < pos[b] for a in range(n) for b in adj[a]))

    def test_bridges_articulation_brute(self):
        rng = random.Random(4)

        def components(n, edges, skip_edge=None, skip_vertex=None):
            parent = list(range(n))

            def find(x):
                while parent[x] != x:
                    x = parent[x]
                return x
            for i, (a, b) in enumerate(edges):
                if i == skip_edge or skip_vertex in (a, b):
                    continue
                parent[find(a)] = find(b)
            return len({find(v) for v in range(n) if v != skip_vertex})

        for _ in range(40):
            n = rng.randint(1, 8)
            edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randint(0, 10))]
            edges = [(a, b) for a, b in edges if a != b]
            base = components(n, edges)
            br, cut = graph.bridges_and_articulation(n, edges)
            self.assertEqual(br, [i for i in range(len(edges)) if components(n, edges, skip_edge=i) > base])
            self.assertEqual(cut, [v for v in range(n) if components(n, edges, skip_vertex=v) > base - (1 if all(
                v not in e for e in edges) else 0)])

    def test_mst(self):
        rng = random.Random(5)
        for _ in range(20):
            n = rng.randint(2, 6)
            edges = [(a, b, rng.randint(1, 20)) for a in range(n) for b in range(a + 1, n)]
            best = INF                                        # brute force over spanning edge subsets
            for comb in itertools.combinations(edges, n - 1):
                total, chosen = graph.kruskal(n, list(comb))
                if len(chosen) == n - 1:
                    best = min(best, total)
            self.assertEqual(graph.kruskal(n, edges)[0], best)
            adj = [[] for _ in range(n)]
            for a, b, w in edges:
                adj[a].append((b, w))
                adj[b].append((a, w))
            self.assertEqual(graph.prim(adj), best)

    def test_bipartite_and_euler(self):
        self.assertIsNotNone(graph.bipartite_coloring([[1, 3], [0, 2], [1, 3], [0, 2]]))
        self.assertIsNone(graph.bipartite_coloring([[1, 2], [0, 2], [0, 1]]))
        edges = [(0, 1), (1, 2), (2, 0), (0, 3), (3, 4), (4, 0)]
        p = graph.euler_path(5, edges)
        self.assertEqual(len(p), 7)
        used = sorted(tuple(sorted(e)) for e in zip(p, p[1:]))
        self.assertEqual(used, sorted(tuple(sorted(e)) for e in edges))
        self.assertIsNone(graph.euler_path(4, [(0, 1), (2, 3)]))
        d = graph.euler_path(3, [(0, 1), (1, 2), (2, 0), (0, 2)], directed=True)
        self.assertEqual((d[0], len(d)), (0, 5))
        self.assertIsNone(graph.euler_path(3, [(0, 1), (0, 2)], directed=True))


class FlowTests(unittest.TestCase):
    def brute_cut(self, n, edges, s, t):
        best = INF
        others = [v for v in range(n) if v not in (s, t)]
        for mask in range(1 << len(others)):
            side = {s} | {others[i] for i in range(len(others)) if mask >> i & 1}
            best = min(best, sum(c for a, b, c in edges if a in side and b not in side))
        return best

    def test_maxflow_equals_min_cut(self):
        rng = random.Random(6)
        for _ in range(40):
            n = rng.randint(2, 7)
            edges = [(rng.randrange(n), rng.randrange(n), rng.randint(0, 9)) for _ in range(rng.randint(0, 14))]
            f = flow.MaxFlow(n)
            for a, b, c in edges:
                f.add_edge(a, b, c)
            value = f.max_flow(0, n - 1)
            self.assertEqual(value, self.brute_cut(n, edges, 0, n - 1))
            side = f.min_cut(0)
            self.assertEqual(sum(c for a, b, c in edges if a in side and b not in side), value)

    def test_min_cost_flow_assignment(self):
        rng = random.Random(7)
        for _ in range(15):
            k = rng.randint(1, 5)
            cost = [[rng.randint(-5, 20) for _ in range(k)] for _ in range(k)]
            brute = min(sum(cost[i][p[i]] for i in range(k)) for p in itertools.permutations(range(k)))
            m = flow.MinCostFlow(2 * k + 2)
            s, t = 2 * k, 2 * k + 1
            for i in range(k):
                m.add_edge(s, i, 1, 0)
                m.add_edge(k + i, t, 1, 0)
                for j in range(k):
                    m.add_edge(i, k + j, 1, cost[i][j])
            self.assertEqual(m.flow(s, t), (k, brute))
            total, assign = flow.hungarian(cost)
            self.assertEqual(total, brute)
            self.assertEqual(sorted(assign), list(range(k)))

    def test_matching(self):
        rng = random.Random(8)
        for _ in range(30):
            nl, nr = rng.randint(1, 6), rng.randint(1, 6)
            adj = [sorted(set(rng.randrange(nr) for _ in range(rng.randint(0, 3)))) for _ in range(nl)]
            size, match = flow.hopcroft_karp(nl, nr, adj)
            f = flow.MaxFlow(nl + nr + 2)
            for u in range(nl):
                f.add_edge(nl + nr, u, 1)
                for v in adj[u]:
                    f.add_edge(u, nl + v, 1)
            for v in range(nr):
                f.add_edge(nl + v, nl + nr + 1, 1)
            self.assertEqual(size, f.max_flow(nl + nr, nl + nr + 1))
            used = [v for v in match if v != -1]
            self.assertEqual(len(used), len(set(used)))
            self.assertTrue(all(v == -1 or v in adj[u] for u, v in enumerate(match)))


if __name__ == "__main__":
    unittest.main()
