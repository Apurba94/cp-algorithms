"""Tree and string algorithms checked against naive versions."""
import random
import unittest

from cp_algorithms import strings, trees


def random_tree(rng, n):
    adj = [[] for _ in range(n)]
    for v in range(1, n):
        p = rng.randrange(v)
        adj[p].append(v)
        adj[v].append(p)
    return adj


def naive_path(adj, a, b):
    parent = {a: None}
    stack = [a]
    while stack:
        v = stack.pop()
        for w in adj[v]:
            if w not in parent:
                parent[w] = v
                stack.append(w)
    path = [b]
    while path[-1] != a:
        path.append(parent[path[-1]])
    return path


class TreeTests(unittest.TestCase):
    def test_lca_distance_kth(self):
        rng = random.Random(1)
        for _ in range(20):
            n = rng.randint(1, 40)
            adj = random_tree(rng, n)
            lca = trees.LCA(adj)
            _, parent, depth = trees.root_tree(adj)
            for _ in range(30):
                a, b = rng.randrange(n), rng.randrange(n)
                anc_a = set()
                x = a
                while x != -1:
                    anc_a.add(x)
                    x = parent[x]
                x = b
                while x not in anc_a:
                    x = parent[x]
                self.assertEqual(lca.lca(a, b), x)
                self.assertEqual(lca.distance(a, b), len(naive_path(adj, a, b)) - 1)
                k = rng.randint(0, depth[a] + 1)
                expect = a
                for _ in range(k):
                    expect = parent[expect] if expect != -1 else -1
                self.assertEqual(lca.kth_ancestor(a, k), expect if k <= depth[a] else -1)

    def test_weighted_distance(self):
        adj = [[1, 2], [0], [0, 3], [2]]
        lca = trees.LCA(adj, weights={(0, 1): 5, (0, 2): 2, (2, 3): 7})
        self.assertEqual(lca.distance(1, 3), 14)

    def test_diameter_centroid_euler(self):
        rng = random.Random(2)
        for _ in range(20):
            n = rng.randint(1, 30)
            adj = random_tree(rng, n)
            best = max(len(naive_path(adj, a, b)) - 1 for a in range(n) for b in range(n))
            d, a, b = trees.diameter(adj)
            self.assertEqual(d, best)
            self.assertEqual(len(naive_path(adj, a, b)) - 1, d)
            cs = trees.centroids(adj)
            self.assertIn(len(cs), (1, 2))
            tin, tout = trees.euler_tour(adj)
            _, parent, _ = trees.root_tree(adj)
            for v in range(n):
                anc = v
                while anc != -1:
                    self.assertTrue(tin[anc] <= tin[v] < tout[anc])
                    anc = parent[anc]
            sizes = trees.subtree_sizes(adj)
            self.assertTrue(all(tout[v] - tin[v] == sizes[v] for v in range(n)))

    def test_hld(self):
        rng = random.Random(3)
        for _ in range(15):
            n = rng.randint(1, 40)
            adj = random_tree(rng, n)
            vals = [rng.randint(-9, 9) for _ in range(n)]
            h = trees.HLD(adj, vals)
            sizes = trees.subtree_sizes(adj)
            tin, tout = trees.euler_tour(adj)
            for _ in range(40):
                if rng.random() < 0.3:
                    v, d = rng.randrange(n), rng.randint(-5, 5)
                    h.add(v, d)
                    vals[v] += d
                a, b = rng.randrange(n), rng.randrange(n)
                self.assertEqual(h.path_sum(a, b), sum(vals[x] for x in naive_path(adj, a, b)))
                self.assertEqual(h.lca(a, b), trees.LCA(adj).lca(a, b))
                sub = [x for x in range(n) if tin[a] <= tin[x] < tout[a]]
                self.assertEqual(h.subtree_sum(a), sum(vals[x] for x in sub))


class StringTests(unittest.TestCase):
    def rand(self, rng, n, alpha="ab"):
        return "".join(rng.choice(alpha) for _ in range(n))

    def test_prefix_z_kmp(self):
        rng = random.Random(4)
        for _ in range(200):
            s = self.rand(rng, rng.randint(1, 20))
            pi = strings.prefix_function(s)
            self.assertEqual(pi, [max(k for k in range(i + 1) if s[:k] == s[i + 1 - k:i + 1] and k <= i) for i in range(len(s))])
            z = strings.z_function(s)
            self.assertEqual(z[1:], [next(k for k in range(len(s) - i, -1, -1) if s[:k] == s[i:i + k]) for i in range(1, len(s))])
            p = self.rand(rng, rng.randint(1, 3))
            self.assertEqual(strings.kmp_search(s, p), [i for i in range(len(s)) if s.startswith(p, i)])

    def test_manacher_and_period(self):
        rng = random.Random(5)
        for _ in range(100):
            s = self.rand(rng, rng.randint(1, 18), "abc")
            best = max((s[i:j] for i in range(len(s)) for j in range(i + 1, len(s) + 1) if s[i:j] == s[i:j][::-1]), key=len)
            self.assertEqual(len(strings.longest_palindrome(s)), len(best))
            p = strings.period(s)
            self.assertTrue(all(s[i] == s[i + p] for i in range(len(s) - p)))
        self.assertEqual(strings.period("abcabcab"), 3)

    def test_suffix_array_lcp_distinct(self):
        rng = random.Random(6)
        for _ in range(100):
            s = self.rand(rng, rng.randint(1, 25), "abc")
            sa = strings.suffix_array(s)
            self.assertEqual(sa, sorted(range(len(s)), key=lambda i: s[i:]))
            lcp = strings.lcp_array(s, sa)
            for i in range(len(s) - 1):
                a, b = s[sa[i]:], s[sa[i + 1]:]
                k = 0
                while k < min(len(a), len(b)) and a[k] == b[k]:
                    k += 1
                self.assertEqual(lcp[i], k)
            self.assertEqual(strings.distinct_substrings(s), len({s[i:j] for i in range(len(s)) for j in range(i + 1, len(s) + 1)}))

    def test_aho_corasick(self):
        rng = random.Random(7)
        for _ in range(60):
            pats = list({self.rand(rng, rng.randint(1, 4)) for _ in range(rng.randint(1, 6))})
            text = self.rand(rng, rng.randint(0, 40))
            ac = strings.AhoCorasick(pats)
            got = sorted(ac.find_all(text))
            expect = sorted((i, pid) for pid, p in enumerate(pats) for i in range(len(text)) if text.startswith(p, i))
            self.assertEqual(got, expect)
        self.assertEqual(strings.AhoCorasick(["he", "she", "his", "hers"]).count("ushers"), [1, 1, 0, 1])

    def test_rolling_hash_and_rotation(self):
        rng = random.Random(8)
        s = self.rand(rng, 60)
        h = strings.RollingHash(s)
        for _ in range(300):
            a, b = rng.randrange(55), rng.randrange(55)
            k = rng.randint(1, 5)
            self.assertEqual(h.get(a, a + k) == h.get(b, b + k), s[a:a + k] == s[b:b + k])
        for _ in range(100):
            t = self.rand(rng, rng.randint(1, 12), "abc")
            k = strings.minimal_rotation(t)
            self.assertEqual(t[k:] + t[:k], min(t[i:] + t[:i] for i in range(len(t))))


if __name__ == "__main__":
    unittest.main()
