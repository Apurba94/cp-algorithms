"""Number theory, geometry and DP checked against brute force, plus the catalog and CLI."""
import io
import itertools
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

from cp_algorithms import catalog, dp, geometry, numtheory
from cp_algorithms.cli import main


class NumberTheoryTests(unittest.TestCase):
    def test_gcd_inverse_crt(self):
        rng = random.Random(1)
        for _ in range(200):
            a, b = rng.randint(0, 10 ** 6), rng.randint(1, 10 ** 6)
            g, x, y = numtheory.ext_gcd(a, b)
            self.assertEqual((g, a * x + b * y), (math.gcd(a, b), g))
        self.assertEqual(numtheory.mod_inverse(3, 11) * 3 % 11, 1)
        with self.assertRaises(ValueError):
            numtheory.mod_inverse(4, 8)
        for _ in range(100):
            mods = [rng.randint(2, 30) for _ in range(3)]
            x = rng.randint(0, 10 ** 5)
            res = numtheory.crt([x % m for m in mods], mods)
            lcm = math.lcm(*mods)
            self.assertEqual(res, (x % lcm, lcm))
        self.assertIsNone(numtheory.crt([1, 2], [4, 6]))

    def test_sieve_primes_factorize(self):
        spf, primes = numtheory.linear_sieve(1000)
        self.assertEqual(primes, [p for p in range(2, 1001) if all(p % d for d in range(2, int(p ** 0.5) + 1))])
        for x in range(2, 1001):
            f = numtheory.factorize_spf(x, spf)
            self.assertEqual(math.prod(p ** e for p, e in f.items()), x)
        self.assertTrue(numtheory.is_prime(2 ** 61 - 1))
        self.assertFalse(numtheory.is_prime(3215031751))
        n = (10 ** 9 + 7) * (998244353) * 2 ** 3
        self.assertEqual(numtheory.factorize(n), {2: 3, 998244353: 1, 10 ** 9 + 7: 1})
        big = 1000000007 * 1000000009
        self.assertEqual(numtheory.factorize(big), {1000000007: 1, 1000000009: 1})
        self.assertEqual(numtheory.divisors(36), [1, 2, 3, 4, 6, 9, 12, 18, 36])
        self.assertEqual([numtheory.phi(k) for k in (1, 9, 10, 97)], [1, 6, 4, 96])

    def test_binomials_matrix_ntt(self):
        b = numtheory.Binomial(100)
        for n in range(30):
            for r in range(-1, n + 2):
                self.assertEqual(b.C(n, r), math.comb(n, r) % numtheory.MOD if 0 <= r <= n else 0)
        self.assertEqual(b.catalan(10), 16796)
        self.assertEqual(numtheory.lucas(10 ** 18, 10 ** 9, 13), self._lucas_check(10 ** 18, 10 ** 9, 13))
        self.assertEqual(numtheory.fibonacci(90), 2880067194370816120)
        self.assertEqual(numtheory.fibonacci(10 ** 6, 10 ** 9 + 7), self._fib_mod(10 ** 6, 10 ** 9 + 7))
        rng = random.Random(2)
        for la, lb in ((5, 7), (40, 70), (300, 1)):
            a = [rng.randrange(numtheory.MOD) for _ in range(la)]
            bb = [rng.randrange(numtheory.MOD) for _ in range(lb)]
            naive = [0] * (la + lb - 1)
            for i, x in enumerate(a):
                for j, y in enumerate(bb):
                    naive[i + j] = (naive[i + j] + x * y) % numtheory.MOD
            self.assertEqual(numtheory.convolve(a, bb), naive)

    @staticmethod
    def _lucas_check(n, r, p):
        res = 1
        while n or r:
            res = res * math.comb(n % p, r % p) % p
            n //= p
            r //= p
        return res

    @staticmethod
    def _fib_mod(n, m):
        a, b = 0, 1
        for _ in range(n):
            a, b = b, (a + b) % m
        return a

    def test_discrete_log_and_primitive_root(self):
        rng = random.Random(3)
        for _ in range(100):
            m = rng.randint(2, 200)
            a, x = rng.randrange(m), rng.randint(0, 50)
            b = pow(a, x, m)
            got = numtheory.discrete_log(a, b, m)
            self.assertIsNotNone(got)
            self.assertEqual(pow(a, got, m), b % m)
            self.assertLessEqual(got, x)
        self.assertIsNone(numtheory.discrete_log(2, 3, 7))
        self.assertEqual(numtheory.primitive_root(998244353), 3)
        self.assertEqual(numtheory.primitive_root(7), 3)


class GeometryTests(unittest.TestCase):
    def test_hull_area_pick(self):
        rng = random.Random(4)
        for _ in range(50):
            pts = [(rng.randint(-10, 10), rng.randint(-10, 10)) for _ in range(rng.randint(3, 25))]
            hull = geometry.convex_hull(pts)
            for p in pts:
                self.assertNotEqual(geometry.point_in_polygon(p, hull) if len(hull) >= 3 else 0, -1)
            if len(hull) >= 3:
                self.assertGreater(geometry.polygon_area2(hull), 0)
                interior = sum(1 for x in range(-10, 11) for y in range(-10, 11) if geometry.point_in_polygon((x, y), hull) == 1)
                self.assertEqual(geometry.pick_interior_points(hull), interior)
        self.assertEqual(geometry.convex_hull([(0, 0), (1, 0), (2, 0), (1, 1)], keep_collinear=True),
                         [(0, 0), (1, 0), (2, 0), (1, 1)])

    def test_segments_closest_diameter(self):
        self.assertTrue(geometry.segments_intersect((0, 0), (2, 2), (0, 2), (2, 0)))
        self.assertTrue(geometry.segments_intersect((0, 0), (2, 0), (1, 0), (3, 0)))
        self.assertFalse(geometry.segments_intersect((0, 0), (1, 0), (2, 0), (3, 0)))
        self.assertEqual(geometry.line_intersection((0, 0), (2, 2), (0, 2), (2, 0)), (1.0, 1.0))
        self.assertIsNone(geometry.line_intersection((0, 0), (1, 1), (0, 1), (1, 2)))
        rng = random.Random(5)
        for _ in range(40):
            pts = list({(rng.randint(-50, 50), rng.randint(-50, 50)) for _ in range(rng.randint(2, 40))})
            if len(pts) < 2:
                continue
            pairs = list(itertools.combinations(pts, 2))
            d2 = lambda a, b: (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
            self.assertEqual(geometry.closest_pair(pts)[0], min(d2(a, b) for a, b in pairs))
            self.assertEqual(geometry.diameter2(pts), max(d2(a, b) for a, b in pairs))
        self.assertEqual(geometry.polygon_centroid([(0, 0), (2, 0), (2, 2), (0, 2)]), (1.0, 1.0))


class DPTests(unittest.TestCase):
    def test_lis_lcs_edit(self):
        rng = random.Random(6)
        for _ in range(100):
            a = [rng.randint(1, 8) for _ in range(rng.randint(0, 9))]
            best = max((len(c) for k in range(len(a) + 1) for c in itertools.combinations(a, k)
                        if all(x < y for x, y in zip(c, c[1:]))), default=0)
            s = dp.lis(a)
            self.assertEqual(len(s), best)
            self.assertTrue(all(x < y for x, y in zip(s, s[1:])))
        self.assertEqual(len(dp.lis([2, 2, 2], strict=False)), 3)
        self.assertEqual(len(dp.lcs("AGGTAB", "GXTXAYB")), 4)
        self.assertEqual(dp.edit_distance("kitten", "sitting"), 3)

    def test_knapsacks_coins(self):
        rng = random.Random(7)
        for _ in range(40):
            items = [(rng.randint(1, 8), rng.randint(1, 20)) for _ in range(rng.randint(1, 7))]
            cap = rng.randint(0, 20)
            best = max(sum(v for w, v in c) for k in range(len(items) + 1) for c in itertools.combinations(items, k)
                       if sum(w for w, v in c) <= cap)
            value, chosen = dp.knapsack_01(items, cap)
            self.assertEqual(value, best)
            self.assertEqual(sum(items[i][1] for i in chosen), best)
            self.assertLessEqual(sum(items[i][0] for i in chosen), cap)
        self.assertEqual(dp.coin_change_ways([1, 2, 5], 5), 4)
        self.assertEqual(dp.coin_change_min([2, 5], 3), -1)
        self.assertEqual(dp.coin_change_min([1, 3, 4], 6), 2)
        self.assertEqual(dp.knapsack_unbounded([(2, 3), (3, 5)], 7), 11)

    def test_tsp_matrix_chain(self):
        rng = random.Random(8)
        for _ in range(10):
            n = rng.randint(2, 6)
            d = [[0 if i == j else rng.randint(1, 30) for j in range(n)] for i in range(n)]
            brute = min(sum(d[a][b] for a, b in zip((0,) + p, p + (0,))) for p in itertools.permutations(range(1, n)))
            cost, tour = dp.tsp(d)
            self.assertEqual(cost, brute)
            self.assertEqual(sum(d[a][b] for a, b in zip(tour, tour[1:])), brute)
        self.assertEqual(dp.matrix_chain([10, 30, 5, 60]), (4500, "((A1 A2) A3)"))

    def test_lichao_digit_dp_search(self):
        rng = random.Random(9)
        lc = dp.LiChao(-100, 100)
        lines = []
        for _ in range(60):
            a, b = rng.randint(-20, 20), rng.randint(-500, 500)
            lc.add(a, b)
            lines.append((a, b))
            x = rng.randint(-100, 100)
            self.assertEqual(lc.query(x), min(a * x + b for a, b in lines))
        self.assertEqual(dp.count_digit_sum(100, 10), sum(1 for k in range(101) if sum(map(int, str(k))) == 10))
        self.assertEqual(dp.first_true(0, 100, lambda x: x * x >= 50), 8)
        self.assertAlmostEqual(dp.bisect_real(0, 2, lambda x: x * x >= 2), math.sqrt(2), places=9)
        self.assertAlmostEqual(dp.ternary_max(0, 3, lambda x: -(x - 1.25) ** 2), 1.25, places=6)
        vals = [rng.randint(1, 1000) for _ in range(14)]
        brute = min((sum(c) for k in range(15) for c in itertools.combinations(vals, k)), key=lambda s: abs(s - 2500))
        self.assertEqual(abs(dp.closest_subset_sum(vals, 2500) - 2500), abs(brute - 2500))


class CatalogTests(unittest.TestCase):
    def test_entries_and_benchmark(self):
        self.assertGreater(len(catalog.ENTRIES), 60)
        self.assertTrue(all(catalog.summary(obj) for _, obj, _, _ in catalog.ENTRIES))
        times = catalog.benchmark("z_function", [100, 200])
        self.assertEqual([n for n, _ in times], [100, 200])
        for name in catalog.BENCHMARKS:
            catalog.benchmark(name, [50])
        with self.assertRaises(KeyError):
            catalog.find("teleport")

    def test_exported_source_runs_standalone(self):
        for name in ("kruskal", "SegmentTree", "convolve", "HLD"):
            src = catalog.source(name)
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "x.py")
                with open(p, "w", encoding="utf-8") as fh:
                    fh.write(src + "\nprint('ok')\n")
                r = subprocess.run([sys.executable, p], capture_output=True, text=True, cwd=d)
                self.assertEqual(r.stdout.strip(), "ok", name + r.stderr)

    def test_cli(self):
        with redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(main(["list", "-c", "strings"]), 0)
            self.assertEqual(main(["show", "dijkstra"]), 0)
            self.assertEqual(main(["bench", "lis", "-n", "100"]), 0)
        out = buf.getvalue()
        self.assertIn("suffix_array", out)
        self.assertIn("Non-negative weights", out)
        self.assertIn("n=100", out)
        self.assertEqual(main(["show", "nope"]), 1)


if __name__ == "__main__":
    unittest.main()
