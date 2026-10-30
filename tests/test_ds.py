"""Data structures checked against naive implementations on random operations."""
import math
import random
import unittest

from cp_algorithms.ds import (DSU, Fenwick, LazySegmentTree, RangeFenwick, RollbackDSU, SegmentTree, SortedList,
                              SparseTable, XorTrie, sliding_window_min)


class DSUTests(unittest.TestCase):
    def test_against_naive_components(self):
        rng = random.Random(1)
        n = 40
        d = DSU(n)
        label = list(range(n))
        for _ in range(200):
            a, b = rng.randrange(n), rng.randrange(n)
            merged = d.union(a, b)
            self.assertEqual(merged, label[a] != label[b])
            old = label[b]
            label = [label[a] if x == old else x for x in label]
            x, y = rng.randrange(n), rng.randrange(n)
            self.assertEqual(d.same(x, y), label[x] == label[y])
        self.assertEqual(d.components, len(set(label)))
        self.assertEqual(sorted(map(len, d.groups())), sorted(label.count(c) for c in set(label)))

    def test_rollback(self):
        d = RollbackDSU(5)
        d.union(0, 1)
        d.union(1, 2)
        d.union(3, 3)
        self.assertEqual(d.find(2), d.find(0))
        d.rollback()
        d.rollback()
        self.assertNotEqual(d.find(2), d.find(0))
        d.rollback()
        self.assertNotEqual(d.find(1), d.find(0))


class FenwickTests(unittest.TestCase):
    def test_point_update_range_sum_and_lower_bound(self):
        rng = random.Random(2)
        a = [rng.randint(0, 9) for _ in range(50)]
        f = Fenwick(a)
        for _ in range(300):
            i, v = rng.randrange(50), rng.randint(0, 9)
            f.add(i, v)
            a[i] += v
            l, r = sorted((rng.randrange(51), rng.randrange(51)))
            self.assertEqual(f.range_sum(l, r), sum(a[l:r]))
            t = rng.randint(1, sum(a))
            k = f.lower_bound(t)
            self.assertTrue(sum(a[:k + 1]) >= t and sum(a[:k]) < t)

    def test_range_fenwick(self):
        rng = random.Random(3)
        n = 30
        a = [0] * n
        f = RangeFenwick(n)
        for _ in range(300):
            l, r = sorted((rng.randrange(n + 1), rng.randrange(n + 1)))
            v = rng.randint(-5, 5)
            f.add(l, r, v)
            for i in range(l, r):
                a[i] += v
            ql, qr = sorted((rng.randrange(n + 1), rng.randrange(n + 1)))
            self.assertEqual(f.range_sum(ql, qr), sum(a[ql:qr]))


class SegmentTreeTests(unittest.TestCase):
    def test_monoids(self):
        rng = random.Random(4)
        a = [rng.randint(-100, 100) for _ in range(37)]
        for op, e, naive in ((lambda x, y: x + y, 0, sum), (min, math.inf, min), (max, -math.inf, max), (math.gcd, 0, None)):
            st = SegmentTree(a, op, e)
            b = list(a)
            for _ in range(200):
                i = rng.randrange(len(b))
                b[i] = rng.randint(-100, 100)
                st.set(i, b[i])
                l, r = sorted((rng.randrange(len(b) + 1), rng.randrange(len(b) + 1)))
                expected = e
                for x in b[l:r]:
                    expected = op(expected, x)
                self.assertEqual(st.query(l, r), expected)

    def test_max_right(self):
        a = [3, 1, 4, 1, 5, 9, 2, 6]
        st = SegmentTree(a)
        for l in range(len(a) + 1):
            for limit in (0, 5, 10, 100):
                r = st.max_right(l, lambda s: s <= limit)
                self.assertTrue(sum(a[l:r]) <= limit)
                self.assertTrue(r == len(a) or sum(a[l:r + 1]) > limit)

    def test_lazy(self):
        rng = random.Random(5)
        n = 23
        for mode, naive in (("sum", sum), ("min", min), ("max", max)):
            a = [rng.randint(-50, 50) for _ in range(n)]
            t = LazySegmentTree(a, mode)
            for _ in range(300):
                l, r = sorted((rng.randrange(n), rng.randrange(n)))
                r += 1
                if rng.random() < 0.5:
                    v = rng.randint(-10, 10)
                    t.add(l, r, v)
                    for i in range(l, r):
                        a[i] += v
                else:
                    self.assertEqual(t.query(l, r), naive(a[l:r]), mode)

    def test_sparse_table(self):
        rng = random.Random(6)
        a = [rng.randint(1, 1000) for _ in range(100)]
        for op in (min, max, math.gcd):
            sp = SparseTable(a, op)
            for _ in range(200):
                l = rng.randrange(100)
                r = rng.randint(l + 1, 100)
                exp = a[l]
                for x in a[l + 1:r]:
                    exp = op(exp, x)
                self.assertEqual(sp.query(l, r), exp)
        with self.assertRaises(ValueError):
            SparseTable([1, 2]).query(1, 1)


class OtherTests(unittest.TestCase):
    def test_sorted_list(self):
        rng = random.Random(7)
        SortedList.LOAD = 4                              # force many buckets
        try:
            sl, ref = SortedList([5, 1, 3]), [1, 3, 5]
            for _ in range(500):
                x = rng.randint(0, 30)
                if rng.random() < 0.6:
                    sl.add(x)
                    ref.append(x)
                    ref.sort()
                elif x in ref:
                    sl.remove(x)
                    ref.remove(x)
                else:
                    self.assertFalse(sl.discard(x))
                self.assertEqual(list(sl), ref)
                q = rng.randint(0, 30)
                import bisect
                self.assertEqual(sl.bisect_left(q), bisect.bisect_left(ref, q))
                self.assertEqual(sl.bisect_right(q), bisect.bisect_right(ref, q))
                if ref:
                    k = rng.randrange(len(ref))
                    self.assertEqual(sl[k], ref[k])
                    self.assertEqual(sl[-1], ref[-1])
        finally:
            SortedList.LOAD = 512

    def test_sliding_window_and_trie(self):
        rng = random.Random(8)
        a = [rng.randint(0, 100) for _ in range(60)]
        for k in (1, 3, 60):
            self.assertEqual(sliding_window_min(a, k), [min(a[i:i + k]) for i in range(len(a) - k + 1)])
        t = XorTrie(bits=10)
        vals = []
        for _ in range(100):
            x = rng.randrange(1024)
            t.insert(x)
            vals.append(x)
            q = rng.randrange(1024)
            self.assertEqual(t.max_xor(q), max(q ^ v for v in vals))
        for v in vals[:-1]:
            t.remove(v)
        self.assertEqual(t.max_xor(0), vals[-1])


if __name__ == "__main__":
    unittest.main()
