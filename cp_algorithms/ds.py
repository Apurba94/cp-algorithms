"""Data structures: DSU, Fenwick trees, segment trees (generic and lazy), sparse table, sorted list,
monotonic deque and a binary trie for XOR queries.

Complexities (n = size): DSU ~alpha(n); Fenwick O(log n); segment trees O(log n); sparse table O(1)
query after O(n log n) build; SortedList O(sqrt n) insert/delete, O(log n) search.
"""
import bisect
from collections import deque


class DSU:
    """Disjoint set union with union by size and path compression."""

    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n
        self.components = n

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:                      # path compression (iterative)
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]
        self.components -= 1
        return True

    def same(self, a, b):
        return self.find(a) == self.find(b)

    def groups(self):
        out = {}
        for v in range(len(self.parent)):
            out.setdefault(self.find(v), []).append(v)
        return list(out.values())


class RollbackDSU:
    """DSU without path compression that can undo unions (offline dynamic connectivity, divide & conquer)."""

    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n
        self.history = []

    def find(self, x):
        while self.parent[x] != x:
            x = self.parent[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            self.history.append(None)
            return False
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]
        self.history.append((a, b))
        return True

    def rollback(self):
        last = self.history.pop()
        if last:
            a, b = last
            self.parent[b] = b
            self.size[a] -= self.size[b]


class Fenwick:
    """Point update, prefix sum, range sum, and k-th smallest (lower_bound on prefix sums)."""

    def __init__(self, n_or_values):
        if isinstance(n_or_values, int):
            self.n, self.t = n_or_values, [0] * (n_or_values + 1)
        else:
            vals = list(n_or_values)
            self.n, self.t = len(vals), [0] + vals
            for i in range(1, self.n + 1):               # O(n) build
                j = i + (i & -i)
                if j <= self.n:
                    self.t[j] += self.t[i]

    def add(self, i, delta):
        i += 1
        while i <= self.n:
            self.t[i] += delta
            i += i & -i

    def prefix(self, i):
        """Sum of the first i elements (indices 0..i-1)."""
        s = 0
        while i > 0:
            s += self.t[i]
            i -= i & -i
        return s

    def range_sum(self, l, r):
        """Sum over [l, r)."""
        return self.prefix(r) - self.prefix(l)

    def lower_bound(self, target):
        """Smallest index i such that prefix(i + 1) >= target (non-negative values)."""
        pos, step = 0, 1 << self.n.bit_length()
        while step:
            nxt = pos + step
            if nxt <= self.n and self.t[nxt] < target:
                pos = nxt
                target -= self.t[nxt]
            step >>= 1
        return pos


class RangeFenwick:
    """Range add and range sum with two Fenwick trees."""

    def __init__(self, n):
        self.n = n
        self.b1, self.b2 = Fenwick(n + 1), Fenwick(n + 1)

    def add(self, l, r, delta):
        """Add delta to every element of [l, r)."""
        self.b1.add(l, delta)
        self.b1.add(r, -delta)
        self.b2.add(l, delta * l)
        self.b2.add(r, -delta * r)

    def prefix(self, i):
        return self.b1.prefix(i) * i - self.b2.prefix(i)

    def range_sum(self, l, r):
        return self.prefix(r) - self.prefix(l)


class SegmentTree:
    """Iterative segment tree over any monoid (op, identity). Point set, range query [l, r), max_right."""

    def __init__(self, values, op=lambda a, b: a + b, identity=0):
        values = list(values)
        self.n = len(values)
        self.size = 1
        while self.size < self.n:
            self.size *= 2
        self.op, self.e = op, identity
        self.t = [identity] * (2 * self.size)
        self.t[self.size:self.size + self.n] = values
        for i in range(self.size - 1, 0, -1):
            self.t[i] = op(self.t[2 * i], self.t[2 * i + 1])

    def set(self, i, value):
        i += self.size
        self.t[i] = value
        i //= 2
        while i:
            self.t[i] = self.op(self.t[2 * i], self.t[2 * i + 1])
            i //= 2

    def get(self, i):
        return self.t[i + self.size]

    def query(self, l, r):
        left, right = self.e, self.e
        l += self.size
        r += self.size
        while l < r:
            if l & 1:
                left = self.op(left, self.t[l])
                l += 1
            if r & 1:
                r -= 1
                right = self.op(self.t[r], right)
            l //= 2
            r //= 2
        return self.op(left, right)

    def max_right(self, l, pred):
        """Largest r such that pred(query(l, r)) is true (pred(identity) must be true, pred monotone)."""
        if l == self.n:
            return self.n
        l += self.size
        acc = self.e
        while True:
            while l % 2 == 0:
                l //= 2
            if not pred(self.op(acc, self.t[l])):
                while l < self.size:
                    l *= 2
                    if pred(self.op(acc, self.t[l])):
                        acc = self.op(acc, self.t[l])
                        l += 1
                return l - self.size
            acc = self.op(acc, self.t[l])
            l += 1
            if l & -l == l:
                return self.n


class LazySegmentTree:
    """Range add + range sum / min / max (recursive, lazy propagation). Indices [l, r)."""

    def __init__(self, values, mode="sum"):
        values = list(values)
        self.n = len(values)
        self.mode = mode
        size = 1
        while size < max(1, self.n):
            size *= 2
        self.size = size
        if mode == "sum":
            self.op, self.e = (lambda a, b: a + b), 0
        elif mode == "min":
            self.op, self.e = min, float("inf")
        elif mode == "max":
            self.op, self.e = max, float("-inf")
        else:
            raise ValueError("mode must be sum, min or max")
        self.t = [self.e] * (2 * size)
        self.lz = [0] * (2 * size)
        self.len = [0] * (2 * size)
        for i in range(self.n):
            self.t[size + i] = values[i]
            self.len[size + i] = 1
        for i in range(size - 1, 0, -1):
            self.t[i] = self.op(self.t[2 * i], self.t[2 * i + 1])
            self.len[i] = self.len[2 * i] + self.len[2 * i + 1]

    def _apply(self, node, delta):
        if self.len[node] == 0:
            return
        self.t[node] += delta * self.len[node] if self.mode == "sum" else delta
        self.lz[node] += delta

    def _push(self, node):
        if self.lz[node]:
            self._apply(2 * node, self.lz[node])
            self._apply(2 * node + 1, self.lz[node])
            self.lz[node] = 0

    def add(self, l, r, delta, node=1, nl=0, nr=None):
        nr = self.size if nr is None else nr
        if r <= nl or nr <= l:
            return
        if l <= nl and nr <= r:
            self._apply(node, delta)
            return
        self._push(node)
        mid = (nl + nr) // 2
        self.add(l, r, delta, 2 * node, nl, mid)
        self.add(l, r, delta, 2 * node + 1, mid, nr)
        self.t[node] = self.op(self.t[2 * node], self.t[2 * node + 1])

    def query(self, l, r, node=1, nl=0, nr=None):
        nr = self.size if nr is None else nr
        if r <= nl or nr <= l:
            return self.e
        if l <= nl and nr <= r:
            return self.t[node]
        self._push(node)
        mid = (nl + nr) // 2
        return self.op(self.query(l, r, 2 * node, nl, mid), self.query(l, r, 2 * node + 1, mid, nr))


class SparseTable:
    """O(1) range queries for idempotent operations (min, max, gcd) on a static array. Indices [l, r)."""

    def __init__(self, values, op=min):
        self.op = op
        self.table = [list(values)]
        j = 1
        while (1 << j) <= len(values):
            prev = self.table[-1]
            half = 1 << (j - 1)
            self.table.append([op(prev[i], prev[i + half]) for i in range(len(values) - (1 << j) + 1)])
            j += 1

    def query(self, l, r):
        if l >= r:
            raise ValueError("empty range")
        k = (r - l).bit_length() - 1
        return self.op(self.table[k][l], self.table[k][r - (1 << k)])


class SortedList:
    """Sorted multiset with bucket decomposition: add, remove, index access, bisect, count."""

    LOAD = 512

    def __init__(self, iterable=()):
        vals = sorted(iterable)
        self.buckets = [vals[i:i + self.LOAD] for i in range(0, len(vals), self.LOAD)] or [[]]
        self.n = len(vals)

    def __len__(self):
        return self.n

    def _locate(self, x):
        for i, b in enumerate(self.buckets):
            if b and x <= b[-1]:
                return i
        return len(self.buckets) - 1

    def add(self, x):
        i = self._locate(x)
        b = self.buckets[i]
        bisect.insort(b, x)
        self.n += 1
        if len(b) > 2 * self.LOAD:
            self.buckets[i:i + 1] = [b[:self.LOAD], b[self.LOAD:]]

    def remove(self, x):
        i = self._locate(x)
        b = self.buckets[i]
        j = bisect.bisect_left(b, x)
        if j == len(b) or b[j] != x:
            raise ValueError("%r not in list" % (x,))
        b.pop(j)
        self.n -= 1
        if not b and len(self.buckets) > 1:
            self.buckets.pop(i)

    def discard(self, x):
        try:
            self.remove(x)
            return True
        except ValueError:
            return False

    def __getitem__(self, k):
        if k < 0:
            k += self.n
        if not 0 <= k < self.n:
            raise IndexError("index out of range")
        for b in self.buckets:
            if k < len(b):
                return b[k]
            k -= len(b)

    def bisect_left(self, x):
        k = 0
        for b in self.buckets:
            if b and b[-1] >= x:
                return k + bisect.bisect_left(b, x)
            k += len(b)
        return k

    def bisect_right(self, x):
        k = 0
        for b in self.buckets:
            if b and b[-1] > x:
                return k + bisect.bisect_right(b, x)
            k += len(b)
        return k

    def count(self, x):
        return self.bisect_right(x) - self.bisect_left(x)

    def __iter__(self):
        for b in self.buckets:
            yield from b

    def __contains__(self, x):
        return self.count(x) > 0


def sliding_window_min(values, k):
    """Minimum of every window of length k in O(n) with a monotonic deque."""
    dq, out = deque(), []
    for i, v in enumerate(values):
        while dq and values[dq[-1]] >= v:
            dq.pop()
        dq.append(i)
        if dq[0] <= i - k:
            dq.popleft()
        if i >= k - 1:
            out.append(values[dq[0]])
    return out


class XorTrie:
    """Binary trie over fixed-width integers: insert/remove and maximum XOR with a query value."""

    def __init__(self, bits=30):
        self.bits = bits
        self.child = [[0, 0]]
        self.cnt = [0]

    def insert(self, x, delta=1):
        node = 0
        self.cnt[0] += delta
        for b in range(self.bits - 1, -1, -1):
            bit = (x >> b) & 1
            if not self.child[node][bit]:
                self.child[node][bit] = len(self.child)
                self.child.append([0, 0])
                self.cnt.append(0)
            node = self.child[node][bit]
            self.cnt[node] += delta

    def remove(self, x):
        self.insert(x, -1)

    def max_xor(self, x):
        if self.cnt[0] <= 0:
            raise ValueError("trie is empty")
        node, res = 0, 0
        for b in range(self.bits - 1, -1, -1):
            want = 1 - ((x >> b) & 1)
            nxt = self.child[node][want]
            if nxt and self.cnt[nxt] > 0:
                res |= 1 << b
                node = nxt
            else:
                node = self.child[node][1 - want]
        return res
