"""Dynamic programming and searching classics: LIS with reconstruction, LCS, edit distance, knapsacks,
coin change, bitmask TSP, matrix-chain order, Li Chao tree (convex hull trick), digit DP, binary and
ternary search, meet-in-the-middle subset sums."""
import bisect
from functools import lru_cache

INF = float("inf")


def lis(seq, strict=True):
    """Longest increasing subsequence in O(n log n); returns the subsequence itself."""
    tails, tails_idx, prev = [], [], [-1] * len(seq)
    for i, x in enumerate(seq):
        j = (bisect.bisect_left if strict else bisect.bisect_right)(tails, x)
        if j == len(tails):
            tails.append(x)
            tails_idx.append(i)
        else:
            tails[j] = x
            tails_idx[j] = i
        prev[i] = tails_idx[j - 1] if j else -1
    out, k = [], tails_idx[-1] if tails_idx else -1
    while k != -1:
        out.append(seq[k])
        k = prev[k]
    return out[::-1]


def lcs(a, b):
    """Longest common subsequence (one of them), O(len(a) * len(b))."""
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            dp[i][j] = dp[i + 1][j + 1] + 1 if a[i] == b[j] else max(dp[i + 1][j], dp[i][j + 1])
    i = j = 0
    out = []
    while i < n and j < m:
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return out if not isinstance(a, str) else "".join(out)


def edit_distance(a, b, ins=1, delete=1, sub=1):
    """Levenshtein distance with configurable costs, O(nm) time and O(m) memory."""
    prev =[j * ins for j in range(len(b) + 1)]
    for i in range(1, len(a) + 1):
        cur = [i * delete] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + delete, cur[j - 1] + ins, prev[j - 1] + (0 if a[i - 1] == b[j - 1] else sub))
        prev = cur
    return prev[-1]


def knapsack_01(items, capacity):
    """items: (weight, value). Returns (best value, chosen item indices)."""
    n = len(items)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i, (w, v) in enumerate(items, 1):
        row, prev = dp[i], dp[i - 1]
        for c in range(capacity + 1):
            row[c] = prev[c]
            if w <= c and prev[c - w] + v > row[c]:
                row[c] = prev[c - w] + v
    chosen, c = [], capacity
    for i in range(n, 0, -1):
        if dp[i][c] != dp[i - 1][c]:
            chosen.append(i - 1)
            c -= items[i - 1][0]
    return dp[n][capacity], chosen[::-1]


def knapsack_unbounded(items, capacity):
    dp = [0] * (capacity + 1)
    for c in range(1, capacity + 1):
        for w, v in items:
            if w <= c:
                dp[c] = max(dp[c], dp[c - w] + v)
    return dp[capacity]


def coin_change_ways(coins, amount, mod=None):
    """Number of multisets of coins summing to amount (order does not matter), O(k * amount)."""
    ways =[1] + [0] * amount
    for c in coins:
        for a in range(c, amount + 1):
            ways[a] += ways[a - c]
            if mod:
                ways[a] %= mod
    return ways[amount]


def coin_change_min(coins, amount):
    dp = [0] + [INF] * amount
    for a in range(1, amount + 1):
        for c in coins:
            if c <= a and dp[a - c] + 1 < dp[a]:
                dp[a] = dp[a - c] + 1
    return dp[amount] if dp[amount] != INF else -1


def tsp(dist):
    """Held-Karp: shortest Hamiltonian cycle from vertex 0, O(2^n n^2). Returns (cost, tour)."""
    n = len(dist)
    if n == 1:
        return 0, [0]
    full = 1 << n
    dp = [[INF] * n for _ in range(full)]
    par = [[-1] * n for _ in range(full)]
    dp[1][0] = 0
    for mask in range(1, full, 2):
        for v in range(n):
            cur = dp[mask][v]
            if cur == INF or not (mask >> v) & 1:
                continue
            for w in range(n):
                if (mask >> w) & 1:
                    continue
                nm = mask | (1 << w)
                if cur + dist[v][w] < dp[nm][w]:
                    dp[nm][w] = cur + dist[v][w]
                    par[nm][w] = v
    best, last = min((dp[full - 1][v] + dist[v][0], v) for v in range(1, n))
    tour, mask = [], full - 1
    while last != -1:
        tour.append(last)
        last, mask = par[mask][last], mask ^ (1 << last)
    return best, tour[::-1] + [0]


def matrix_chain(dims):
    """Minimum scalar multiplications for matrices with dimensions dims[i] x dims[i+1], plus parenthesisation."""
    n = len(dims) - 1
    cost = [[0] * n for _ in range(n)]
    split = [[0] * n for _ in range(n)]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            cost[i][j] = INF
            for k in range(i, j):
                c = cost[i][k] + cost[k + 1][j] + dims[i] * dims[k + 1] * dims[j + 1]
                if c < cost[i][j]:
                    cost[i][j], split[i][j] = c, k

    def paren(i, j):
        return "A%d" % (i + 1) if i == j else "(%s %s)" % (paren(i, split[i][j]), paren(split[i][j] + 1, j))
    return cost[0][n - 1], paren(0, n - 1)


class LiChao:
    """Minimum of lines y = a*x + b at integer points of [lo, hi]; O(log range) insert and query."""

    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi
        self.tree = {}

    def add(self, a, b):
        node, lo, hi = 1, self.lo, self.hi
        line = (a, b)
        while True:
            cur = self.tree.get(node)
            if cur is None:
                self.tree[node] = line
                return
            mid = (lo + hi) // 2
            f = lambda ln, x: ln[0] * x + ln[1]
            left_better = f(line, lo) < f(cur, lo)
            mid_better = f(line, mid) < f(cur, mid)
            if mid_better:
                self.tree[node], line = line, cur
            if lo == hi:
                return
            if left_better != mid_better:
                node, hi = 2 * node, mid
            else:
                node, lo = 2 * node + 1, mid + 1

    def query(self, x):
        node, lo, hi = 1, self.lo, self.hi
        best = INF
        while node in self.tree:
            a, b = self.tree[node]
            best = min(best, a * x + b)
            if lo == hi:
                break
            mid = (lo + hi) // 2
            if x <= mid:
                node, hi = 2 * node, mid
            else:
                node, lo = 2 * node + 1, mid + 1
        return best


def count_digit_sum(n, target):
    """How many integers in [0, n] have digit sum equal to target (digit DP template)."""
    digits = list(map(int, str(n)))

    @lru_cache(maxsize=None)
    def go(pos, rem, tight):
        if rem < 0:
            return 0
        if pos == len(digits):
            return int(rem == 0)
        top = digits[pos] if tight else 9
        return sum(go(pos + 1, rem - d, tight and d == top) for d in range(top + 1))
    return go(0, target, True)


def first_true(lo, hi, pred):
    """Smallest x in [lo, hi] with pred(x) true for a monotone predicate; hi + 1 if none."""
    while lo <= hi:
        mid = (lo + hi) // 2
        if pred(mid):
            hi = mid - 1
        else:
            lo = mid + 1
    return lo


def bisect_real(lo, hi, pred, iterations=100):
    """Boundary of a monotone predicate on reals (pred false below, true above)."""
    for _ in range(iterations):
        mid = (lo + hi) / 2
        if pred(mid):
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def ternary_max(lo, hi, f, iterations=200):
    """Argmax of a unimodal function on [lo, hi]."""
    for _ in range(iterations):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if f(m1) < f(m2):
            lo = m1
        else:
            hi = m2
    return (lo + hi) / 2


def subset_sums(values):
    sums = [0]
    for v in values:
        sums += [s + v for s in sums]
    return sums


def closest_subset_sum(values, target):
    """Meet in the middle: subset sum closest to target for up to ~40 values, O(2^(n/2) n)."""
    half = len(values) // 2
    left, right = subset_sums(values[:half]), sorted(subset_sums(values[half:]))
    best = None
    for s in left:
        j = bisect.bisect_left(right, target - s)
        for k in (j - 1, j):
            if 0 <= k < len(right):
                cand = s + right[k]
                if best is None or abs(cand - target) < abs(best - target):
                    best = cand
    return best
