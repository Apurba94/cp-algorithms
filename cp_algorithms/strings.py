"""String algorithms: prefix function (KMP), Z-function, Manacher, suffix array + LCP (Kasai),
Aho-Corasick, double rolling hash, minimal rotation (Booth), distinct substrings."""
from collections import deque


def prefix_function(s):
    """pi[i] = length of the longest proper prefix of s[:i+1] that is also its suffix (KMP), O(n)."""
    pi = [0] * len(s)
    for i in range(1, len(s)):
        k = pi[i - 1]
        while k and s[i] != s[k]:
            k = pi[k - 1]
        if s[i] == s[k]:
            k += 1
        pi[i] = k
    return pi


def kmp_search(text, pattern):
    """All start indices of pattern in text, O(n + m)."""
    if not pattern:
        return list(range(len(text) + 1))
    pi = prefix_function(pattern)
    out, k = [], 0
    for i, ch in enumerate(text):
        while k and ch != pattern[k]:
            k = pi[k - 1]
        if ch == pattern[k]:
            k += 1
        if k == len(pattern):
            out.append(i - k + 1)
            k = pi[k - 1]
    return out


def z_function(s):
    """z[i] = length of the longest common prefix of s and s[i:] (z[0] = n), O(n)."""
    n = len(s)
    z = [0] * n
    if n:
        z[0] = n
    l = r = 0
    for i in range(1, n):
        if i < r:
            z[i] = min(r - i, z[i - l])
        while i + z[i] < n and s[z[i]] == s[i + z[i]]:
            z[i] += 1
        if i + z[i] > r:
            l, r = i, i + z[i]
    return z


def manacher(s):
    """d1[i]: number of odd palindromes centred at i; d2[i]: even palindromes centred between i-1 and i."""
    n = len(s)
    d1, d2 = [0] * n, [0] * n
    l, r = 0, -1
    for i in range(n):
        k = 1 if i > r else min(d1[l + r - i], r - i + 1)
        while 0 <= i - k and i + k < n and s[i - k] == s[i + k]:
            k += 1
        d1[i] = k
        if i + k - 1 > r:
            l, r = i - k + 1, i + k - 1
    l, r = 0, -1
    for i in range(n):
        k = 0 if i > r else min(d2[l + r - i + 1], r - i + 1)
        while 0 <= i - k - 1 and i + k < n and s[i - k - 1] == s[i + k]:
            k += 1
        d2[i] = k
        if i + k - 1 > r:
            l, r = i - k, i + k - 1
    return d1, d2


def longest_palindrome(s):
    if not s:
        return ""
    d1, d2 = manacher(s)
    best, start = 0, 0
    for i in range(len(s)):
        if 2 * d1[i] - 1 > best:
            best, start = 2 * d1[i] - 1, i - d1[i] + 1
        if 2 * d2[i] > best:
            best, start = 2 * d2[i], i - d2[i]
    return s[start:start + best]


def suffix_array(s):
    """Prefix doubling with radix-free sorting by tuple keys: O(n log^2 n) but fast in Python."""
    n = len(s)
    if n == 0:
        return []
    rank = [ord(c) for c in s]
    sa = list(range(n))
    k = 1
    while True:
        key = [(rank[i], rank[i + k] if i + k < n else -1) for i in range(n)]
        sa.sort(key=key.__getitem__)
        new = [0] * n
        for j in range(1, n):
            new[sa[j]] = new[sa[j - 1]] + (key[sa[j]] != key[sa[j - 1]])
        rank = new
        if rank[sa[-1]] == n - 1:
            return sa
        k *= 2


def lcp_array(s, sa):
    """Kasai: lcp[i] = longest common prefix of suffixes sa[i] and sa[i+1]."""
    n = len(s)
    rank = [0] * n
    for i, p in enumerate(sa):
        rank[p] = i
    lcp = [0] * max(0, n - 1)
    h = 0
    for i in range(n):
        if rank[i] + 1 < n:
            j = sa[rank[i] + 1]
            while i + h < n and j + h < n and s[i + h] == s[j + h]:
                h += 1
            lcp[rank[i]] = h
            if h:
                h -= 1
        else:
            h = 0
    return lcp


def distinct_substrings(s):
    n = len(s)
    sa = suffix_array(s)
    return n * (n + 1) // 2 - sum(lcp_array(s, sa))


class AhoCorasick:
    """Multi-pattern matching: build once, then find all (end position, pattern id) occurrences."""

    def __init__(self, patterns):
        self.goto = [{}]
        self.fail = [0]
        self.out = [[]]
        self.patterns = list(patterns)
        for pid, p in enumerate(self.patterns):
            node = 0
            for ch in p:
                if ch not in self.goto[node]:
                    self.goto[node][ch] = len(self.goto)
                    self.goto.append({})
                    self.fail.append(0)
                    self.out.append([])
                node = self.goto[node][ch]
            self.out[node].append(pid)
        q = deque(self.goto[0].values())
        while q:
            v = q.popleft()
            for ch, w in self.goto[v].items():
                f = self.fail[v]
                while f and ch not in self.goto[f]:
                    f = self.fail[f]
                self.fail[w] = self.goto[f].get(ch, 0) if self.goto[f].get(ch, 0) != w else 0
                self.out[w] = self.out[w] + self.out[self.fail[w]]
                q.append(w)

    def find_all(self, text):
        node, res = 0, []
        for i, ch in enumerate(text):
            while node and ch not in self.goto[node]:
                node = self.fail[node]
            node = self.goto[node].get(ch, 0)
            for pid in self.out[node]:
                res.append((i - len(self.patterns[pid]) + 1, pid))
        return res

    def count(self, text):
        c = [0] * len(self.patterns)
        for _, pid in self.find_all(text):
            c[pid] += 1
        return c


class RollingHash:
    """Double polynomial hash (two large primes) with O(1) substring hashes."""

    MODS = (1_000_000_007, 998_244_353)

    def __init__(self, s, base=911382323):
        self.n = len(s)
        self.h, self.p = [], []
        for mod in self.MODS:
            h, p = [0] * (self.n + 1), [1] * (self.n + 1)
            for i, ch in enumerate(s):
                h[i + 1] = (h[i] * base + ord(ch)) % mod
                p[i + 1] = p[i] * base % mod
            self.h.append(h)
            self.p.append(p)

    def get(self, l, r):
        """Hash of s[l:r] as a tuple."""
        return tuple((h[r] - h[l] * p[r - l]) % mod for h, p, mod in zip(self.h, self.p, self.MODS))


def minimal_rotation(s):
    """Index where the lexicographically smallest rotation starts (Booth's algorithm, O(n))."""
    ss = s + s
    n = len(s)
    f = [-1] * (2 * n)
    k = 0
    for j in range(1, 2 * n):
        i = f[j - k - 1]
        while i != -1 and ss[j] != ss[k + i + 1]:
            if ss[j] < ss[k + i + 1]:
                k = j - i - 1
            i = f[i]
        if i == -1 and ss[j] != ss[k + i + 1]:
            if ss[j] < ss[k + i + 1]:
                k = j
            f[j - k] = -1
        else:
            f[j - k] = i + 1
    return k


def period(s):
    """Smallest period p such that s[i] == s[i + p] for all valid i."""
    return len(s) - prefix_function(s)[-1] if s else 0
