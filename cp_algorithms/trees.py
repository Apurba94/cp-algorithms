"""Tree algorithms (vertices 0..n-1, adjacency lists, iterative): rooting, LCA with binary lifting,
distances, k-th ancestor, diameter, centroids, Euler tour, and heavy-light decomposition with path sums."""
from collections import deque

from .ds import Fenwick


def root_tree(adj, root=0):
    """BFS order, parent and depth arrays."""
    n = len(adj)
    parent = [-1] * n
    depth = [0] * n
    order = [root]
    seen = [False] * n
    seen[root] = True
    for v in order:
        for w in adj[v]:
            if not seen[w]:
                seen[w] = True
                parent[w] = v
                depth[w] = depth[v] + 1
                order.append(w)
    return order, parent, depth


def subtree_sizes(adj, root=0):
    order, parent, _ = root_tree(adj, root)
    size = [1] * len(adj)
    for v in reversed(order):
        if parent[v] >= 0:
            size[parent[v]] += size[v]
    return size


class LCA:
    """Binary lifting: O(n log n) build, O(log n) queries for lca, distance, k-th ancestor."""

    def __init__(self, adj, root=0, weights=None):
        n = len(adj)
        order, parent, depth = root_tree(adj, root)
        self.depth = depth
        self.LOG = max(1, (n - 1).bit_length())
        up = [parent[:]]
        up[0] = [p if p >= 0 else root for p in parent]
        for _ in range(1, self.LOG):
            prev = up[-1]
            up.append([prev[prev[v]] for v in range(n)])
        self.up = up
        self.dist_root = [0] * n
        if weights:                                   # weights: dict {(u, v): w} for weighted distances
            for v in order[1:]:
                p = parent[v]
                self.dist_root[v] = self.dist_root[p] + weights.get((p, v), weights.get((v, p), 1))
        else:
            self.dist_root = depth[:]

    def kth_ancestor(self, v, k):
        if k > self.depth[v]:
            return -1
        j = 0
        while k:
            if k & 1:
                v = self.up[j][v]
            k >>= 1
            j += 1
        return v

    def lca(self, a, b):
        if self.depth[a] < self.depth[b]:
            a, b = b, a
        a = self.kth_ancestor(a, self.depth[a] - self.depth[b])
        if a == b:
            return a
        for j in range(self.LOG - 1, -1, -1):
            if self.up[j][a] != self.up[j][b]:
                a, b = self.up[j][a], self.up[j][b]
        return self.up[0][a]

    def distance(self, a, b):
        return self.dist_root[a] + self.dist_root[b] - 2 * self.dist_root[self.lca(a, b)]


def diameter(adj):
    """(length, endpoint a, endpoint b) of an unweighted tree via two BFS passes."""
    def far(s):
        dist = [-1] * len(adj)
        dist[s] = 0
        q = deque([s])
        while q:
            v = q.popleft()
            for w in adj[v]:
                if dist[w] < 0:
                    dist[w] = dist[v] + 1
                    q.append(w)
        best = max(range(len(adj)), key=lambda v: dist[v])
        return best, dist[best]
    a, _ = far(0)
    b, d = far(a)
    return d, a, b


def centroids(adj):
    """The one or two centroids of a tree (vertices whose removal leaves components of size <= n/2)."""
    n = len(adj)
    order, parent, _ = root_tree(adj, 0)
    size = [1] * n
    for v in reversed(order):
        if parent[v] >= 0:
            size[parent[v]] += size[v]
    out = []
    for v in range(n):
        biggest = n - size[v]
        for w in adj[v]:
            if w != parent[v]:
                biggest = max(biggest, size[w])
        if biggest <= n // 2:
            out.append(v)
    return out


def euler_tour(adj, root=0):
    """tin/tout such that u is an ancestor of v iff tin[u] <= tin[v] < tout[u]; subtree of v is [tin, tout)."""
    n = len(adj)
    tin, tout = [0] * n, [0] * n
    timer = 0
    stack = [(root, -1, False)]
    while stack:
        v, p, done = stack.pop()
        if done:
            tout[v] = timer
            continue
        tin[v] = timer
        timer += 1
        stack.append((v, p, True))
        for w in reversed(adj[v]):
            if w != p:
                stack.append((w, v, False))
    return tin, tout


class HLD:
    """Heavy-light decomposition with a Fenwick tree for vertex values: point add, path sum, subtree sum."""

    def __init__(self, adj, values=None, root=0):
        n = len(adj)
        order, parent, depth = root_tree(adj, root)
        size = [1] * n
        for v in reversed(order):
            if parent[v] >= 0:
                size[parent[v]] += size[v]
        heavy = [-1] * n
        for v in order:
            best = 0
            for w in adj[v]:
                if w != parent[v] and size[w] > best:
                    best, heavy[v] = size[w], w
        head, pos = [0] * n, [0] * n
        cur = 0
        stack = [root]
        while stack:                       # walk heavy chains; push light children
            h = stack.pop()
            v = h
            while v != -1:
                head[v] = h
                pos[v] = cur
                cur += 1
                for w in adj[v]:
                    if w != parent[v] and w != heavy[v]:
                        stack.append(w)
                v = heavy[v]
        self.parent, self.depth, self.heavy, self.head, self.pos, self.size = parent, depth, heavy, head, pos, size
        self.bit = Fenwick(n)
        if values:
            for v, x in enumerate(values):
                self.bit.add(pos[v], x)

    def add(self, v, delta):
        self.bit.add(self.pos[v], delta)

    def path_sum(self, a, b):
        total = 0
        while self.head[a] != self.head[b]:
            if self.depth[self.head[a]] < self.depth[self.head[b]]:
                a, b = b, a
            h = self.head[a]
            total += self.bit.range_sum(self.pos[h], self.pos[a] + 1)
            a = self.parent[h]
        lo, hi = sorted((self.pos[a], self.pos[b]))
        return total + self.bit.range_sum(lo, hi + 1)

    def subtree_sum(self, v):
        return self.bit.range_sum(self.pos[v], self.pos[v] + self.size[v])

    def lca(self, a, b):
        while self.head[a] != self.head[b]:
            if self.depth[self.head[a]] < self.depth[self.head[b]]:
                a, b = b, a
            a = self.parent[self.head[a]]
        return a if self.depth[a] < self.depth[b] else b
