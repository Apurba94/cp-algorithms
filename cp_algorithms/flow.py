"""Network flow and matching: Dinic max flow with min cut, min-cost max-flow (successive shortest paths
with potentials), Hopcroft-Karp bipartite matching, Hungarian assignment."""
import heapq
from collections import deque

INF = float("inf")


class MaxFlow:
    """Dinic's algorithm, O(V^2 E) in general, O(E sqrt V) on unit-capacity bipartite graphs."""

    def __init__(self, n):
        self.n = n
        self.graph = [[] for _ in range(n)]       # edges: [to, cap, rev_index]

    def add_edge(self, u, v, cap, rev_cap=0):
        self.graph[u].append([v, cap, len(self.graph[v])])
        self.graph[v].append([u, rev_cap, len(self.graph[u]) - 1])
        return (u, len(self.graph[u]) - 1)

    def _bfs(self, s, t):
        self.level = [-1] * self.n
        self.level[s] = 0
        q = deque([s])
        while q:
            v = q.popleft()
            for to, cap, _ in self.graph[v]:
                if cap > 0 and self.level[to] < 0:
                    self.level[to] = self.level[v] + 1
                    q.append(to)
        return self.level[t] >= 0

    def _dfs(self, s, t, limit):
        """Iterative blocking-flow DFS (current-arc optimisation)."""
        it = self.it
        total = 0
        while True:
            stack, path = [s], []
            found = False
            while stack:
                v = stack[-1]
                if v == t:
                    found = True
                    break
                advanced = False
                while it[v] < len(self.graph[v]):
                    e = self.graph[v][it[v]]
                    if e[1] > 0 and self.level[e[0]] == self.level[v] + 1:
                        path.append((v, it[v]))
                        stack.append(e[0])
                        advanced = True
                        break
                    it[v] += 1
                if not advanced:
                    stack.pop()
                    if path:
                        pv, pi = path.pop()
                        it[pv] += 1
                    else:
                        break
            if not found:
                return total
            f = min([limit - total] + [self.graph[v][i][1] for v, i in path])
            for v, i in path:
                e = self.graph[v][i]
                e[1] -= f
                self.graph[e[0]][e[2]][1] += f
            total += f
            if total == limit:
                return total

    def max_flow(self, s, t, limit=INF):
        flow = 0
        while flow < limit and self._bfs(s, t):
            self.it = [0] * self.n
            f = self._dfs(s, t, limit - flow)
            if not f:
                break
            flow += f
        return flow

    def min_cut(self, s):
        """Vertices on the source side of a minimum cut (call after max_flow)."""
        seen = [False] * self.n
        seen[s] = True
        q = deque([s])
        while q:
            v = q.popleft()
            for to, cap, _ in self.graph[v]:
                if cap > 0 and not seen[to]:
                    seen[to] = True
                    q.append(to)
        return [v for v in range(self.n) if seen[v]]

    def flow_on(self, edge_ref):
        u, i = edge_ref
        to, cap, rev = self.graph[u][i]
        return self.graph[to][rev][1]


class MinCostFlow:
    """Successive shortest paths with Johnson potentials (Bellman-Ford first, so negative costs are allowed
    as long as there is no negative cycle)."""

    def __init__(self, n):
        self.n = n
        self.graph = [[] for _ in range(n)]     # [to, cap, cost, rev]

    def add_edge(self, u, v, cap, cost):
        self.graph[u].append([v, cap, cost, len(self.graph[v])])
        self.graph[v].append([u, 0, -cost, len(self.graph[u]) - 1])

    def flow(self, s, t, max_flow=INF):
        n = self.n
        pot = [0] * n
        dist = [INF] * n                      # Bellman-Ford for initial potentials
        dist[s] = 0
        for _ in range(n):
            changed = False
            for v in range(n):
                if dist[v] == INF:
                    continue
                for to, cap, cost, _ in self.graph[v]:
                    if cap > 0 and dist[v] + cost < dist[to]:
                        dist[to] = dist[v] + cost
                        changed = True
            if not changed:
                break
        pot = [d if d != INF else 0 for d in dist]
        flow = cost_total = 0
        while flow < max_flow:
            dist = [INF] * n
            prev = [None] * n
            dist[s] = 0
            pq = [(0, s)]
            while pq:
                d, v = heapq.heappop(pq)
                if d > dist[v]:
                    continue
                for i, (to, cap, cost, _) in enumerate(self.graph[v]):
                    nd = d + cost + pot[v] - pot[to]
                    if cap > 0 and nd < dist[to]:
                        dist[to] = nd
                        prev[to] = (v, i)
                        heapq.heappush(pq, (nd, to))
            if dist[t] == INF:
                break
            for v in range(n):
                if dist[v] < INF:
                    pot[v] += dist[v]
            f = max_flow - flow
            v = t
            while v != s:
                u, i = prev[v]
                f = min(f, self.graph[u][i][1])
                v = u
            v = t
            while v != s:
                u, i = prev[v]
                e = self.graph[u][i]
                e[1] -= f
                self.graph[v][e[3]][1] += f
                cost_total += f * e[2]
                v = u
            flow += f
        return flow, cost_total


def hopcroft_karp(n_left, n_right, adj):
    """Maximum bipartite matching. adj[u] lists right vertices of left vertex u.
    Returns (size, match_left) where match_left[u] is the matched right vertex or -1."""
    match_l = [-1] * n_left
    match_r = [-1] * n_right
    dist = [0] * n_left

    def bfs():
        q = deque()
        found = False
        for u in range(n_left):
            if match_l[u] == -1:
                dist[u] = 0
                q.append(u)
            else:
                dist[u] = -1
        while q:
            u = q.popleft()
            for v in adj[u]:
                w = match_r[v]
                if w == -1:
                    found = True
                elif dist[w] == -1:
                    dist[w] = dist[u] + 1
                    q.append(w)
        return found

    def dfs(root):
        stack = [(root, iter(adj[root]))]
        path = []
        while stack:
            u, it = stack[-1]
            advanced = False
            for v in it:
                w = match_r[v]
                if w == -1:
                    path.append((u, v))
                    for a, b in path:                 # augment along the path
                        match_l[a] = b
                        match_r[b] = a
                    return True
                if dist[w] == dist[u] + 1:
                    path.append((u, v))
                    stack.append((w, iter(adj[w])))
                    advanced = True
                    break
            if not advanced:
                dist[u] = -1
                stack.pop()
                if path:
                    path.pop()
        return False

    size = 0
    while bfs():
        for u in range(n_left):
            if match_l[u] == -1 and dfs(u):
                size += 1
    return size, match_l


def hungarian(cost):
    """Minimum-cost perfect assignment for an n x m matrix (n <= m), O(n^2 m).
    Returns (total cost, assignment) with assignment[i] = column of row i."""
    n, m = len(cost), len(cost[0])
    if n > m:
        raise ValueError("need rows <= columns")
    u, v = [0] * (n + 1), [0] * (m + 1)
    p, way = [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    assign = [-1] * n
    for j in range(1, m + 1):
        if p[j]:
            assign[p[j] - 1] = j - 1
    return sum(cost[i][assign[i]] for i in range(n)), assign
