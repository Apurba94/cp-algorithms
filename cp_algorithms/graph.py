"""Graph algorithms on adjacency lists (vertices 0..n-1). All traversals are iterative (no recursion limit).

adj for unweighted graphs: list of lists of neighbours; weighted: list of lists of (neighbour, weight).
"""
import heapq
from collections import deque

INF = float("inf")


def bfs(adj, source):
    """Shortest path lengths in an unweighted graph (-1 = unreachable) and the BFS parent array."""
    dist = [-1] * len(adj)
    parent = [-1] * len(adj)
    dist[source] = 0
    q = deque([source])
    while q:
        v = q.popleft()
        for w in adj[v]:
            if dist[w] < 0:
                dist[w] = dist[v] + 1
                parent[w] = v
                q.append(w)
    return dist, parent


def zero_one_bfs(adj, source):
    """Shortest paths when every weight is 0 or 1, O(V + E)."""
    dist = [INF] * len(adj)
    dist[source] = 0
    dq = deque([source])
    while dq:
        v = dq.popleft()
        for w, c in adj[v]:
            nd = dist[v] + c
            if nd < dist[w]:
                dist[w] = nd
                (dq.appendleft if c == 0 else dq.append)(w)
    return dist


def dijkstra(adj, source):
    """Non-negative weights, O((V + E) log V). Returns (dist, parent)."""
    dist = [INF] * len(adj)
    parent = [-1] * len(adj)
    dist[source] = 0
    pq = [(0, source)]
    while pq:
        d, v = heapq.heappop(pq)
        if d > dist[v]:
            continue
        for w, c in adj[v]:
            nd = d + c
            if nd < dist[w]:
                dist[w] = nd
                parent[w] = v
                heapq.heappush(pq, (nd, w))
    return dist, parent


def path_from_parents(parent, target):
    path = []
    while target != -1:
        path.append(target)
        target = parent[target]
    return path[::-1]


def bellman_ford(n, edges, source):
    """edges: (u, v, w). Returns (dist, has_negative_cycle_reachable_from_source). O(VE)."""
    dist = [INF] * n
    dist[source] = 0
    for _ in range(n - 1):
        changed = False
        for u, v, w in edges:
            if dist[u] != INF and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                changed = True
        if not changed:
            return dist, False
    for u, v, w in edges:
        if dist[u] != INF and dist[u] + w < dist[v]:
            return dist, True
    return dist, False


def floyd_warshall(n, edges, directed=True):
    """All-pairs shortest paths, O(V^3). d[i][i] < 0 indicates a negative cycle through i."""
    d = [[INF] * n for _ in range(n)]
    for i in range(n):
        d[i][i] = 0
    for u, v, w in edges:
        d[u][v] = min(d[u][v], w)
        if not directed:
            d[v][u] = min(d[v][u], w)
    for k in range(n):
        dk = d[k]
        for i in range(n):
            dik = d[i][k]
            if dik == INF:
                continue
            di = d[i]
            for j in range(n):
                if dik + dk[j] < di[j]:
                    di[j] = dik + dk[j]
    return d


def topological_sort(adj):
    """Kahn's algorithm; returns an order or None if the graph has a cycle."""
    n = len(adj)
    indeg = [0] * n
    for v in range(n):
        for w in adj[v]:
            indeg[w] += 1
    q = deque(v for v in range(n) if indeg[v] == 0)
    order = []
    while q:
        v = q.popleft()
        order.append(v)
        for w in adj[v]:
            indeg[w] -= 1
            if indeg[w] == 0:
                q.append(w)
    return order if len(order) == n else None


def scc(adj):
    """Strongly connected components (iterative Tarjan). Returns comp ids in reverse topological order
    of the condensation (comp[v] of a sink component is 0)."""
    n = len(adj)
    index = [-1] * n
    low = [0] * n
    on_stack = [False] * n
    comp = [-1] * n
    stack, counter, ncomp = [], 0, 0
    for s in range(n):
        if index[s] != -1:
            continue
        work = [(s, 0)]
        index[s] = low[s] = counter
        counter += 1
        stack.append(s)
        on_stack[s] = True
        while work:
            v, i = work[-1]
            if i < len(adj[v]):
                work[-1] = (v, i + 1)
                w = adj[v][i]
                if index[w] == -1:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on_stack[w] = True
                    work.append((w, 0))
                elif on_stack[w]:
                    low[v] = min(low[v], index[w])
            else:
                work.pop()
                if work:
                    u = work[-1][0]
                    low[u] = min(low[u], low[v])
                if low[v] == index[v]:
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp[w] = ncomp
                        if w == v:
                            break
                    ncomp += 1
    return comp, ncomp


def bridges_and_articulation(n, edges):
    """Undirected graph given as an edge list (multi-edges allowed). Returns (bridge edge indices,
    articulation vertices), iterative DFS with edge ids."""
    adj = [[] for _ in range(n)]
    for i, (a, b) in enumerate(edges):
        adj[a].append((b, i))
        adj[b].append((a, i))
    tin = [-1] * n
    low = [0] * n
    timer = 0
    bridges, cut = [], set()
    for root in range(n):
        if tin[root] != -1:
            continue
        tin[root] = low[root] = timer
        timer += 1
        children = 0
        stack = [(root, -1, 0)]
        while stack:
            v, pe, i = stack[-1]
            if i < len(adj[v]):
                stack[-1] = (v, pe, i + 1)
                w, eid = adj[v][i]
                if eid == pe:
                    continue
                if tin[w] == -1:
                    tin[w] = low[w] = timer
                    timer += 1
                    if v == root:
                        children += 1
                    stack.append((w, eid, 0))
                else:
                    low[v] = min(low[v], tin[w])
            else:
                stack.pop()
                if stack:
                    u = stack[-1][0]
                    low[u] = min(low[u], low[v])
                    if low[v] > tin[u]:
                        bridges.append(pe)
                    if u != root and low[v] >= tin[u]:
                        cut.add(u)
        if children > 1:
            cut.add(root)
    return sorted(bridges), sorted(cut)


def kruskal(n, edges):
    """Minimum spanning forest; edges (u, v, w). Returns (total weight, chosen edges)."""
    from .ds import DSU
    d = DSU(n)
    total, chosen = 0, []
    for u, v, w in sorted(edges, key=lambda e: e[2]):
        if d.union(u, v):
            total += w
            chosen.append((u, v, w))
    return total, chosen


def prim(adj):
    """MST weight of a connected weighted graph (adjacency lists of (v, w)), O(E log V)."""
    n = len(adj)
    seen = [False] * n
    pq = [(0, 0)]
    total = 0
    while pq:
        w, v = heapq.heappop(pq)
        if seen[v]:
            continue
        seen[v] = True
        total += w
        for u, c in adj[v]:
            if not seen[u]:
                heapq.heappush(pq, (c, u))
    return total if all(seen) else None


def bipartite_coloring(adj):
    """2-colouring of an undirected graph, or None if an odd cycle exists."""
    color = [-1] * len(adj)
    for s in range(len(adj)):
        if color[s] != -1:
            continue
        color[s] = 0
        q = deque([s])
        while q:
            v = q.popleft()
            for w in adj[v]:
                if color[w] == -1:
                    color[w] = 1 - color[v]
                    q.append(w)
                elif color[w] == color[v]:
                    return None
    return color


def euler_path(n, edges, directed=False):
    """Hierholzer's algorithm. Returns a vertex sequence using every edge once, or None."""
    adj = [[] for _ in range(n)]
    deg_in, deg_out = [0] * n, [0] * n
    for i, (a, b) in enumerate(edges):
        adj[a].append((b, i))
        deg_out[a] += 1
        deg_in[b] += 1
        if not directed:
            adj[b].append((a, i))
    if not edges:
        return [0] if n else []
    if directed:
        starts = [v for v in range(n) if deg_out[v] - deg_in[v] == 1]
        ends = [v for v in range(n) if deg_in[v] - deg_out[v] == 1]
        if not ((not starts and not ends) or (len(starts) == 1 and len(ends) == 1)) or \
                any(abs(deg_out[v] - deg_in[v]) > 1 for v in range(n)):
            return None
        start = starts[0] if starts else next(v for v in range(n) if deg_out[v])
    else:
        odd = [v for v in range(n) if (deg_out[v] + deg_in[v]) % 2]
        if len(odd) not in (0, 2):
            return None
        start = odd[0] if odd else next(v for v in range(n) if adj[v])
    used = [False] * len(edges)
    ptr = [0] * n
    stack, path = [start], []
    while stack:
        v = stack[-1]
        while ptr[v] < len(adj[v]) and used[adj[v][ptr[v]][1]]:
            ptr[v] += 1
        if ptr[v] == len(adj[v]):
            path.append(stack.pop())
        else:
            w, i = adj[v][ptr[v]]
            used[i] = True
            stack.append(w)
    if len(path) != len(edges) + 1:
        return None                     # graph not connected
    return path[::-1]
