"""2-D computational geometry with exact integer arithmetic where possible: orientation, segment
intersection, convex hull, polygon area and centroid, point-in-polygon, closest pair, rotating calipers."""
import math


def cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def dot(o, a, b):
    return (a[0] - o[0]) * (b[0] - o[0]) + (a[1] - o[1]) * (b[1] - o[1])


def orientation(a, b, c):
    """1 counter-clockwise, -1 clockwise, 0 collinear."""
    v = cross(a, b, c)
    return (v > 0) - (v < 0)


def on_segment(p, a, b):
    return cross(a, b, p) == 0 and min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])


def segments_intersect(a, b, c, d):
    """True if closed segments ab and cd share at least one point."""
    o1, o2, o3, o4 = orientation(a, b, c), orientation(a, b, d), orientation(c, d, a), orientation(c, d, b)
    if o1 != o2 and o3 != o4:
        return True
    return (o1 == 0 and on_segment(c, a, b)) or (o2 == 0 and on_segment(d, a, b)) or \
        (o3 == 0 and on_segment(a, c, d)) or (o4 == 0 and on_segment(b, c, d))


def line_intersection(a, b, c, d):
    """Intersection point of infinite lines ab and cd (floats), or None if parallel."""
    den = (a[0] - b[0]) * (c[1] - d[1]) - (a[1] - b[1]) * (c[0] - d[0])
    if den == 0:
        return None
    t = ((a[0] - c[0]) * (c[1] - d[1]) - (a[1] - c[1]) * (c[0] - d[0])) / den
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))


def convex_hull(points, keep_collinear=False):
    """Andrew's monotone chain; counter-clockwise hull starting at the lowest-left point."""
    pts = sorted(set(map(tuple, points)))
    if len(pts) <= 2:
        return pts
    bad = (lambda v: v < 0) if keep_collinear else (lambda v: v <= 0)
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and bad(cross(lower[-2], lower[-1], p)):
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and bad(cross(upper[-2], upper[-1], p)):
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    if keep_collinear and len(hull) < len(pts) and all(cross(pts[0], pts[-1], p) == 0 for p in pts):
        return pts                       # all collinear: the hull is the sorted point list
    return hull


def polygon_area2(poly):
    """Twice the signed area (positive for counter-clockwise), exact for integer points."""
    s = 0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return s


def polygon_centroid(poly):
    a2 = polygon_area2(poly)
    if a2 == 0:
        raise ValueError("degenerate polygon")
    cx = cy = 0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        f = x1 * y2 - x2 * y1
        cx += (x1 + x2) * f
        cy += (y1 + y2) * f
    return cx / (3 * a2), cy / (3 * a2)


def point_in_polygon(p, poly):
    """1 inside, 0 on the boundary, -1 outside (works for any simple polygon)."""
    inside = False
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        if on_segment(p, a, b):
            return 0
        if (a[1] > p[1]) != (b[1] > p[1]):
            x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if p[0] < x:
                inside = not inside
    return 1 if inside else -1


def closest_pair(points):
    """Squared distance and the pair of closest points, O(n log n) divide and conquer."""
    pts = sorted(map(tuple, points))
    if len(pts) < 2:
        raise ValueError("need at least two points")

    def d2(a, b):
        return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2

    def solve(lo, hi):
        if hi - lo <= 3:
            best = (float("inf"), None)
            for i in range(lo, hi):
                for j in range(i + 1, hi):
                    best = min(best, (d2(pts[i], pts[j]), (pts[i], pts[j])))
            ys = sorted(pts[lo:hi], key=lambda p: p[1])
            return best, ys
        mid = (lo + hi) // 2
        midx = pts[mid][0]
        bl, yl = solve(lo, mid)
        br, yr = solve(mid, hi)
        best = min(bl, br)
        merged, i, j = [], 0, 0
        while i < len(yl) or j < len(yr):
            if j == len(yr) or (i < len(yl) and yl[i][1] <= yr[j][1]):
                merged.append(yl[i])
                i += 1
            else:
                merged.append(yr[j])
                j += 1
        strip = [p for p in merged if (p[0] - midx) ** 2 < best[0]]
        for i in range(len(strip)):
            for j in range(i + 1, len(strip)):
                if (strip[j][1] - strip[i][1]) ** 2 >= best[0]:
                    break
                best = min(best, (d2(strip[i], strip[j]), (strip[i], strip[j])))
        return best, merged

    return solve(0, len(pts))[0]


def diameter2(points):
    """Squared diameter (farthest pair) via rotating calipers on the convex hull."""
    h = convex_hull(points)
    if len(h) == 1:
        return 0
    if len(h) == 2:
        return (h[0][0] - h[1][0]) ** 2 + (h[0][1] - h[1][1]) ** 2
    best, j, n = 0, 1, len(h)
    for i in range(n):
        ni = (i + 1) % n
        while abs(cross(h[i], h[ni], h[(j + 1) % n])) > abs(cross(h[i], h[ni], h[j])):
            j = (j + 1) % n
        for k in (i, ni):
            best = max(best, (h[k][0] - h[j][0]) ** 2 + (h[k][1] - h[j][1]) ** 2)
    return best


def lattice_points_on_segment(a, b):
    return math.gcd(abs(a[0] - b[0]), abs(a[1] - b[1])) + 1


def pick_interior_points(poly):
    """Interior lattice points of an integer simple polygon (Pick's theorem)."""
    area2 = abs(polygon_area2(poly))
    boundary = sum(math.gcd(abs(poly[i][0] - poly[(i + 1) % len(poly)][0]),
                            abs(poly[i][1] - poly[(i + 1) % len(poly)][1])) for i in range(len(poly)))
    return (area2 - boundary + 2) // 2
