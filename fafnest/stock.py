"""The stock parts are nested onto: a rectangle (--sheet WxH) or any polygon (--sheet-svg), minus exclusion regions
(holes in the stock, already-cut areas, clamps: inner paths of the sheet SVG and --exclude SVGs).

Every sheet's occupancy grid starts from `blocked`: a cell is free only if it lies wholly inside the outline,
outside every exclusion and at least `margin` from both. Cells only partly inside count as occupied, and the margin
is applied by growing the outside (and the exclusions) with the same exact dilation the part masks use."""
import json
import math

import numpy as np

from . import geom, svg

TOL = 0.01          # mm chord tolerance for stock curves; the blocked region is grown by it on top of the margin


def _ring(P):
    return P[:-1] if len(P) > 1 and np.allclose(P[0], P[-1]) else P


def ring_area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def inside(ring, Q):
    """Even-odd point-in-polygon of points Q (N x 2) against one ring (closing edge implied)."""
    Q = np.atleast_2d(Q)
    a, b = ring, np.roll(ring, -1, 0)
    ay, by = a[None, :, 1], b[None, :, 1]
    qy, qx = Q[:, None, 1], Q[:, None, 0]
    span = (ay > qy) != (by > qy)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = a[None, :, 0] + (qy - ay) * (b[None, :, 0] - a[None, :, 0]) / (by - ay)
    return ((span & (qx < x)).sum(1) & 1).astype(bool)


def _segs(P, closed):
    if len(P) == 1:
        return P, P
    if closed and len(P) > 2:
        return P, np.roll(P, -1, 0)
    return P[:-1], P[1:]


def _point_seg(Q, A, B):
    """Distances from points Q (N) to segments AB (M): N x M."""
    ab = B - A
    l2 = (ab ** 2).sum(1)
    t = np.einsum("nmk,mk->nm", Q[:, None] - A[None], ab) / np.where(l2 > 1e-24, l2, 1.0)
    t = np.clip(np.where(l2 > 1e-24, t, 0.0), 0, 1)
    return np.linalg.norm(Q[:, None] - (A[None] + t[..., None] * ab[None]), axis=2)


def seg_dist(A, B, C, D):
    """Distances between segments AB (N) and CD (M), 0 where they cross: N x M."""
    def cross(o, p, q):
        return (p[..., 0] - o[..., 0]) * (q[..., 1] - o[..., 1]) - (p[..., 1] - o[..., 1]) * (q[..., 0] - o[..., 0])
    a, b, c, d = A[:, None], B[:, None], C[None], D[None]
    hit = (cross(c, d, a) * cross(c, d, b) < 0) & (cross(a, b, c) * cross(a, b, d) < 0)
    m = np.minimum(np.minimum(_point_seg(A, C, D), _point_seg(B, C, D)), np.minimum(_point_seg(C, A, B), _point_seg(D, A, B)).T)
    return np.where(hit, 0.0, m)


class Stock:
    def __init__(self, size, outline, rect=False, exclusions=()):
        self.size = tuple(size)                 # sheet document extent (mm), the output SVGs' size
        self.outline = np.asarray(outline, float)
        self.rect = rect                        # plain --sheet WxH: the grid alone keeps parts inside the margins
        self.exclusions = list(exclusions)      # [(N x 2 mm points, closed)]

    @classmethod
    def rectangle(cls, w, h):
        return cls((w, h), [[0, 0], [w, 0], [w, h], [0, h]], rect=True)

    @classmethod
    def from_svg(cls, path, user_unit_mm=None):
        """The closed path enclosing the largest area is the outline, every other path an exclusion."""
        part = svg.Part(path, user_unit_mm)
        polys = part.polylines(TOL)
        rings = [k for k, (P, c) in enumerate(polys) if c and len(P) >= 3]
        if not rings:
            raise ValueError("%s: no closed path for the sheet outline" % path)
        k = max(rings, key=lambda k: abs(ring_area(polys[k][0])))
        outline = _ring(polys.pop(k)[0])
        hi = outline.max(0)
        size = part.size or tuple(hi)
        return cls((max(size[0], hi[0]), max(size[1], hi[1])), outline, False, polys)

    @classmethod
    def from_json(cls, path):
        """{"outline_mm": [[x, y], ...], "exclude_mm": [polygon, ...], "lines_mm": [open polyline, ...],
        "size_mm": [w, h]}; all but outline_mm optional. A placements.json of an earlier run works too."""
        top = json.load(open(path))
        v = top.get("stock", top)
        outline = _ring(np.asarray(v["outline_mm"], float).reshape(-1, 2))
        if len(outline) < 3:
            raise ValueError("%s: outline_mm needs at least 3 points" % path)
        ex = [(np.asarray(P, float).reshape(-1, 2), closed) for key, closed in (("exclude_mm", True), ("lines_mm", False))
              for P in v.get(key, [])]
        hi = outline.max(0)
        size = v.get("size_mm") or top.get("sheet_mm") or hi
        return cls((max(size[0], hi[0]), max(size[1], hi[1])), outline, False, ex)

    def exclude_svg(self, path, user_unit_mm=None):
        self.exclusions += svg.Part(path, user_unit_mm).polylines(TOL)

    @property
    def irregular(self):
        return not self.rect or bool(self.exclusions)

    def frame(self, margin, res):
        """mm position of grid cell (0, 0)'s corner and the grid size (W, H) in cells."""
        lo, hi = self.outline.min(0), self.outline.max(0)
        W, H = (int(math.floor(v)) for v in (hi - lo - 2 * margin) / res)
        return lo + margin, W, H

    def blocked(self, origin, W, H, margin, res):
        """Cells of the H x W grid at `origin` not wholly inside the outline, outside the exclusions and at least
        `margin` from both."""
        if not self.irregular:
            return np.zeros((H, W), bool)
        r = (margin + TOL) / res
        pad = int(math.ceil(r)) + 2                     # beyond the dilation's reach: clamped edge pixels can't leak in
        fh, fw = H + 2 * pad, W + 2 * pad
        o = np.asarray(origin) - pad * res

        def px(P):
            return (P - o) / res

        def closed(P):
            P = px(_ring(P))
            return np.vstack([P, P[:1]])
        m = np.zeros((fh, fw), bool)
        if not self.rect:
            out = closed(self.outline)
            m = ~geom.fill([out], fh, fw)
            geom.trace([out], m)
        ex = [(closed(P), True) if c and len(P) >= 3 else (px(P), False) for P, c in self.exclusions if len(P)]
        m |= geom.fill([P for P, c in ex if c], fh, fw)
        if ex:
            geom.trace([P for P, _ in ex], m)
        g, gp = geom.dilate(m, r)
        off = pad + gp
        return g[off:off + H, off:off + W].copy()

    def area(self):
        """Usable stock area (mm^2): inside the outline and outside the closed exclusions (raster estimate)."""
        if not any(c for _, c in self.exclusions):
            return abs(ring_area(self.outline))
        o, W, H = self.frame(0.0, 1.0)
        res = max(math.sqrt(W * H / 4e6), 0.05)
        gh, gw = int(math.ceil(H / res)) + 2, int(math.ceil(W / res)) + 2
        inner = geom.fill([(self.outline - o) / res], gh, gw)
        ex = geom.fill([(P - o) / res for P, c in self.exclusions if c and len(P) >= 3], gh, gw)
        return float((inner & ~ex).sum()) * res * res

    def violation(self, polys, margin):
        """How far (mm) a placed part's full-resolution polylines violate the stock: the margin minus its clearance
        from the outline and the exclusions, or more if it lies outside the outline, inside an exclusion, or wraps
        one. <= 0 when the part is fine."""
        polys = [(P, c) for P, c in polys if len(P)]
        if not polys:
            return 0.0
        allp = np.vstack([P for P, _ in polys])
        lo, hi = allp.min(0), allp.max(0)
        segs = [_segs(P, c) for P, c in polys]
        A, B = np.vstack([s[0] for s in segs]), np.vstack([s[1] for s in segs])
        worst = -np.inf

        def clearance(C, D):
            near = ((np.minimum(C, D) <= hi + margin) & (np.maximum(C, D) >= lo - margin)).all(1)
            if not near.any():
                return -np.inf
            return margin - float(seg_dist(A, B, C[near], D[near]).min())
        if self.rect:
            W, H = self.size
            worst = max(worst, float(np.max(np.r_[margin - lo, hi - (W - margin, H - margin)])))
        else:
            worst = max(worst, clearance(*_segs(self.outline, True)))
        for P, c in self.exclusions:
            worst = max(worst, clearance(*_segs(P, c)))
        q = polys[0][0][:1]
        outside = not self.rect and not inside(self.outline, q)[0]
        in_ex = any(c and len(P) >= 3 and inside(P, q)[0] for P, c in self.exclusions)
        rings = [P for P, c in polys if c and len(P) >= 3]
        wraps = any((lo <= P[0]).all() and (P[0] <= hi).all() and sum(inside(R, P[:1])[0] for R in rings) % 2 == 1
                    for P, _ in self.exclusions if len(P))
        if outside or in_ex or wraps:
            worst = max(worst, margin + 1.0)
        return worst

    def to_json(self):
        r = lambda P: [[round(float(x), 4), round(float(y), 4)] for x, y in P]
        return {"outline_mm": r(self.outline), "exclude_mm": [r(P) for P, c in self.exclusions if c],
                "lines_mm": [r(P) for P, c in self.exclusions if not c]}

    def svg_paths(self):
        """[(id, d, closed)] drawing the outline and the exclusions (for the output sheets; not to be cut)."""
        def d(P, c):
            return " ".join("%s%.4f,%.4f" % ("M" if i == 0 else "L", x, y) for i, (x, y) in enumerate(P)) + (" Z" if c else "")
        return [("sheet-outline", d(self.outline, True), True)] + \
               [("sheet-exclusion%d" % (i + 1), d(P, c), c) for i, (P, c) in enumerate(self.exclusions)]
