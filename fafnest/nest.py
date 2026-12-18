"""FFT-domain raster nesting.

Every part rotation becomes a conservative bitmap ("test" mask: the decimated outline, grown by the decimation
tolerance). Placing a part on a sheet is a cross-correlation of the sheet's occupancy grid with that mask,
computed with real FFTs: zero entries are collision-free positions. The lowest-reaching, then leftmost, free
position over all rotations wins (bottom-left fill, with "bottom" = sheet y = 0 in SVG coordinates). After
placing, a second mask grown by the part spacing is OR-ed into the grid, so neighbours keep at least that gap.
Part order is optimised by a randomised local search within a time budget.

Every sheet starts from the stock's blocked cells (outside a polygon sheet, exclusions, margins), so the same rule
fills irregular sheets from their lowest free row up. A copy with no free position on any sheet is left unplaced."""
import math
import random
import time
from dataclasses import dataclass, field

import numpy as np

from . import geom, svg
from .stock import Stock

try:
    from scipy.fft import irfft2, next_fast_len, rfft2
    _FFT_KW = {"workers": 1}
except ImportError:                                             # numpy-only fallback
    from numpy.fft import irfft2, rfft2
    _FFT_KW = {}

    def next_fast_len(n):
        m = 1
        while m < n:
            m *= 2
        best = m
        for p2 in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192):
            for p3 in (1, 3, 9, 27, 81, 243):
                for p5 in (1, 5, 25, 125):
                    v = p2 * p3 * p5
                    if n <= v < best:
                        best = v
        return best


@dataclass
class Variant:
    angle: float
    test: np.ndarray            # bool h x w; pixel (0,0)'s corner is at rotated-part coordinate `origin`
    stamp: np.ndarray           # test grown by the spacing, padded by `spad` px on each side
    spad: int
    origin: np.ndarray


@dataclass
class Shape:
    """A nestable shape: one source part with its rotation variants (copies share a Shape)."""
    part: svg.Part
    variants: list
    area: float                 # mm^2 of the base (undilated) mask
    label: str


def build_shape(part, angles, res, tol, spacing, holes=False, label=None):
    """Decimate the part outline (curves flattened and RDP-simplified, each within tol/2), then rasterise every
    rotation conservatively: the mask is grown by tol so it covers the full-resolution geometry."""
    polys = [(geom.rdp(P, tol / 2), c) for P, c in part.polylines(tol / 2)]
    rule = "evenodd" if holes else "union"
    variants, seen, area = [], set(), None
    for a in angles:
        R = svg.rot3(a)[:2, :2]
        rp = [(P @ R.T, c) for P, c in polys]
        lo = np.vstack([P for P, _ in rp]).min(0)
        base = geom.rasterize(rp, lo, res, rule=rule)
        if area is None:
            area = float(base.sum()) * res * res
        test, p1 = geom.dilate(base, tol / res)
        stamp, p2 = geom.dilate(test, spacing / res)
        key = (test.shape, stamp.shape, test.tobytes(), stamp.tobytes())
        if key in seen:                                         # symmetric rotations give identical masks
            continue
        seen.add(key)
        variants.append(Variant(float(a), test, stamp, p2, lo - p1 * res))
    return Shape(part, variants, area, label or part.path)


@dataclass
class Placement:
    item: int
    sheet: int
    variant: Variant
    x: int
    y: int


@dataclass
class Result:
    placements: list
    extents: list               # per sheet: rows used (px)
    score: tuple = field(default=None)  # (unplaced area px + copies, sheets, last sheet's reach, total reach)
    unplaced: list = field(default_factory=list)    # items that did not fit


class Nester:
    def __init__(self, shapes, items, sheet_w=None, sheet_h=None, margin=3.0, res=0.5, stock=None, max_sheets=None):
        """shapes: list of Shape; items: list of shape indices (one entry per copy to place). The sheet is
        `stock` (a stock.Stock) or else a sheet_w x sheet_h rectangle; at most `max_sheets` sheets (None: any)."""
        self.shapes, self.items, self.res, self.margin = shapes, items, res, margin
        self.stock = stock if stock is not None else Stock.rectangle(sheet_w, sheet_h)
        self.sheet, self.max_sheets = self.stock.size, max_sheets
        self.origin, self.W, self.H = self.stock.frame(margin, res)
        if self.W < 1 or self.H < 1:
            raise ValueError("sheet is smaller than its margins")
        self.base = self.stock.blocked(self.origin, self.W, self.H, margin, res)
        self.area = self.stock.area()
        self.vars = [[x for x in s.variants if x.test.shape[0] <= self.H and x.test.shape[1] <= self.W] for s in shapes]
        hmax = max([v.test.shape[0] for vs in self.vars for v in vs] or [1])
        wmax = max([v.test.shape[1] for vs in self.vars for v in vs] or [1])
        self.fshape = (next_fast_len(self.H + hmax - 1), next_fast_len(self.W + wmax - 1))
        self.spec = [[rfft2(v.test[::-1, ::-1].astype(np.float32), self.fshape, **_FFT_KW) for v in vs] for vs in self.vars]
        F = rfft2(self.base.astype(np.float32), self.fshape, **_FFT_KW)
        # shapes with no free position on an empty sheet never will have one
        self.fits = [self._find(self.base, F, si) is not None for si in range(len(shapes))]

    def _find(self, occ, F, si):
        """Best free position on one sheet over all variants of shape si: (reach, x, y, vi) or None."""
        best = None
        for vi, (v, S) in enumerate(zip(self.vars[si], self.spec[si])):
            h, w = v.test.shape
            c = irfft2(F * S, self.fshape, **_FFT_KW)[h - 1:self.H, w - 1:self.W]
            free = c < 0.5
            rows = free.any(1)
            if not rows.any():
                continue
            y = int(rows.argmax())
            x = int(free[y].argmax())
            cand = (y + h, x, y, vi)
            if best is None or cand[:2] < best[:2]:
                best = cand
        return best

    def run(self, order):
        sheets, specs, ext, place, unplaced = [], [], [], [], []
        for it in order:
            si = self.items[it]
            b = None
            for k in range(len(sheets) + 1 if self.fits[si] else 0):
                if self.max_sheets is not None and k >= self.max_sheets:
                    break
                if k == len(sheets):
                    sheets.append(self.base.copy())
                    specs.append(None)
                    ext.append(0)
                if specs[k] is None:
                    specs[k] = rfft2(sheets[k].astype(np.float32), self.fshape, **_FFT_KW)
                b = self._find(sheets[k], specs[k], si)
                if b:
                    break
            if not b:
                unplaced.append(it)
                continue
            reach, x, y, vi = b
            v = self.vars[si][vi]
            p = v.spad
            sh, sw = v.stamp.shape
            y0, x0 = y - p, x - p
            ys, xs = max(y0, 0), max(x0, 0)
            ye, xe = min(y0 + sh, self.H), min(x0 + sw, self.W)
            sheets[k][ys:ye, xs:xe] |= v.stamp[ys - y0:ye - y0, xs - x0:xe - x0]
            specs[k] = None
            ext[k] = max(ext[k], reach)
            place.append(Placement(it, k, v, x, y))
        lost = sum(int(round(self.shapes[self.items[it]].area / self.res ** 2)) + 1 for it in unplaced)
        return Result(place, ext, (lost, len(ext), ext[-1] if ext else 0, sum(ext)), unplaced)

    def matrix(self, pl):
        """3x3 mm transform for a placement: sheet point = M @ part point."""
        t = self.origin + np.array([pl.x * self.res, pl.y * self.res]) - pl.variant.origin
        return svg.translate3(*t) @ svg.rot3(pl.variant.angle)

    def search(self, budget, seed=0, log=print):
        rng = random.Random(seed)
        n = len(self.items)
        area = [self.shapes[self.items[i]].area for i in range(n)]
        dims = [max([max(v.test.shape) for v in self.vars[self.items[i]]] or [0]) for i in range(n)]
        starts = [sorted(range(n), key=lambda i: -area[i]), sorted(range(n), key=lambda i: -dims[i]),
                  sorted(range(n), key=lambda i: (-area[i] * dims[i]))]
        t0, best, tries = time.time(), None, 0
        cur = cur_score = None
        for o in starts:
            r = self.run(o)
            tries += 1
            if best is None or r.score < best.score:
                best, cur, cur_score = r, o, r.score
        log("start: %d sheet(s), last sheet used to %.1f mm, %d unplaced" % (
            best.score[1], best.score[2] * self.res + self.origin[1], len(best.unplaced)))
        while time.time() - t0 < budget and n > 1 and best.score[1] > 0:
            order = cur[:]
            for _ in range(rng.choice((1, 1, 2, 3))):
                i, j = rng.sample(range(n), 2)
                if self.items[order[i]] == self.items[order[j]] and rng.random() < 0.8:
                    continue                                    # swapping identical copies changes nothing
                if rng.random() < 0.7:
                    order[i], order[j] = order[j], order[i]
                else:
                    order.insert(j, order.pop(i))
            r = self.run(order)
            tries += 1
            if r.score <= cur_score:
                cur, cur_score = order, r.score
                if r.score < best.score:
                    best = r
                    log("try %d (%.1fs): %d sheet(s), last sheet used to %.1f mm, %d unplaced" % (
                        tries, time.time() - t0, r.score[1], r.score[2] * self.res + self.origin[1], len(r.unplaced)))
        log("%d tries in %.1fs" % (tries, time.time() - t0))
        return best


def check(nester, result, tol=0.01, res=0.02):
    """Verify a result on full-resolution geometry (curves flattened to `tol`): every part inside the sheet margins,
    clear of the exclusions, and no two parts overlapping. Returns (max out-of-bounds distance mm,
    [(i, j, overlap mm^2)])."""
    geo = {}
    for pl in result.placements:
        sh = nester.shapes[nester.items[pl.item]]
        M = nester.matrix(pl)
        polys = [(P @ M[:2, :2].T + M[:2, 2], c) for P, c in sh.part.polylines(tol)]
        allp = np.vstack([P for P, _ in polys])
        geo[pl.item] = (pl.sheet, polys, allp.min(0), allp.max(0))
    oob = max([nester.stock.violation(polys, nester.margin) for _, polys, _, _ in geo.values()] + [0.0])
    bad, keys = [], sorted(geo)
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            sa, pa, la, ha = geo[keys[a]]
            sb, pb, lb, hb = geo[keys[b]]
            lo, hi = np.maximum(la, lb), np.minimum(ha, hb)
            if sa != sb or (hi <= lo).any():
                continue
            shape = (int(math.ceil((hi[1] - lo[1]) / res)), int(math.ceil((hi[0] - lo[0]) / res)))
            ma = geom.fill([(P - lo) / res for P, c in pa if c], *shape)
            mb = geom.fill([(P - lo) / res for P, c in pb if c], *shape)
            ov = float((ma & mb).sum()) * res * res
            if ov > 0:
                bad.append((keys[a], keys[b], ov))
    return oob, bad
