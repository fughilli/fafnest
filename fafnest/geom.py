"""Vectorised polyline simplification and conservative rasterisation."""
import math

import numpy as np


def rdp(P, tol):
    """Ramer-Douglas-Peucker on an N x 2 polyline (closed loops: first == last). Uses point-to-segment distance,
    so every dropped point lies within `tol` of the simplified polyline."""
    n = len(P)
    if n < 3 or tol <= 0:
        return P
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, ab, seg = P[i], P[j] - P[i], P[i + 1:j]
        L2 = float(ab @ ab)
        t = np.clip(((seg - a) @ ab) / L2, 0, 1) if L2 > 1e-24 else np.zeros(len(seg))
        d = np.hypot(*(seg - a - t[:, None] * ab).T)
        k = int(np.argmax(d))
        if d[k] > tol:
            m = i + 1 + k
            keep[m] = True
            stack += [(i, m), (m, j)]
    return P[keep]


def _ranges(start, count):
    """Concatenated aranges: for each k, start[k] .. start[k]+count[k]-1, plus the owning index."""
    idx = np.repeat(np.arange(len(count)), count)
    off = np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)
    return idx, start[idx] + off, off


def fill(polys, h, w, rule="union"):
    """Pixel-centre fill of closed polygons given in pixel units (pixel (r, c) has centre (c+0.5, r+0.5)).
    rule='evenodd' treats all polygons together (holes stay empty); 'union' ORs each polygon's interior (holes filled)."""
    out = np.zeros((h, w), bool)
    groups = [polys] if rule == "evenodd" else [[P] for P in polys]
    for grp in groups:
        acc = np.zeros((h, w + 1), np.int32)
        for P in grp:
            if len(P) < 3:
                continue
            Q = np.vstack([P, P[:1]])
            x0, y0, x1, y1 = Q[:-1, 0], Q[:-1, 1], Q[1:, 0], Q[1:, 1]
            r0 = np.clip(np.ceil(np.minimum(y0, y1) - 0.5).astype(np.int64), 0, h)   # rows whose centre is in [ymin, ymax)
            r1 = np.clip(np.ceil(np.maximum(y0, y1) - 0.5).astype(np.int64), 0, h)
            cnt = np.maximum(r1 - r0, 0)
            if not cnt.any():
                continue
            e, rows, _ = _ranges(r0, cnt)
            yc = rows + 0.5
            x = x0[e] + (yc - y0[e]) * (x1[e] - x0[e]) / (y1[e] - y0[e])
            c = np.clip(np.floor(x - 0.5).astype(np.int64) + 1, 0, w)                 # first column whose centre is right of x
            np.add.at(acc, (rows, c), 1)
        out |= (np.cumsum(acc, 1)[:, :w] & 1).astype(bool)
    return out


def trace(polys, m):
    """Mark every pixel a polyline passes through, exactly (supercover), in place: each segment is cut at every
    grid line it crosses and the pixel under each piece's midpoint is marked."""
    h, w = m.shape
    for P in polys:
        if len(P) == 1:
            P = np.vstack([P, P])
        a, d = P[:-1], P[1:] - P[:-1]
        ts, ids = [np.zeros(len(d)), np.ones(len(d))], [np.arange(len(d))] * 2
        for ax in (0, 1):
            lo = np.minimum(a[:, ax], a[:, ax] + d[:, ax])
            hi = np.maximum(a[:, ax], a[:, ax] + d[:, ax])
            k0 = np.floor(lo).astype(np.int64) + 1
            cnt = np.maximum(np.ceil(hi).astype(np.int64) - k0, 0)      # grid lines strictly inside (lo, hi)
            e, k, _ = _ranges(k0, cnt)
            ts.append((k - a[e, ax]) / d[e, ax])
            ids.append(e)
        t, e = np.concatenate(ts), np.concatenate(ids)
        o = np.lexsort((t, e))
        t, e = t[o], e[o]
        same = e[1:] == e[:-1]
        tm = ((t[1:] + t[:-1]) / 2)[same]
        em = e[1:][same]
        pts = a[em] + tm[:, None] * d[em]
        m[np.clip(np.floor(pts[:, 1]).astype(np.int64), 0, h - 1), np.clip(np.floor(pts[:, 0]).astype(np.int64), 0, w - 1)] = True
        ends = np.vstack([P[:1], P[-1:]])                            # zero-length polylines
        m[np.clip(np.floor(ends[:, 1]).astype(np.int64), 0, h - 1), np.clip(np.floor(ends[:, 0]).astype(np.int64), 0, w - 1)] = True
    return m


def dilate(m, r):
    """Grow a mask so it covers every point within distance r (pixels) of its pixels' squares.
    Returns (mask padded by `pad` on every side, pad)."""
    if r <= 0:
        return m.copy(), 0
    R = int(math.floor(r)) + 1
    H, W = m.shape
    base = np.zeros((H, W + 2 * R), bool)
    base[:, R:R + W] = m
    horiz, cur = [base.copy()], base.copy()
    for k in range(1, R + 1):                                   # horiz[k] = base dilated by |dx| <= k
        cur[:, k:] |= base[:, :-k]
        cur[:, :-k] |= base[:, k:]
        horiz.append(cur.copy())
    out = np.zeros((H + 2 * R, W + 2 * R), bool)
    for dy in range(-R, R + 1):
        a = max(abs(dy) - 1, 0)
        rem = r * r - a * a
        if rem < 0:
            continue
        k = min(int(math.floor(math.sqrt(rem))) + 1, R)
        out[R + dy:R + dy + H] |= horiz[k]
    return out, R


def rasterize(polylines, origin, res, shape=None, rule="union"):
    """[(pts mm, closed)] -> conservative bool mask: filled closed contours plus every pixel any edge touches.
    origin is the mm coordinate of pixel (0, 0)'s corner."""
    px = [((P - origin) / res, c) for P, c in polylines]
    if shape is None:
        hi = np.vstack([P for P, _ in px]).max(0)
        shape = (int(math.floor(hi[1])) + 1, int(math.floor(hi[0])) + 1)
    m = fill([P for P, c in px if c], shape[0], shape[1], rule)
    return trace([P for P, _ in px], m)
