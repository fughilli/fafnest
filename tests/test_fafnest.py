import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from fafnest import geom, nest, svg

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def write(tmp_path, name, body, w=100, h=100, unit="mm", vb=None):
    vb = vb or (0, 0, w, h)
    p = tmp_path / name
    p.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="%g%s" height="%g%s" viewBox="%g %g %g %g">%s</svg>'
                 % (w, unit, h, unit, *vb, body))
    return str(p)


def test_arc_circle_radius():
    (segs, closed), = svg.parse_path("M60,50 A10,10 0 1 0 40,50 A10,10 0 1 0 60,50 Z")
    P = svg.flatten(segs, 1e-4)
    assert closed
    assert np.allclose(np.hypot(P[:, 0] - 50, P[:, 1] - 50), 10, atol=1e-4)


def test_path_commands_relative_and_implicit():
    (segs, closed), = svg.parse_path("m10 10 h10v10 l-5,5-5-5z")
    P = svg.flatten(segs, 0.1)
    assert closed
    assert np.allclose(P, [[10, 10], [20, 10], [20, 20], [15, 25], [10, 20], [10, 10]])
    (segs, _), = svg.parse_path("M0,0 C0,10 10,10 10,0 S20,-10 20,0 Q25,5 30,0 T40,0")
    assert [s[0] for s in segs] == ["C", "C", "Q", "Q"]
    assert np.allclose(segs[1][2], [10, -10]) and np.allclose(segs[3][2], [35, -5])


def test_compact_arc_flags():
    (segs, _), = svg.parse_path("M0,0a5 5 0 105 5")
    assert np.allclose(segs[-1][-1], [5, 5])


def test_units_and_transforms(tmp_path):
    p = write(tmp_path, "a.svg", '<g transform="translate(10,0)"><rect x="0" y="0" width="10" height="5"/></g>',
              w=1, h=1, unit="in", vb=(0, 0, 100, 100))
    P = np.vstack([P for P, _ in svg.Part(p).polylines(0.01)])
    assert np.allclose(P.min(0), [2.54, 0]) and np.allclose(P.max(0), [5.08, 1.27])


def test_rdp_error_bound():
    t = np.linspace(0, 2 * np.pi, 2000)
    P = np.c_[50 * np.cos(t) + 7 * np.cos(9 * t), 50 * np.sin(t)]
    Q = geom.rdp(P, 0.3)
    assert len(Q) < len(P) / 5
    seg_a, seg_b = Q[:-1], Q[1:]
    ab = seg_b - seg_a
    tt = np.clip(np.einsum("nij,ij->ni", P[:, None] - seg_a[None], ab) / (ab ** 2).sum(1), 0, 1)
    d = np.linalg.norm(P[:, None] - (seg_a[None] + tt[..., None] * ab[None]), axis=2).min(1)
    assert d.max() <= 0.3 + 1e-9


def test_raster_is_conservative():
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = np.sort(rng.uniform(0, 2 * np.pi, 9))
        r = rng.uniform(5, 20, 9)
        P = np.c_[25 + r * np.cos(a), 25 + r * np.sin(a)]
        P = np.vstack([P, P[:1]])
        m = geom.rasterize([(P, True)], np.zeros(2), 0.7, shape=(80, 80))
        # dense samples of the polygon interior and boundary must all land on marked pixels
        t = np.linspace(0, 1, 50)[:, None]
        edge = (P[:-1, None] * (1 - t) + P[1:, None] * t).reshape(-1, 2)
        assert m[(edge[:, 1] / 0.7).astype(int), (edge[:, 0] / 0.7).astype(int)].all()
        g = rng.uniform(0, 50, (4000, 2))
        inside = geom.fill([P / 0.01], 5000, 5000)[(g[:, 1] / 0.01).astype(int), (g[:, 0] / 0.01).astype(int)]
        assert m[(g[inside, 1] / 0.7).astype(int), (g[inside, 0] / 0.7).astype(int)].all()


def test_dilate_matches_brute_force():
    rng = np.random.default_rng(1)
    m = rng.random((30, 40)) < 0.02
    for r in (0.3, 1.0, 2.5, 4.0):
        out, pad = geom.dilate(m, r)
        ys, xs = np.nonzero(m)
        Y, X = np.mgrid[:out.shape[0], :out.shape[1]]
        want = np.zeros_like(out)
        for y, x in zip(ys + pad, xs + pad):
            want |= (np.maximum(abs(Y - y) - 1, 0) ** 2 + np.maximum(abs(X - x) - 1, 0) ** 2) <= r * r
        assert (out == want).all()


def test_rectangles_pack_and_check(tmp_path):
    p = write(tmp_path, "r.svg", '<rect x="0" y="0" width="40" height="20"/>', 40, 20)
    shp = nest.build_shape(svg.Part(p), [0, 90], 0.5, 0.1, 1.0)
    n = nest.Nester([shp], [0] * 8, 100, 100, 2, 0.5)
    r = n.search(0.5, log=lambda *a: None)
    assert r.score[:2] == (0, 1)                                 # all placed, on one sheet
    oob, bad = nest.check(n, r)
    assert oob <= 1e-6 and not bad
    # 1 mm spacing honoured between full-resolution outlines
    boxes = []
    for pl in r.placements:
        M = n.matrix(pl)
        P = np.array([[0, 0], [40, 0], [40, 20], [0, 20]]) @ M[:2, :2].T + M[:2, 2]
        boxes.append((P.min(0), P.max(0)))
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            gap = np.maximum(boxes[i][0] - boxes[j][1], boxes[j][0] - boxes[i][1]).max()
            assert gap >= 1.0 - 1e-6


def test_export_roundtrip_matches_placement(tmp_path):
    p = write(tmp_path, "c.svg", '<g transform="rotate(15 30 30)"><path d="M10,10 C40,0 60,30 50,50 Q20,60 10,10 Z"/></g>',
              w=2, h=2, unit="in", vb=(0, 0, 60, 60))
    part = svg.Part(p)
    shp = nest.build_shape(part, [0, 90, 180, 270], 0.4, 0.2, 1.0)
    n = nest.Nester([shp], [0, 0, 0], 120, 120, 3, 0.4)
    r = n.search(0.3, log=lambda *a: None)
    items = [(part, n.matrix(pl), "x") for pl in r.placements]
    out = tmp_path / "sheet.svg"
    svg.write_sheet(str(out), 120, 120, items)
    sheet = svg.Part(str(out))
    got = [P for P, _ in sheet.polylines(0.001)]
    want = [P @ M[:2, :2].T + M[:2, 2] for _, M, _ in items for P, _ in part.polylines(0.001)]
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g.shape == w.shape and np.abs(g - w).max() < 1e-6


def test_cli_examples(tmp_path):
    subprocess.check_call([sys.executable, os.path.join(ROOT, "examples", "make_parts.py")])
    parts = os.path.join(ROOT, "examples", "parts")
    rc = subprocess.call([sys.executable, "-m", "fafnest", os.path.join(parts, "gear.svg:3"), os.path.join(parts, "star.svg:4"),
                          os.path.join(parts, "crescent.svg:2"), "--sheet", "250x250", "--time", "1", "-o", str(tmp_path)],
                         env=dict(os.environ, PYTHONPATH=ROOT))
    assert rc == 0
    assert (tmp_path / "sheet-1.svg").exists() and (tmp_path / "placements.json").exists()


# ---------------------------------------------------------------- stock of any shape

from fafnest.stock import Stock  # noqa: E402

STOCK = os.path.join(ROOT, "examples", "stock")
PARTS = os.path.join(ROOT, "examples", "parts")


def _nest(specs, budget=0.3, **kw):
    shapes, items = [], []
    for path, n in specs:
        shapes.append(nest.build_shape(svg.Part(path), [0, 90, 180, 270], 1.0, 0.25, 1.0, label=os.path.basename(path)))
        items += [len(shapes) - 1] * n
    n = nest.Nester(shapes, items, res=1.0, **kw)
    return n, n.search(budget, log=lambda *a: None)


def test_blocked_is_conservative():
    t = np.linspace(0, 2 * np.pi, 65)[:-1]
    disc = lambda c, r: np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)]
    st = Stock((100, 100), disc((50, 50), 45), exclusions=[(disc((40, 55), 8), True)])
    margin, res = 2.0, 0.7
    o, W, H = st.frame(margin, res)
    g = st.blocked(o, W, H, margin, res)
    for y, x in zip(*np.nonzero(~g)):
        x0, y0 = o + (x * res, y * res)
        cell = np.array([[x0, y0], [x0 + res, y0], [x0 + res, y0 + res], [x0, y0 + res], [x0, y0]])
        assert st.violation([(cell, True)], margin) <= 1e-9
    want = np.pi * ((45 - margin) ** 2 - (8 + margin) ** 2)
    assert 0.9 * want < (~g).sum() * res * res < want


def test_l_shaped_sheet(tmp_path):
    plate = write(tmp_path, "plate.svg", '<rect x="0" y="0" width="250" height="200"/>', 250, 200)  # fits the bbox only
    n, r = _nest([(os.path.join(PARTS, "tab.svg"), 8), (plate, 1)], stock=Stock.from_svg(os.path.join(STOCK, "l-sheet.svg")))
    assert n.fits == [True, False]
    assert len(r.placements) == 8 and len(r.unplaced) == 1 and r.score[1] == 1
    oob, bad = nest.check(n, r)
    assert oob <= 0.01 and not bad


def test_disc_sheet_with_a_bore():
    st = Stock.from_svg(os.path.join(STOCK, "disc.svg"))
    assert len(st.exclusions) == 1 and st.size == (300, 300)
    n, r = _nest([(os.path.join(PARTS, "tab.svg"), 40)], stock=st, max_sheets=1)
    assert len(r.placements) >= 15 and r.unplaced and len(r.placements) + len(r.unplaced) == 40
    assert all(pl.sheet == 0 for pl in r.placements)
    oob, bad = nest.check(n, r)
    assert oob <= 0.01 and not bad
    assert abs(n.area - np.pi * (150 ** 2 - 30 ** 2)) < 0.01 * n.area


def test_rectangle_with_an_already_cut_region():
    st = Stock.rectangle(300, 200)
    st.exclude_svg(os.path.join(STOCK, "cut.svg"))
    n, r = _nest([(os.path.join(PARTS, "gear.svg"), 2), (os.path.join(PARTS, "tab.svg"), 6)], stock=st)
    assert not r.unplaced
    oob, bad = nest.check(n, r)
    assert oob <= 0.01 and not bad
    # a tab dropped into the cut corner fails the check
    pl = next(p for p in r.placements if n.items[p.item] == 1)
    pl.sheet, pl.x, pl.y = 0, 0, 0
    assert nest.check(n, r)[0] > 0.01


def test_nothing_fits(tmp_path):
    t0 = time.time()
    n, r = _nest([(os.path.join(PARTS, "bracket.svg"), 2)], budget=5, sheet_w=100, sheet_h=60)
    assert time.time() - t0 < 2 and not r.placements and len(r.unplaced) == 2 and r.score[1] == 0
    rc = subprocess.call([sys.executable, "-m", "fafnest", os.path.join(PARTS, "bracket.svg"), "--sheet", "100x60",
                          "--time", "1", "-o", str(tmp_path)], env=dict(os.environ, PYTHONPATH=ROOT))
    assert rc == 1
    assert json.load(open(tmp_path / "placements.json"))["unplaced"] == ["bracket.svg #1"]


def test_cli_sheet_svg(tmp_path):
    rc = subprocess.call([sys.executable, "-m", "fafnest", os.path.join(PARTS, "tab.svg:30"), "--sheet-svg",
                          os.path.join(STOCK, "disc.svg"), "--sheets", "1", "--outline", "--time", "1", "-o", str(tmp_path)],
                         env=dict(os.environ, PYTHONPATH=ROOT))
    assert rc == 0
    out = json.load(open(tmp_path / "placements.json"))
    assert len(out["stock"]["exclude_mm"]) == 1 and out["unplaced"] and len(out["placements"]) + len(out["unplaced"]) == 30
    assert "sheet-exclusion1" in (tmp_path / "sheet-1.svg").read_text()


def test_json_sheet_spec_round_trip(tmp_path):
    st = Stock.from_json(os.path.join(STOCK, "offcut.json"))
    assert len(st.outline) == 5 and [c for _, c in st.exclusions] == [True, False] and st.size == (420, 300)
    out = subprocess.run([sys.executable, "-m", "fafnest", os.path.join(PARTS, "tab.svg:12"), "--sheet-json",
                          os.path.join(STOCK, "offcut.json"), "--time", "1", "--json", "-o", str(tmp_path)],
                         env=dict(os.environ, PYTHONPATH=ROOT), capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    assert len(d["placements"]) == 12 and not d["unplaced"]
    again = Stock.from_json(str(tmp_path / "placements.json"))
    assert again.size == st.size and len(again.outline) == 5 and [c for _, c in again.exclusions] == [True, False]
