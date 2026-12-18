"""Minimal SVG reader/writer: enough geometry to build nesting masks, and a writer that re-emits each part's
original elements under one affine transform, so the nested output keeps the exact source curves."""
import copy
import math
import re
import xml.etree.ElementTree as ET

import numpy as np

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
for _p, _u in (("", SVG_NS), ("xlink", XLINK_NS),
               ("inkscape", "http://www.inkscape.org/namespaces/inkscape"),
               ("sodipodi", "http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd")):
    ET.register_namespace(_p, _u)

PX_MM = 25.4 / 96
UNIT_MM = {"mm": 1.0, "cm": 10.0, "in": 25.4, "pt": 25.4 / 72, "pc": 25.4 / 6, "px": PX_MM, "q": 0.25}
NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
SKIP = {"defs", "clipPath", "mask", "symbol", "marker", "pattern", "metadata", "title", "desc", "style",
        "linearGradient", "radialGradient", "filter", "namedview", "script", "font"}
PRESENTATION = {"fill", "fill-rule", "fill-opacity", "stroke", "stroke-width", "stroke-opacity", "stroke-linecap",
                "stroke-linejoin", "stroke-miterlimit", "stroke-dasharray", "opacity", "style", "color", "class",
                "font-family", "font-size", "font-weight", "vector-effect"}


def _tag(el):
    return el.tag.rsplit("}", 1)[-1] if isinstance(el.tag, str) else ""


def length_mm(s):
    """'210mm' -> 210.0; unitless means px. None for missing or percentage lengths."""
    if s is None:
        return None
    m = re.fullmatch(r"\s*(" + NUM.pattern + r")\s*([a-zA-Z%]*)\s*", s)
    if not m or m.group(2) == "%":
        return None
    return float(m.group(1)) * UNIT_MM.get(m.group(2).lower() or "px", PX_MM)


def parse_transform(s):
    M = np.eye(3)
    for name, args in re.findall(r"([a-zA-Z]+)\s*\(([^)]*)\)", s or ""):
        v = [float(t) for t in NUM.findall(args)]
        T = np.eye(3)
        if name == "matrix":
            T = np.array([[v[0], v[2], v[4]], [v[1], v[3], v[5]], [0, 0, 1]])
        elif name == "translate":
            T[0, 2], T[1, 2] = v[0], (v[1] if len(v) > 1 else 0.0)
        elif name == "scale":
            T[0, 0], T[1, 1] = v[0], (v[1] if len(v) > 1 else v[0])
        elif name == "rotate":
            T = rot3(v[0])
            if len(v) == 3:
                T = translate3(v[1], v[2]) @ T @ translate3(-v[1], -v[2])
        elif name == "skewX":
            T[0, 1] = math.tan(math.radians(v[0]))
        elif name == "skewY":
            T[1, 0] = math.tan(math.radians(v[0]))
        M = M @ T
    return M


def rot3(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def translate3(x, y):
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1.0]])


# ---------------------------------------------------------------- path data

class _Scan:
    CMDS = set("MmZzLlHhVvCcSsQqTtAa")

    def __init__(self, d):
        self.d, self.i = d, 0

    def _skip(self):
        while self.i < len(self.d) and self.d[self.i] in " \t\r\n,":
            self.i += 1

    def done(self):
        self._skip()
        return self.i >= len(self.d)

    def at_cmd(self):
        self._skip()
        return self.i < len(self.d) and self.d[self.i] in self.CMDS

    def cmd(self):
        self.i += 1
        return self.d[self.i - 1]

    def num(self):
        self._skip()
        m = NUM.match(self.d, self.i)
        if not m:
            raise ValueError("bad path data near %r" % self.d[self.i:self.i + 20])
        self.i = m.end()
        return float(m.group())

    def flag(self):
        self._skip()
        c = self.d[self.i:self.i + 1]
        if c not in ("0", "1"):
            raise ValueError("bad arc flag near %r" % self.d[self.i:self.i + 20])
        self.i += 1
        return c == "1"


def arc_to_cubics(p0, rx, ry, phi, large, sweep, p1):
    """SVG elliptical arc (endpoint form) -> cubic segments, each spanning at most 45 degrees (radial error < 5e-6 r)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    if np.allclose(p0, p1):
        return []
    rx, ry = abs(rx), abs(ry)
    if rx == 0 or ry == 0:
        return [("L", p0, p1)]
    c, s = math.cos(math.radians(phi)), math.sin(math.radians(phi))
    dx, dy = (p0 - p1) / 2
    x1, y1 = c * dx + s * dy, -s * dx + c * dy
    lam = x1 * x1 / (rx * rx) + y1 * y1 / (ry * ry)
    if lam > 1:
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx * rx * ry * ry - rx * rx * y1 * y1 - ry * ry * x1 * x1
    den = rx * rx * y1 * y1 + ry * ry * x1 * x1
    co = math.sqrt(max(0.0, num / den)) if den else 0.0
    if large == sweep:
        co = -co
    cxp, cyp = co * rx * y1 / ry, -co * ry * x1 / rx
    cx, cy = c * cxp - s * cyp + (p0[0] + p1[0]) / 2, s * cxp + c * cyp + (p0[1] + p1[1]) / 2

    def ang(ux, uy, vx, vy):
        return math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)
    t1 = ang(1, 0, (x1 - cxp) / rx, (y1 - cyp) / ry)
    dt = ang((x1 - cxp) / rx, (y1 - cyp) / ry, (-x1 - cxp) / rx, (-y1 - cyp) / ry)
    if not sweep and dt > 0:
        dt -= 2 * math.pi
    elif sweep and dt < 0:
        dt += 2 * math.pi
    n = max(1, math.ceil(abs(dt) / (math.pi / 4) - 1e-9))
    d = dt / n
    k = 4 / 3 * math.tan(d / 4)

    def pt(t):
        return np.array([cx + rx * math.cos(t) * c - ry * math.sin(t) * s, cy + rx * math.cos(t) * s + ry * math.sin(t) * c])

    def der(t):
        return np.array([-rx * math.sin(t) * c - ry * math.cos(t) * s, -rx * math.sin(t) * s + ry * math.cos(t) * c])
    out, prev = [], p0
    for i in range(n):
        a, b = t1 + i * d, t1 + (i + 1) * d
        e = p1 if i == n - 1 else pt(b)
        out.append(("C", prev, prev + k * der(a), e - k * der(b), e))
        prev = e
    return out


def parse_path(d):
    """Path data -> list of (segments, closed). Segments are ('L', p0, p1), ('Q', p0, c, p1) or ('C', p0, c1, c2, p1)."""
    sc = _Scan(d)
    subs, segs = [], None
    cur, start = np.zeros(2), np.zeros(2)
    cmd, last_c, last_q = None, None, None
    while not sc.done():
        if sc.at_cmd():
            cmd = sc.cmd()
        elif cmd is None:
            raise ValueError("path data must start with a command")
        rel, C = cmd.islower(), cmd.upper()
        base = cur.copy() if rel else np.zeros(2)

        def P():
            x = sc.num()
            return base + (x, sc.num())
        if C == "Z":
            if segs is not None:
                if not np.allclose(cur, start):
                    segs.append(("L", cur.copy(), start.copy()))
                subs[-1][1] = True
            cur, segs, cmd, last_c, last_q = start.copy(), None, None, None, None
            continue
        if C == "M":
            cur = start = P()
            segs = []
            subs.append([segs, False])
            cmd = "l" if rel else "L"
            last_c = last_q = None
            continue
        if segs is None:                                    # drawing right after Z: new subpath at the start point
            start = cur.copy()
            segs = []
            subs.append([segs, False])
        nc = nq = None
        if C == "L":
            p = P()
            segs.append(("L", cur, p))
        elif C == "H":
            x = sc.num()
            p = np.array([cur[0] + x if rel else x, cur[1]])
            segs.append(("L", cur, p))
        elif C == "V":
            y = sc.num()
            p = np.array([cur[0], cur[1] + y if rel else y])
            segs.append(("L", cur, p))
        elif C in "CS":
            c1 = P() if C == "C" else (2 * cur - last_c if last_c is not None else cur.copy())
            c2 = P()
            p = P()
            segs.append(("C", cur, c1, c2, p))
            nc = c2
        elif C in "QT":
            q = P() if C == "Q" else (2 * cur - last_q if last_q is not None else cur.copy())
            p = P()
            segs.append(("Q", cur, q, p))
            nq = q
        elif C == "A":
            rx, ry, phi = sc.num(), sc.num(), sc.num()
            large, sweep = sc.flag(), sc.flag()
            p = P()
            segs.extend(arc_to_cubics(cur, rx, ry, phi, large, sweep, p))
        cur, last_c, last_q = p, nc, nq
    return [(s, closed) for s, closed in subs if s]


def _f(el, name, default=0.0):
    v = el.get(name)
    if v is None:
        return default
    m = NUM.match(v.strip())
    return float(m.group()) if m else default


def _ellipse_d(cx, cy, rx, ry):
    return "M%r,%r A%r,%r 0 1 0 %r,%r A%r,%r 0 1 0 %r,%r Z" % (cx + rx, cy, rx, ry, cx - rx, cy, rx, ry, cx + rx, cy)


def element_subpaths(el):
    t = _tag(el)
    if t == "path":
        return parse_path(el.get("d", ""))
    if t == "rect":
        x, y, w, h = _f(el, "x"), _f(el, "y"), _f(el, "width"), _f(el, "height")
        if w <= 0 or h <= 0:
            return []
        rx, ry = el.get("rx"), el.get("ry")
        rx, ry = (_f(el, "rx") if rx else None), (_f(el, "ry") if ry else None)
        rx, ry = (rx if rx is not None else ry or 0.0), (ry if ry is not None else rx or 0.0)
        rx, ry = min(rx, w / 2), min(ry, h / 2)
        if rx <= 0 or ry <= 0:
            return parse_path("M%r,%r h%r v%r h%r Z" % (x, y, w, h, -w))
        return parse_path("M%r,%r H%r A%r,%r 0 0 1 %r,%r V%r A%r,%r 0 0 1 %r,%r H%r A%r,%r 0 0 1 %r,%r V%r A%r,%r 0 0 1 %r,%r Z" % (
            x + rx, y, x + w - rx, rx, ry, x + w, y + ry, y + h - ry, rx, ry, x + w - rx, y + h,
            x + rx, rx, ry, x, y + h - ry, y + ry, rx, ry, x + rx, y))
    if t == "circle":
        r = _f(el, "r")
        return parse_path(_ellipse_d(_f(el, "cx"), _f(el, "cy"), r, r)) if r > 0 else []
    if t == "ellipse":
        rx, ry = _f(el, "rx"), _f(el, "ry")
        return parse_path(_ellipse_d(_f(el, "cx"), _f(el, "cy"), rx, ry)) if rx > 0 and ry > 0 else []
    if t == "line":
        return parse_path("M%r,%r L%r,%r" % (_f(el, "x1"), _f(el, "y1"), _f(el, "x2"), _f(el, "y2")))
    if t in ("polyline", "polygon"):
        v = [float(n) for n in NUM.findall(el.get("points", ""))]
        if len(v) < 4:
            return []
        d = "M" + " L".join("%r,%r" % (v[i], v[i + 1]) for i in range(0, len(v) - 1, 2))
        return parse_path(d + (" Z" if t == "polygon" else ""))
    return []


def _hidden(el):
    style = el.get("style", "")
    return el.get("display") == "none" or re.search(r"display\s*:\s*none", style) is not None


# ---------------------------------------------------------------- parts

def flatten(segs, tol):
    """Segments -> polyline (N x 2) with chord error <= tol."""
    out = [segs[0][1][None, :]]
    for s in segs:
        if s[0] == "L":
            out.append(s[2][None, :])
            continue
        if s[0] == "C":
            p0, c1, c2, p3 = s[1:]
            D = max(np.linalg.norm(p0 - 2 * c1 + c2), np.linalg.norm(c1 - 2 * c2 + p3))
            n = max(1, math.ceil(math.sqrt(0.75 * D / tol))) if D > 0 else 1
            t = np.linspace(0, 1, n + 1)[1:, None]
            out.append((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * p3)
        else:
            p0, c, p2 = s[1:]
            D = np.linalg.norm(p0 - 2 * c + p2)
            n = max(1, math.ceil(math.sqrt(D / (4 * tol)))) if D > 0 else 1
            t = np.linspace(0, 1, n + 1)[1:, None]
            out.append((1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t ** 2 * p2)
    return np.vstack(out)


class Part:
    """One input SVG = one rigid part. `subpaths` are in millimetres (source user units mapped by `root_matrix`)."""

    def __init__(self, path, user_unit_mm=None):
        self.path = path
        self.tree = ET.parse(path)
        self.root = self.tree.getroot()
        if _tag(self.root) != "svg":
            raise ValueError("%s: not an SVG document" % path)
        self.root_matrix = self._root_matrix(user_unit_mm)
        vb = [float(v) for v in NUM.findall(self.root.get("viewBox", ""))]
        if len(vb) == 4 and vb[2] > 0 and vb[3] > 0:
            self.size = (vb[2] * self.root_matrix[0, 0], vb[3] * self.root_matrix[1, 1])   # document size in mm
        else:
            w, h = length_mm(self.root.get("width")), length_mm(self.root.get("height"))
            self.size = (w, h) if w and h else None
        self.subpaths = []
        self.skipped = set()
        self._walk(self.root, self.root_matrix, top=True)
        if not self.subpaths:
            raise ValueError("%s: no geometry found" % path)

    def _root_matrix(self, user_unit_mm):
        r = self.root
        vb = [float(v) for v in NUM.findall(r.get("viewBox", ""))]
        if user_unit_mm is not None:
            s = (user_unit_mm, user_unit_mm)
        elif len(vb) == 4 and vb[2] > 0 and vb[3] > 0:
            w, h = length_mm(r.get("width")), length_mm(r.get("height"))
            sx, sy = (w / vb[2] if w else None), (h / vb[3] if h else None)
            s = (sx or sy or PX_MM, sy or sx or PX_MM)
        else:
            s = (PX_MM, PX_MM)
        tx, ty = (-vb[0], -vb[1]) if len(vb) == 4 else (0.0, 0.0)
        return np.diag([s[0], s[1], 1.0]) @ translate3(tx, ty)

    def _walk(self, el, M, top=False):
        t = _tag(el)
        if not top:
            if t in SKIP or _hidden(el):
                return
            M = M @ parse_transform(el.get("transform"))
        if t in ("text", "image", "use", "foreignObject"):
            self.skipped.add(t)
            return
        for segs, closed in element_subpaths(el):
            self.subpaths.append(([_xf_seg(s, M) for s in segs], closed))
        for ch in el:
            self._walk(ch, M)

    def polylines(self, tol):
        """[(N x 2 mm points, closed)] flattened with chord error <= tol."""
        return [(flatten(s, tol), c) for s, c in self.subpaths]


def _xf_seg(s, M):
    A, b = M[:2, :2], M[:2, 2]
    return (s[0],) + tuple(A @ p + b for p in s[1:])


# ---------------------------------------------------------------- output

_URL = re.compile(r"url\(\s*#([^)\s]+)\s*\)")


def _relabel(els, prefix):
    ids = {}
    for top in els:
        for e in top.iter():
            if e.get("id"):
                ids[e.get("id")] = prefix + e.get("id")
    for top in els:
        for e in top.iter():
            for k, v in list(e.attrib.items()):
                if k == "id":
                    e.set(k, ids[v])
                elif k.endswith("href") and v.startswith("#") and v[1:] in ids:
                    e.set(k, "#" + ids[v[1:]])
                elif "url(" in v:
                    e.set(k, _URL.sub(lambda m: "url(#%s)" % ids.get(m.group(1), m.group(1)), v))


def matrix_attr(M):
    return "matrix(%s)" % " ".join("%.9g" % v for v in (M[0, 0], M[1, 0], M[0, 1], M[1, 1], M[0, 2], M[1, 2]))


def write_sheet(path, width_mm, height_mm, items, outline=False, stock=None):
    """items: [(Part, 3x3 placement matrix in mm, label)]. Each part's original elements are copied verbatim
    into a <g> whose transform is placement @ part.root_matrix. outline: draw the sheet (the stock's outline and
    exclusions for an irregular stock)."""
    root = ET.Element("{%s}svg" % SVG_NS, {"version": "1.1", "width": "%.6gmm" % width_mm, "height": "%.6gmm" % height_mm,
                                           "viewBox": "0 0 %.6g %.6g" % (width_mm, height_mm)})
    if outline and stock is not None and stock.irregular:
        g = ET.SubElement(root, "{%s}g" % SVG_NS, {"id": "sheet", "fill": "none", "stroke": "#999", "stroke-width": "0.2"})
        for pid, d, closed in stock.svg_paths():
            extra = {"fill": "#999", "fill-opacity": "0.25"} if closed and pid != "sheet-outline" else {}
            ET.SubElement(g, "{%s}path" % SVG_NS, dict(id=pid, d=d, **extra))
    elif outline:
        ET.SubElement(root, "{%s}rect" % SVG_NS, {"id": "sheet", "x": "0", "y": "0", "width": "%.6g" % width_mm,
                                                  "height": "%.6g" % height_mm, "fill": "none", "stroke": "#999", "stroke-width": "0.2"})
    for i, (part, M, label) in enumerate(items):
        attrs = {k: v for k, v in part.root.attrib.items() if k in PRESENTATION}
        attrs.update({"id": "part%d" % (i + 1), "transform": matrix_attr(M @ part.root_matrix)})
        attrs["{http://www.inkscape.org/namespaces/inkscape}label"] = label
        g = ET.SubElement(root, "{%s}g" % SVG_NS, attrs)
        kids = [copy.deepcopy(c) for c in part.root if _tag(c) not in ("metadata", "namedview", "title")]
        _relabel(kids, "p%d-" % (i + 1))
        g.extend(kids)
    ET.indent(root, space=" ")
    ET.ElementTree(root).write(path, xml_declaration=True, encoding="utf-8")
