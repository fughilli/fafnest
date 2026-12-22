#!/usr/bin/env python3
"""Render animations from fafnest --trace files.

    fafnest parts/*.svg --sheet 8x30 --units in --trace trace.json
    python3 tools/animate.py trace.json -o media/lamp        # -> lamp-search.mp4/.gif, lamp-build.mp4/.gif
    python3 tools/animate.py --chain job1.json job2.json job3.json -o media/reuse   # -> reuse-chain.mp4/.gif

search: the best nest so far, morphing between successive improvements (parts glide and rotate about their
        centroids), with the real search clock and counters.
build:  the final nest assembled in placement order, each part sliding in against the packing direction.
chain:  stock reuse: several jobs, each nested into what the one before left (its remnant-N.json); every job
        searches, settles, shows the largest free rectangle, and is cut out of the stock before the next.
singulate: with --singulation placements.json (from a --singulate run): the final nest, the relief chords
        cut in travel order, then the skeleton dropping out as scrap while the remnant kept for reuse stays.

    fafnest parts/*.svg --sheet-svg offcut.svg --objective remnant --singulate --trace trace.json -o job
    python3 tools/animate.py trace.json --singulation job/placements.json -o media/offcut   # offcut-singulate.mp4/.gif

Sheets of any shape are drawn from the trace's stock (outline, holes, exclusions, earlier cuts). With
--objective remnant the largest free rectangle is shown too (--free-rect forces it on or off).

Needs rsvg-convert (librsvg) and ffmpeg on PATH."""
import argparse
import colorsys
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

BG, SHEET, MARGIN_LINE, TEXT = "#16181d", "#262a33", "#3a404c", "#c9d1d9"
CHORD, SCRAP, SCRAP_LINE = "#ff8a3d", "#3d4456", "#6b748c"
CUT, CUT_LINE, FREE = "#121317", "#4a3a33", "#5ac878"


def path_d(p, closed):
    return "M" + " L".join("%.2f,%.2f" % (x, y) for x, y in p) + (" Z" if closed else "")


def stock_svg(stock, W, H, m):
    """The stock's own drawing, in sheet mm: outline filled, closed exclusions cut out, open ones as lines."""
    if stock is None or (len(stock["outline_mm"]) == 4 and not stock["exclude_mm"] and not stock["lines_mm"]
                         and sorted(map(tuple, stock["outline_mm"])) == sorted([(0, 0), (W, 0), (W, H), (0, H)])):
        return ('<rect width="%g" height="%g" rx="2" fill="%s"/>'
                '<rect x="%g" y="%g" width="%g" height="%g" fill="none" stroke="%s" stroke-width="0.6" stroke-dasharray="3 3"/>'
                % (W, H, SHEET, m, m, W - 2 * m, H - 2 * m, MARGIN_LINE))
    out = ['<path d="%s" fill="%s" stroke="%s" stroke-width="0.6"/>' % (path_d(stock["outline_mm"], True), SHEET, MARGIN_LINE)]
    if stock["exclude_mm"]:
        out.append('<path d="%s" fill="%s" fill-rule="nonzero" stroke="%s" stroke-width="0.35"/>'
                   % (" ".join(path_d(p, True) for p in stock["exclude_mm"]), CUT, CUT_LINE))
    if stock["lines_mm"]:
        out.append('<path d="%s" fill="none" stroke="%s" stroke-width="0.6"/>' % (" ".join(path_d(p, False) for p in stock["lines_mm"]), CUT_LINE))
    return "".join(out)


def free_svg(r, opacity=1.0):
    if not r or r[2] <= 0 or r[3] <= 0:
        return ""
    x, y, w, h = r
    fs = max(8.0, min(w, h) * 0.09)
    return ('<g opacity="%.3f"><rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="%s" fill-opacity="0.13" stroke="%s" stroke-width="1" stroke-dasharray="5 3"/>'
            '<text x="%.2f" y="%.2f" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="%.1f" fill="%s">%.0f × %.0f mm free</text></g>'
            % (opacity, x, y, w, h, FREE, FREE, x + w / 2, y + h / 2 + fs * 0.35, fs, FREE, w, h))


def area(p):
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(p, p[1:] + p[:1]))) / 2


def color(i):
    r, g, b = colorsys.hsv_to_rgb((i * 0.618034) % 1, 0.55, 0.95)
    return "#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255))


def shape_defs(shapes):
    """<defs> with one group per shape: translucent fill (outline minus holes, even-odd) + outline strokes."""
    out, cent = [], []
    for i, s in enumerate(shapes):
        closed = sorted([p["pts"] for p in s["polylines"] if p["closed"] and len(p["pts"]) >= 3], key=lambda p: -area(p))
        d = lambda p, z: "M" + " L".join("%.2f,%.2f" % (x, y) for x, y in p) + (" Z" if z else "")
        fill = ""
        if closed:
            a0 = area(closed[0])
            rings = [closed[0]] + [p for p in closed[1:] if area(p) < 0.98 * a0]
            fill = '<path d="%s" fill="%s" fill-opacity="0.28" fill-rule="evenodd"/>' % (" ".join(d(p, True) for p in rings), color(i))
            xs, ys = zip(*closed[0])
            cent.append(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2))
        else:
            pts = [q for p in s["polylines"] for q in p["pts"]]
            cent.append((sum(q[0] for q in pts) / len(pts), sum(q[1] for q in pts) / len(pts)))
        strokes = "".join('<path d="%s"/>' % d(p["pts"], p["closed"]) for p in s["polylines"])
        out.append('<g id="s%d">%s<g fill="none" stroke="%s" stroke-width="0.45" stroke-linejoin="round">%s</g></g>' % (i, fill, color(i), strokes))
    return "<defs>%s</defs>" % "".join(out), cent


class Canvas:
    """Sheet layout on the frame: tall sheets are shown rotated to landscape; multiple sheets stack."""

    def __init__(self, sheet, nsheets, width, hud):
        self.W, self.H = sheet
        self.rot = self.H > self.W
        lw, lh = (self.H, self.W) if self.rot else (self.W, self.H)
        self.gap = 0.04 * lh
        self.pad = 24
        self.k = (width - 2 * self.pad) / lw
        self.n = nsheets
        self.width = width
        self.hud = hud
        self.height = int(round(hud + 2 * self.pad + self.k * (nsheets * lh + (nsheets - 1) * self.gap)))
        self.lh = lh

    def sheet_xf(self, k):
        """SVG transform mapping sheet k's mm coordinates into the frame."""
        oy = self.hud + self.pad + self.k * k * (self.lh + self.gap)
        if self.rot:   # sheet (x, y) -> frame (y, W - x): packing direction (toward y = 0) points left
            return "translate(%.3f %.3f) scale(%.6f) matrix(0 -1 1 0 0 %.6f)" % (self.pad, oy, self.k, self.W)
        return "translate(%.3f %.3f) scale(%.6f)" % (self.pad, oy, self.k)

    def frame(self, defs, items, hud_text, m, stock=None, free=None, overlay=""):
        """items: (sheet, shape, matrix[, opacity]); free: (sheet, rect, opacity) drawn over the parts;
        overlay: extra SVG in sheet 0's frame (cut-out effects)."""
        out = ['<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="%d" height="%d">' % (self.width, self.height),
               defs, '<rect width="100%%" height="100%%" fill="%s"/>' % BG]
        art = stock_svg(stock, self.W, self.H, m)
        for k in range(self.n):
            out.append('<g transform="%s">%s</g>' % (self.sheet_xf(k), art))
        for it in items:
            sheet, shape, M = it[:3]
            op = ' opacity="%.3f"' % it[3] if len(it) > 3 and it[3] < 1 else ""
            out.append('<g transform="%s"%s><use xlink:href="#s%d" transform="matrix(%s)"/></g>'
                       % (self.sheet_xf(sheet), op, shape, " ".join("%.5f" % v for v in M)))
        if overlay:
            out.append('<g transform="%s">%s</g>' % (self.sheet_xf(0), overlay))
        if free:
            out.append('<g transform="%s">%s</g>' % (self.sheet_xf(free[0]), free_svg(free[1], free[2])))
        out.append('<text x="%d" y="%d" font-family="Helvetica, Arial, sans-serif" font-size="%d" fill="%s">%s</text>'
                   % (self.pad, int(self.hud * 0.7), int(self.hud * 0.42), TEXT, hud_text))
        out.append("</svg>")
        return "".join(out)


def decompose(M, c):
    """matrix [a b c d e f] -> (angle rad, position of the shape-local point c)."""
    a, b, cc, d, e, f = M
    return math.atan2(b, a), (a * c[0] + cc * c[1] + e, b * c[0] + d * c[1] + f)


def compose(ang, pos, c):
    ca, sa = math.cos(ang), math.sin(ang)
    return [ca, sa, -sa, ca, pos[0] - (ca * c[0] - sa * c[1]), pos[1] - (sa * c[0] + ca * c[1])]


def ease(t):
    return t * t * (3 - 2 * t)


def lerp_angle(a, b, t):
    d = (b - a + math.pi) % (2 * math.pi) - math.pi
    return a + d * t


def hud(t, ev, sheets, reach):
    return "fafnest  ·  t = %.2f s  ·  %s nests  ·  %d sheet%s  ·  %.0f mm" % (t, format(ev, ","), sheets, "" if sheets == 1 else "s", reach)


def search_frames(tr, cent, tween, hold, end_hold):
    fr = tr["frames"]
    out = []
    for k, f in enumerate(fr):
        items = [(it["sheet"], it["shape"], it["matrix"]) for it in f["items"]]
        if k > 0:
            p = fr[k - 1]
            for j in range(1, tween):
                t = ease(j / tween)
                its = []
                for a, b in zip(p["items"], f["items"]):
                    c = cent[b["shape"]]
                    if a["sheet"] != b["sheet"]:
                        its.append((b["sheet"] if t > 0.5 else a["sheet"], b["shape"], b["matrix"] if t > 0.5 else a["matrix"]))
                        continue
                    (aa, ap), (ba, bp) = decompose(a["matrix"], c), decompose(b["matrix"], c)
                    pos = (ap[0] + (bp[0] - ap[0]) * t, ap[1] + (bp[1] - ap[1]) * t)
                    its.append((b["sheet"], b["shape"], compose(lerp_angle(aa, ba, t), pos, c)))
                tt = p["t"] + (f["t"] - p["t"]) * t
                ev = int(p["evaluated"] + (f["evaluated"] - p["evaluated"]) * t)
                out.append((its, hud(tt, ev, f["sheets"], p["reach_mm"] + (f["reach_mm"] - p["reach_mm"]) * t), None))
        for _ in range(end_hold if k == len(fr) - 1 else hold):
            out.append((items, hud(f["t"], f["evaluated"], f["sheets"], f["reach_mm"]), (f["sheets"] - 1, f.get("free_rect_mm"), 1.0)))
    return out


def build_frames(tr, cent, travel, stagger, end_hold):
    f = tr["frames"][-1]
    W, H = tr["sheet_mm"]
    order = sorted(f["items"], key=lambda it: it["step"])
    total = (len(order) - 1) * stagger + travel + end_hold
    out = []
    for n in range(total):
        its = []
        for k, it in enumerate(order):
            t = (n - k * stagger) / travel
            if t <= 0:
                continue
            t = min(t, 1.0)
            ang, pos = decompose(it["matrix"], cent[it["shape"]])
            dist = (1 - ease(t)) * (H * 1.05)            # arrive from beyond the far edge, against the packing direction
            its.append((it["sheet"], it["shape"], compose(ang, (pos[0], pos[1] + dist), cent[it["shape"]])))
        placed = sum(1 for k in range(len(order)) if n - k * stagger >= travel)
        done = n >= (len(order) - 1) * stagger + travel
        fr = (f["sheets"] - 1, f.get("free_rect_mm"), min(1.0, (n - (len(order) - 1) * stagger - travel) / 15)) if done else None
        out.append((its, "fafnest  ·  placing %d / %d  ·  best of %s nests in %.2f s" % (placed, len(order), format(f["evaluated"], ","), f["t"]), fr))
    return out


def chain_frames(traces, cents, tween, hold, settle, cut):
    """Stock reuse: per job, its search (short holds), a settle on the result with the free rectangle, then the
    parts are cut out (they darken into holes) and the next job, whose stock already has those holes, begins."""
    out = []
    for j, (tr, cent) in enumerate(zip(traces, cents)):
        pre = "job %d / %d  ·  " % (j + 1, len(traces))
        fr = tr["frames"]
        for _ in range(20):   # the stock as this job finds it
            out.append((j, [], pre + "%d parts to nest into what is left" % len(fr[-1]["items"]), None))
        for k, f in enumerate(fr):
            items = [(it["sheet"], it["shape"], it["matrix"]) for it in f["items"]]
            if k > 0:
                p = fr[k - 1]
                for i in range(1, tween):
                    t = ease(i / tween)
                    its = []
                    for a, b in zip(p["items"], f["items"]):
                        c = cent[b["shape"]]
                        (aa, ap), (ba, bp) = decompose(a["matrix"], c), decompose(b["matrix"], c)
                        its.append((b["sheet"], b["shape"], compose(lerp_angle(aa, ba, t), (ap[0] + (bp[0] - ap[0]) * t, ap[1] + (bp[1] - ap[1]) * t), c)))
                    out.append((j, its, pre + "searching  ·  %s nests" % format(int(p["evaluated"] + (f["evaluated"] - p["evaluated"]) * t), ","), None))
            for _ in range(hold):
                out.append((j, items, pre + "searching  ·  %s nests" % format(f["evaluated"], ","), (f["sheets"] - 1, f.get("free_rect_mm"), 0.55)))
        last = fr[-1]
        items = [(it["sheet"], it["shape"], it["matrix"]) for it in last["items"]]
        r = last.get("free_rect_mm")
        msg = pre + "%d parts placed in %.1f s  ·  largest free rectangle %.0f × %.0f mm" % (len(items), last["t"], r[2], r[3]) if r else pre + "done"
        for _ in range(settle):
            out.append((j, items, msg, (last["sheets"] - 1, r, 1.0)))
        if j + 1 < len(traces):
            for i in range(cut):   # cut out: the parts fade, the holes they leave stay (next job's stock has them)
                t = ease((i + 1) / cut)
                out.append((j, [it + (1 - t,) for it in items], pre + "cut", (last["sheets"] - 1, r, 1 - t), t))
    return out


def singulate_frames(tr, cent, sing, hold=30, draw=90, split=20, drop=75, settle=90):
    """The final nest; the chords cut one after another (travel order); the scrap pieces show, then drop out of
    the sheet in a sweep, leaving the parts and the remnant kept for reuse."""
    f = tr["frames"][-1]
    items = [(it["sheet"], it["shape"], it["matrix"]) for it in f["items"]]
    chords, scrap, rem = sing["chords_mm"], sing.get("scrap_mm") or [], sing.get("remnant_mm")
    if not scrap:
        sys.exit("placements.json has no scrap outlines: rerun with a fafnest that writes singulation.scrap_mm")
    cen = [(sum(q[0] for q in r) / len(r), sum(q[1] for q in r) / len(r)) for r in scrap]
    W, H = tr["sheet_mm"]
    rot = H > W   # landscape frame: the sweep runs along the sheet's long side
    key = [c[1] if rot else c[0] for c in cen]
    lo, hi = min(key), max(key)
    delay = [0.75 * (k - lo) / max(hi - lo, 1e-9) for k in key]
    n = len(chords)
    total = sing["length_mm"]
    lens = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in chords]
    rem_area = sing.get("remnant_area_mm2", 0) / 100

    def chord_svg(upto, op=1.0):
        out = []
        for i, (a, b) in enumerate(chords):
            t = min(1.0, max(0.0, upto - i))
            if t <= 0:
                break
            ex, ey = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
            out.append("M%.2f,%.2f L%.2f,%.2f" % (a[0], a[1], ex, ey))
        return '<path d="%s" fill="none" stroke="%s" stroke-width="1.1" stroke-linecap="round" opacity="%.3f"/>' % (" ".join(out), CHORD, op) if out else ""

    def rem_svg(op):
        if not rem or op <= 0:
            return ""
        xs, ys = zip(*rem)
        fs = max(8.0, min(max(xs) - min(xs), max(ys) - min(ys)) * 0.09)
        return ('<g opacity="%.3f"><path d="%s" fill="%s" fill-opacity="0.13" stroke="%s" stroke-width="1" stroke-dasharray="5 3"/>'
                '<text x="%.2f" y="%.2f" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="%.1f" fill="%s">kept for reuse: %.0f cm²</text></g>'
                % (op, path_d(rem, True), FREE, FREE, (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2 + fs * 0.35, fs, FREE, rem_area))

    out = []
    for _ in range(hold):
        out.append((items, "fafnest  ·  %d parts nested  ·  the skeleton around them hooks into the notches" % len(items), None, ""))
    for k in range(draw):
        upto = (k + 1) / draw * (n + 1)
        done = sum(lens[: int(min(upto, n))])
        out.append((items, "singulation  ·  %d / %d relief chords  ·  %.0f mm of cutting" % (min(int(upto), n), n, done), None, chord_svg(upto)))
    for k in range(split):
        t = ease((k + 1) / split)
        pcs = "".join('<path d="%s" fill="%s" fill-opacity="%.3f" stroke="%s" stroke-opacity="%.3f" stroke-width="0.4"/>' % (
            path_d(r, True), SCRAP, t, SCRAP_LINE, t) for r in scrap)
        out.append((items, "singulation  ·  the skeleton is now %d separate pieces, none over %.0f mm" % (len(scrap), sing["largest_scrap_mm"]), None, pcs + chord_svg(n + 1)))
    for k in range(drop):
        tt = (k + 1) / drop
        holes, pcs = [], []
        for r, c, d0 in zip(scrap, cen, delay):
            u = min(1.0, max(0.0, (tt - d0) / 0.25))
            e = u * u
            if u > 0:
                holes.append('<path d="%s" fill="%s" fill-opacity="%.3f"/>' % (path_d(r, True), BG, min(1.0, u * 1.5)))
            if u < 1:
                s_ = 1 - 0.25 * e
                pcs.append('<path d="%s" transform="translate(%.3f %.3f) scale(%.4f) translate(%.3f %.3f)" fill="%s" fill-opacity="%.3f" stroke="%s" stroke-opacity="%.3f" stroke-width="0.35"/>'
                           % (path_d(r, True), c[0], c[1], s_, -c[0], -c[1], SCRAP, 1 - e, SCRAP_LINE, 1 - e))
        gone = sum(1 for d0 in delay if tt - d0 >= 0.25)
        out.append((items, "drop  ·  %d / %d scrap pieces fall through; the parts lift out" % (gone, len(scrap)), None,
                    "".join(holes) + "".join(pcs) + chord_svg(n + 1, max(0.0, 1 - 2 * tt))))
    holes = "".join('<path d="%s" fill="%s"/>' % (path_d(r, True), BG) for r in scrap)
    for k in range(settle):
        out.append((items, "%d chords, %.0f mm  ·  %d scrap pieces ≤ %.0f mm  ·  the remnant stays whole" % (n, total, len(scrap), sing["largest_scrap_mm"]),
                    None, holes + rem_svg(ease(min(1.0, (k + 1) / 20)))))
    return out


def render(name, frames, canvas, defs, margin, fps, out, gif_width, stock=None, show_free=False):
    """frames: (items, hud, free) for one trace (defs/stock fixed), or for --chain (job, items, hud, free[, cut t])
    with defs, stock and margin per job."""
    tmp = tempfile.mkdtemp(prefix="fafnest-anim-")
    try:
        def one(k):
            svg = os.path.join(tmp, "f%05d.svg" % k)
            f = frames[k]
            if isinstance(f[0], int):    # chain
                j, items, text, free = f[:4]
                over = ""
                if len(f) > 4:   # cutting: the next stock's holes darken in under the fading parts
                    nxt = stock[j + 1]
                    over = '<path d="%s" fill="%s" fill-opacity="%.3f" stroke="%s" stroke-opacity="%.3f" stroke-width="0.35"/>' % (
                        " ".join(path_d(p, True) for p in nxt["exclude_mm"][len(stock[j]["exclude_mm"]):]), CUT, f[4], CUT_LINE, f[4])
                    svg_text = canvas.frame(defs[j], [], text, margin[j], stock[j], free, over)
                    svg_text = svg_text.replace("</svg>", "".join(
                        '<g transform="%s" opacity="%.3f"><use xlink:href="#s%d" transform="matrix(%s)"/></g>' % (canvas.sheet_xf(it[0]), it[3], it[1], " ".join("%.5f" % v for v in it[2]))
                        for it in items) + "</svg>")
                else:
                    svg_text = canvas.frame(defs[j], items, text, margin[j], stock[j], free if show_free else None)
            else:
                svg_text = canvas.frame(defs, f[0], f[1], margin, stock, f[2] if show_free else None, f[3] if len(f) > 3 else "")
            with open(svg, "w") as fh:
                fh.write(svg_text)
            subprocess.run(["rsvg-convert", "-b", BG, "-o", os.path.join(tmp, "f%05d.png" % k), svg], check=True)
            os.remove(svg)
        with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
            list(ex.map(one, range(len(frames))))
        pattern = os.path.join(tmp, "f%05d.png")
        mp4, gif = "%s-%s.mp4" % (out, name), "%s-%s.gif" % (out, name)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", pattern, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-crf", "20", mp4], check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", pattern, "-vf",
                        "fps=%d,scale=%d:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=sierra2_4a" % (min(fps, 25), gif_width),
                        gif], check=True)
        print("%s: %d frames -> %s, %s" % (name, len(frames), mp4, gif))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", nargs="?")
    ap.add_argument("--chain", nargs="+", metavar="TRACE", help="stock reuse: traces of successive jobs, each nested into the last one's remnant")
    ap.add_argument("--free-rect", choices=("on", "off"), help="show the largest free rectangle (default: on with --objective remnant)")
    ap.add_argument("-o", "--out", default="fafnest", help="output prefix (default: fafnest)")
    ap.add_argument("--width", type=int, default=1600, help="frame width in px")
    ap.add_argument("--gif-width", type=int, default=900)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--only", choices=("search", "build"))
    ap.add_argument("--singulation", metavar="PLACEMENTS", help="placements.json of a --singulate run: render only <out>-singulate (sheet 1)")
    a = ap.parse_args()
    for tool in ("rsvg-convert", "ffmpeg"):
        if not shutil.which(tool):
            sys.exit("%s not found on PATH" % tool)
    d = os.path.dirname(a.out)
    if d:
        os.makedirs(d, exist_ok=True)
    if a.chain:
        trs = [json.load(open(p)) for p in a.chain]
        if any(not t["frames"] for t in trs):
            sys.exit("a trace has no frames")
        dc = [shape_defs(t["shapes"]) for t in trs]
        canvas = Canvas(trs[0]["sheet_mm"], 1, a.width, hud=56)
        frames = chain_frames(trs, [c for _, c in dc], tween=10, hold=4, settle=70, cut=30)
        render("chain", frames, canvas, [x for x, _ in dc], [t["margin_mm"] for t in trs], a.fps, a.out, a.gif_width,
               stock=[t.get("stock") for t in trs], show_free=a.free_rect != "off")
        return
    if not a.trace:
        sys.exit("give a trace, or --chain traces")
    tr = json.load(open(a.trace))
    if not tr["frames"]:
        sys.exit("trace has no frames")
    show_free = a.free_rect == "on" or (a.free_rect is None and tr.get("objective") == "remnant")
    defs, cent = shape_defs(tr["shapes"])
    nsheets = max(f["sheets"] for f in tr["frames"])
    canvas = Canvas(tr["sheet_mm"], nsheets, a.width, hud=56)
    st = tr.get("stock")
    if a.singulation:
        sheets = json.load(open(a.singulation))["sheets"]
        sing = sheets[0].get("singulation")
        if not sing:
            sys.exit("%s has no singulation (run fafnest with --singulate)" % a.singulation)
        render("singulate", singulate_frames(tr, cent, sing), canvas, defs, tr["margin_mm"], a.fps, a.out, a.gif_width, st, False)
        return
    if a.only in (None, "search"):
        render("search", search_frames(tr, cent, tween=12, hold=6, end_hold=60), canvas, defs, tr["margin_mm"], a.fps, a.out, a.gif_width, st, show_free)
    if a.only in (None, "build"):
        render("build", build_frames(tr, cent, travel=14, stagger=max(1, round(240 / len(tr["frames"][-1]["items"]))), end_hold=60), canvas, defs, tr["margin_mm"], a.fps, a.out, a.gif_width, st, show_free)


if __name__ == "__main__":
    main()
