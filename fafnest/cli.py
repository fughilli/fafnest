"""fafnest command line."""
import argparse
import json
import os
import re
import sys
import time


from . import nest, svg
from .stock import Stock

UNIT = {"mm": 1.0, "cm": 10.0, "in": 25.4}


def parse_part(spec):
    """'gear.svg' or 'gear.svg:5' (five copies)."""
    if os.path.exists(spec):
        return spec, 1
    m = re.fullmatch(r"(.+?)[:*](\d+)", spec)
    if m and os.path.exists(m.group(1)):
        return m.group(1), int(m.group(2))
    raise SystemExit("no such file: %s" % spec)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fafnest-py", description="Nest SVG parts onto sheets with FFT raster packing.")
    ap.add_argument("parts", nargs="+", help="SVG files, one part each; 'part.svg:N' places N copies")
    ap.add_argument("-o", "--out", default="nested", help="output directory (default: nested)")
    sheet = ap.add_mutually_exclusive_group(required=True)
    sheet.add_argument("--sheet", help="sheet size WxH, e.g. 600x400")
    sheet.add_argument("--sheet-svg", metavar="FILE",
                       help="sheet of any shape: the outermost closed path of this SVG is the outline, inner paths are holes")
    sheet.add_argument("--sheet-json", metavar="FILE",
                       help='sheet of any shape from JSON: {"outline_mm": [[x, y], ...], "exclude_mm": [[[x, y], ...], ...]}')
    ap.add_argument("--exclude", metavar="FILE", action="append", default=[],
                    help="SVG of regions to keep clear (already cut, clamps, defects), in the sheet's frame; repeatable")
    ap.add_argument("--sheets", type=int, metavar="N", help="use at most N sheets; copies that don't fit are reported as unplaced")
    ap.add_argument("--units", choices=UNIT, default="mm", help="units of --sheet/--margin/--spacing/--res/--tolerance")
    ap.add_argument("--margin", type=float, default=3.0, help="keep-out band along the sheet edges (default 3 mm)")
    ap.add_argument("--spacing", type=float, default=1.0, help="minimum gap between parts (default 1 mm)")
    ap.add_argument("--res", type=float, default=0.5, help="raster cell size (default 0.5 mm); smaller = tighter, slower")
    ap.add_argument("--tolerance", type=float, default=0.25,
                    help="decimation tolerance for the nesting proxy (default 0.25 mm); masks are grown by it")
    ap.add_argument("--rotations", type=int, default=4, help="evenly spaced rotations to try (default 4)")
    ap.add_argument("--angles", help="explicit comma-separated rotation angles in degrees (overrides --rotations)")
    ap.add_argument("--time", type=float, default=20.0, help="search time budget in seconds (default 20)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holes", action="store_true",
                    help="let parts nest inside other parts' holes (only if every closed contour inside a part is a cut)")
    ap.add_argument("--user-unit", type=float, help="override: millimetres per SVG user unit in the inputs")
    ap.add_argument("--outline", action="store_true", help="draw the sheet outline and exclusions in the output (do not cut them!)")
    ap.add_argument("--no-check", action="store_true", help="skip the full-resolution overlap check")
    ap.add_argument("--json", action="store_true", help="print placements.json on stdout (the progress report goes to stderr)")
    a = ap.parse_args(argv)

    u = UNIT[a.units]
    say = (lambda *m: print(*m, file=sys.stderr)) if a.json else print   # with --json, stdout carries only the JSON
    if a.sheet_svg:
        stock = Stock.from_svg(a.sheet_svg, a.user_unit)
    elif a.sheet_json:
        stock = Stock.from_json(a.sheet_json)
    else:
        try:
            stock = Stock.rectangle(*(float(v) * u for v in a.sheet.lower().split("x")))
        except (ValueError, TypeError):
            raise SystemExit("--sheet must look like 600x400")
    for path in a.exclude:
        stock.exclude_svg(path, a.user_unit)
    sw, sh = stock.size
    if a.sheets is not None and a.sheets < 1:
        raise SystemExit("--sheets must be at least 1")
    margin, spacing, res, tol = a.margin * u, a.spacing * u, a.res * u, a.tolerance * u
    angles = [float(v) for v in a.angles.split(",")] if a.angles else [i * 360.0 / a.rotations for i in range(a.rotations)]

    t0 = time.time()
    shapes, items = [], []
    for spec in a.parts:
        path, n = parse_part(spec)
        part = svg.Part(path, a.user_unit)
        if part.skipped:
            print("warning: %s: ignoring <%s> for nesting (still exported)" % (path, ">, <".join(sorted(part.skipped))), file=sys.stderr)
        shapes.append(nest.build_shape(part, angles, res, tol, spacing, a.holes, os.path.basename(path)))
        items += [len(shapes) - 1] * n
    say("prepared %d part(s), %d to place, in %.1fs" % (len(shapes), len(items), time.time() - t0))

    nester = nest.Nester(shapes, items, margin=margin, res=res, stock=stock, max_sheets=a.sheets)
    for si, ok in enumerate(nester.fits):
        if not ok:
            print("warning: %s does not fit on the sheet at any allowed rotation; leaving its %d copies unplaced"
                  % (shapes[si].label, items.count(si)), file=sys.stderr)
    best = nester.search(a.time, a.seed, log=say)

    os.makedirs(a.out, exist_ok=True)
    nsheets = best.score[1]
    copy = [items[:i + 1].count(si) for i, si in enumerate(items)]   # copy number of each item
    out = {"sheet_mm": [sw, sh], "margin_mm": margin, "spacing_mm": spacing, "res_mm": res, "tolerance_mm": tol}
    if stock.irregular:
        out["stock"] = stock.to_json()
    unplaced = ["%s #%d" % (shapes[items[it]].label, copy[it]) for it in sorted(best.unplaced)]
    out.update({"unplaced": unplaced, "sheets": [], "placements": []})
    by_sheet = [[] for _ in range(nsheets)]
    for pl in sorted(best.placements, key=lambda p: p.item):
        shp = shapes[items[pl.item]]
        label = "%s #%d" % (shp.label, copy[pl.item])
        M = nester.matrix(pl)
        by_sheet[pl.sheet].append((shp.part, M, label))
        out["placements"].append({"part": shp.part.path, "copy": copy[pl.item], "sheet": pl.sheet + 1, "angle": pl.variant.angle,
                                  "matrix": [M[0, 0], M[1, 0], M[0, 1], M[1, 1], M[0, 2], M[1, 2]]})
    for k, its in enumerate(by_sheet):
        path = os.path.join(a.out, "sheet-%d.svg" % (k + 1))
        svg.write_sheet(path, sw, sh, its, a.outline, stock)
        used = sum(shapes[items[p.item]].area for p in best.placements if p.sheet == k)
        reach = best.extents[k] * res + nester.origin[1]
        out["sheets"].append({"file": path, "used_height_mm": reach, "parts": len(its), "utilisation": used / nester.area})
        say("%s: %d part(s), used to %.1f of %.1f mm, %.0f%% of the sheet area" % (
            path, len(its), reach, sh, 100 * used / nester.area))
    json.dump(out, open(os.path.join(a.out, "placements.json"), "w"), indent=1)
    if a.json:
        json.dump(out, sys.stdout, indent=1)
        print()

    if not a.no_check:
        oob, bad = nest.check(nester, best)
        if oob > 0.01 or any(ov > 0.01 for *_, ov in bad):
            print("CHECK FAILED: out of bounds by %.3f mm, overlaps %s" % (oob, bad), file=sys.stderr)
            return 2
        say("check: full-resolution geometry inside the sheet margins and clear of exclusions, no overlaps")
    if unplaced and len(unplaced) == len(items):
        print("error: none of the %d copies fit on the sheet (listed as unplaced in placements.json)" % len(items), file=sys.stderr)
        return 1
    if unplaced:
        print("warning: %d of %d copies did not fit and are listed as unplaced in placements.json: %s"
              % (len(unplaced), len(items), ", ".join(unplaced)), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
