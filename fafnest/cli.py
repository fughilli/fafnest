"""fafnest command line."""
import argparse
import json
import os
import re
import sys
import time


from . import nest, svg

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
    ap.add_argument("--sheet", required=True, help="sheet size WxH, e.g. 600x400")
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
    ap.add_argument("--outline", action="store_true", help="draw the sheet outline in the output (do not cut it!)")
    ap.add_argument("--no-check", action="store_true", help="skip the full-resolution overlap check")
    a = ap.parse_args(argv)

    u = UNIT[a.units]
    try:
        sw, sh = (float(v) * u for v in a.sheet.lower().split("x"))
    except ValueError:
        raise SystemExit("--sheet must look like 600x400")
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
    print("prepared %d part(s), %d to place, in %.1fs" % (len(shapes), len(items), time.time() - t0))

    nester = nest.Nester(shapes, items, sw, sh, margin, res)
    best = nester.search(a.time, a.seed)

    os.makedirs(a.out, exist_ok=True)
    nsheets = best.score[0]
    copies, out = {}, {"sheet_mm": [sw, sh], "margin_mm": margin, "spacing_mm": spacing, "res_mm": res,
                       "tolerance_mm": tol, "sheets": [], "placements": []}
    by_sheet = [[] for _ in range(nsheets)]
    for pl in sorted(best.placements, key=lambda p: p.item):
        shp = shapes[items[pl.item]]
        copies[shp.label] = copies.get(shp.label, 0) + 1
        label = "%s #%d" % (shp.label, copies[shp.label])
        M = nester.matrix(pl)
        by_sheet[pl.sheet].append((shp.part, M, label))
        out["placements"].append({"part": shp.part.path, "copy": copies[shp.label], "sheet": pl.sheet + 1, "angle": pl.variant.angle,
                                  "matrix": [M[0, 0], M[1, 0], M[0, 1], M[1, 1], M[0, 2], M[1, 2]]})
    for k, its in enumerate(by_sheet):
        path = os.path.join(a.out, "sheet-%d.svg" % (k + 1))
        svg.write_sheet(path, sw, sh, its, a.outline)
        used = sum(shapes[items[p.item]].area for p in best.placements if p.sheet == k)
        out["sheets"].append({"file": path, "used_height_mm": best.extents[k] * res + margin, "parts": len(its),
                              "utilisation": used / (sw * sh)})
        print("%s: %d part(s), used to %.1f of %.1f mm, %.0f%% of the sheet area" % (
            path, len(its), best.extents[k] * res + margin, sh, 100 * used / (sw * sh)))
    json.dump(out, open(os.path.join(a.out, "placements.json"), "w"), indent=1)

    if not a.no_check:
        oob, bad = nest.check(nester, best)
        if oob > 0.01 or any(ov > 0.01 for *_, ov in bad):
            print("CHECK FAILED: out of bounds by %.3f mm, overlaps %s" % (oob, bad), file=sys.stderr)
            return 2
        print("check: full-resolution geometry inside margins, no overlaps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
