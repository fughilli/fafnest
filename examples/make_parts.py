"""Write a set of demo parts into examples/parts/: curves, arcs, holes, transforms, mm and inch documents."""
import math
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parts")
CUT = 'fill="none" stroke="#e00" stroke-width="0.1"'
ETCH = 'fill="none" stroke="#00e" stroke-width="0.1"'


def doc(name, w, h, body, unit="mm", vb=None):
    vb = vb or (0, 0, w, h)
    with open(os.path.join(OUT, name), "w") as f:
        f.write('<svg xmlns="http://www.w3.org/2000/svg" width="%g%s" height="%g%s" viewBox="%g %g %g %g">\n%s\n</svg>\n'
                % (w, unit, h, unit, *vb, body))


def gear(teeth, r_root, r_tip, cx, cy):
    pts = []
    for i in range(teeth):
        a = 2 * math.pi * i / teeth
        for da, r in ((-0.30, r_root), (-0.14, r_tip), (0.14, r_tip), (0.30, r_root)):
            t = a + da * 2 * math.pi / teeth
            pts.append((cx + r * math.cos(t), cy + r * math.sin(t)))
    d = "M" + " ".join("%.3f,%.3f" % p for p in pts) + " Z"
    return d


def main():
    os.makedirs(OUT, exist_ok=True)
    # gear with a bore and a keyway-ish etch
    doc("gear.svg", 90, 90, '<path %s d="%s"/>\n<circle %s cx="45" cy="45" r="9"/>\n<path %s d="M45,30 v-6"/>'
        % (CUT, gear(18, 38, 44, 45, 45), CUT, ETCH))
    # L bracket with rounded corners via arcs and two holes
    doc("bracket.svg", 120, 80, ('<path %s d="M5,0 H35 A5,5 0 0 1 40,5 V40 H115 A5,5 0 0 1 120,45 V75 A5,5 0 0 1 115,80 '
                                 'H5 A5,5 0 0 1 0,75 V5 A5,5 0 0 1 5,0 Z"/>\n<circle %s cx="20" cy="20" r="4"/>\n'
                                 '<circle %s cx="100" cy="60" r="4"/>') % (CUT, CUT, CUT))
    # crescent of two cubic-ish arcs, drawn in a rotated/scaled group, document in inches
    doc("crescent.svg", 3, 3, ('<g transform="rotate(20 50 50) scale(1.1) translate(-4 -4)"><path %s '
                               'd="M50,5 C80,5 95,30 95,50 C95,80 70,95 50,95 C70,80 78,65 78,50 C78,30 68,15 50,5 Z"/></g>') % CUT,
        unit="in", vb=(0, 0, 100, 100))
    # ring: outer circle + hole (try --holes to nest small parts inside)
    doc("ring.svg", 100, 100, '<circle %s cx="50" cy="50" r="49"/>\n<circle %s cx="50" cy="50" r="34"/>' % (CUT, CUT))
    # rounded tab with quadratic curves and an etched label line
    doc("tab.svg", 60, 30, ('<path %s d="M0,15 Q0,0 15,0 H45 Q60,0 60,15 Q60,30 45,30 H15 Q0,30 0,15 Z"/>\n'
                            '<rect %s x="10" y="12" width="40" height="6" rx="3"/>') % (CUT, ETCH))
    # star polygon
    star = " ".join("%.3f,%.3f" % (35 + (34 if i % 2 == 0 else 14) * math.cos(math.pi * i / 5 - math.pi / 2),
                                   35 + (34 if i % 2 == 0 else 14) * math.sin(math.pi * i / 5 - math.pi / 2)) for i in range(10))
    doc("star.svg", 70, 70, '<polygon %s points="%s"/>' % (CUT, star))
    print("wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
