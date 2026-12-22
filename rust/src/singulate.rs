//! Drop-sheet singulation: extra cuts ("chords") across the skeleton left between nested parts, so that once
//! everything is cut the skeleton falls apart into small pieces instead of one lattice that hooks into the parts'
//! curves and notches and has to be wrestled off the bed.
//!
//! Chords are straight cuts from a part's outline across the web of skeleton to the next boundary (another part,
//! the same part across a notch, the stock edge or an exclusion). They start at the outline's inflection points
//! and corners, where a skeleton piece would otherwise wrap round a bulge or into a notch, plus evenly spaced
//! points along every outline. A dense, non-crossing set of candidates is cut first in the raster, then pruned:
//! each chord is dropped (evenly spaced ones before inflection and corner ones, longest first) whenever the two
//! pieces it separates are acceptable as one. A scrap piece is acceptable when it is at most `scrap_max` across
//! and its convex hull barely covers any part (a piece whose hull covers parts is hooked round them).
//!
//! It dovetails with stock reuse: the reusable remnant (the free rectangle the nest reports, plus every free
//! region wide and large enough to reuse) is never crossed by a chord, and the piece holding it may keep only a
//! thin fringe of skeleton, so the offcut comes off clean and the rest of the skeleton is scrap. The surviving
//! piece's outline becomes the remnant's stock outline.

use crate::geom::{self, Grid};
use crate::stock::Stock;
use crate::svg::P;

/// All lengths in millimetres.
#[derive(Clone, Debug)]
pub struct Params {
    /// raster cell for the skeleton (kept at most a quarter of the part spacing)
    pub res: f64,
    /// largest scrap piece, measured across its convex hull
    pub scrap_max: f64,
    /// longest chord
    pub chord_max: f64,
    /// spacing of the evenly spaced candidate chords along each outline
    pub step: f64,
    /// a free region counts as reusable where a disc of this radius fits ...
    pub keep_radius: f64,
    /// ... and it covers at least this area (mm^2); the nest's free rectangle is always kept
    pub keep_area: f64,
    /// how far skeleton may reach beyond the reusable region in the piece that keeps it
    pub keep_fringe: f64,
    /// a scrap piece whose convex hull covers parts by more than this fraction of its own area is hooked
    pub hook: f64,
    /// chords run this far past the stock edge, so a slightly misplaced edge still parts cleanly
    pub overshoot: f64,
}

impl Default for Params {
    fn default() -> Self {
        Params { res: 0.25, scrap_max: 60.0, chord_max: 40.0, step: 5.0, keep_radius: 15.0, keep_area: 2250.0, keep_fringe: 15.0, hook: 0.3, overshoot: 1.5 }
    }
}

/// The singulation of one sheet.
#[derive(Clone, Debug, Default)]
pub struct Singulation {
    /// cuts to make after the parts, in a short travel order
    pub chords: Vec<[P; 2]>,
    /// total chord length (mm)
    pub length: f64,
    /// scrap pieces the skeleton falls into
    pub pieces: usize,
    /// the largest scrap piece, across (mm)
    pub largest_scrap: f64,
    /// scrap pieces still hooked round parts (no chord short enough could free them)
    pub unresolved: usize,
    /// scrap pieces larger than scrap_max but not hooked (open gaps wider than chord_max): loose, just big
    pub oversize: usize,
    /// where they are (centre of each one's convex hull, mm)
    pub unresolved_at: Vec<P>,
    /// outline of the largest piece kept for reuse, if any
    pub remnant: Option<Vec<P>>,
    /// outline of every piece that comes loose, i.e. all but the remnant (mm, stock frame), for previews
    pub scrap: Vec<Vec<P>>,
    /// its area (mm^2)
    pub remnant_area: f64,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Stock,
    Part,
    Excl,
}

struct Raster {
    o: P,
    res: f64,
    w: usize,
    h: usize,
}

impl Raster {
    fn px(&self, q: P) -> P {
        [(q[0] - self.o[0]) / self.res, (q[1] - self.o[1]) / self.res]
    }
    fn cell(&self, q: P) -> Option<usize> {
        let p = self.px(q);
        let (x, y) = (p[0].floor(), p[1].floor());
        (x >= 0.0 && y >= 0.0 && (x as usize) < self.w && (y as usize) < self.h).then(|| y as usize * self.w + x as usize)
    }
}

/// Boundary segments, bucketed for ray casts.
struct Segs {
    s: Vec<(P, P, Kind)>,
    o: P,
    b: f64,
    bw: usize,
    bh: usize,
    cells: Vec<Vec<u32>>,
}

impl Segs {
    fn new(s: Vec<(P, P, Kind)>, lo: P, hi: P, b: f64) -> Segs {
        let bw = ((hi[0] - lo[0]) / b).ceil() as usize + 1;
        let bh = ((hi[1] - lo[1]) / b).ceil() as usize + 1;
        let mut cells = vec![vec![]; bw * bh];
        for (i, (a, c, _)) in s.iter().enumerate() {
            let (x0, x1) = (((a[0].min(c[0]) - lo[0]) / b).floor() as i64, ((a[0].max(c[0]) - lo[0]) / b).floor() as i64);
            let (y0, y1) = (((a[1].min(c[1]) - lo[1]) / b).floor() as i64, ((a[1].max(c[1]) - lo[1]) / b).floor() as i64);
            for y in y0.max(0)..=y1.min(bh as i64 - 1) {
                for x in x0.max(0)..=x1.min(bw as i64 - 1) {
                    cells[y as usize * bw + x as usize].push(i as u32);
                }
            }
        }
        Segs { s, o: lo, b, bw, bh, cells }
    }

    /// First boundary hit along q + t d (d unit), 0.02 < t <= tmax: (t, kind).
    fn cast(&self, q: P, d: P, tmax: f64, seen: &mut Vec<u32>, stamp: u32) -> Option<(f64, Kind)> {
        let e = [q[0] + d[0] * tmax, q[1] + d[1] * tmax];
        let fx = |v: f64| ((v - self.o[0]) / self.b).floor() as i64;
        let fy = |v: f64| ((v - self.o[1]) / self.b).floor() as i64;
        let (x0, x1) = (fx(q[0].min(e[0])).max(0), fx(q[0].max(e[0])).min(self.bw as i64 - 1));
        let (y0, y1) = (fy(q[1].min(e[1])).max(0), fy(q[1].max(e[1])).min(self.bh as i64 - 1));
        let mut best: Option<(f64, Kind)> = None;
        for y in y0..=y1 {
            for x in x0..=x1 {
                for &i in &self.cells[y as usize * self.bw + x as usize] {
                    if seen[i as usize] == stamp {
                        continue;
                    }
                    seen[i as usize] = stamp;
                    let (a, c, k) = self.s[i as usize];
                    let r = [c[0] - a[0], c[1] - a[1]];
                    let den = d[0] * r[1] - d[1] * r[0];
                    if den.abs() < 1e-12 {
                        continue;
                    }
                    let w = [a[0] - q[0], a[1] - q[1]];
                    let t = (w[0] * r[1] - w[1] * r[0]) / den;
                    let u = (w[0] * d[1] - w[1] * d[0]) / den;
                    if t > 0.02 && t <= tmax && (-1e-9..=1.0 + 1e-9).contains(&u) && best.is_none_or(|b| t < b.0) {
                        best = Some((t, k));
                    }
                }
            }
        }
        best
    }
}

/// Candidate points along a ring: (point, unit tangent, class) with class 0 for inflection points and corners,
/// 1 for evenly spaced points.
fn samples(ring: &[P], step: f64) -> Vec<(P, P, u8)> {
    let n = ring.len();
    let mut out = vec![];
    if n < 3 {
        return out;
    }
    let edge = |i: usize| {
        let (a, b) = (ring[i], ring[(i + 1) % n]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l = dx.hypot(dy);
        (if l > 1e-12 { [dx / l, dy / l] } else { [1.0, 0.0] }, l)
    };
    let edges: Vec<(P, f64)> = (0..n).map(edge).collect();
    let total: f64 = edges.iter().map(|e| e.1).sum();
    if total <= 1e-9 {
        return out;
    }
    // arc position of each vertex, and the turn at it (edge i-1 -> edge i)
    let mut s = vec![0.0; n];
    for i in 1..n {
        s[i] = s[i - 1] + edges[i - 1].1;
    }
    let turn: Vec<f64> = (0..n)
        .map(|i| {
            let (a, b) = (edges[(i + n - 1) % n].0, edges[i].0);
            (a[0] * b[1] - a[1] * b[0]).atan2(a[0] * b[0] + a[1] * b[1])
        })
        .collect();
    let at = |i: usize, off: f64| -> (P, P) {
        // point `off` mm along edge i from its start (clamped)
        let (t, l) = edges[i];
        let o = off.clamp(0.0, l);
        ([ring[i][0] + t[0] * o, ring[i][1] + t[1] * o], t)
    };
    // corners: a sharp turn at one vertex; sample both sides of it
    for i in 0..n {
        if turn[i].abs() > 0.35 {
            let j = (i + n - 1) % n;
            let (p, t) = at(j, edges[j].1 - 0.3);
            out.push((p, t, 0));
            let (p, t) = at(i, 0.3);
            out.push((p, t, 0));
        }
    }
    // inflection points: the sign of the turning, summed over a 2 mm window, flips
    let win = 1.0;
    let mut kappa = vec![0.0; n];
    for i in 0..n {
        let mut acc = 0.0;
        for dir in [1i64, -1] {
            let mut j = i as i64;
            loop {
                j += dir;
                let jj = j.rem_euclid(n as i64) as usize;
                if jj == i {
                    break;
                }
                let mut ds = (s[jj] - s[i]).abs();
                ds = ds.min(total - ds);
                if ds > win {
                    break;
                }
                acc += turn[jj];
            }
        }
        if turn[i].abs() <= 0.35 {
            kappa[i] = acc + turn[i];
        }
    }
    let sig = 0.02;
    let first = (0..n).find(|&i| kappa[i].abs() > sig);
    if let Some(f) = first {
        let mut last = f;
        for k in 1..=n {
            let i = (f + k) % n;
            if kappa[i].abs() <= sig {
                continue;
            }
            if kappa[i].signum() != kappa[last].signum() {
                // the flattest vertex between the two
                let mut m = (last + 1) % n;
                let mut j = m;
                while j != i {
                    if kappa[j].abs() < kappa[m].abs() {
                        m = j;
                    }
                    j = (j + 1) % n;
                }
                let (p, t) = at(m, 0.0);
                out.push((p, t, 0));
            }
            last = i;
        }
    }
    // evenly spaced
    let mut i = 0;
    let mut d = step * 0.5;
    while d < total {
        while i + 1 < n && s[i + 1] <= d {
            i += 1;
        }
        let (p, t) = at(i, d - s[i]);
        out.push((p, t, 1));
        d += step;
    }
    out
}

fn hull(mut p: Vec<P>) -> Vec<P> {
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let cross = |o: P, a: P, b: P| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut h: Vec<P> = vec![];
    for pass in 0..2 {
        let start = h.len();
        let it: Box<dyn Iterator<Item = &P>> = if pass == 0 { Box::new(p.iter()) } else { Box::new(p.iter().rev()) };
        for &q in it {
            while h.len() >= start + 2 && cross(h[h.len() - 2], h[h.len() - 1], q) <= 0.0 {
                h.pop();
            }
            h.push(q);
        }
        h.pop();
    }
    h
}

fn diameter(h: &[P]) -> f64 {
    let mut d: f64 = 0.0;
    for i in 0..h.len() {
        for j in i + 1..h.len() {
            d = d.max((h[i][0] - h[j][0]).hypot(h[i][1] - h[j][1]));
        }
    }
    d
}

fn dt1(f: &[f64], d: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    let mut k = 0;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        let mut s;
        loop {
            let p = v[k];
            s = ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * q as f64 - 2.0 * p as f64);
            if s <= z[k] && k > 0 {
                k -= 1;
            } else {
                break;
            }
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }
    k = 0;
    for q in 0..n {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let dq = q as f64 - v[k] as f64;
        d[q] = dq * dq + f[v[k]];
    }
}

/// Exact Euclidean distance (cells) from every cell to the nearest feature cell.
fn edt(feat: &[bool], w: usize, h: usize) -> Vec<f32> {
    const INF: f64 = 1e20;
    let n = w.max(h);
    let (mut f, mut d, mut v, mut z) = (vec![0.0; n], vec![0.0; n], vec![0usize; n], vec![0.0; n + 1]);
    let mut g = vec![0.0f64; w * h];
    for x in 0..w {
        for y in 0..h {
            f[y] = if feat[y * w + x] { 0.0 } else { INF };
        }
        dt1(&f[..h], &mut d[..h], &mut v, &mut z);
        for y in 0..h {
            g[y * w + x] = d[y];
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        f[..w].copy_from_slice(&g[y * w..y * w + w]);
        dt1(&f[..w], &mut d[..w], &mut v, &mut z);
        for x in 0..w {
            out[y * w + x] = d[x].min(INF).sqrt() as f32;
        }
    }
    out
}

/// 8-connected labels of `m` (0 = not in m); returns (labels, count).
fn label(m: &[bool], w: usize, h: usize) -> (Vec<u32>, u32) {
    let mut lab = vec![0u32; w * h];
    let mut n = 0;
    let mut stack = vec![];
    for s in 0..w * h {
        if !m[s] || lab[s] != 0 {
            continue;
        }
        n += 1;
        lab[s] = n;
        stack.push(s);
        while let Some(c) = stack.pop() {
            let (x, y) = ((c % w) as i64, (c / w) as i64);
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                        continue;
                    }
                    let k = ny as usize * w + nx as usize;
                    if m[k] && lab[k] == 0 {
                        lab[k] = n;
                        stack.push(k);
                    }
                }
            }
        }
    }
    (lab, n)
}

#[derive(Clone)]
struct Piece {
    n: usize,
    k: usize,
    fringe: f32,
    hull: Vec<P>,
}

struct Judge<'a> {
    w: usize,
    h: usize,
    res: f64,
    /// per-row prefix counts of part cells (w + 1 per row)
    parts: &'a [u32],
    p: &'a Params,
}

impl Judge<'_> {
    /// Part cells under a convex hull (cell units).
    fn covered(&self, hl: &[P]) -> usize {
        if hl.len() < 3 {
            return 0;
        }
        let (mut y0, mut y1) = (f64::MAX, f64::MIN);
        for q in hl {
            y0 = y0.min(q[1]);
            y1 = y1.max(q[1]);
        }
        let mut c = 0;
        let r0 = (y0 - 0.5).ceil().max(0.0) as usize;
        let r1 = ((y1 - 0.5).floor() as i64).min(self.h as i64 - 1);
        for r in r0 as i64..=r1 {
            let yc = r as f64 + 0.5;
            let (mut xl, mut xr) = (f64::MAX, f64::MIN);
            for i in 0..hl.len() {
                let (a, b) = (hl[i], hl[(i + 1) % hl.len()]);
                if (a[1] <= yc) != (b[1] <= yc) {
                    let x = a[0] + (yc - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
                    xl = xl.min(x);
                    xr = xr.max(x);
                }
            }
            if xl > xr {
                continue;
            }
            let c0 = ((xl - 0.5).ceil().max(0.0) as usize).min(self.w);
            let c1 = (((xr - 0.5).floor() + 1.0).max(0.0) as usize).min(self.w);
            if c1 > c0 {
                let row = &self.parts[r as usize * (self.w + 1)..];
                c += (row[c1] - row[c0]) as usize;
            }
        }
        c
    }

    fn hooked(&self, pc: &Piece) -> bool {
        diameter(&pc.hull) * self.res > 12.0 && self.covered(&pc.hull) as f64 > self.p.hook * pc.n as f64
    }

    fn ok(&self, pc: &Piece) -> bool {
        if pc.k > 0 {
            return pc.fringe as f64 * self.res <= self.p.keep_fringe;
        }
        let d = diameter(&pc.hull) * self.res;
        if d > self.p.scrap_max {
            return false;
        }
        d <= 12.0 || self.covered(&pc.hull) as f64 <= self.p.hook * pc.n as f64
    }
}

/// Outer boundary (cell units) of the cells where `m` is true: the loop of cell edges enclosing the most area.
fn outline(m: &[bool], w: usize, h: usize) -> Vec<P> {
    use std::collections::HashMap;
    let at = |x: i64, y: i64| x >= 0 && y >= 0 && x < w as i64 && y < h as i64 && m[y as usize * w + x as usize];
    let mut next: HashMap<(i64, i64), Vec<(i64, i64)>> = HashMap::new();
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            if !at(x, y) {
                continue;
            }
            if !at(x, y - 1) {
                next.entry((x, y)).or_default().push((x + 1, y));
            }
            if !at(x + 1, y) {
                next.entry((x + 1, y)).or_default().push((x + 1, y + 1));
            }
            if !at(x, y + 1) {
                next.entry((x + 1, y + 1)).or_default().push((x, y + 1));
            }
            if !at(x - 1, y) {
                next.entry((x, y + 1)).or_default().push((x, y));
            }
        }
    }
    let mut best: Vec<P> = vec![];
    let mut best_a = 0.0;
    let starts: Vec<(i64, i64)> = next.keys().copied().collect();
    for s in starts {
        while next.get(&s).is_some_and(|v| !v.is_empty()) {
            let mut lp = vec![];
            let mut cur = s;
            loop {
                let Some(v) = next.get_mut(&cur) else { break };
                let Some(nx) = v.pop() else { break };
                lp.push([cur.0 as f64, cur.1 as f64]);
                cur = nx;
                if cur == s {
                    break;
                }
            }
            let a = geom::ring_area(&lp).abs();
            if a > best_a {
                best_a = a;
                best = lp;
            }
        }
    }
    // drop collinear vertices
    let n = best.len();
    (0..n)
        .filter(|&i| {
            let (a, b, c) = (best[(i + n - 1) % n], best[i], best[(i + 1) % n]);
            ((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])).abs() > 1e-9
        })
        .map(|i| best[i])
        .collect()
}

/// Singulate one sheet. `parts`: the outer outline of every placed part (closed rings, stock frame); `keep`: the
/// free rectangle [x, y, width, height] to keep for reuse, if any.
pub fn singulate(stock: &Stock, parts: &[Vec<P>], keep: Option<[f64; 4]>, p: &Params) -> Singulation {
    let res = p.res;
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for q in &stock.outline {
        for k in 0..2 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    let pad = p.overshoot + 2.0;
    let o = [lo[0] - pad, lo[1] - pad];
    let ras = Raster { o, res, w: ((hi[0] - lo[0] + 2.0 * pad) / res).ceil() as usize + 1, h: ((hi[1] - lo[1] + 2.0 * pad) / res).ceil() as usize + 1 };
    let (w, h) = (ras.w, ras.h);
    let px = |ring: &[P]| ring.iter().map(|&q| ras.px(q)).collect::<Vec<P>>();

    // the skeleton: inside the stock, outside every part, exclusion and earlier cut
    let inside = geom::fill(&[&px(&stock.outline)], h, w, false);
    let parts_px: Vec<Vec<P>> = parts.iter().map(|r| px(r)).collect();
    let part_mask = geom::fill(&parts_px.iter().map(|r| r.as_slice()).collect::<Vec<_>>(), h, w, false);
    let excl_px: Vec<(Vec<P>, bool)> = stock.exclusions.iter().map(|(r, c)| (px(r), *c)).collect();
    let mut blocked = geom::fill(&excl_px.iter().filter(|e| e.1).map(|e| e.0.as_slice()).collect::<Vec<_>>(), h, w, false);
    geom::trace(&excl_px.iter().filter(|e| !e.1).map(|e| e.0.as_slice()).collect::<Vec<_>>(), &mut blocked);
    let skel: Vec<bool> = (0..w * h).map(|i| inside.d[i] && !part_mask.d[i] && !blocked.d[i]).collect();

    // the reusable region: opening of the skeleton by a disc of keep_radius, big components only, plus the
    // nest's free rectangle
    let r_keep = p.keep_radius / res;
    let not_skel: Vec<bool> = skel.iter().map(|&b| !b).collect();
    let dist = edt(&not_skel, w, h);
    let centres: Vec<bool> = dist.iter().map(|&d| d as f64 >= r_keep).collect();
    let to_centre = edt(&centres, w, h);
    let mut keep_m: Vec<bool> = (0..w * h).map(|i| skel[i] && (to_centre[i] as f64) <= r_keep).collect();
    let (klab, kn) = label(&keep_m, w, h);
    let mut karea = vec![0usize; kn as usize + 1];
    for &l in &klab {
        karea[l as usize] += 1;
    }
    let mut in_rect = vec![false; w * h];
    if let Some([x, y, rw, rh]) = keep {
        if rw > 0.0 && rh > 0.0 {
            for r in 0..h {
                let yc = o[1] + (r as f64 + 0.5) * res;
                if yc < y || yc > y + rh {
                    continue;
                }
                for c in 0..w {
                    let xc = o[0] + (c as f64 + 0.5) * res;
                    if xc >= x && xc <= x + rw && skel[r * w + c] {
                        in_rect[r * w + c] = true;
                    }
                }
            }
        }
    }
    let mut rect_comp = vec![false; kn as usize + 1];
    for i in 0..w * h {
        if in_rect[i] {
            rect_comp[klab[i] as usize] = true;
        }
    }
    // Only one region is kept for reuse: the open skeleton around the free rectangle or, with no free rectangle,
    // the largest open region (if it is big enough). Any other open region would come loose as a big piece
    // wrapped round parts, so it is chorded like the rest of the skeleton.
    let min_cells = p.keep_area / (res * res);
    let has_rect = in_rect.iter().any(|&b| b);
    let biggest = (1..=kn as usize).max_by_key(|&l| karea[l]).filter(|&l| karea[l] as f64 >= min_cells);
    for i in 0..w * h {
        let l = klab[i] as usize;
        keep_m[i] = in_rect[i] || (l != 0 && if has_rect { rect_comp[l] } else { Some(l) == biggest });
    }
    let to_keep = edt(&keep_m, w, h);
    // skeleton next to parts: the fringe the remnant may not carry (a bare stock corner far from any part is
    // harmless; a web between parts is not)
    let to_part = edt(&part_mask.d, w, h);
    let near = (p.keep_radius / res) as f32;

    // candidate chords: rays from samples along every outline, across the skeleton to the first boundary
    let mut segs = vec![];
    let mut rings: Vec<(&[P], Kind)> = vec![(&stock.outline, Kind::Stock)];
    rings.extend(parts.iter().map(|r| (r.as_slice(), Kind::Part)));
    for (r, c) in &stock.exclusions {
        rings.push((r.as_slice(), Kind::Excl));
        if !c {
            for s in r.windows(2) {
                segs.push((s[0], s[1], Kind::Excl));
            }
        }
    }
    for &(r, k) in &rings {
        if k == Kind::Excl && !stock.exclusions.iter().any(|(e, c)| *c && e.as_slice() == r) {
            continue;
        }
        for i in 0..r.len() {
            segs.push((r[i], r[(i + 1) % r.len()], k));
        }
    }
    let segs = Segs::new(segs, [o[0], o[1]], [o[0] + w as f64 * res, o[1] + h as f64 * res], 8.0);
    let mut seen = vec![0u32; segs.s.len()];
    let mut stamp = 0u32;
    let in_skel = |q: P| ras.cell(q).is_some_and(|i| skel[i]);
    let mut cands: Vec<([P; 2], f64, u8)> = vec![];
    for &(r, kind) in &rings {
        if kind == Kind::Excl {
            continue;
        }
        for (q, t, class) in samples(r, p.step) {
            let n = [-t[1], t[0]];
            let side = [0.4, 0.8, 1.5].iter().find_map(|&d| {
                if in_skel([q[0] + n[0] * d, q[1] + n[1] * d]) {
                    Some(1.0)
                } else if in_skel([q[0] - n[0] * d, q[1] - n[1] * d]) {
                    Some(-1.0)
                } else {
                    None
                }
            });
            let Some(sd) = side else { continue };
            let n = [n[0] * sd, n[1] * sd];
            for deg in [0.0f64, -15.0, 15.0, -30.0, 30.0] {
                let (s, c) = deg.to_radians().sin_cos();
                let d = [n[0] * c - n[1] * s, n[0] * s + n[1] * c];
                stamp += 1;
                let Some((t_hit, k_hit)) = segs.cast(q, d, p.chord_max, &mut seen, stamp) else { continue };
                let mut a = q;
                if kind == Kind::Stock {
                    a = [q[0] - d[0] * p.overshoot, q[1] - d[1] * p.overshoot];
                }
                let te = if k_hit == Kind::Stock { t_hit + p.overshoot } else { t_hit };
                let b = [q[0] + d[0] * te, q[1] + d[1] * te];
                // through the skeleton, and not across the reusable region
                let (mut off, mut kept, mut m) = (0usize, 0.0, 0.0);
                let step = res * 0.5;
                let mut s2 = 0.3;
                while s2 < t_hit - 0.3 {
                    let pt = [q[0] + d[0] * s2, q[1] + d[1] * s2];
                    match ras.cell(pt) {
                        Some(i) if skel[i] => {
                            if keep_m[i] {
                                kept += step;
                            }
                        }
                        _ => off += 1,
                    }
                    m += 1.0;
                    s2 += step;
                }
                if (off as f64) > 2.0 + 0.02 * m || kept > 1.0 {
                    continue;
                }
                cands.push(([a, b], t_hit, class));
            }
        }
    }

    // keep a non-crossing set: inflection and corner chords first, then the shortest
    cands.sort_by(|x, y| x.2.cmp(&y.2).then(x.1.total_cmp(&y.1)));
    let gap = (4.0 * res).max(1.0);
    let bucket = 10.0;
    let mut grid: std::collections::HashMap<(i64, i64), Vec<usize>> = std::collections::HashMap::new();
    let mut chosen: Vec<([P; 2], f64, u8)> = vec![];
    for c in cands {
        let [a, b] = c.0;
        let (x0, x1) = (((a[0].min(b[0]) - gap) / bucket).floor() as i64, ((a[0].max(b[0]) + gap) / bucket).floor() as i64);
        let (y0, y1) = (((a[1].min(b[1]) - gap) / bucket).floor() as i64, ((a[1].max(b[1]) + gap) / bucket).floor() as i64);
        let mut clash = false;
        'scan: for y in y0..=y1 {
            for x in x0..=x1 {
                if let Some(v) = grid.get(&(x, y)) {
                    for &j in v {
                        let [c0, c1] = chosen[j].0;
                        if geom::seg_dist(a, b, c0, c1) < gap {
                            clash = true;
                            break 'scan;
                        }
                    }
                }
            }
        }
        if clash {
            continue;
        }
        let id = chosen.len();
        chosen.push(c);
        for y in y0..=y1 {
            for x in x0..=x1 {
                grid.entry((x, y)).or_default().push(id);
            }
        }
    }

    // cut them all in the raster and label the pieces
    let mut bar = Grid::new(h, w);
    let chord_px: Vec<Vec<P>> = chosen
        .iter()
        .map(|c| {
            let [a, b] = c.0;
            let l = (b[0] - a[0]).hypot(b[1] - a[1]).max(1e-9);
            let e = [(b[0] - a[0]) / l * res, (b[1] - a[1]) / l * res];
            vec![ras.px([a[0] - e[0], a[1] - e[1]]), ras.px([b[0] + e[0], b[1] + e[1]])]
        })
        .collect();
    geom::trace(&chord_px.iter().map(|c| c.as_slice()).collect::<Vec<_>>(), &mut bar);
    let cut: Vec<bool> = (0..w * h).map(|i| skel[i] && !bar.d[i]).collect();
    let (lab, ln) = label(&cut, w, h);
    let mut pcs: Vec<Piece> = vec![Piece { n: 0, k: 0, fringe: 0.0, hull: vec![] }; ln as usize + 1];
    let mut pts: Vec<Vec<P>> = vec![vec![]; ln as usize + 1];
    for r in 0..h {
        let mut c = 0;
        while c < w {
            let l = lab[r * w + c];
            let c0 = c;
            while c < w && lab[r * w + c] == l {
                let i = r * w + c;
                if l != 0 {
                    let pc = &mut pcs[l as usize];
                    pc.n += 1;
                    if keep_m[i] {
                        pc.k += 1;
                    } else if to_part[i] <= near {
                        pc.fringe = pc.fringe.max(to_keep[i]);
                    }
                }
                c += 1;
            }
            if l != 0 {
                let v = &mut pts[l as usize];
                let (a, b, y) = (c0 as f64, c as f64, r as f64);
                v.extend([[a, y], [b, y], [a, y + 1.0], [b, y + 1.0]]);
            }
        }
    }
    for (l, v) in pts.into_iter().enumerate() {
        pcs[l].hull = hull(v);
    }

    // prune: drop chords whose two sides are acceptable as one piece
    let mut prefix = vec![0u32; h * (w + 1)];
    for r in 0..h {
        for c in 0..w {
            prefix[r * (w + 1) + c + 1] = prefix[r * (w + 1) + c] + part_mask.d[r * w + c] as u32;
        }
    }
    let judge = Judge { w, h, res, parts: &prefix, p };
    let mut parent: Vec<u32> = (0..=ln).collect();
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            parent[x as usize] = parent[parent[x as usize] as usize];
            x = parent[x as usize];
        }
        x
    }
    // every piece the chord's cut line touches (along its length and past its ends): dropping the chord joins
    // all of them, not just the two it was placed between
    let adj_labels = |c: &[P; 2]| -> Vec<u32> {
        let [a, b] = *c;
        let l = (b[0] - a[0]).hypot(b[1] - a[1]).max(1e-9);
        let (u, n) = ([(b[0] - a[0]) / l, (b[1] - a[1]) / l], [-(b[1] - a[1]) / l, (b[0] - a[0]) / l]);
        let mut out: Vec<u32> = vec![];
        let steps = ((l + 4.0 * res) / (0.5 * res)).ceil() as usize;
        for s in 0..=steps {
            let t = -2.0 * res + s as f64 * 0.5 * res;
            for k in -4i32..=4 {
                let d = k as f64 * 0.5 * res;
                if let Some(i) = ras.cell([a[0] + u[0] * t + n[0] * d, a[1] + u[1] * t + n[1] * d]) {
                    if lab[i] != 0 && !out.contains(&lab[i]) {
                        out.push(lab[i]);
                    }
                }
            }
        }
        out
    };
    let mut order: Vec<usize> = (0..chosen.len()).collect();
    order.sort_by(|&x, &y| chosen[y].2.cmp(&chosen[x].2).then(chosen[y].1.total_cmp(&chosen[x].1)));
    let mut kept = vec![true; chosen.len()];
    for &ci in &order {
        let mut roots: Vec<u32> = vec![];
        for l in adj_labels(&chosen[ci].0) {
            let r = find(&mut parent, l);
            if !roots.contains(&r) {
                roots.push(r);
            }
        }
        if roots.len() < 2 {
            kept[ci] = false; // separates nothing
            continue;
        }
        let mut merged = pcs[roots[0] as usize].clone();
        for &r in &roots[1..] {
            let pb = &pcs[r as usize];
            let mut hp = merged.hull.clone();
            hp.extend_from_slice(&pb.hull);
            merged = Piece { n: merged.n + pb.n, k: merged.k + pb.k, fringe: merged.fringe.max(pb.fringe), hull: hull(hp) };
        }
        if judge.ok(&merged) {
            for &r in &roots[1..] {
                parent[r as usize] = roots[0];
            }
            pcs[roots[0] as usize] = merged;
            kept[ci] = false;
        }
    }

    // report
    let mut out = Singulation::default();
    let mut roots: Vec<u32> = (1..=ln).filter(|&l| find(&mut parent, l) == l).collect();
    roots.retain(|&l| pcs[l as usize].n > 0);
    let mut best_keep: Option<u32> = None;
    for &l in &roots {
        let pc = &pcs[l as usize];
        if pc.k > 0 {
            if best_keep.is_none_or(|b| pcs[b as usize].n < pc.n) {
                best_keep = Some(l);
            }
            if !judge.ok(pc) {
                out.unresolved += 1;
                let c = pc.hull.iter().fold([0.0, 0.0], |a, q| [a[0] + q[0], a[1] + q[1]]);
                let n = pc.hull.len().max(1) as f64;
                out.unresolved_at.push([o[0] + c[0] / n * res, o[1] + c[1] / n * res]);
            }
            continue;
        }
        out.pieces += 1;
        out.largest_scrap = out.largest_scrap.max(diameter(&pc.hull) * res);
        if !judge.ok(pc) && !judge.hooked(pc) {
            out.oversize += 1;
        } else if !judge.ok(pc) {
            out.unresolved += 1;
            let c = pc.hull.iter().fold([0.0, 0.0], |a, q| [a[0] + q[0], a[1] + q[1]]);
            let n = pc.hull.len().max(1) as f64;
            out.unresolved_at.push([o[0] + c[0] / n * res, o[1] + c[1] / n * res]);
        }
    }
    let root_of: Vec<u32> = (0..=ln).map(|l| find(&mut parent, l)).collect();
    // The physical pieces: the skeleton cut by the chords that are kept. (A pruned chord's cells still split `lab`,
    // so pieces are re-labelled here.) The one holding most of the kept piece's cells is the remnant; every other
    // one comes loose and is traced for previews.
    let mut bar2 = Grid::new(h, w);
    let kept_px: Vec<&[P]> = chord_px.iter().zip(&kept).filter(|(_, k)| **k).map(|(c, _)| c.as_slice()).collect();
    geom::trace(&kept_px, &mut bar2);
    let fin: Vec<bool> = (0..w * h).map(|i| skel[i] && !bar2.d[i]).collect();
    let (flab, fln) = label(&fin, w, h);
    let mut bb = vec![(usize::MAX, usize::MAX, 0usize, 0usize, 0usize, 0usize); fln as usize + 1];
    for i in 0..w * h {
        let l = flab[i] as usize;
        if l == 0 {
            continue;
        }
        let (x, y) = (i % w, i / w);
        let b = &mut bb[l];
        let inkeep = best_keep.is_some_and(|k| lab[i] != 0 && root_of[lab[i] as usize] == k) as usize;
        *b = (b.0.min(x), b.1.min(y), b.2.max(x), b.3.max(y), b.4 + 1, b.5 + inkeep);
    }
    let rem_l = (1..=fln as usize).filter(|&l| bb[l].5 > 0).max_by_key(|&l| bb[l].5);
    let ring_of = |l: usize| -> Option<Vec<P>> {
        let (x0, y0, x1, y1, _, _) = bb[l];
        if x0 > x1 {
            return None;
        }
        let (cw, ch) = (x1 - x0 + 1, y1 - y0 + 1);
        let m: Vec<bool> = (0..cw * ch).map(|j| flab[(j / cw + y0) * w + j % cw + x0] as usize == l).collect();
        let ring: Vec<P> = outline(&m, cw, ch).into_iter().map(|q| [o[0] + (q[0] + x0 as f64) * res, o[1] + (q[1] + y0 as f64) * res]).collect();
        if ring.len() < 3 {
            return None;
        }
        let mut r = geom::rdp(&[ring.clone(), vec![ring[0]]].concat(), res * 0.5);
        r.pop();
        Some(r)
    };
    for l in 1..=fln as usize {
        if Some(l) != rem_l {
            out.scrap.extend(ring_of(l));
        }
    }
    if let Some(l) = rem_l {
        out.remnant_area = bb[l].4 as f64 * res * res;
        out.remnant = ring_of(l);
    }
    // travel order: nearest unvisited chord end, starting from the sheet origin
    let mut left: Vec<[P; 2]> = chosen.iter().zip(&kept).filter(|(_, k)| **k).map(|(c, _)| c.0).collect();
    let mut at = [lo[0], lo[1]];
    while !left.is_empty() {
        let (mut bi, mut bd, mut flip) = (0, f64::MAX, false);
        for (i, c) in left.iter().enumerate() {
            for (f, e) in [(false, c[0]), (true, c[1])] {
                let d = (e[0] - at[0]).hypot(e[1] - at[1]);
                if d < bd {
                    (bi, bd, flip) = (i, d, f);
                }
            }
        }
        let mut c = left.swap_remove(bi);
        if flip {
            c.swap(0, 1);
        }
        at = c[1];
        out.length += (c[1][0] - c[0][0]).hypot(c[1][1] - c[0][1]);
        out.chords.push(c);
    }
    out
}
