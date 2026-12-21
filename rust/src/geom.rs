//! Polyline simplification and conservative rasterisation (same semantics as the Python reference).

use crate::svg::P;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Grid {
    pub h: usize,
    pub w: usize,
    pub d: Vec<bool>,
}

impl Grid {
    pub fn new(h: usize, w: usize) -> Grid {
        Grid { h, w, d: vec![false; h * w] }
    }
    pub fn count(&self) -> usize {
        self.d.iter().filter(|&&b| b).count()
    }
    /// Bit-packed rows: bit b of word k of row r is pixel (r, 32k + b).
    pub fn packed(&self) -> (usize, Vec<u32>) {
        let mw = self.w.div_ceil(32);
        let mut out = vec![0u32; self.h * mw];
        for r in 0..self.h {
            for c in 0..self.w {
                if self.d[r * self.w + c] {
                    out[r * mw + c / 32] |= 1 << (c % 32);
                }
            }
        }
        (mw, out)
    }
}

/// Ramer-Douglas-Peucker with point-to-segment distance: every dropped point is within tol of the result.
pub fn rdp(p: &[P], tol: f64) -> Vec<P> {
    let n = p.len();
    if n < 3 || tol <= 0.0 {
        return p.to_vec();
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack = vec![(0usize, n - 1)];
    while let Some((i, j)) = stack.pop() {
        if j <= i + 1 {
            continue;
        }
        let a = p[i];
        let ab = [p[j][0] - a[0], p[j][1] - a[1]];
        let l2 = ab[0] * ab[0] + ab[1] * ab[1];
        let (mut dmax, mut kmax) = (-1.0, i + 1);
        for (k, q) in p.iter().enumerate().take(j).skip(i + 1) {
            let t = if l2 > 1e-24 { (((q[0] - a[0]) * ab[0] + (q[1] - a[1]) * ab[1]) / l2).clamp(0.0, 1.0) } else { 0.0 };
            let d = (q[0] - a[0] - t * ab[0]).hypot(q[1] - a[1] - t * ab[1]);
            if d > dmax {
                dmax = d;
                kmax = k;
            }
        }
        if dmax > tol {
            keep[kmax] = true;
            stack.push((i, kmax));
            stack.push((kmax, j));
        }
    }
    p.iter().zip(keep).filter(|(_, k)| *k).map(|(q, _)| *q).collect()
}

/// Pixel-centre fill of closed polygons in pixel units. evenodd: all polygons together (holes stay empty);
/// otherwise the union of each polygon's interior (holes filled).
pub fn fill(polys: &[&[P]], h: usize, w: usize, evenodd: bool) -> Grid {
    let mut out = Grid::new(h, w);
    let groups: Vec<Vec<&[P]>> = if evenodd { vec![polys.to_vec()] } else { polys.iter().map(|p| vec![*p]).collect() };
    let mut acc = vec![0u8; h * (w + 1)];
    for grp in groups {
        acc.iter_mut().for_each(|v| *v = 0);
        let mut any = false;
        for poly in grp {
            if poly.len() < 3 {
                continue;
            }
            for i in 0..poly.len() {
                let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
                let (ymin, ymax) = (a[1].min(b[1]), a[1].max(b[1]));
                let r0 = ((ymin - 0.5).ceil().max(0.0) as usize).min(h);
                let r1 = ((ymax - 0.5).ceil().max(0.0) as usize).min(h);
                for r in r0..r1 {
                    let yc = r as f64 + 0.5;
                    let x = a[0] + (yc - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
                    let c = ((x - 0.5).floor() + 1.0).clamp(0.0, w as f64) as usize;
                    acc[r * (w + 1) + c] ^= 1;
                    any = true;
                }
            }
        }
        if !any {
            continue;
        }
        for r in 0..h {
            let mut par = 0u8;
            for c in 0..w {
                par ^= acc[r * (w + 1) + c];
                if par != 0 {
                    out.d[r * w + c] = true;
                }
            }
        }
    }
    out
}

/// Mark every pixel a polyline passes through, exactly: each segment is cut at every grid line it crosses and
/// the pixel under each piece's midpoint is marked.
pub fn trace(polys: &[&[P]], m: &mut Grid) {
    let (h, w) = (m.h as i64, m.w as i64);
    let mut mark = |p: P| {
        let (x, y) = ((p[0].floor() as i64).clamp(0, w - 1), (p[1].floor() as i64).clamp(0, h - 1));
        m.d[(y * w + x) as usize] = true;
    };
    let mut ts = Vec::new();
    for poly in polys {
        if poly.is_empty() {
            continue;
        }
        mark(poly[0]);
        mark(poly[poly.len() - 1]);
        for s in poly.windows(2) {
            let (a, d) = (s[0], [s[1][0] - s[0][0], s[1][1] - s[0][1]]);
            ts.clear();
            ts.push(0.0);
            ts.push(1.0);
            for ax in 0..2 {
                let (lo, hi) = (a[ax].min(a[ax] + d[ax]), a[ax].max(a[ax] + d[ax]));
                let mut k = lo.floor() + 1.0;
                while k < hi {
                    ts.push((k - a[ax]) / d[ax]);
                    k += 1.0;
                }
            }
            ts.sort_by(|x, y| x.partial_cmp(y).unwrap());
            for t in ts.windows(2) {
                let tm = (t[0] + t[1]) / 2.0;
                mark([a[0] + tm * d[0], a[1] + tm * d[1]]);
            }
        }
    }
}

/// Grow a mask to cover every point within r pixels of its pixels' squares. Returns (mask padded by pad, pad).
pub fn dilate(m: &Grid, r: f64) -> (Grid, usize) {
    if r <= 0.0 {
        return (m.clone(), 0);
    }
    let rr = r.floor() as usize + 1;
    let (h, w) = (m.h, m.w);
    let wp = w + 2 * rr;
    let mut base = vec![false; h * wp];
    for y in 0..h {
        base[y * wp + rr..y * wp + rr + w].copy_from_slice(&m.d[y * w..(y + 1) * w]);
    }
    let mut horiz = vec![base.clone()];
    let mut cur = base.clone();
    for k in 1..=rr {
        for y in 0..h {
            let row = y * wp;
            for x in 0..wp {
                if (x >= k && base[row + x - k]) || (x + k < wp && base[row + x + k]) {
                    cur[row + x] = true;
                }
            }
        }
        horiz.push(cur.clone());
    }
    let mut out = Grid::new(h + 2 * rr, wp);
    for dy in -(rr as i64)..=(rr as i64) {
        let a = (dy.unsigned_abs() as f64 - 1.0).max(0.0);
        let rem = r * r - a * a;
        if rem < 0.0 {
            continue;
        }
        let k = ((rem.sqrt().floor() as usize) + 1).min(rr);
        let src = &horiz[k];
        for y in 0..h {
            let oy = (y as i64 + rr as i64 + dy) as usize;
            for x in 0..wp {
                if src[y * wp + x] {
                    out.d[oy * wp + x] = true;
                }
            }
        }
    }
    (out, rr)
}

/// [(points mm, closed)] -> conservative mask (filled closed contours + every pixel an edge touches).
/// origin: mm coordinate of pixel (0,0)'s corner.
pub fn rasterize(polylines: &[(Vec<P>, bool)], origin: P, res: f64, evenodd: bool) -> Grid {
    let px: Vec<(Vec<P>, bool)> = polylines
        .iter()
        .map(|(p, c)| (p.iter().map(|q| [(q[0] - origin[0]) / res, (q[1] - origin[1]) / res]).collect(), *c))
        .collect();
    let (mut hx, mut hy) = (0.0f64, 0.0f64);
    for (p, _) in &px {
        for q in p {
            hx = hx.max(q[0]);
            hy = hy.max(q[1]);
        }
    }
    let (h, w) = (hy.floor() as usize + 1, hx.floor() as usize + 1);
    let closed: Vec<&[P]> = px.iter().filter(|(_, c)| *c).map(|(p, _)| p.as_slice()).collect();
    let mut m = fill(&closed, h, w, evenodd);
    let all: Vec<&[P]> = px.iter().map(|(p, _)| p.as_slice()).collect();
    trace(&all, &mut m);
    m
}

/// Signed shoelace area of a ring (closing edge implied).
pub fn ring_area(p: &[P]) -> f64 {
    (0..p.len())
        .map(|i| {
            let (a, b) = (p[i], p[(i + 1) % p.len()]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum::<f64>()
        / 2.0
}

/// Even-odd point-in-polygon test of one ring (closing edge implied).
pub fn inside(ring: &[P], q: P) -> bool {
    let mut odd = false;
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
        if (a[1] > q[1]) != (b[1] > q[1]) && q[0] < a[0] + (q[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) {
            odd = !odd;
        }
    }
    odd
}

fn point_seg(q: P, a: P, b: P) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let l2 = ab[0] * ab[0] + ab[1] * ab[1];
    let t = if l2 > 1e-24 { (((q[0] - a[0]) * ab[0] + (q[1] - a[1]) * ab[1]) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (q[0] - a[0] - t * ab[0]).hypot(q[1] - a[1] - t * ab[1])
}

/// Distance between segments ab and cd (0 if they cross).
pub fn seg_dist(a: P, b: P, c: P, d: P) -> f64 {
    let cross = |o: P, p: P, q: P| (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0]);
    let (d1, d2, d3, d4) = (cross(c, d, a), cross(c, d, b), cross(a, b, c), cross(a, b, d));
    if d1 * d2 < 0.0 && d3 * d4 < 0.0 {
        return 0.0;
    }
    point_seg(a, c, d).min(point_seg(b, c, d)).min(point_seg(c, a, b)).min(point_seg(d, a, b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polygon_helpers() {
        let sq: Vec<P> = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        assert_eq!(ring_area(&sq), 100.0);
        assert!(inside(&sq, [5.0, 5.0]) && !inside(&sq, [11.0, 5.0]));
        assert_eq!(seg_dist([0.0, 0.0], [10.0, 10.0], [0.0, 10.0], [10.0, 0.0]), 0.0);
        assert!((seg_dist([0.0, 0.0], [10.0, 0.0], [3.0, 2.0], [7.0, 5.0]) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn dilate_matches_brute_force() {
        let mut m = Grid::new(30, 40);
        let mut s = 12345u64;
        for v in m.d.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *v = s % 50 == 0;
        }
        for r in [0.3, 1.0, 2.5, 4.0] {
            let (out, pad) = dilate(&m, r);
            for oy in 0..out.h {
                for ox in 0..out.w {
                    let mut want = false;
                    for y in 0..m.h {
                        for x in 0..m.w {
                            if m.d[y * m.w + x] {
                                let dy = ((oy as f64 - (y + pad) as f64).abs() - 1.0).max(0.0);
                                let dx = ((ox as f64 - (x + pad) as f64).abs() - 1.0).max(0.0);
                                want |= dx * dx + dy * dy <= r * r;
                            }
                        }
                    }
                    assert_eq!(out.d[oy * out.w + ox], want, "r={r} at {oy},{ox}");
                }
            }
        }
    }

    #[test]
    fn raster_conservative() {
        let mut s = 99u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 1_000_000) as f64 / 1e6
        };
        for _ in 0..20 {
            let mut ang: Vec<f64> = (0..9).map(|_| rnd() * std::f64::consts::TAU).collect();
            ang.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mut p: Vec<P> = ang.iter().map(|a| {
                let r = 5.0 + 15.0 * rnd();
                [25.0 + r * a.cos(), 25.0 + r * a.sin()]
            }).collect();
            p.push(p[0]);
            let m = rasterize(&[(p.clone(), true)], [0.0, 0.0], 0.7, false);
            for s in p.windows(2) {
                for i in 0..=50 {
                    let t = i as f64 / 50.0;
                    let q = [s[0][0] + t * (s[1][0] - s[0][0]), s[0][1] + t * (s[1][1] - s[0][1])];
                    let (x, y) = ((q[0] / 0.7) as usize, (q[1] / 0.7) as usize);
                    assert!(m.d[y * m.w + x]);
                }
            }
        }
    }
}
