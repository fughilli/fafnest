//! The stock parts are nested onto: a rectangle (`--sheet WxH`) or any polygon (`--sheet-svg`), minus exclusion
//! regions (holes in the stock, already-cut areas, clamps: inner paths of the sheet SVG and `--exclude` SVGs).
//!
//! The placement grid of every sheet starts from `blocked`: a cell is free only if it lies wholly inside the
//! outline, outside every exclusion, and at least `margin` from both. Cells only partly inside count as occupied,
//! and the margin is applied by growing the outside (and the exclusions) with the same exact dilation the part
//! masks use, so the raster never admits a position the full-resolution check would reject.

use crate::geom::{self, Grid};
use crate::json::Json;
use crate::svg::{self, P};
use std::fmt::Write as _;

/// Chord tolerance (mm) for flattening stock curves; the blocked region is grown by it on top of the margin.
const TOL: f64 = 0.01;

#[derive(Clone, Debug)]
pub struct Stock {
    /// Extent of the sheet document (mm), the size of the output SVGs. The stock frame is the sheet SVG's own
    /// frame: (0, 0) is its top-left corner, y down.
    pub size: (f64, f64),
    /// Outline polygon (mm); the rectangle (0, 0)-size for `--sheet WxH`.
    pub outline: Vec<P>,
    /// True for a plain `--sheet WxH`: the grid alone keeps parts inside the margins.
    pub rect: bool,
    /// Regions parts must keep `margin` away from: (points mm, closed). Closed ones are filled, open ones
    /// (scored or already-cut lines) block the cells they pass through.
    pub exclusions: Vec<(Vec<P>, bool)>,
}

fn ring(mut p: Vec<P>) -> Vec<P> {
    if p.len() > 1 && p.first() == p.last() {
        p.pop();
    }
    p
}

impl Stock {
    pub fn rect(w: f64, h: f64) -> Stock {
        Stock { size: (w, h), outline: vec![[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], rect: true, exclusions: vec![] }
    }

    /// Polygon stock from an SVG: the closed path enclosing the largest area is the outline, every other path is
    /// an exclusion (holes in the stock, regions already used). Units as for part SVGs.
    pub fn from_svg(path: &str, user_unit: Option<f64>) -> Result<Stock, String> {
        let part = svg::Part::load(path, user_unit)?;
        let mut polys = part.polylines(TOL);
        let outer = polys
            .iter()
            .enumerate()
            .filter(|(_, (p, c))| *c && p.len() >= 3)
            .max_by(|a, b| geom::ring_area(&a.1 .0).abs().partial_cmp(&geom::ring_area(&b.1 .0).abs()).unwrap())
            .map(|(i, _)| i)
            .ok_or(format!("{path}: no closed path for the sheet outline"))?;
        let outline = ring(polys.remove(outer).0);
        let (mut hi_x, mut hi_y) = (0.0f64, 0.0f64);
        for q in &outline {
            hi_x = hi_x.max(q[0]);
            hi_y = hi_y.max(q[1]);
        }
        let size = part.size.unwrap_or([hi_x, hi_y]);
        Ok(Stock { size: (size[0].max(hi_x), size[1].max(hi_y)), outline, rect: false, exclusions: polys })
    }

    /// Stock from JSON: {"outline_mm": [[x, y], ...], "exclude_mm": [[[x, y], ...], ...], "lines_mm": [...],
    /// "size_mm": [w, h]}; exclude_mm are polygons, lines_mm open polylines, both optional. A placements.json
    /// from an earlier run works too (its "stock" and "sheet_mm").
    pub fn from_json(path: &str) -> Result<Stock, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let top = Json::parse(&text).map_err(|e| format!("{path}: {e}"))?;
        let v = top.get("stock").unwrap_or(&top);
        let bad = |what: &str| format!("{path}: {what} must be a list of [x, y] points");
        let outline = ring(v.get("outline_mm").and_then(Json::points).ok_or_else(|| bad("outline_mm"))?);
        if outline.len() < 3 {
            return Err(format!("{path}: outline_mm needs at least 3 points"));
        }
        let mut exclusions = vec![];
        for (key, closed) in [("exclude_mm", true), ("lines_mm", false)] {
            if let Some(list) = v.get(key) {
                for p in list.arr().ok_or_else(|| bad(key))? {
                    exclusions.push((p.points().ok_or_else(|| bad(key))?, closed));
                }
            }
        }
        let (mut hi_x, mut hi_y) = (0.0f64, 0.0f64);
        for q in &outline {
            hi_x = hi_x.max(q[0]);
            hi_y = hi_y.max(q[1]);
        }
        let size = v.get("size_mm").or(top.get("sheet_mm")).and_then(Json::point).unwrap_or([hi_x, hi_y]);
        Ok(Stock { size: (size[0].max(hi_x), size[1].max(hi_y)), outline, rect: false, exclusions })
    }

    /// Add every path of an SVG (same frame as the sheet) as an exclusion.
    pub fn exclude_svg(&mut self, path: &str, user_unit: Option<f64>) -> Result<(), String> {
        let part = svg::Part::load(path, user_unit)?;
        self.exclusions.extend(part.polylines(TOL));
        Ok(())
    }

    /// The stock moved by `m` (a rotation by a multiple of 90 degrees plus a shift) into a frame of the given size.
    pub fn transformed(&self, m: &svg::M3, size: (f64, f64)) -> Stock {
        let f = |p: &Vec<P>| p.iter().map(|q| svg::apply(m, *q)).collect::<Vec<P>>();
        let mut outline = f(&self.outline);
        if self.rect {
            // keep the corner order `violation` expects of a rectangle: (0, 0), (w, 0), (w, h), (0, h)
            outline = vec![[0.0, 0.0], [size.0, 0.0], [size.0, size.1], [0.0, size.1]];
        }
        Stock { size, outline, rect: self.rect, exclusions: self.exclusions.iter().map(|(p, c)| (f(p), *c)).collect() }
    }

    /// True if some grid cells may be blocked before any part is placed.
    pub fn irregular(&self) -> bool {
        !self.rect || !self.exclusions.is_empty()
    }

    /// The placement grid: mm position of cell (0, 0)'s corner and the size in cells. It covers the outline's
    /// bounding box less the margin (nothing outside that can be free).
    pub fn frame(&self, margin: f64, res: f64) -> (P, i64, i64) {
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for q in &self.outline {
            lo = [lo[0].min(q[0]), lo[1].min(q[1])];
            hi = [hi[0].max(q[0]), hi[1].max(q[1])];
        }
        let w = ((hi[0] - lo[0] - 2.0 * margin) / res).floor() as i64;
        let h = ((hi[1] - lo[1] - 2.0 * margin) / res).floor() as i64;
        ([lo[0] + margin, lo[1] + margin], w, h)
    }

    /// Cells of the grid at `origin` (h x w) not wholly inside the outline, outside the exclusions and at least
    /// `margin` from both.
    pub fn blocked(&self, origin: P, w: usize, h: usize, margin: f64, res: f64) -> Grid {
        if !self.irregular() {
            return Grid::new(h, w);
        }
        let r = (margin + TOL) / res;
        // work in a frame padded beyond the reach of the dilation, so clamped edge pixels can't leak in
        let pad = r.ceil() as usize + 2;
        let (fh, fw) = (h + 2 * pad, w + 2 * pad);
        let o = [origin[0] - pad as f64 * res, origin[1] - pad as f64 * res];
        let px = |p: &[P]| -> Vec<P> { p.iter().map(|q| [(q[0] - o[0]) / res, (q[1] - o[1]) / res]).collect() };
        let closed = |p: &[P]| -> Vec<P> {
            let mut v = px(p);
            v.push(v[0]);
            v
        };
        let mut m = Grid::new(fh, fw);
        if !self.rect {
            let out = closed(&self.outline);
            let inner = geom::fill(&[&out], fh, fw, false);
            m.d = inner.d.iter().map(|b| !b).collect();
            geom::trace(&[&out], &mut m);
        }
        let ex: Vec<(Vec<P>, bool)> = self
            .exclusions
            .iter()
            .filter(|(p, _)| !p.is_empty())
            .map(|(p, c)| if *c && p.len() >= 3 { (closed(&ring(p.clone())), true) } else { (px(p), false) })
            .collect();
        let filled: Vec<&[P]> = ex.iter().filter(|(_, c)| *c).map(|(p, _)| p.as_slice()).collect();
        let f = geom::fill(&filled, fh, fw, false);
        m.d.iter_mut().zip(&f.d).for_each(|(a, b)| *a |= b);
        geom::trace(&ex.iter().map(|(p, _)| p.as_slice()).collect::<Vec<_>>(), &mut m);
        let (g, gp) = geom::dilate(&m, r);
        let mut out = Grid::new(h, w);
        let off = pad + gp;
        for y in 0..h {
            out.d[y * w..(y + 1) * w].copy_from_slice(&g.d[(y + off) * g.w + off..(y + off) * g.w + off + w]);
        }
        out
    }

    /// Usable stock area (mm^2): inside the outline and outside the closed exclusions, estimated on a raster.
    pub fn area(&self) -> f64 {
        if self.exclusions.iter().all(|(_, c)| !c) {
            return geom::ring_area(&self.outline).abs();
        }
        let (o, w, h) = self.frame(0.0, 1.0);
        let res = ((w * h) as f64 / 4e6).sqrt().max(0.05);
        let (gw, gh) = ((w as f64 / res).ceil() as usize + 2, (h as f64 / res).ceil() as usize + 2);
        let px = |p: &[P]| -> Vec<P> { p.iter().map(|q| [(q[0] - o[0]) / res, (q[1] - o[1]) / res]).collect() };
        let out = px(&self.outline);
        let inner = geom::fill(&[&out], gh, gw, false);
        let ex: Vec<Vec<P>> = self.exclusions.iter().filter(|(p, c)| *c && p.len() >= 3).map(|(p, _)| px(p)).collect();
        let f = geom::fill(&ex.iter().map(|p| p.as_slice()).collect::<Vec<_>>(), gh, gw, false);
        inner.d.iter().zip(&f.d).filter(|(a, b)| **a && !**b).count() as f64 * res * res
    }

    /// How far (mm) a placed part's full-resolution polylines violate the stock: the margin minus its clearance
    /// from the outline and every exclusion, or more if it lies outside the outline, inside an exclusion, or
    /// encloses one. <= 0 when the part is fine.
    pub fn violation(&self, polys: &[(Vec<P>, bool)], margin: f64) -> f64 {
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for (p, _) in polys {
            for q in p {
                lo = [lo[0].min(q[0]), lo[1].min(q[1])];
                hi = [hi[0].max(q[0]), hi[1].max(q[1])];
            }
        }
        if !lo[0].is_finite() {
            return 0.0;
        }
        let mut worst = f64::NEG_INFINITY;
        let (sw, sh) = (self.outline[2][0], self.outline[2][1]);
        let segs = |p: &[P], closed: bool| -> Vec<(P, P)> {
            let n = p.len();
            let k = if closed && n > 2 { n } else { n.saturating_sub(1) };
            let mut v: Vec<(P, P)> = (0..k).map(|i| (p[i], p[(i + 1) % n])).collect();
            if n == 1 {
                v.push((p[0], p[0]));
            }
            v
        };
        let part_segs: Vec<(P, P)> = polys.iter().flat_map(|(p, c)| segs(p, *c)).collect();
        // part segments bucketed on a grid, so a boundary segment is only measured against the part segments
        // within `margin` of it (farther ones cannot raise the violation above zero)
        let cell = (margin.max(0.5) * 2.0).max(((hi[0] - lo[0]).max(hi[1] - lo[1])) / 256.0);
        let (gw, gh) = (((hi[0] - lo[0]) / cell) as usize + 1, ((hi[1] - lo[1]) / cell) as usize + 1);
        let cl = |v: f64, o: f64, n: usize| (((v - o) / cell).floor().max(0.0) as usize).min(n - 1);
        let mut grid: Vec<Vec<u32>> = vec![vec![]; gw * gh];
        for (i, (a, b)) in part_segs.iter().enumerate() {
            for gy in cl(a[1].min(b[1]), lo[1], gh)..=cl(a[1].max(b[1]), lo[1], gh) {
                for gx in cl(a[0].min(b[0]), lo[0], gw)..=cl(a[0].max(b[0]), lo[0], gw) {
                    grid[gy * gw + gx].push(i as u32);
                }
            }
        }
        let mut seen = vec![0u32; part_segs.len()];
        let mut stamp = 0u32;
        // margin minus the distance to a boundary, over the boundary segments near the part
        let mut clearance = |b: Vec<(P, P)>| {
            let mut v = f64::NEG_INFINITY;
            for (c, d) in b {
                if c[0].min(d[0]) > hi[0] + margin || c[0].max(d[0]) < lo[0] - margin || c[1].min(d[1]) > hi[1] + margin || c[1].max(d[1]) < lo[1] - margin {
                    continue;
                }
                stamp += 1;
                for gy in cl(c[1].min(d[1]) - margin, lo[1], gh)..=cl(c[1].max(d[1]) + margin, lo[1], gh) {
                    for gx in cl(c[0].min(d[0]) - margin, lo[0], gw)..=cl(c[0].max(d[0]) + margin, lo[0], gw) {
                        for &i in &grid[gy * gw + gx] {
                            if seen[i as usize] == stamp {
                                continue;
                            }
                            seen[i as usize] = stamp;
                            let (a, b) = part_segs[i as usize];
                            v = v.max(margin - geom::seg_dist(a, b, c, d));
                        }
                    }
                }
            }
            v
        };
        let near = |p: &[P]| {
            let (mut l, mut h) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
            for q in p {
                l = [l[0].min(q[0]), l[1].min(q[1])];
                h = [h[0].max(q[0]), h[1].max(q[1])];
            }
            !(l[0] > hi[0] + margin || h[0] < lo[0] - margin || l[1] > hi[1] + margin || h[1] < lo[1] - margin)
        };
        if self.rect {
            worst = worst.max((margin - lo[0]).max(margin - lo[1]).max(hi[0] - (sw - margin)).max(hi[1] - (sh - margin)));
        } else {
            worst = worst.max(clearance(segs(&self.outline, true)));
        }
        for (p, c) in self.exclusions.iter().filter(|(p, _)| near(p)) {
            worst = worst.max(clearance(segs(p, *c)));
        }
        // sidedness: clear of every boundary, the part could still be wholly outside the outline, wholly inside an
        // exclusion, or wrap around one
        let q = part_segs[0].0;
        let outside = !self.rect && !geom::inside(&self.outline, q);
        let in_ex = self.exclusions.iter().any(|(p, c)| *c && p.len() >= 3 && geom::inside(p, q));
        let rings: Vec<&Vec<P>> = polys.iter().filter(|(p, c)| *c && p.len() >= 3).map(|(p, _)| p).collect();
        let wraps = self.exclusions.iter().any(|(p, _)| {
            p.first().is_some_and(|&e| e[0] >= lo[0] && e[0] <= hi[0] && e[1] >= lo[1] && e[1] <= hi[1] && rings.iter().filter(|r| geom::inside(r, e)).count() % 2 == 1)
        });
        if outside || in_ex || wraps {
            worst = worst.max(margin + 1.0);
        }
        worst
    }

    /// SVG elements drawing the outline and the exclusions (for the output sheets; not to be cut).
    pub fn svg(&self) -> String {
        let d = |p: &[P], closed: bool| {
            let mut s = String::new();
            for (i, q) in p.iter().enumerate() {
                let _ = write!(s, "{}{:.4},{:.4} ", if i == 0 { "M" } else { "L" }, q[0], q[1]);
            }
            if closed {
                s.push('Z');
            }
            s
        };
        let (w, h) = self.size;
        if !self.irregular() {
            return format!(" <rect id=\"sheet\" x=\"0\" y=\"0\" width=\"{w}\" height=\"{h}\" fill=\"none\" stroke=\"#999\" stroke-width=\"0.2\"/>\n");
        }
        let mut s = format!(" <g id=\"sheet\" fill=\"none\" stroke=\"#999\" stroke-width=\"0.2\">\n  <path id=\"sheet-outline\" d=\"{}\"/>\n", d(&self.outline, true));
        for (i, (p, c)) in self.exclusions.iter().enumerate() {
            let fill = if *c { " fill=\"#999\" fill-opacity=\"0.25\"" } else { "" };
            let _ = writeln!(s, "  <path id=\"sheet-exclusion{}\"{fill} d=\"{}\"/>", i + 1, d(p, *c));
        }
        s.push_str(" </g>\n");
        s
    }

    /// {"outline_mm": [[x, y], ...], "exclude_mm": [polygon, ...], "lines_mm": [open polyline, ...]}, as read by
    /// `from_json`
    pub fn json(&self) -> String {
        let pts = |p: &[P]| format!("[{}]", p.iter().map(|q| format!("[{:.4}, {:.4}]", q[0], q[1])).collect::<Vec<_>>().join(", "));
        let list = |closed: bool| self.exclusions.iter().filter(|(_, c)| *c == closed).map(|(p, _)| pts(p)).collect::<Vec<_>>().join(", ");
        format!("{{\"outline_mm\": {}, \"exclude_mm\": [{}], \"lines_mm\": [{}]}}", pts(&self.outline), list(true), list(false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn disc(c: P, r: f64, n: usize) -> Vec<P> {
        (0..n).map(|i| {
            let a = i as f64 * std::f64::consts::TAU / n as f64;
            [c[0] + r * a.cos(), c[1] + r * a.sin()]
        }).collect()
    }

    /// Every free cell lies wholly inside the outline, outside the exclusions, and >= margin from both.
    #[test]
    fn blocked_is_conservative() {
        let st = Stock { size: (100.0, 100.0), outline: disc([50.0, 50.0], 45.0, 64), rect: false, exclusions: vec![(disc([40.0, 55.0], 8.0, 32), true)] };
        let (margin, res) = (2.0, 0.7);
        let (o, w, h) = st.frame(margin, res);
        let g = st.blocked(o, w as usize, h as usize, margin, res);
        let mut free = 0;
        for y in 0..h as usize {
            for x in 0..w as usize {
                if g.d[y * w as usize + x] {
                    continue;
                }
                free += 1;
                let (x0, y0) = (o[0] + x as f64 * res, o[1] + y as f64 * res);
                let cell = vec![[x0, y0], [x0 + res, y0], [x0 + res, y0 + res], [x0, y0 + res], [x0, y0]];
                assert!(st.violation(&[(cell, true)], margin) <= 1e-9, "cell {x},{y}");
            }
        }
        // and it is not wildly pessimistic: the free area is close to the eroded disc minus the eroded hole
        let want = std::f64::consts::PI * ((45.0 - margin).powi(2) - (8.0 + margin).powi(2));
        let got = free as f64 * res * res;
        assert!(got < want && got > 0.9 * want, "{got} vs {want}");
    }

    #[test]
    fn violation_sides() {
        let st = Stock { size: (100.0, 100.0), outline: vec![[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]], rect: false, exclusions: vec![(vec![[40.0, 40.0], [60.0, 40.0], [60.0, 60.0], [40.0, 60.0]], true)] };
        let sq = |x: f64, y: f64, s: f64| (vec![[x, y], [x + s, y], [x + s, y + s], [x, y + s], [x, y]], true);
        assert!(st.violation(&[sq(10.0, 10.0, 10.0)], 3.0) <= 0.0);
        assert!((st.violation(&[sq(1.0, 10.0, 10.0)], 3.0) - 2.0).abs() < 1e-9); // 1 mm from the edge
        assert!(st.violation(&[sq(45.0, 45.0, 5.0)], 3.0) > 3.0); // inside the exclusion
        assert!(st.violation(&[sq(30.0, 30.0, 40.0)], 3.0) > 3.0); // wraps the exclusion
        assert!(st.violation(&[sq(150.0, 10.0, 10.0)], 3.0) > 3.0); // off the sheet
    }
}
