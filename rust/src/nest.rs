//! Shapes, packed mask tables, the bit-packed placement evaluator (CPU reference for the GPU kernel),
//! the population search over part orders, and the full-resolution overlap check.
//!
//! Placement rule (identical on CPU and GPU, and equivalent to the Python FFT reference): sheets are stacked
//! into one tall grid; for the next part, every rotation variant and every position is a candidate, and the
//! candidate with the smallest key wins, where
//!     key = ((global_row + h) * W + x) * VMAX + variant
//! i.e. first-fit over sheets, then lowest reach (row + height), then leftmost, then first variant.
//! Every sheet starts from the stock's blocked cells (outside a polygon sheet, exclusions, margins), so the same
//! rule fills irregular sheets from their lowest free row up. A part with no free position on any sheet the order
//! may use is skipped (key NONE) and counted as unplaced.

use crate::geom::{self, Grid};
use crate::stock::Stock;
use crate::svg::{self, Part, M3, P};
use rayon::prelude::*;
use std::time::Instant;

pub const NONE: u32 = u32::MAX;
/// An order entry is `shape | gene << GENE_SHIFT`: gene 0 lets the placement rule choose among the shape's base
/// rotations, gene g > 0 fixes it to variant slot g - 1 (any rotation, including the per-part angle pool).
pub const GENE_SHIFT: u32 = 16;
pub const SHAPE_MASK: u32 = (1 << GENE_SHIFT) - 1;
pub const EMPTY_ROW: u32 = u32::MAX;

fn longest_run(it: impl Iterator<Item = bool>) -> u32 {
    let (mut best, mut cur) = (0u32, 0u32);
    for b in it {
        cur = if b { cur + 1 } else { 0 };
        best = best.max(cur);
    }
    best
}

/// Longest run of free cells in [0, w) of one packed occupancy row.
pub fn row_maxrun(occ: &[u32], row: usize, w: usize) -> u32 {
    let (mut best, mut cur) = (0u32, 0u32);
    let mut c = 0usize;
    while c < w {
        let word = occ[row + (c >> 5)];
        if c & 31 == 0 && c + 32 <= w && (word == 0 || word == u32::MAX) {
            cur = if word == 0 { cur + 32 } else { 0 };
            best = best.max(cur);
            c += 32;
            continue;
        }
        cur = if word >> (c & 31) & 1 == 0 { cur + 1 } else { 0 };
        best = best.max(cur);
        c += 1;
    }
    best
}

/// What the search optimises after placing as much as it can on as few sheets as it can.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Objective {
    /// how far the last sheet is used (shortest strip)
    #[default]
    Length,
    /// the largest free axis-aligned rectangle left on the last sheet: the most reusable offcut
    Remnant,
}

/// The sheet edge parts are packed against. The engine always fills its grid from the top; the other edges are
/// the stock rotated into that frame (never mirrored: parts must not flip).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Fill {
    #[default]
    Top,
    Left,
    Bottom,
    Right,
}

impl Fill {
    pub const ALL: [Fill; 4] = [Fill::Top, Fill::Left, Fill::Bottom, Fill::Right];

    /// Sheet frame -> engine frame, and the engine frame's size, for a sheet of size (w, h).
    pub fn to_engine(self, (w, h): (f64, f64)) -> (M3, (f64, f64)) {
        let m = |a: f64, b: f64, c: f64, d: f64, e: f64, f: f64| [[a, b, e], [c, d, f], [0.0, 0.0, 1.0]];
        match self {
            Fill::Top => (m(1.0, 0.0, 0.0, 1.0, 0.0, 0.0), (w, h)),
            Fill::Left => (m(0.0, -1.0, 1.0, 0.0, h, 0.0), (h, w)),      // (x, y) -> (h - y, x)
            Fill::Bottom => (m(-1.0, 0.0, 0.0, -1.0, w, h), (w, h)),     // (x, y) -> (w - x, h - y)
            Fill::Right => (m(0.0, 1.0, -1.0, 0.0, 0.0, w), (h, w)),     // (x, y) -> (y, w - x)
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Fill::Top => "top",
            Fill::Left => "left",
            Fill::Bottom => "bottom",
            Fill::Right => "right",
        }
    }
}

/// Inverse of a rotation-plus-shift matrix.
fn rigid_inverse(m: &M3) -> M3 {
    let (a, b, c, d) = (m[0][0], m[0][1], m[1][0], m[1][1]);
    let (e, f) = (m[0][2], m[1][2]);
    // R^T, -R^T t
    [[a, c, -(a * e + c * f)], [b, d, -(b * e + d * f)], [0.0, 0.0, 1.0]]
}

pub struct Variant {
    pub angle: f64,
    pub test: Grid,
    pub stamp: Grid,
    pub spad: usize,
    pub origin: P,
    /// the part's bounding-box centre after this rotation, in the same frame as `origin` (mm); the angle tree
    /// lines rotations up on it
    pub pivot: P,
    /// one of the base rotations (the placement rule's own choices), not only the search's per-part angle pool
    pub base: bool,
}

pub struct Shape {
    pub part: Part,
    pub variants: Vec<Variant>,
    pub area: f64,
    pub label: String,
}

/// Decimate (flatten at tol/2, RDP at tol/2), rasterise each rotation conservatively, grow by tol (test mask)
/// and by tol + spacing (stamp mask). Rotations producing identical masks are dropped. `angles` are the base
/// rotations, `pool` further angles only the search assigns to individual parts; variants come base first.
pub fn build_shape(part: Part, angles: &[f64], pool: &[f64], res: f64, tol: f64, spacing: f64, holes: bool, label: String) -> Shape {
    let polys: Vec<(Vec<P>, bool)> = part.polylines(tol / 2.0).into_iter().map(|(p, c)| (geom::rdp(&p, tol / 2.0), c)).collect();
    let centre = {
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for q in polys.iter().flat_map(|(p, _)| p) {
            lo = [lo[0].min(q[0]), lo[1].min(q[1])];
            hi = [hi[0].max(q[0]), hi[1].max(q[1])];
        }
        [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0]
    };
    let all: Vec<(f64, bool)> = angles.iter().map(|&a| (a, true)).chain(pool.iter().map(|&a| (a, false))).collect();
    let made: Vec<Variant> = all
        .par_iter()
        .map(|&(a, is_base)| {
            let r = svg::rot3(a);
            let rp: Vec<(Vec<P>, bool)> = polys.iter().map(|(p, c)| (p.iter().map(|q| svg::apply(&r, *q)).collect(), *c)).collect();
            let mut lo = [f64::INFINITY; 2];
            for (p, _) in &rp {
                for q in p {
                    lo = [lo[0].min(q[0]), lo[1].min(q[1])];
                }
            }
            let base = geom::rasterize(&rp, lo, res, holes);
            let (test, p1) = geom::dilate(&base, tol / res);
            let (stamp, p2) = geom::dilate(&test, spacing / res);
            Variant { angle: a, test, stamp, spad: p2, origin: [lo[0] - p1 as f64 * res, lo[1] - p1 as f64 * res], pivot: svg::apply(&r, centre), base: is_base }
        })
        .collect();
    let area = {
        let r = svg::rot3(0.0);
        let rp: Vec<(Vec<P>, bool)> = polys.iter().map(|(p, c)| (p.iter().map(|q| svg::apply(&r, *q)).collect(), *c)).collect();
        let mut lo = [f64::INFINITY; 2];
        for (p, _) in &rp {
            for q in p {
                lo = [lo[0].min(q[0]), lo[1].min(q[1])];
            }
        }
        geom::rasterize(&rp, lo, res, holes).count() as f64 * res * res
    };
    let mut variants: Vec<Variant> = Vec::new();
    for v in made {
        if !variants.iter().any(|u| u.test == v.test && u.stamp == v.stamp) {
            variants.push(v);
        }
    }
    Shape { part, variants, area, label }
}

pub struct Problem {
    pub shapes: Vec<Shape>,
    pub items: Vec<u32>,
    /// extent of the sheet document (mm)
    pub sheet: (f64, f64),
    pub stock: Stock,
    /// usable stock area (mm^2)
    pub area: f64,
    pub margin: f64,
    pub res: f64,
    /// mm position of grid cell (0, 0)'s corner on the sheet
    pub origin: P,
    pub w: u32,
    pub h: u32,
    pub ww: u32,
    pub vmax: u32,
    pub masks: Vec<u32>,
    /// per variant: [test_off, h, w, mw, stamp_off, sh, sw, smw, spad, lr_off, 0, 0]; at lr_off, for each test
    /// row: leftmost set pixel (EMPTY_ROW if none), then rightmost, then the longest run of set pixels
    /// ("need": a sheet row whose longest free run is shorter cannot host that mask row anywhere)
    pub vtab: Vec<u32>,
    /// per shape: [first variant, variant count, base variant count (the first ones), 0]
    pub stab: Vec<u32>,
    pub max_stamp_words: u32,
    pub max_stamp_rows: u32,
    /// some cells are blocked before any part goes down; then `masks` holds one sheet's packed occupancy (h rows
    /// of ww words) at base_off and its per-row loss (w - longest free run) at base_off + h * ww
    pub irregular: bool,
    pub base_off: u32,
    /// per shape: the gene to start from: 0 (the rule's choice of base rotation) when a base rotation fits on an
    /// empty sheet, else the first per-part angle that does
    pub default_gene: Vec<u32>,
    pub objective: Objective,
    /// the edge parts pack against, and the engine frame -> sheet frame transform (`origin` and the grid live in
    /// the engine frame; `stock`, `sheet` and every matrix handed out are in the sheet's own frame)
    pub fill: Fill,
    pub to_sheet: M3,
}

impl Problem {
    /// Shapes whose masks exceed the grid at every rotation keep no variants: their copies are never placed.
    pub fn new(shapes: Vec<Shape>, items: Vec<u32>, stock: Stock, margin: f64, res: f64) -> Result<Problem, String> {
        Problem::with_fill(shapes, items, stock, margin, res, Fill::Top)
    }

    pub fn with_fill(mut shapes: Vec<Shape>, items: Vec<u32>, stock: Stock, margin: f64, res: f64, fill: Fill) -> Result<Problem, String> {
        let (to_engine, esize) = fill.to_engine(stock.size);
        let engine = if fill == Fill::Top { stock.clone() } else { stock.transformed(&to_engine, esize) };
        let (origin, w, h) = engine.frame(margin, res);
        if w < 1 || h < 1 {
            return Err("sheet is smaller than its margins".into());
        }
        let (w, h) = (w as u32, h as u32);
        for s in shapes.iter_mut() {
            s.variants.retain(|v| v.test.h as u32 <= h && v.test.w as u32 <= w);
            s.variants.sort_by_key(|v| !v.base); // stable: base rotations first, each group in angle order
        }
        let (mut masks, mut vtab, mut stab, mut msw, mut msr) = (vec![], vec![], vec![], 0u32, 0u32);
        for s in &shapes {
            stab.extend([(vtab.len() / 12) as u32, s.variants.len() as u32, s.variants.iter().filter(|v| v.base).count() as u32, 0]);
            for v in &s.variants {
                let (mw, t) = v.test.packed();
                let (smw, st) = v.stamp.packed();
                let toff = masks.len() as u32;
                masks.extend(t);
                let soff = masks.len() as u32;
                masks.extend(st);
                let lroff = masks.len() as u32;
                let (tw, th) = (v.test.w, v.test.h);
                let row = |r: usize| (0..tw).filter(move |&c| v.test.d[r * tw + c]);
                masks.extend((0..th).map(|r| row(r).next().map_or(EMPTY_ROW, |c| c as u32)));
                masks.extend((0..th).map(|r| row(r).last().map_or(EMPTY_ROW, |c| c as u32)));
                masks.extend((0..th).map(|r| longest_run((0..tw).map(|c| v.test.d[r * tw + c]))));
                vtab.extend([toff, v.test.h as u32, v.test.w as u32, mw as u32, soff, v.stamp.h as u32, v.stamp.w as u32, smw as u32, v.spad as u32, lroff, 0, 0]);
                msw = msw.max((v.stamp.h * (smw + 1)) as u32);
                msr = msr.max(v.stamp.h as u32);
            }
        }
        let ww = w.div_ceil(32) + 1;
        let blocked = engine.blocked(origin, w as usize, h as usize, margin, res);
        let irregular = blocked.d.contains(&true);
        let base_off = masks.len() as u32;
        if irregular {
            let (bw, packed) = blocked.packed();
            for r in 0..h as usize {
                masks.extend(&packed[r * bw..(r + 1) * bw]);
                masks.extend(std::iter::repeat_n(0, ww as usize - bw));
            }
            for r in 0..h as usize {
                masks.push(w - row_maxrun(&masks, base_off as usize + r * ww as usize, w as usize));
            }
        }
        if masks.is_empty() {
            masks.push(0);
        }
        let vmax = shapes.iter().map(|s| s.variants.len() as u32).max().unwrap_or(0).max(1);
        let (sheet, area) = (stock.size, stock.area());
        let mut pr = Problem {
            shapes,
            items,
            sheet,
            stock,
            area,
            margin,
            res,
            origin,
            w,
            h,
            ww,
            vmax,
            masks,
            vtab,
            stab,
            max_stamp_words: msw,
            max_stamp_rows: msr,
            irregular,
            base_off,
            default_gene: vec![],
            objective: Objective::Length,
            fill,
            to_sheet: rigid_inverse(&to_engine),
        };
        // a shape with no free position on an empty sheet never will have one: give it no variants in the tables,
        // so neither evaluator searches for it again
        for k in 0..pr.shapes.len() {
            let n = pr.stab[k * 4 + 1];
            let gene = if eval_one(&pr, &[k as u32], 1)[0] != NONE {
                Some(0)
            } else {
                (pr.stab[k * 4 + 2]..n).map(|v| v + 1).find(|g| eval_one(&pr, &[k as u32 | g << GENE_SHIFT], 1)[0] != NONE)
            };
            if gene.is_none() {
                pr.stab[k * 4 + 1] = 0;
                pr.stab[k * 4 + 2] = 0;
            }
            pr.default_gene.push(gene.unwrap_or(0));
        }
        Ok(pr)
    }

    /// One empty sheet's occupancy (h rows of ww words) and per-row loss; None for a plain rectangle.
    pub fn base(&self) -> Option<(&[u32], &[u32])> {
        let (o, n) = (self.base_off as usize, (self.h * self.ww) as usize);
        self.irregular.then(|| (&self.masks[o..o + n], &self.masks[o + n..o + n + self.h as usize]))
    }

    /// Whether a shape fits on an empty sheet at all.
    pub fn fits(&self, shape: u32) -> bool {
        self.stab[shape as usize * 4 + 1] > 0
    }

    /// Variant slots of a shape: all of them, and the base ones (the first).
    pub fn counts(&self, shape: u32) -> (u32, u32) {
        (self.stab[shape as usize * 4 + 1], self.stab[shape as usize * 4 + 2])
    }

    /// An order entry's shape and the variant slots the placement rule may choose from.
    pub fn slots(&self, entry: u32) -> (u32, std::ops::Range<u32>) {
        let (shape, gene) = (entry & SHAPE_MASK, entry >> GENE_SHIFT);
        let (n, nb) = self.counts(shape);
        let r = match gene {
            0 => 0..nb,
            g if g <= n => g - 1..g,
            _ => 0..0,
        };
        (shape, r)
    }

    /// Whether any shape has rotations beyond its base ones: only then do genes matter.
    pub fn has_pool(&self) -> bool {
        (0..self.shapes.len() as u32).any(|k| {
            let (n, nb) = self.counts(k);
            n > nb
        })
    }

    /// Largest sheet count whose keys fit in u32.
    pub fn max_sheets_for_keys(&self) -> u32 {
        let hmax = (0..self.vtab.len() / 12).map(|v| self.vtab[v * 12 + 1]).max().unwrap_or(0) as u64;
        let lim = (u32::MAX as u64 - 1) / self.vmax as u64 / (self.w as u64 + 1);
        (lim.saturating_sub(hmax) / self.h as u64) as u32
    }

    pub fn vt(&self, shape: u32, vs: u32) -> &[u32] {
        let v = (self.stab[shape as usize * 4] + vs) as usize;
        &self.vtab[v * 12..v * 12 + 12]
    }

    /// key -> (sheet, row, x, variant slot)
    pub fn decode(&self, shape: u32, key: u32) -> (u32, u32, u32, u32) {
        let vs = key % self.vmax;
        let rest = key / self.vmax;
        let x = rest % self.w;
        let yg = rest / self.w - self.vt(shape, vs)[1];
        (yg / self.h, yg % self.h, x, vs)
    }

    /// (unplaced area in cells + copies, sheets used, objective, total reach) from one member's keys. The
    /// objective is the reach on the last sheet, or with `Objective::Remnant` the free area outside the largest
    /// free rectangle there (coarse cells), so smaller is better either way.
    pub fn score(&self, shapes: &[u32], keys: &[u32]) -> Score {
        let mut unplaced = 0u64;
        let mut ext: Vec<u64> = vec![];
        for (&s, &k) in shapes.iter().zip(keys) {
            if k == NONE {
                unplaced += (self.shapes[s as usize].area / (self.res * self.res)).round() as u64 + 1;
                continue;
            }
            let (sheet, ry, _, vs) = self.decode(s, k);
            if ext.len() <= sheet as usize {
                ext.resize(sheet as usize + 1, 0);
            }
            let reach = (ry + self.vt(s, vs)[1]) as u64;
            ext[sheet as usize] = ext[sheet as usize].max(reach);
        }
        let last = ext.last().copied().unwrap_or(0);
        let obj = match self.objective {
            Objective::Length => last,
            Objective::Remnant if ext.is_empty() => 0,
            Objective::Remnant => {
                let (cells, best, _) = self.free_rect_cells(shapes, keys, ext.len() as u32 - 1);
                cells - best
            }
        };
        (unplaced, ext.len() as u64, obj, ext.iter().sum())
    }

    /// Coarse cell size (in grid cells) of the remnant measure: about 2 mm, at most 256 coarse cells across.
    fn coarse(&self) -> usize {
        let f = (2.0 / self.res).round().max(1.0) as usize;
        f.max((self.w.max(self.h) as usize).div_ceil(256))
    }

    /// Largest free axis-aligned rectangle on one sheet of a result, on a coarse grid (a coarse cell is free only if
    /// all its cells are): (coarse cells in the grid, cells in the rectangle, rectangle (x0, y0, x1, y1) in grid cells).
    pub fn free_rect_cells(&self, shapes: &[u32], keys: &[u32], sheet: u32) -> (u64, u64, [usize; 4]) {
        let (w, h, ww) = (self.w as usize, self.h as usize, self.ww as usize);
        let (mut occ, mut loss) = fresh(self, 1);
        for (&s, &k) in shapes.iter().zip(keys) {
            if k == NONE || self.decode(s, k).0 != sheet {
                continue;
            }
            // stamp onto the single sheet: same cells, sheet 0
            let k0 = k - sheet * self.h * self.w * self.vmax;
            stamp(self, &mut occ, &mut loss, s, k0);
        }
        let f = self.coarse();
        let (cw, ch) = (w / f, h / f);
        let mut heights = vec![0u32; cw];
        let mut row = vec![0u32; ww];
        let mut best = (0u64, [0usize; 4]);
        let mut stack: Vec<(usize, u32)> = Vec::with_capacity(cw + 1);
        for cy in 0..ch {
            row.iter_mut().for_each(|x| *x = 0);
            for y in cy * f..cy * f + f {
                for (r, o) in row.iter_mut().zip(&occ[y * ww..y * ww + ww]) {
                    *r |= o;
                }
            }
            for (cx, hgt) in heights.iter_mut().enumerate() {
                let (x0, x1) = (cx * f, cx * f + f);
                let mut busy = false;
                let mut x = x0;
                while x < x1 && !busy {
                    let (k, o) = (x >> 5, x & 31);
                    let n = (32 - o).min(x1 - x);
                    let m = if n == 32 { u32::MAX } else { ((1u32 << n) - 1) << o };
                    busy = row[k] & m != 0;
                    x += n;
                }
                *hgt = if busy { 0 } else { *hgt + 1 };
            }
            // largest rectangle under the histogram
            stack.clear();
            for i in 0..=cw {
                let hi = if i < cw { heights[i] } else { 0 };
                let mut start = i;
                while let Some(&(j, hj)) = stack.last() {
                    if hj < hi {
                        break;
                    }
                    stack.pop();
                    let a = hj as u64 * (i - j) as u64;
                    if a > best.0 {
                        best = (a, [j * f, (cy + 1 - hj as usize) * f, i * f, (cy + 1) * f]);
                    }
                    start = j;
                }
                stack.push((start, hi));
            }
        }
        ((cw * ch) as u64, best.0, best.1)
    }

    /// The largest free rectangle on a sheet in mm: (area mm^2, [x, y, width, height] on the sheet).
    pub fn free_rect(&self, shapes: &[u32], keys: &[u32], sheet: u32) -> (f64, [f64; 4]) {
        let (_, _, r) = self.free_rect_cells(shapes, keys, sheet);
        let a = svg::apply(&self.to_sheet, [self.origin[0] + r[0] as f64 * self.res, self.origin[1] + r[1] as f64 * self.res]);
        let b = svg::apply(&self.to_sheet, [self.origin[0] + r[2] as f64 * self.res, self.origin[1] + r[3] as f64 * self.res]);
        let (rw, rh) = ((a[0] - b[0]).abs(), (a[1] - b[1]).abs());
        (rw * rh, [a[0].min(b[0]), a[1].min(b[1]), rw, rh])
    }

    pub fn matrix(&self, shape: u32, key: u32) -> (u32, M3, f64) {
        let (sheet, ry, x, vs) = self.decode(shape, key);
        let v = &self.shapes[shape as usize].variants[vs as usize];
        let t = [self.origin[0] + x as f64 * self.res - v.origin[0], self.origin[1] + ry as f64 * self.res - v.origin[1]];
        let m = svg::mul(&self.to_sheet, &svg::mul(&svg::translate3(t[0], t[1]), &svg::rot3(v.angle)));
        (sheet, m, m[1][0].atan2(m[0][0]).to_degrees().rem_euclid(360.0))
    }
}

// ------------------------------------------------------------------ CPU evaluator (reference + fallback)

#[inline]
/// The first cell (counted from word orow) where the shifted mask row meets an occupied cell, if any.
fn row_hits(occ: &[u32], orow: usize, masks: &[u32], mrow: usize, mw: usize, s: u32) -> Option<usize> {
    let mut prev = 0u32;
    for k in 0..=mw {
        let mk = if k < mw { masks[mrow + k] } else { 0 };
        let sh = if s != 0 { (mk << s) | (prev >> (32 - s)) } else { mk };
        prev = mk;
        let hit = sh & occ[orow + k];
        if hit != 0 {
            return Some(k * 32 + hit.trailing_zeros() as usize);
        }
    }
    None
}

/// First free cell at or after p in an occupancy row (row_len words); >= 32*row_len if none.
#[inline]
fn next_free(occ: &[u32], row: usize, row_len: usize, p: usize) -> usize {
    let mut k = p >> 5;
    if k >= row_len {
        return p;
    }
    let mut bits = !occ[row + k] & (u32::MAX << (p & 31));
    while bits == 0 {
        k += 1;
        if k >= row_len {
            return k * 32;
        }
        bits = !occ[row + k];
    }
    k * 32 + bits.trailing_zeros() as usize
}

#[inline]
fn occupied(occ: &[u32], row: usize, p: usize) -> bool {
    occ[row + (p >> 5)] >> (p & 31) & 1 != 0
}

/// None if mask row j at x is collision-free; otherwise the next x worth testing: if the row's leftmost or
/// rightmost pixel sits on an occupied run, every x until that run ends collides too, and if the row is solid
/// (no gaps between those pixels), so does every x until the first occupied run it meets ends (interior
/// obstacles: a bore, an exclusion, a placed part).
#[inline]
fn row_check(pr: &Problem, occ: &[u32], row: usize, t: &[u32], j: usize, x: usize) -> Option<usize> {
    let (toff, mw, lroff, vh) = (t[0] as usize, t[3] as usize, t[9] as usize, t[1] as usize);
    let c = (x & !31) + row_hits(occ, row + (x >> 5), &pr.masks, toff + j * mw, mw, (x & 31) as u32)?;
    let ww = pr.ww as usize;
    let (l, r) = (pr.masks[lroff + j] as usize, pr.masks[lroff + vh + j] as usize);
    let mut nx = x + 1;
    if pr.masks[lroff + 2 * vh + j] as usize == r - l + 1 {
        nx = nx.max(next_free(occ, row, ww, c) - l);
    }
    if occupied(occ, row, x + l) {
        nx = nx.max(next_free(occ, row, ww, x + l) - l);
    }
    if occupied(occ, row, x + r) {
        nx = nx.max(next_free(occ, row, ww, x + r) - r);
    }
    Some(nx)
}

/// Empty sheets for one evaluation: occupancy (smax * h rows of ww words) and per-row loss.
pub fn fresh(pr: &Problem, smax: u32) -> (Vec<u32>, Vec<u32>) {
    let (h, ww) = (pr.h as usize, pr.ww as usize);
    match pr.base() {
        Some((bo, bl)) => (bo.repeat(smax as usize), bl.repeat(smax as usize)),
        None => (vec![0u32; smax as usize * h * ww], vec![0u32; smax as usize * h]), // loss: w - longest free run, per sheet row
    }
}

/// Mark a placed part's stamp mask as occupied and refresh the loss of the rows it touched; returns its sheet.
pub fn stamp(pr: &Problem, occ: &mut [u32], loss: &mut [u32], shape: u32, key: u32) -> u32 {
    let (w, h, ww) = (pr.w as usize, pr.h as usize, pr.ww as usize);
    let (sheet, ry, x, vs) = pr.decode(shape, key);
    let t = pr.vt(shape, vs);
    let (soff, sh, sw, smw, spad) = (t[4] as usize, t[5] as i64, t[6] as i64, t[7] as usize, t[8] as i64);
    for r in 0..sh {
        let ty = ry as i64 - spad + r;
        if ty < 0 || ty >= h as i64 {
            continue;
        }
        for c in 0..sw {
            let tx = x as i64 - spad + c;
            if tx < 0 || tx >= w as i64 {
                continue;
            }
            if pr.masks[soff + r as usize * smw + c as usize / 32] >> (c % 32) & 1 != 0 {
                occ[((sheet as usize * h) + ty as usize) * ww + tx as usize / 32] |= 1 << (tx % 32);
            }
        }
        let lrow = sheet as usize * h + ty as usize;
        loss[lrow] = w as u32 - row_maxrun(occ, lrow * ww, w);
    }
    sheet
}

pub fn eval_one(pr: &Problem, order: &[u32], smax: u32) -> Vec<u32> {
    let (w, h, ww, vmax) = (pr.w as usize, pr.h as usize, pr.ww as usize, pr.vmax);
    let (mut occ, mut loss) = fresh(pr, smax);
    let mut nsheets = 0u32;
    let mut keys = Vec::with_capacity(order.len());
    for &entry in order {
        let (shape, slots) = pr.slots(entry);
        let mut best = NONE;
        for vs in slots {
            let t = pr.vt(shape, vs);
            let (vh, vw) = (t[1] as usize, t[2] as usize);
            let need = &pr.masks[t[9] as usize + 2 * vh..t[9] as usize + 3 * vh];
            let mut rhint = 0usize;
            let rows = (nsheets + 1).min(smax) as usize * h;
            let mut hint = 0usize;
            'rows: for yg in 0..rows {
                let (sheet, ry) = (yg / h, yg % h);
                if ry + vh > h {
                    continue;
                }
                let kbase = ((yg + vh) * w) as u64;
                if kbase * vmax as u64 + vs as u64 >= best as u64 {
                    break;
                }
                let lrow = sheet * h + ry;
                let short = |j: usize| (w as u32 - loss[lrow + j]) < need[j];
                if short(rhint) {
                    continue;
                }
                if let Some(j) = (0..vh).find(|&j| short(j)) {
                    rhint = j;
                    continue;
                }
                let rowbase = (sheet * h + ry) * ww;
                let mut x = 0usize;
                while x <= w - vw {
                    let key = ((kbase + x as u64) * vmax as u64 + vs as u64) as u32;
                    if key >= best {
                        break 'rows;
                    }
                    if let Some(nx) = row_check(pr, &occ, rowbase + hint * ww, t, hint, x) {
                        x = nx;
                        continue;
                    }
                    let hit = (0..vh).filter(|&j| j != hint).find_map(|j| row_check(pr, &occ, rowbase + j * ww, t, j, x).map(|nx| (j, nx)));
                    match hit {
                        Some((j, nx)) => {
                            hint = j;
                            x = nx;
                        }
                        None => {
                            best = key;
                            break 'rows;
                        }
                    }
                }
            }
        }
        keys.push(best);
        if best == NONE {
            continue;
        }
        let sheet = stamp(pr, &mut occ, &mut loss, shape, best);
        nsheets = nsheets.max(sheet + 1);
    }
    keys
}

pub trait Evaluator {
    fn capacity(&self) -> usize;
    fn eval(&mut self, orders: &[Vec<u32>]) -> Vec<Vec<u32>>;
    fn name(&self) -> String;
}

pub struct Cpu<'a> {
    pub pr: &'a Problem,
    pub smax: u32,
    pub pop: usize,
}

impl Evaluator for Cpu<'_> {
    fn capacity(&self) -> usize {
        self.pop
    }
    fn eval(&mut self, orders: &[Vec<u32>]) -> Vec<Vec<u32>> {
        orders.par_iter().map(|o| eval_one(self.pr, o, self.smax)).collect()
    }
    fn name(&self) -> String {
        format!("CPU ({} threads)", rayon::current_num_threads())
    }
}

// ------------------------------------------------------------------ search

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn mutate(pr: &Problem, parent: &[u32], rng: &mut Rng) -> Vec<u32> {
    let n = parent.len();
    let mut o = parent.to_vec();
    if n < 2 {
        return o;
    }
    let ops = [1, 1, 2, 3][rng.below(4)];
    for _ in 0..ops {
        let (i, j) = (rng.below(n), rng.below(n));
        if i == j || (pr.items[o[i] as usize] == pr.items[o[j] as usize] && rng.unit() < 0.8) {
            continue;
        }
        let u = rng.unit();
        if u < 0.6 {
            o.swap(i, j);
        } else if u < 0.9 {
            let v = o.remove(i);
            o.insert(j, v);
        } else {
            let (a, b) = (i.min(j), i.max(j));
            o[a..=b].reverse();
        }
    }
    o
}

/// (unplaced area in cells + copies, sheets used, reach on the last sheet, total reach): smaller is better.
pub type Score = (u64, u64, u64, u64);

#[derive(Clone)]
pub struct Best {
    /// the order: item indices in placement sequence
    pub perm: Vec<u32>,
    /// per item (not per position): 0 = the placement rule picks among the base rotations, g = variant slot g - 1
    pub genes: Vec<u32>,
    pub keys: Vec<u32>,
    pub score: Score,
    pub evaluated: u64,
}

/// Reported after every generation; `improved` carries the new best when there is one.
pub struct Progress<'b> {
    pub generation: u64,
    pub elapsed: f64,
    pub evaluated: u64,
    pub best: &'b Best,
    pub improved: bool,
}

/// Order entries (see `GENE_SHIFT`) of a member.
pub fn entries(pr: &Problem, perm: &[u32], genes: &[u32]) -> Vec<u32> {
    perm.iter().map(|&i| pr.items[i as usize] | genes[i as usize] << GENE_SHIFT).collect()
}

/// What the rotation-gene mutations need to know about each shape.
struct GeneInfo {
    /// per shape: variant slots sorted by angle (a "nudge" moves to a neighbouring angle)
    ring: Vec<Vec<u32>>,
    /// per shape: (angle in [0, 360), slot) of every variant
    angle: Vec<Vec<(f64, u32)>>,
    /// per shape: (long, short) side of its unrotated mask, to group look-alike parts (a set of ribs)
    dims: Vec<(f64, f64)>,
}

impl GeneInfo {
    fn new(pr: &Problem) -> GeneInfo {
        let n = pr.shapes.len() as u32;
        let angle: Vec<Vec<(f64, u32)>> = (0..n)
            .map(|k| (0..pr.counts(k).0).map(|v| (pr.shapes[k as usize].variants[v as usize].angle.rem_euclid(360.0), v)).collect())
            .collect();
        let ring = angle
            .iter()
            .map(|a| {
                let mut a = a.clone();
                a.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
                a.into_iter().map(|x| x.1).collect()
            })
            .collect();
        let dims = pr
            .shapes
            .iter()
            .map(|s| s.variants.first().map_or((0.0, 0.0), |v| (v.test.w.max(v.test.h) as f64, v.test.w.min(v.test.h) as f64)))
            .collect();
        GeneInfo { ring, angle, dims }
    }

    /// The slot of a shape whose angle is closest to `a` degrees.
    fn nearest(&self, shape: u32, a: f64) -> Option<u32> {
        let d = |x: f64| ((x - a).rem_euclid(360.0)).min((a - x).rem_euclid(360.0));
        self.angle[shape as usize].iter().min_by(|x, y| d(x.0).partial_cmp(&d(y.0)).unwrap()).map(|x| x.1)
    }

    fn alike(&self, a: u32, b: u32) -> bool {
        let ((la, sa), (lb, sb)) = (self.dims[a as usize], self.dims[b as usize]);
        (la - lb).abs() <= 0.15 * la.max(lb) && (sa - sb).abs() <= 0.25 * sa.max(sb)
    }
}

/// Change rotation genes: one item back to the rule's choice, to any rotation, or near the rotation it was placed
/// at in the parent; or a whole group of look-alike parts (say, a set of ribs) to one shared tilt, optionally
/// alternating with its half turn along the placement order, so they can nest as a parallel array.
fn mutate_gene(pr: &Problem, gi: &GeneInfo, perm: &[u32], keys: &[u32], genes: &mut [u32], rng: &mut Rng) {
    let i = rng.below(genes.len());
    let shape = pr.items[i];
    let ring = &gi.ring[shape as usize];
    if ring.len() < 2 {
        return;
    }
    // the slot it has now: fixed by its gene, or where the rule put it in the parent
    let pos = perm.iter().position(|&p| p as usize == i).unwrap();
    let cur = match genes[i] {
        0 if keys[pos] != NONE => keys[pos] % pr.vmax,
        0 => ring[rng.below(ring.len())],
        g => g - 1,
    };
    let nudge = |rng: &mut Rng| {
        let at = ring.iter().position(|&v| v == cur).unwrap_or(0) as i64;
        let step = 1 + rng.below(3) as i64;
        ring[(at + if rng.unit() < 0.5 { step } else { -step }).rem_euclid(ring.len() as i64) as usize]
    };
    let u = rng.unit();
    if u < 0.4 {
        // a shared tilt for every part like this one: its current angle, nudged or not, or any angle
        let theta = if rng.unit() < 0.3 { gi.angle[shape as usize][rng.below(ring.len())].0 } else {
            let s = if rng.unit() < 0.5 { cur } else { nudge(rng) };
            gi.angle[shape as usize].iter().find(|x| x.1 == s).unwrap().0
        };
        let alternate = rng.unit() < 0.5;
        let mut k = 0;
        for &p in perm {
            let other = pr.items[p as usize];
            if gi.alike(shape, other) {
                let a = theta + if alternate && k % 2 == 1 { 180.0 } else { 0.0 };
                if let Some(v) = gi.nearest(other, a) {
                    genes[p as usize] = v + 1;
                }
                k += 1;
            }
        }
    } else if u < 0.55 {
        genes[i] = 0;
    } else if u < 0.7 {
        genes[i] = ring[rng.below(ring.len())] + 1;
    } else {
        genes[i] = nudge(rng) + 1;
    }
}

/// (mu + lambda) evolution over part orders and, when the problem has a per-part angle pool, per-part rotation
/// genes: each generation the whole population is evaluated in one batch. Runs until `budget` seconds pass or
/// `stop` is set.
pub fn search(
    pr: &Problem,
    ev: &mut dyn Evaluator,
    budget: f64,
    seed: u64,
    stop: &std::sync::atomic::AtomicBool,
    on: &mut dyn FnMut(&Progress),
) -> Best {
    let n = pr.items.len();
    let mut rng = Rng::new(seed);
    let pool = pr.has_pool();
    let gi = GeneInfo::new(pr);
    let area: Vec<f64> = pr.items.iter().map(|&s| pr.shapes[s as usize].area).collect();
    let dim: Vec<f64> = pr.items.iter().map(|&s| pr.shapes[s as usize].variants.iter().map(|v| v.test.h.max(v.test.w)).max().unwrap_or(0) as f64).collect();
    let by = |f: &dyn Fn(usize) -> f64| {
        let mut o: Vec<u32> = (0..n as u32).collect();
        o.sort_by(|&a, &b| f(b as usize).partial_cmp(&f(a as usize)).unwrap());
        o
    };
    let seeds = vec![by(&|i| area[i]), by(&|i| dim[i]), by(&|i| area[i] * dim[i])];
    let pop = ev.capacity().max(seeds.len());
    let elite_n = (pop / 8).clamp(1, 32);
    let free: Vec<u32> = pr.items.iter().map(|&k| pr.default_gene[k as usize]).collect();
    let mut popn: Vec<(Vec<u32>, Vec<u32>)> = seeds.iter().map(|o| (o.clone(), free.clone())).collect();
    while popn.len() < pop {
        let p = seeds[popn.len() % seeds.len()].clone();
        popn.push((mutate(pr, &p, &mut rng), free.clone()));
    }
    let t0 = Instant::now();
    let mut best: Option<Best> = None;
    // (score, perm, genes, keys)
    let mut elite: Vec<(Score, Vec<u32>, Vec<u32>, Vec<u32>)> = vec![];
    let mut evaluated = 0u64;
    let mut gen = 0u64;
    // generation size adapts so a generation takes about `target` seconds: big jobs still iterate often
    let target = (budget / 20.0).clamp(0.05, 1.0);
    let floor = rayon::current_num_threads().max(seeds.len());
    let mut gen_size: usize;
    loop {
        let tg = Instant::now();
        let orders: Vec<Vec<u32>> = popn.iter().map(|(o, g)| entries(pr, o, g)).collect();
        let keys = ev.eval(&orders);
        evaluated += popn.len() as u64;
        let mut improved = false;
        let scores: Vec<Score> = popn
            .par_iter()
            .zip(&keys)
            .map(|((o, _), ks)| pr.score(&o.iter().map(|&i| pr.items[i as usize]).collect::<Vec<u32>>(), ks))
            .collect();
        for (((o, g), ks), &sc) in popn.iter().zip(&keys).zip(&scores) {
            if best.as_ref().is_none_or(|b| sc < b.score) {
                improved = true;
                best = Some(Best { perm: o.clone(), genes: g.clone(), keys: ks.clone(), score: sc, evaluated: 0 });
            }
            if !elite.iter().any(|e| &e.1 == o && &e.2 == g) {
                elite.push((sc, o.clone(), g.clone(), ks.clone()));
            }
        }
        elite.sort_by(|a, b| a.0.cmp(&b.0));
        elite.truncate(elite_n);
        let dt = tg.elapsed().as_secs_f64().max(1e-6);
        gen_size = ((popn.len() as f64 * target / dt).round() as usize).clamp(floor, ev.capacity().max(floor));
        if let Some(b) = best.as_mut() {
            b.evaluated = evaluated;
            on(&Progress { generation: gen, elapsed: t0.elapsed().as_secs_f64(), evaluated, best: b, improved });
        }
        gen += 1;
        // nothing placed by any order means no part fits on an empty sheet: no order can do better
        let none_fit = best.as_ref().is_some_and(|b| b.score.1 == 0);
        let fixed = n < 2 && !pool;
        if t0.elapsed().as_secs_f64() >= budget || fixed || none_fit || stop.load(std::sync::atomic::Ordering::Relaxed) {
            break;
        }
        popn = (0..gen_size)
            .map(|_| {
                let r = rng.unit();
                let (_, p, g, ks) = &elite[((r * r) * elite.len() as f64) as usize]; // rank-biased parent
                if !pool {
                    return (mutate(pr, p, &mut rng), g.clone());
                }
                // reorder, re-angle, or both
                let u = rng.unit();
                let o = if u < 0.7 { mutate(pr, p, &mut rng) } else { p.clone() };
                let mut g = g.clone();
                if u >= 0.4 {
                    for _ in 0..1 + rng.below(2) {
                        mutate_gene(pr, &gi, p, ks, &mut g, &mut rng);
                    }
                }
                (o, g)
            })
            .collect();
    }
    best.unwrap()
}

// ------------------------------------------------------------------ check

/// Full-resolution check: max out-of-bounds distance (mm: how far a part is inside the margin band, off the
/// outline or into an exclusion) and overlapping pairs (i, j, mm^2).
pub fn check(pr: &Problem, placed: &[(u32, u32, M3)], tol: f64, res: f64) -> (f64, Vec<(usize, usize, f64)>) {
    let geo: Vec<(u32, Vec<(Vec<P>, bool)>, P, P)> = placed
        .par_iter()
        .map(|(shape, sheet, mat)| {
            let polys: Vec<(Vec<P>, bool)> = pr.shapes[*shape as usize]
                .part
                .polylines(tol)
                .into_iter()
                .map(|(p, c)| (p.into_iter().map(|q| svg::apply(mat, q)).collect(), c))
                .collect();
            let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
            for (p, _) in &polys {
                for q in p {
                    lo = [lo[0].min(q[0]), lo[1].min(q[1])];
                    hi = [hi[0].max(q[0]), hi[1].max(q[1])];
                }
            }
            (*sheet, polys, lo, hi)
        })
        .collect();
    let oob = geo.par_iter().map(|(_, polys, _, _)| pr.stock.violation(polys, pr.margin)).reduce(|| 0.0, f64::max);
    let pairs: Vec<(usize, usize)> = (0..geo.len()).flat_map(|a| (a + 1..geo.len()).map(move |b| (a, b))).collect();
    let bad = pairs
        .par_iter()
        .filter_map(|&(a, b)| {
            let (sa, pa, la, ha) = &geo[a];
            let (sb, pb, lb, hb) = &geo[b];
            let lo = [la[0].max(lb[0]), la[1].max(lb[1])];
            let hi = [ha[0].min(hb[0]), ha[1].min(hb[1])];
            if sa != sb || hi[0] <= lo[0] || hi[1] <= lo[1] {
                return None;
            }
            let (gh, gw) = (((hi[1] - lo[1]) / res).ceil() as usize, ((hi[0] - lo[0]) / res).ceil() as usize);
            let px = |ps: &Vec<(Vec<P>, bool)>| -> Vec<Vec<P>> {
                ps.iter().filter(|(_, c)| *c).map(|(p, _)| p.iter().map(|q| [(q[0] - lo[0]) / res, (q[1] - lo[1]) / res]).collect()).collect()
            };
            let (qa, qb) = (px(pa), px(pb));
            let ga = geom::fill(&qa.iter().map(|v| v.as_slice()).collect::<Vec<_>>(), gh, gw, false);
            let gb = geom::fill(&qb.iter().map(|v| v.as_slice()).collect::<Vec<_>>(), gh, gw, false);
            let ov = ga.d.iter().zip(&gb.d).filter(|(x, y)| **x && **y).count() as f64 * res * res;
            (ov > 0.0).then_some((a, b, ov))
        })
        .collect();
    (oob, bad)
}
