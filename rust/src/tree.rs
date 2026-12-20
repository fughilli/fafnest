//! Exact placement over many rotations at once, by branch and bound over angle intervals.
//!
//! A shape's rotation variants (in angle order) are the leaves of a binary tree; each inner node covers a
//! contiguous run of angles. All variants are lined up in one frame on an anchor: a column (the rotated
//! bounding-box centre, the pivot) and a row (the bottom edge, or the pivot too; see `Anchor`). A node keeps its
//! **core**: the cells every variant under it covers, in that frame. Wherever the core collides, every variant
//! under the node collides, so a whole interval of angles is ruled out with one test.
//!
//! The search runs anchor row by anchor row, top of the sheet first. At each row the candidate pivot columns
//! are a list of ranges; a node's core narrows it, its children inherit the narrowed list, and a leaf tests its
//! own mask exactly. The first row where any leaf fits wins, at its leftmost column, then the first variant.
//! With `Anchor::Bottom` that is the key of `nest::eval_one`, so the two evaluators agree placement for
//! placement.
//!
//! A mask row is a list of runs of set cells, and an occupancy row a list of free runs. A run of length L at
//! offset a fits at pivot column p when [p + a, p + a + L) lies inside one free run [s, e): p in [s - a, e - L - a].

use crate::nest::{self, Evaluator, Problem, NONE};
use rayon::prelude::*;

/// Which row of a placed part the placement rule ranks by (smaller first).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Anchor {
    /// the bottom edge (reach): the rule of the plain evaluators
    Bottom,
    /// the part's centre: the point it rotates about, so a part is never tilted just to tuck its edge higher
    Centre,
}

pub struct Row {
    /// sheet row minus anchor row
    pub o: i32,
    /// (offset from the pivot column, length) of each run of set cells
    pub runs: Vec<(i32, u32)>,
    /// longest run: a sheet row whose longest free run is shorter cannot host it
    pub need: u32,
}

pub struct Node {
    /// variant slots [lo, hi)
    pub lo: u32,
    pub hi: u32,
    pub kids: Option<(u32, u32)>,
    pub rows: Vec<Row>,
    /// largest pivot column of the variants under it (bounds the columns still worth testing)
    pub maxpivot: u32,
}

pub struct Tree {
    pub nodes: Vec<Node>,
    /// the tree over the base rotations (None if there are none); other slots are lone leaves
    pub root: Option<u32>,
    /// per variant slot: its leaf node
    pub leaf: Vec<u32>,
    /// per variant slot: pivot column and anchor row in its test mask, test mask height and width
    pub pivot: Vec<u32>,
    pub arow: Vec<u32>,
    pub h: Vec<u32>,
    pub w: Vec<u32>,
}

/// Pivot column and anchor row of one variant's test mask.
pub fn anchor(pr: &Problem, v: &nest::Variant, a: Anchor) -> (u32, u32) {
    let cell = |k: usize| (((v.pivot[k] - v.origin[k]) / pr.res).floor().max(0.0) as u32);
    let col = cell(0).min(v.test.w as u32 - 1);
    let row = match a {
        Anchor::Bottom => v.test.h as u32,
        Anchor::Centre => cell(1).min(v.test.h as u32 - 1),
    };
    (col, row)
}

impl Tree {
    /// The tree of one shape's variants (those the problem kept); empty if the shape fits nowhere.
    pub fn new(pr: &Problem, shape: u32, a: Anchor) -> Tree {
        let (n, nb) = pr.counts(shape);
        let s = &pr.shapes[shape as usize];
        let vs: Vec<&nest::Variant> = s.variants.iter().take(n as usize).collect();
        let (pivot, arow): (Vec<u32>, Vec<u32>) = vs.iter().map(|v| anchor(pr, v, a)).unzip();
        let h: Vec<u32> = vs.iter().map(|v| v.test.h as u32).collect();
        let w: Vec<u32> = vs.iter().map(|v| v.test.w as u32).collect();
        let mut t = Tree { nodes: vec![], root: None, leaf: vec![0; n as usize], pivot, arow, h, w };
        if n == 0 {
            return t;
        }
        // the frame: rows omin.. relative to the anchor row, columns from -pmax relative to the pivot
        let pmax = *t.pivot.iter().max().unwrap() as i32;
        let fw = (0..n as usize).map(|l| t.w[l] as i32 - t.pivot[l] as i32).max().unwrap() + pmax;
        let omin = (0..n as usize).map(|l| -(t.arow[l] as i32)).min().unwrap();
        let omax = (0..n as usize).map(|l| t.h[l] as i32 - t.arow[l] as i32).max().unwrap();
        let frame = Frame { fw: fw as usize, fh: (omax - omin) as usize, pmax, omin };
        if nb > 0 {
            t.root = Some(t.build(&frame, &vs, 0, nb).0);
        }
        for l in nb..n {
            t.build(&frame, &vs, l, l + 1);
        }
        t
    }

    fn build(&mut self, f: &Frame, vs: &[&nest::Variant], lo: u32, hi: u32) -> (u32, Vec<bool>) {
        let (kids, grid) = if hi - lo == 1 {
            let (l, v) = (lo as usize, &vs[lo as usize].test);
            let mut g = vec![false; f.fh * f.fw];
            for r in 0..v.h {
                let fr = (r as i32 - self.arow[l] as i32 - f.omin) as usize;
                for c in 0..v.w {
                    if v.d[r * v.w + c] {
                        g[fr * f.fw + (c as i32 - self.pivot[l] as i32 + f.pmax) as usize] = true;
                    }
                }
            }
            (None, g)
        } else {
            let mid = lo + (hi - lo) / 2;
            let (a, ga) = self.build(f, vs, lo, mid);
            let (b, gb) = self.build(f, vs, mid, hi);
            (Some((a, b)), ga.iter().zip(&gb).map(|(x, y)| *x && *y).collect())
        };
        let mut rows = vec![];
        for fr in 0..f.fh {
            let line = &grid[fr * f.fw..(fr + 1) * f.fw];
            let mut runs = vec![];
            let mut c = 0;
            while c < f.fw {
                if !line[c] {
                    c += 1;
                    continue;
                }
                let s = c;
                while c < f.fw && line[c] {
                    c += 1;
                }
                runs.push((s as i32 - f.pmax, (c - s) as u32));
            }
            if !runs.is_empty() {
                let need = runs.iter().map(|r| r.1).max().unwrap();
                rows.push(Row { o: fr as i32 + f.omin, runs, need });
            }
        }
        // test the widest rows first: they rule out the most columns
        rows.sort_by_key(|r| std::cmp::Reverse(r.runs.iter().map(|x| x.1).sum::<u32>()));
        let maxpivot = (lo..hi).map(|l| self.pivot[l as usize]).max().unwrap();
        if kids.is_none() {
            self.leaf[lo as usize] = self.nodes.len() as u32;
        }
        self.nodes.push(Node { lo, hi, kids, rows, maxpivot });
        ((self.nodes.len() - 1) as u32, grid)
    }
}

struct Frame {
    fw: usize,
    fh: usize,
    pmax: i32,
    omin: i32,
}

/// Free runs [s, e) of one packed occupancy row of w cells.
fn free_runs(occ: &[u32], row: usize, w: usize, out: &mut Vec<(u32, u32)>) {
    out.clear();
    let mut c = 0usize;
    while c < w {
        // next free cell
        let mut k = c >> 5;
        let mut bits = !occ[row + k] & (u32::MAX << (c & 31));
        while bits == 0 && (k + 1) * 32 < w {
            k += 1;
            bits = !occ[row + k];
        }
        if bits == 0 {
            break;
        }
        let s = k * 32 + bits.trailing_zeros() as usize;
        if s >= w {
            break;
        }
        // next occupied cell after it
        let mut k = s >> 5;
        let mut bits = occ[row + k] & (u32::MAX << (s & 31));
        while bits == 0 && (k + 1) * 32 < w {
            k += 1;
            bits = occ[row + k];
        }
        let e = if bits == 0 { w } else { (k * 32 + bits.trailing_zeros() as usize).min(w) };
        out.push((s as u32, e as u32));
        c = e;
    }
}

/// Candidates are sorted, disjoint, inclusive ranges of pivot columns.
type Ranges = Vec<(i32, i32)>;

/// Work buffers for one evaluation.
struct Scratch {
    /// candidate ranges, one per tree depth
    cand: Vec<Ranges>,
    tmp: Ranges,
    /// per node: index of the row that last emptied its candidates
    hint: Vec<u32>,
    tests: u64,
}

struct Ctx<'a> {
    pr: &'a Problem,
    /// free runs of every occupancy row
    runs: &'a [Vec<(u32, u32)>],
    loss: &'a [u32],
    /// first occupancy row of the sheet, and the anchor row on it
    sheet_row: usize,
    y: i32,
}

impl Ctx<'_> {
    /// Narrow `c` to the pivot columns where row `row` of a node fits; false if none remain.
    fn and_row(&self, sc: &mut Scratch, c: &mut Ranges, row: &Row) -> bool {
        let free = &self.runs[self.sheet_row + (self.y + row.o) as usize];
        for &(a, l) in &row.runs {
            sc.tests += 1;
            // a run of length l at offset a fits at p when [p + a, p + a + l) lies in one free run [s, e)
            let out = &mut sc.tmp;
            out.clear();
            let (mut i, mut j) = (0, 0);
            while i < c.len() && j < free.len() {
                let (s, e) = free[j];
                if e - s < l {
                    j += 1;
                    continue;
                }
                let (fl, fh) = (s as i32 - a, (e - l) as i32 - a);
                let (cl, ch) = c[i];
                let (lo, hi) = (cl.max(fl), ch.min(fh));
                if lo <= hi {
                    out.push((lo, hi));
                }
                if ch < fh {
                    i += 1;
                } else {
                    j += 1;
                }
            }
            std::mem::swap(c, out);
            if c.is_empty() {
                return false;
            }
        }
        true
    }

    /// Visit node `n` with candidate columns `sc.cand[depth]`; updates `best` = (x, variant slot).
    fn visit(&self, t: &Tree, n: u32, depth: usize, sc: &mut Scratch, best: &mut Option<(u32, u32)>) {
        let node = &t.nodes[n as usize];
        let w = self.pr.w;
        // cheap rejections first: core rows off the sheet, or rows wider than the longest free run there
        let h = self.pr.h as i32;
        for row in &node.rows {
            let y = self.y + row.o;
            if y < 0 || y >= h || w - self.loss[self.sheet_row + y as usize] < row.need {
                return;
            }
        }
        let leaf = node.kids.is_none().then_some(node.lo as usize);
        if leaf.is_some_and(|l| self.y < t.arow[l] as i32 || self.y - t.arow[l] as i32 + t.h[l] as i32 > h) {
            return;
        }
        if sc.cand.len() <= depth + 1 {
            sc.cand.push(vec![]);
        }
        let mut c = std::mem::take(&mut sc.cand[depth + 1]);
        // pivot columns: left of the best column found so far at this reach (a later variant must beat it), and
        // for a leaf, those that keep its whole mask on the sheet
        let mut hi = w as i32 - 1;
        let mut lo = 0i32;
        if let Some((bx, _)) = *best {
            hi = hi.min(bx as i32 + node.maxpivot as i32 - 1);
        }
        if let Some(l) = leaf {
            lo = t.pivot[l] as i32;
            hi = hi.min((w - t.w[l] + t.pivot[l]) as i32);
        }
        c.clear();
        c.extend(sc.cand[depth].iter().filter_map(|&(a, b)| {
            let (a, b) = (a.max(lo), b.min(hi));
            (a <= b).then_some((a, b))
        }));
        let mut ok = !c.is_empty();
        if ok {
            let hint = sc.hint[n as usize] as usize;
            for i in std::iter::once(hint).chain((0..node.rows.len()).filter(|&i| i != hint)) {
                if i < node.rows.len() && !self.and_row(sc, &mut c, &node.rows[i]) {
                    sc.hint[n as usize] = i as u32;
                    ok = false;
                    break;
                }
            }
        }
        if let (true, Some(l)) = (ok, leaf) {
            let x = c[0].0 as u32 - t.pivot[l];
            if best.is_none_or(|b| (x, node.lo) < b) {
                *best = Some((x, node.lo));
            }
        }
        sc.cand[depth + 1] = c;
        if let (true, Some((a, b))) = (ok, node.kids) {
            self.visit(t, a, depth + 1, sc, best);
            self.visit(t, b, depth + 1, sc, best);
        }
    }
}

/// The same placements as `nest::eval_one`, found through the angle trees; also returns the run tests made.
pub fn eval_tree(pr: &Problem, trees: &[Tree], order: &[u32], smax: u32) -> (Vec<u32>, u64) {
    let (w, h, ww, vmax) = (pr.w as usize, pr.h as usize, pr.ww as usize, pr.vmax as u64);
    let (mut occ, mut loss) = nest::fresh(pr, smax);
    let mut runs: Vec<Vec<(u32, u32)>> = vec![vec![]; smax as usize * h];
    for (y, r) in runs.iter_mut().enumerate() {
        free_runs(&occ, y * ww, w, r);
    }
    let mut nsheets = 0u32;
    let mut keys = Vec::with_capacity(order.len());
    let mut sc = Scratch { cand: vec![vec![(0, w as i32 - 1)]], tmp: vec![], hint: vec![], tests: 0 };
    for &entry in order {
        let (shape, slots) = pr.slots(entry);
        let t = &trees[shape as usize];
        let mut key = NONE;
        // the whole base tree, or the lone leaf of a fixed rotation
        let start = match entry >> nest::GENE_SHIFT {
            0 => t.root,
            _ if slots.is_empty() => None,
            _ => Some(t.leaf[slots.start as usize]),
        };
        if let Some(start) = start {
            sc.hint.clear();
            sc.hint.resize(t.nodes.len(), 0);
            let ylo = slots.clone().map(|l| t.arow[l as usize] as i32).min().unwrap();
            let yhi = slots.clone().map(|l| h as i32 - t.h[l as usize] as i32 + t.arow[l as usize] as i32).max().unwrap();
            'sheets: for sheet in 0..(nsheets + 1).min(smax) as usize {
                for y in ylo..=yhi {
                    let cx = Ctx { pr, runs: &runs, loss: &loss, sheet_row: sheet * h, y };
                    let mut best = None;
                    cx.visit(t, start, 0, &mut sc, &mut best);
                    if let Some((x, v)) = best {
                        let ry = (y - t.arow[v as usize] as i32) as usize;
                        key = (((sheet * h + ry + t.h[v as usize] as usize) as u64 * w as u64 + x as u64) * vmax + v as u64) as u32;
                        break 'sheets;
                    }
                }
            }
        }
        keys.push(key);
        if key != NONE {
            let sheet = nest::stamp(pr, &mut occ, &mut loss, shape, key);
            nsheets = nsheets.max(sheet + 1);
            let (_, ry, _, vs) = pr.decode(shape, key);
            let vt = pr.vt(shape, vs);
            let (sh, spad) = (vt[5] as i64, vt[8] as i64);
            for ty in (ry as i64 - spad).max(0)..(ry as i64 - spad + sh).min(h as i64) {
                let y = sheet as usize * h + ty as usize;
                free_runs(&occ, y * ww, w, &mut runs[y]);
            }
        }
    }
    (keys, sc.tests)
}

/// CPU evaluator through the angle trees.
pub struct TreeCpu<'a> {
    pub pr: &'a Problem,
    pub anchor: Anchor,
    pub trees: Vec<Tree>,
    pub smax: u32,
    pub pop: usize,
}

impl<'a> TreeCpu<'a> {
    pub fn new(pr: &'a Problem, smax: u32, anchor: Anchor) -> TreeCpu<'a> {
        let trees = (0..pr.shapes.len() as u32).into_par_iter().map(|k| Tree::new(pr, k, anchor)).collect();
        TreeCpu { pr, anchor, trees, smax, pop: rayon::current_num_threads() * 8 }
    }
}

impl Evaluator for TreeCpu<'_> {
    fn capacity(&self) -> usize {
        self.pop
    }
    fn eval(&mut self, orders: &[Vec<u32>]) -> Vec<Vec<u32>> {
        orders.par_iter().map(|o| eval_tree(self.pr, &self.trees, o, self.smax).0).collect()
    }
    fn name(&self) -> String {
        let rule = if self.anchor == Anchor::Centre { ", lowest centre" } else { "" };
        format!("CPU angle tree{rule} ({} threads)", rayon::current_num_threads())
    }
}

/// The placement rule by brute force: every variant at every anchor row and column, cell by cell. Slow; for tests.
pub fn eval_reference(pr: &Problem, order: &[u32], smax: u32, a: Anchor) -> Vec<u32> {
    let (w, h, ww, vmax) = (pr.w as usize, pr.h as usize, pr.ww as usize, pr.vmax as u64);
    let (mut occ, mut loss) = nest::fresh(pr, smax);
    let mut nsheets = 0u32;
    let mut keys = vec![];
    for &entry in order {
        let (shape, slots) = pr.slots(entry);
        let s = &pr.shapes[shape as usize];
        let mut best: Option<(usize, i32, usize, usize)> = None; // (sheet, anchor row, x, variant)
        for sheet in 0..(nsheets + 1).min(smax) as usize {
            for vs in slots.clone().map(|v| v as usize) {
                let v = &s.variants[vs];
                let (_, ar) = anchor(pr, v, a);
                let m = &v.test;
                for ry in 0..=h.saturating_sub(m.h) {
                    let y = ry as i32 + ar as i32;
                    if best.is_some_and(|b| (sheet, y) > (b.0, b.1)) {
                        break;
                    }
                    for x in 0..=w.saturating_sub(m.w) {
                        if best.is_some_and(|b| (sheet, y, x, vs) > b) {
                            break;
                        }
                        let hit = (0..m.h).any(|r| {
                            (0..m.w).any(|c| m.d[r * m.w + c] && occ[(sheet * h + ry + r) * ww + (x + c) / 32] >> ((x + c) % 32) & 1 != 0)
                        });
                        if !hit {
                            best = Some((sheet, y, x, vs));
                            break;
                        }
                    }
                }
            }
            if best.is_some() {
                break;
            }
        }
        let key = best.map_or(NONE, |(sheet, y, x, vs)| {
            let v = &s.variants[vs];
            let ry = (y - anchor(pr, v, a).1 as i32) as usize;
            (((sheet * h + ry + v.test.h) as u64 * w as u64 + x as u64) * vmax + vs as u64) as u32
        });
        keys.push(key);
        if key != NONE {
            nsheets = nsheets.max(nest::stamp(pr, &mut occ, &mut loss, shape, key) + 1);
        }
    }
    keys
}
