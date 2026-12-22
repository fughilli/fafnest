//! The pipeline shared by the CLI and the GUI: settings -> shapes -> problem -> evaluator -> search -> export.

use crate::singulate;
use crate::nest::{self, Best, Evaluator, Problem, Shape, NONE};
use crate::stock::Stock;
use crate::svg;
use rayon::prelude::*;
use std::fmt::Write as _;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// GPU and all CPU cores together
    Hybrid,
    Cpu,
    Gpu,
}

/// All lengths in millimetres.
#[derive(Clone, Debug)]
pub struct Settings {
    /// rectangular sheet size, unless `sheet_svg` is set
    pub sheet: (f64, f64),
    /// SVG whose outermost closed path is the sheet outline; its other paths are exclusions
    pub sheet_svg: Option<String>,
    /// JSON sheet spec (see `Stock::from_json`), instead of `sheet_svg`
    pub sheet_json: Option<String>,
    /// SVGs of further exclusion regions (already cut, clamps, defects), in the sheet's frame
    pub exclude: Vec<String>,
    /// at most this many sheets; copies that don't fit are reported as unplaced (None: as many as needed)
    pub max_sheets: Option<u32>,
    pub margin: f64,
    pub spacing: f64,
    pub res: f64,
    pub tolerance: f64,
    pub angles: Vec<f64>,
    /// further rotations (N evenly spaced, 0 = none) the search may assign to individual parts
    pub part_angles: u32,
    /// what to optimise once everything that fits is placed: strip length, or the reusable offcut left over
    pub objective: nest::Objective,
    /// edges to pack against: one, or several (each gets an equal share of the time; the best result wins)
    pub fill: Vec<nest::Fill>,
    pub holes: bool,
    pub user_unit: Option<f64>,
    pub population: usize,
    pub lanes: u32,
    pub mode: Mode,
    pub seed: u64,
    pub time: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            sheet: (600.0, 400.0),
            sheet_svg: None,
            sheet_json: None,
            exclude: vec![],
            max_sheets: None,
            margin: 3.0,
            spacing: 1.0,
            res: 0.5,
            tolerance: 0.25,
            angles: vec![0.0, 90.0, 180.0, 270.0],
            part_angles: 0,
            objective: nest::Objective::Length,
            fill: vec![nest::Fill::Top],
            holes: false,
            user_unit: None,
            population: 512,
            lanes: 32,
            mode: Mode::Hybrid,
            seed: 0,
            time: 10.0,
        }
    }
}

pub fn evenly_spaced(n: u32) -> Vec<f64> {
    let n = n.max(1);
    (0..n).map(|i| i as f64 * 360.0 / n as f64).collect()
}

/// `part.svg` or `part.svg:N` (N copies).
pub fn parse_part(spec: &str) -> Result<(String, usize), String> {
    if std::path::Path::new(spec).exists() {
        return Ok((spec.to_string(), 1));
    }
    if let Some(i) = spec.rfind([':', '*']) {
        if let Ok(n) = spec[i + 1..].parse::<usize>() {
            if std::path::Path::new(&spec[..i]).exists() {
                return Ok((spec[..i].to_string(), n));
            }
        }
    }
    Err(format!("no such file: {spec}"))
}

/// The stock from the settings: the sheet SVG or rectangle, plus the exclusion SVGs.
pub fn stock(s: &Settings) -> Result<Stock, String> {
    let mut st = match (&s.sheet_svg, &s.sheet_json) {
        (Some(path), _) => Stock::from_svg(path, s.user_unit)?,
        (None, Some(path)) => Stock::from_json(path)?,
        (None, None) => Stock::rect(s.sheet.0, s.sheet.1),
    };
    for path in &s.exclude {
        st.exclude_svg(path, s.user_unit)?;
    }
    Ok(st)
}

/// Load and rasterise every part; returns the problem and the per-order sheet budget. Parts that fit nowhere on
/// an empty sheet are reported through `warn` and left unplaced.
pub fn prepare(specs: &[(String, usize)], s: &Settings, warn: &(dyn Fn(String) + Sync)) -> Result<(Problem, u32), String> {
    let shapes: Vec<Shape> = specs
        .par_iter()
        .map(|(path, _)| {
            let part = svg::Part::load(path, s.user_unit)?;
            if !part.skipped.is_empty() {
                warn(format!("{path}: ignoring <{}> for nesting (still exported)", part.skipped.iter().cloned().collect::<Vec<_>>().join(">, <")));
            }
            let label = std::path::Path::new(path).file_name().unwrap().to_string_lossy().to_string();
            let pool = if s.part_angles > 0 { evenly_spaced(s.part_angles) } else { vec![] };
            Ok(nest::build_shape(part, &s.angles, &pool, s.res, s.tolerance, s.spacing, s.holes, label))
        })
        .collect::<Result<_, String>>()?;
    let items: Vec<u32> = specs.iter().enumerate().flat_map(|(i, (_, n))| std::iter::repeat_n(i as u32, *n)).collect();
    if items.is_empty() {
        return Err("nothing to place".into());
    }
    let mut pr = Problem::with_fill(shapes, items, stock(s)?, s.margin, s.res, s.fill.first().copied().unwrap_or_default())?;
    pr.objective = s.objective;
    let kcap = pr.max_sheets_for_keys();
    if kcap == 0 {
        return Err("sheet grid too large for 32-bit keys; raise the resolution (res)".into());
    }
    let misfits: Vec<u32> = (0..pr.shapes.len() as u32).filter(|&k| !pr.fits(k)).collect();
    for &k in &misfits {
        let n = pr.items.iter().filter(|&&i| i == k).count();
        warn(format!("{} does not fit on the sheet at any allowed rotation; leaving its {n} cop{} unplaced", pr.shapes[k as usize].label, if n == 1 { "y" } else { "ies" }));
    }
    if let Some(m) = s.max_sheets {
        if m == 0 {
            return Err("--sheets must be at least 1".into());
        }
        if m > kcap {
            warn(format!("at most {kcap} sheets fit in 32-bit keys at this resolution; using {kcap}"));
        }
        return Ok((pr, m.min(kcap)));
    }
    // sheet budget per order: what a greedy area-first nest needs, plus one spare
    let mut greedy: Vec<u32> = (0..pr.items.len() as u32).collect();
    greedy.sort_by(|&x, &y| pr.shapes[pr.items[y as usize] as usize].area.partial_cmp(&pr.shapes[pr.items[x as usize] as usize].area).unwrap());
    let gshapes: Vec<u32> = greedy.iter().map(|&i| pr.items[i as usize]).collect();
    let gentries: Vec<u32> = gshapes.iter().map(|&k| k | pr.default_gene[k as usize] << nest::GENE_SHIFT).collect();
    let gkeys = nest::eval_one(&pr, &gentries, (pr.items.len() as u32).min(kcap));
    if gkeys.iter().zip(&gshapes).any(|(&k, s)| k == NONE && !misfits.contains(s)) {
        return Err("parts need more sheets than 32-bit keys allow; raise the resolution (res)".into());
    }
    let smax = (pr.score(&gshapes, &gkeys).1 as u32 + 1).min(kcap);
    Ok((pr, smax))
}

/// A result's rank across problems with different fill directions (their grids differ): unplaced area, sheets,
/// then the objective in mm (strip length, or minus the largest free rectangle's area), then total reach.
fn rank(pr: &Problem, best: &Best) -> (u64, u64, f64, u64) {
    let last = (best.score.1 as u32).max(1) - 1;
    let obj = match pr.objective {
        nest::Objective::Length => sheet_reach(pr, best).last().copied().unwrap_or(0.0),
        nest::Objective::Remnant => -free_rect(pr, best, last).0,
    };
    let unplaced = (best.score.0 as f64 * pr.res * pr.res) as u64;
    (unplaced, best.score.1, obj, best.score.3)
}

/// Prepare and search once per fill direction in `s.fill`, splitting the time budget, and keep the best result.
/// `on` sees every generation of every direction's search with its own problem; `improved` is set only when the
/// result beats everything so far. `evaluated` and `elapsed` run on across directions.
pub fn solve(
    specs: &[(String, usize)],
    s: &Settings,
    warn: &(dyn Fn(String) + Sync),
    stop: &std::sync::atomic::AtomicBool,
    on: &mut dyn FnMut(&Problem, &nest::Progress, &str),
) -> Result<(Problem, Best, String), String> {
    let fills = if s.fill.is_empty() { vec![nest::Fill::Top] } else { s.fill.clone() };
    let share = s.time / fills.len() as f64;
    let mut best: Option<(Problem, Best, (u64, u64, f64, u64))> = None;
    let (mut evaluated, mut engines, t0) = (0u64, vec![], std::time::Instant::now());
    for (n, &fill) in fills.iter().enumerate() {
        if n > 0 && stop.load(std::sync::atomic::Ordering::Relaxed) {
            break;
        }
        let sd = Settings { fill: vec![fill], time: share, ..s.clone() };
        let (pr, smax) = prepare(specs, &sd, warn)?;
        let mut ev = evaluator(&pr, smax, &sd, &|m| warn(m));
        let engine = ev.name();
        let floor = best.as_ref().map(|b| b.2);
        let mut top = floor;
        let r = nest::search(&pr, ev.as_mut(), share, s.seed, stop, &mut |p| {
            let rk = rank(&pr, p.best);
            let better = p.improved && top.is_none_or(|t| rk < t);
            if better {
                top = Some(rk);
            }
            let q = nest::Progress { generation: p.generation, elapsed: t0.elapsed().as_secs_f64(), evaluated: evaluated + p.evaluated, best: p.best, improved: better };
            on(&pr, &q, &engine);
        });
        drop(ev);
        evaluated += r.evaluated;
        engines.push(engine);
        let rk = rank(&pr, &r);
        if best.as_ref().is_none_or(|b| rk < b.2) {
            best = Some((pr, r, rk));
        }
    }
    let (pr, mut b, _) = best.ok_or("nothing to search")?;
    b.evaluated = evaluated;
    engines.dedup();
    Ok((pr, b, engines.join(", ")))
}

pub fn evaluator<'a>(pr: &'a Problem, smax: u32, s: &Settings, warn: &dyn Fn(String)) -> Box<dyn Evaluator + 'a> {
    let cpu = || Box::new(nest::Cpu { pr, smax, pop: rayon::current_num_threads() * 8 });
    if s.mode == Mode::Cpu {
        return cpu();
    }
    #[cfg(feature = "gpu")]
    match crate::gpu::Gpu::new(pr, s.population, smax, s.lanes) {
        Ok(g) if s.mode == Mode::Gpu => Box::new(g),
        Ok(g) => Box::new(crate::gpu::Hybrid { gpu: g, pr, smax, frac_gpu: 0.4 }),
        Err(e) => {
            warn(format!("{e}; falling back to the CPU"));
            cpu()
        }
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (smax, s.population, s.lanes);
        warn("built without the gpu feature; using the CPU".into());
        cpu()
    }
}

/// One placed part.
#[derive(Clone, Debug)]
pub struct Placed {
    pub shape: u32,
    pub copy: usize,
    pub sheet: u32,
    pub matrix: svg::M3,
    pub angle: f64,
    /// position in the placement sequence (the order the nester put it down)
    pub step: usize,
    pub label: String,
}

/// Every copy of a result, sorted by item (stable labels): (shape, copy number, placement step, key or NONE).
fn copies(pr: &Problem, best: &Best) -> Vec<(u32, usize, usize, u32)> {
    let mut idx: Vec<usize> = (0..best.perm.len()).collect();
    idx.sort_by_key(|&k| best.perm[k]);
    let mut n = vec![0usize; pr.shapes.len()];
    idx.iter()
        .map(|&k| {
            let shape = pr.items[best.perm[k] as usize];
            n[shape as usize] += 1;
            (shape, n[shape as usize], k, best.keys[k])
        })
        .collect()
}

/// Placements of a result, sorted by item (stable labels), each carrying its placement step.
pub fn placements(pr: &Problem, best: &Best) -> Vec<Placed> {
    copies(pr, best)
        .into_iter()
        .filter(|c| c.3 != NONE)
        .map(|(shape, copy, step, key)| {
            let (sheet, matrix, angle) = pr.matrix(shape, key);
            Placed { shape, copy, sheet, matrix, angle, step, label: format!("{} #{}", pr.shapes[shape as usize].label, copy) }
        })
        .collect()
}

/// Copies that did not fit, as "label #copy".
pub fn unplaced(pr: &Problem, best: &Best) -> Vec<String> {
    copies(pr, best).into_iter().filter(|c| c.3 == NONE).map(|(shape, copy, _, _)| format!("{} #{}", pr.shapes[shape as usize].label, copy)).collect()
}

/// How far down each sheet the parts reach: the y (mm, sheet frame) of the lowest part bottom, per sheet.
pub fn sheet_reach(pr: &Problem, best: &Best) -> Vec<f64> {
    let mut r = vec![0.0f64; best.score.1 as usize];
    for (&key, &i) in best.keys.iter().zip(&best.perm) {
        if key == NONE {
            continue;
        }
        let s = pr.items[i as usize];
        let (sheet, ry, _, vs) = pr.decode(s, key);
        r[sheet as usize] = r[sheet as usize].max((ry + pr.vt(s, vs)[1]) as f64 * pr.res + pr.origin[1]);
    }
    r
}

fn json_str(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

fn json_m(m: &svg::M3) -> String {
    format!("[{}, {}, {}, {}, {}, {}]", m[0][0], m[1][0], m[0][1], m[1][1], m[0][2], m[1][2])
}

/// Write sheet-N.svg files and placements.json; returns one summary line per sheet.
pub fn export(pr: &Problem, best: &Best, out: &str, outline: bool) -> Result<Vec<String>, String> {
    export_with(pr, best, out, outline, None)
}

/// The outer outline of every part placed on one sheet (stock frame): each part's closed contour enclosing the
/// most area.
pub fn part_outlines(pr: &Problem, placed: &[Placed], sheet: u32) -> Vec<Vec<svg::P>> {
    placed
        .iter()
        .filter(|p| p.sheet == sheet)
        .filter_map(|p| {
            pr.shapes[p.shape as usize]
                .part
                .polylines(0.05)
                .into_iter()
                .filter(|(q, c)| *c && q.len() >= 3)
                .map(|(q, _)| q.into_iter().map(|v| svg::apply(&p.matrix, v)).collect::<Vec<_>>())
                .max_by(|a, b| crate::geom::ring_area(a).abs().total_cmp(&crate::geom::ring_area(b).abs()))
        })
        .collect()
}

/// A ring as JSON, 0.01 mm.
fn ring_json(r: &[svg::P]) -> String {
    format!("[{}]", r.iter().map(|q| format!("[{:.2}, {:.2}]", q[0], q[1])).collect::<Vec<_>>().join(", "))
}

/// SVG group of singulation chords (cut them after the parts).
fn chords_svg(s: &singulate::Singulation) -> String {
    let mut g = String::from(" <g id=\"singulation\" inkscape:label=\"singulation: cut after the parts\" fill=\"none\" stroke=\"#00a000\" stroke-width=\"0.1\">\n");
    for (i, [a, b]) in s.chords.iter().enumerate() {
        let _ = writeln!(g, "  <path id=\"chord{}\" d=\"M{:.4},{:.4} L{:.4},{:.4}\"/>", i + 1, a[0], a[1], b[0], b[1]);
    }
    g.push_str(" </g>\n");
    g
}

/// `export`, optionally singulating each sheet's drop sheet: the chords go into sheet-N.svg (group
/// "singulation"), placements.json and remnant-N.json (whose outline becomes the piece kept for reuse).
pub fn export_with(pr: &Problem, best: &Best, out: &str, outline: bool, sing: Option<&singulate::Params>) -> Result<Vec<String>, String> {
    std::fs::create_dir_all(out).map_err(|e| format!("{out}: {e}"))?;
    let (sw, sh) = pr.sheet;
    let placed = placements(pr, best);
    let reach = sheet_reach(pr, best);
    let mut json = String::new();
    let _ = write!(json, "{{\n \"sheet_mm\": [{sw}, {sh}], \"margin_mm\": {}, \"res_mm\": {},", pr.margin, pr.res);
    if pr.stock.irregular() {
        let _ = write!(json, "\n \"stock\": {},", pr.stock.json());
    }
    let missing = unplaced(pr, best);
    let _ = write!(json, "\n \"unplaced\": [{}],\n \"placements\": [", missing.iter().map(|u| json_str(u)).collect::<Vec<_>>().join(", "));
    for (n, p) in placed.iter().enumerate() {
        let _ = write!(
            json,
            "{}\n  {{\"part\": {}, \"copy\": {}, \"sheet\": {}, \"angle\": {}, \"matrix\": {}}}",
            if n > 0 { "," } else { "" },
            json_str(&pr.shapes[p.shape as usize].part.path),
            p.copy, p.sheet + 1, p.angle, json_m(&p.matrix)
        );
    }
    json.push_str("\n ],\n \"sheets\": [");
    let mut lines = vec![];
    let drawing = outline.then(|| pr.stock.svg());
    for k in 0..best.score.1 as usize {
        let path = format!("{out}/sheet-{}.svg", k + 1);
        let its: Vec<(&svg::Part, svg::M3, String)> =
            placed.iter().filter(|p| p.sheet as usize == k).map(|p| (&pr.shapes[p.shape as usize].part, p.matrix, p.label.clone())).collect();
        let (fa, fr) = free_rect(pr, best, k as u32);
        let cut = sing.map(|sp| singulate::singulate(&pr.stock, &part_outlines(pr, &placed, k as u32), (fa > 0.0).then_some(fr), sp));
        let mut extra = drawing.clone().unwrap_or_default();
        if let Some(c) = &cut {
            extra.push_str(&chords_svg(c));
        }
        svg::write_sheet(&path, sw, sh, &its, (!extra.is_empty()).then_some(extra.as_str())).map_err(|e| format!("{path}: {e}"))?;
        let used: f64 = placed.iter().filter(|p| p.sheet as usize == k).map(|p| pr.shapes[p.shape as usize].area).sum();
        let rem = format!("{out}/remnant-{}.json", k + 1);
        std::fs::write(&rem, remnant_with(pr, &placed, k as u32, fr, cut.as_ref())).map_err(|e| format!("{rem}: {e}"))?;
        lines.push(format!(
            "{path}: {} part(s), used to {:.1} of {sh:.1} mm, {:.0}% of the sheet area; largest free rectangle {:.0} x {:.0} mm ({rem})",
            its.len(), reach[k], 100.0 * used / pr.area, fr[2], fr[3]
        ));
        if let Some(c) = &cut {
            lines.push(format!(
                "  singulation: {} chord(s), {:.0} mm of cutting; the skeleton falls into {} piece(s), the largest {:.0} mm across{}{}{}",
                c.chords.len(), c.length, c.pieces, c.largest_scrap,
                match &c.remnant { Some(_) => format!("; the reusable remnant ({:.0} cm2) stays whole", c.remnant_area / 100.0), None => String::new() },
                if c.oversize > 0 { format!("; {} loose piece(s) larger than --scrap-max (gaps wider than --chord-max)", c.oversize) } else { String::new() },
                if c.unresolved > 0 {
                    format!("; WARNING: {} piece(s) still hooked round parts, near {} (raise --chord-max?)", c.unresolved,
                        c.unresolved_at.iter().map(|q| format!("({:.0}, {:.0})", q[0], q[1])).collect::<Vec<_>>().join(", "))
                } else { String::new() }
            ));
        }
        let sing_json = match &cut {
            None => String::new(),
            Some(c) => format!(
                ", \"singulation\": {{\"chords_mm\": [{}], \"length_mm\": {:.1}, \"scrap_pieces\": {}, \"largest_scrap_mm\": {:.1}, \"oversize\": {}, \"unresolved\": {}, \"unresolved_at_mm\": [{}], \"remnant_area_mm2\": {:.0}, \"remnant_mm\": {}, \"scrap_mm\": [{}]}}",
                c.chords.iter().map(|[a, b]| format!("[[{:.4}, {:.4}], [{:.4}, {:.4}]]", a[0], a[1], b[0], b[1])).collect::<Vec<_>>().join(", "),
                c.length, c.pieces, c.largest_scrap, c.oversize, c.unresolved,
                c.unresolved_at.iter().map(|q| format!("[{:.1}, {:.1}]", q[0], q[1])).collect::<Vec<_>>().join(", "), c.remnant_area,
                c.remnant.as_deref().map(ring_json).unwrap_or_else(|| "null".into()),
                c.scrap.iter().map(|r| ring_json(r)).collect::<Vec<_>>().join(", ")
            ),
        };
        let _ = write!(
            json,
            "{}\n  {{\"file\": {}, \"parts\": {}, \"used_height_mm\": {}, \"utilisation\": {}, \"free_rect_mm\": [{:.2}, {:.2}, {:.2}, {:.2}], \"free_rect_area_mm2\": {:.0}, \"remnant\": {}{}}}",
            if k > 0 { "," } else { "" }, json_str(&path), its.len(), reach[k], used / pr.area, fr[0], fr[1], fr[2], fr[3], fa, json_str(&rem), sing_json
        );
    }
    json.push_str("\n ]\n}\n");
    std::fs::write(format!("{out}/placements.json"), json).map_err(|e| e.to_string())?;
    Ok(lines)
}

/// Largest free rectangle on one sheet of a result: (area mm^2, [x, y, width, height] mm).
pub fn free_rect(pr: &Problem, best: &Best, sheet: u32) -> (f64, [f64; 4]) {
    let shapes: Vec<u32> = best.perm.iter().map(|&i| pr.items[i as usize]).collect();
    pr.free_rect(&shapes, &best.keys, sheet)
}

/// What is left of a sheet once its parts are cut, as stock JSON for `--sheet-json`: the sheet's stock plus
/// every placed part's outline as an exclusion (closed contours filled, open ones as lines).
pub fn remnant(pr: &Problem, placed: &[Placed], sheet: u32, free: [f64; 4]) -> String {
    remnant_with(pr, placed, sheet, free, None)
}

/// `remnant`, after singulation: the stock outline becomes the outline of the piece kept for reuse (the rest of
/// the skeleton falls away as scrap) and every chord is added as a cut line.
pub fn remnant_with(pr: &Problem, placed: &[Placed], sheet: u32, free: [f64; 4], sing: Option<&singulate::Singulation>) -> String {
    let mut st = pr.stock.clone();
    st.rect = false;
    if let Some(s) = sing {
        if let Some(r) = &s.remnant {
            st.outline = r.clone();
        }
        for [a, b] in &s.chords {
            st.exclusions.push((vec![*a, *b], false));
        }
    }
    for p in placed.iter().filter(|p| p.sheet == sheet) {
        for (poly, closed) in pr.shapes[p.shape as usize].part.polylines(0.05) {
            let q: Vec<svg::P> = crate::geom::rdp(&poly, 0.02).into_iter().map(|v| svg::apply(&p.matrix, v)).collect();
            st.exclusions.push((q, closed));
        }
    }
    format!(
        "{{\"sheet_mm\": [{}, {}], \"free_rect_mm\": [{:.2}, {:.2}, {:.2}, {:.2}],\n \"stock\": {}}}\n",
        pr.sheet.0, pr.sheet.1, free[0], free[1], free[2], free[3], st.json()
    )
}

/// Full-resolution check of a result; Err describes what failed.
pub fn check(pr: &Problem, best: &Best) -> Result<(), String> {
    let placed: Vec<(u32, u32, svg::M3)> = placements(pr, best).iter().map(|p| (p.shape, p.sheet, p.matrix)).collect();
    let (oob, bad) = nest::check(pr, &placed, 0.01, 0.02);
    if oob > 0.01 || bad.iter().any(|b| b.2 > 0.01) {
        return Err(format!("CHECK FAILED: out of bounds by {oob:.3} mm, overlaps {bad:?}"));
    }
    Ok(())
}

/// Records every improvement of a search (for animations): part outlines once, then one frame per new best.
pub struct Trace {
    out: String,
}

impl Trace {
    pub fn new(pr: &Problem) -> Trace {
        let mut out = String::new();
        let _ = write!(out, "{{\n \"sheet_mm\": [{}, {}], \"margin_mm\": {},", pr.sheet.0, pr.sheet.1, pr.margin);
        let _ = write!(out, "\n \"objective\": \"{}\",\n \"stock\": {},\n \"shapes\": [", if pr.objective == nest::Objective::Remnant { "remnant" } else { "length" }, pr.stock.json());
        for (i, s) in pr.shapes.iter().enumerate() {
            let polys: Vec<String> = s
                .part
                .polylines(0.05)
                .iter()
                .map(|(p, c)| {
                    let q = crate::geom::rdp(p, 0.05);
                    format!("{{\"closed\": {c}, \"pts\": [{}]}}", q.iter().map(|v| format!("[{:.3},{:.3}]", v[0], v[1])).collect::<Vec<_>>().join(","))
                })
                .collect();
            let _ = write!(out, "{}\n  {{\"label\": {}, \"polylines\": [{}]}}", if i > 0 { "," } else { "" }, json_str(&s.label), polys.join(","));
        }
        out.push_str("\n ],\n \"frames\": [");
        Trace { out }
    }

    pub fn record(&mut self, pr: &Problem, p: &nest::Progress) {
        let first = self.out.ends_with('[');
        let placed = placements(pr, p.best);
        let items: Vec<String> = placed
            .iter()
            .map(|q| format!("{{\"shape\": {}, \"sheet\": {}, \"step\": {}, \"matrix\": {}}}", q.shape, q.sheet, q.step, json_m(&q.matrix)))
            .collect();
        let last = (p.best.score.1 as u32).max(1) - 1;
        let (fa, fr) = free_rect(pr, p.best, last);
        let _ = write!(
            self.out,
            "{}\n  {{\"t\": {:.4}, \"generation\": {}, \"evaluated\": {}, \"sheets\": {}, \"reach_mm\": {:.2}, \"free_rect_mm\": [{:.2}, {:.2}, {:.2}, {:.2}], \"free_rect_area_mm2\": {:.0}, \"unplaced\": {}, \"items\": [{}]}}",
            if first { "" } else { "," },
            p.elapsed, p.generation, p.evaluated, p.best.score.1, sheet_reach(pr, p.best).last().copied().unwrap_or(0.0),
            fr[0], fr[1], fr[2], fr[3], fa, unplaced(pr, p.best).len(), items.join(", ")
        );
    }

    pub fn finish(mut self, path: &str) -> Result<(), String> {
        self.out.push_str("\n ]\n}\n");
        std::fs::write(path, self.out).map_err(|e| format!("{path}: {e}"))
    }
}
