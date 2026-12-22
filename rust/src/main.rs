//! fafnest CLI.

use clap::Parser;
use fafnest::job::{self, Mode, Settings};
use fafnest::nest;
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "fafnest", version, about = "Fast As F#$& Nester: GPU + CPU raster nesting of SVG parts")]
struct Args {
    /// SVG files, one part each; `part.svg:N` places N copies
    #[arg(required = true)]
    parts: Vec<String>,
    /// Output directory
    #[arg(short, long, default_value = "nested")]
    out: String,
    /// Sheet size WxH, e.g. 600x400
    #[arg(long, required_unless_present_any = ["sheet_svg", "sheet_json"], conflicts_with_all = ["sheet_svg", "sheet_json"])]
    sheet: Option<String>,
    /// Sheet of any shape: the outermost closed path of this SVG is the outline, inner paths are holes
    #[arg(long, value_name = "FILE", conflicts_with = "sheet_json")]
    sheet_svg: Option<String>,
    /// Sheet of any shape from JSON: {"outline_mm": [[x, y], ...], "exclude_mm": [[[x, y], ...], ...]}
    #[arg(long, value_name = "FILE")]
    sheet_json: Option<String>,
    /// SVG of regions to keep clear (already cut, clamps, defects), in the sheet's frame; repeatable
    #[arg(long, value_name = "FILE")]
    exclude: Vec<String>,
    /// Use at most N sheets; copies that don't fit are reported as unplaced
    #[arg(long, value_name = "N")]
    sheets: Option<u32>,
    /// Units of --sheet/--margin/--spacing/--res/--tolerance: mm, cm or in
    #[arg(long, default_value = "mm")]
    units: String,
    /// Keep-out band along the sheet edges
    #[arg(long, default_value_t = 3.0)]
    margin: f64,
    /// Minimum gap between parts
    #[arg(long, default_value_t = 1.0)]
    spacing: f64,
    /// Raster cell size; smaller = tighter packing, slower
    #[arg(long, default_value_t = 0.5)]
    res: f64,
    /// Decimation tolerance of the nesting proxy; masks are grown by it, so the result stays collision-free
    #[arg(long, default_value_t = 0.25)]
    tolerance: f64,
    /// Number of evenly spaced rotations to try
    #[arg(long, default_value_t = 4)]
    rotations: u32,
    /// Explicit comma-separated rotation angles in degrees (overrides --rotations)
    #[arg(long)]
    angles: Option<String>,
    /// What to optimise once everything that fits is placed: `length` (shortest strip) or `remnant` (leave the
    /// largest free rectangle on the last sheet, for reuse; pass remnant-N.json back with --sheet-json)
    #[arg(long, default_value = "length")]
    objective: String,
    /// Edge to pack parts against: top, left, bottom, right, or auto (try all four, a quarter of the time each,
    /// keep the best). Default: top, or auto with --objective remnant
    #[arg(long, value_name = "EDGE")]
    fill_from: Option<String>,
    /// Also let the search give individual parts any of N evenly spaced angles (e.g. 72 = 5° steps; 0 = off)
    #[arg(long, default_value_t = 0, value_name = "N")]
    part_angles: u32,
    /// Search time budget in seconds
    #[arg(long, default_value_t = 10.0)]
    time: f64,
    /// Part orders evaluated per GPU batch (GPU memory permitting)
    #[arg(long, default_value_t = 512)]
    population: usize,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Let parts nest inside other parts' holes (only if every closed contour inside a part is a cut)
    #[arg(long)]
    holes: bool,
    /// Override: millimetres per SVG user unit in the inputs
    #[arg(long)]
    user_unit: Option<f64>,
    /// Draw the sheet outline and exclusions in the output (do not cut them!)
    #[arg(long)]
    outline: bool,
    /// Singulate the drop sheet: add cuts ("chords", made after the parts) across the skeleton at the parts'
    /// inflection points and corners so it falls apart into small pieces that don't hook the parts; the reusable
    /// remnant is left whole (Rust only)
    #[arg(long)]
    singulate: bool,
    /// With --singulate: largest scrap piece, across (mm)
    #[arg(long, default_value_t = 60.0, value_name = "MM")]
    scrap_max: f64,
    /// With --singulate: longest chord (mm)
    #[arg(long, default_value_t = 40.0, value_name = "MM")]
    chord_max: f64,
    /// With --singulate: free regions where a disc of this radius fits (and the free rectangle) are kept for reuse
    #[arg(long, default_value_t = 15.0, value_name = "MM")]
    keep_radius: f64,
    /// With --singulate: a scrap piece whose convex hull covers parts by more than this fraction of its own area
    /// counts as hooked round them and is cut further
    #[arg(long, default_value_t = 0.3, value_name = "FRACTION")]
    hook: f64,
    /// Use only the CPU (all cores)
    #[arg(long, conflicts_with = "gpu_only")]
    cpu: bool,
    /// Use only the GPU (default: GPU and CPU together)
    #[arg(long)]
    gpu_only: bool,
    /// Skip the full-resolution overlap check
    #[arg(long)]
    no_check: bool,
    /// Print placements.json on stdout (the progress report goes to stderr)
    #[arg(long)]
    json: bool,
    /// Record every improvement to a JSON trace (input for tools/animate.py)
    #[arg(long)]
    trace: Option<String>,
    /// GPU threads per (order, rotation) row sweep
    #[arg(long, default_value_t = 32, hide = true)]
    lanes: u32,
    /// Evaluate random orders on both GPU and CPU and compare (debugging)
    #[arg(long, hide = true)]
    verify_gpu: bool,
    /// Use the angle-tree CPU evaluator
    #[arg(long, hide = true)]
    tree: bool,
    /// With --tree: rank placements by the part's centre row instead of its bottom edge
    #[arg(long, hide = true)]
    centre: bool,
    /// With --verify-tree: also compare against the brute-force reference on this many orders
    #[arg(long, hide = true, default_value_t = 0)]
    verify_brute: usize,
    /// Evaluate N random orders with the angle tree and the plain CPU evaluator, compare and time them
    #[arg(long, hide = true, value_name = "N")]
    verify_tree: Option<usize>,
}

/// A shuffled order of every item; with a per-part angle pool, about half the items get a random fixed rotation.
fn random_order(pr: &nest::Problem, rng: &mut nest::Rng) -> Vec<u32> {
    let mut o: Vec<u32> = pr.items.clone();
    for i in (1..o.len()).rev() {
        o.swap(i, rng.below(i + 1));
    }
    if pr.has_pool() {
        for e in o.iter_mut() {
            let n = pr.counts(*e).0;
            if n > 0 && rng.unit() < 0.5 {
                *e |= (rng.below(n as usize) as u32 + 1) << nest::GENE_SHIFT;
            }
        }
    }
    o
}

fn main() {
    if let Err(e) = run(Args::parse()) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run(a: Args) -> Result<(), String> {
    let u = match a.units.as_str() {
        "mm" => 1.0,
        "cm" => 10.0,
        "in" => 25.4,
        x => return Err(format!("unknown units {x}")),
    };
    let sheet = match &a.sheet {
        Some(v) => {
            let dims: Vec<f64> =
                v.to_lowercase().split('x').map(|v| v.trim().parse::<f64>()).collect::<Result<_, _>>().map_err(|_| "--sheet must look like 600x400")?;
            if dims.len() != 2 {
                return Err("--sheet must look like 600x400".into());
            }
            (dims[0] * u, dims[1] * u)
        }
        None => (0.0, 0.0),
    };
    let s = Settings {
        sheet,
        sheet_svg: a.sheet_svg.clone(),
        sheet_json: a.sheet_json.clone(),
        exclude: a.exclude.clone(),
        max_sheets: a.sheets,
        margin: a.margin * u,
        spacing: a.spacing * u,
        res: a.res * u,
        tolerance: a.tolerance * u,
        angles: match &a.angles {
            Some(s) => s.split(',').map(|v| v.trim().parse::<f64>().map_err(|_| format!("bad angle {v}"))).collect::<Result<_, _>>()?,
            None => job::evenly_spaced(a.rotations),
        },
        part_angles: a.part_angles,
        fill: match a.fill_from.as_deref().unwrap_or(if a.objective == "remnant" { "auto" } else { "top" }) {
            "top" => vec![nest::Fill::Top],
            "left" => vec![nest::Fill::Left],
            "bottom" => vec![nest::Fill::Bottom],
            "right" => vec![nest::Fill::Right],
            "auto" => nest::Fill::ALL.to_vec(),
            f => return Err(format!("--fill-from must be top, left, bottom, right or auto, not {f}")),
        },
        objective: match a.objective.as_str() {
            "length" => nest::Objective::Length,
            "remnant" => nest::Objective::Remnant,
            o => return Err(format!("--objective must be length or remnant, not {o}")),
        },
        holes: a.holes,
        user_unit: a.user_unit,
        population: a.population,
        lanes: a.lanes,
        mode: if a.cpu { Mode::Cpu } else if a.gpu_only || a.verify_gpu { Mode::Gpu } else { Mode::Hybrid },
        seed: a.seed,
        time: a.time,
    };
    let warn = |m: String| eprintln!("warning: {m}");
    // with --json, stdout carries only placements.json
    let json = a.json;
    macro_rules! say {
        ($($t:tt)*) => {
            if json { eprintln!($($t)*) } else { println!($($t)*) }
        };
    }

    let t0 = Instant::now();
    let specs: Vec<(String, usize)> = a.parts.iter().map(|p| job::parse_part(p)).collect::<Result<_, _>>()?;
    let (pr, smax) = job::prepare(&specs, &s, &warn)?;
    say!("prepared {} part(s), {} to place, grid {}x{} cells, in {:.2}s", pr.shapes.len(), pr.items.len(), pr.w, pr.h, t0.elapsed().as_secs_f64());

    if let Some(n) = a.verify_tree {
        let mut rng = nest::Rng::new(a.seed + 11);
        let orders: Vec<Vec<u32>> = (0..n)
            .map(|_| {
                random_order(&pr, &mut rng)
            })
            .collect();
        let tb = Instant::now();
        let rule = if a.centre { fafnest::tree::Anchor::Centre } else { fafnest::tree::Anchor::Bottom };
        let tc = fafnest::tree::TreeCpu::new(&pr, smax, rule);
        let build = tb.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let c: Vec<Vec<u32>> = orders.par_iter().map(|o| if a.centre { fafnest::tree::eval_tree(&pr, &tc.trees, o, smax).0 } else { nest::eval_one(&pr, o, smax) }).collect();
        let brute = orders.iter().take(a.verify_brute).zip(&c).filter(|(o, k)| &fafnest::tree::eval_reference(&pr, o, smax, rule) == *k).count();
        if a.verify_brute > 0 {
            say!("verify-tree: {brute} of {} orders identical to the brute-force reference", a.verify_brute.min(n));
            if brute != a.verify_brute.min(n) {
                return Err("angle tree and brute-force reference disagree".into());
            }
        }
        let plain = t1.elapsed().as_secs_f64();
        let t2 = Instant::now();
        let g: Vec<(Vec<u32>, u64)> = orders.par_iter().map(|o| fafnest::tree::eval_tree(&pr, &tc.trees, o, smax)).collect();
        let tree = t2.elapsed().as_secs_f64();
        let same = g.iter().zip(&c).filter(|(x, y)| &x.0 == *y).count();
        let tests: u64 = g.iter().map(|x| x.1).sum();
        say!(
            "verify-tree: {same} of {n} orders identical; plain {:.1} nests/s, tree {:.1} nests/s ({:.1}x), tree build {build:.2}s, {:.0} run tests/nest, {} variants max",
            n as f64 / plain,
            n as f64 / tree,
            plain / tree,
            tests as f64 / n as f64,
            pr.vmax
        );
        if same != n {
            for (i, (x, y)) in g.iter().zip(&c).enumerate().filter(|(_, (x, y))| &x.0 != *y).take(3) {
                let k = x.0.iter().zip(y.iter()).position(|(p, q)| p != q).unwrap();
                say!("  order {i}, step {k} (shape {}): tree {} plain {}", orders[i][k], x.0[k], y[k]);
            }
            return Err("angle tree and plain evaluator disagree".into());
        }
        return Ok(());
    }
    let rule = if a.centre { fafnest::tree::Anchor::Centre } else { fafnest::tree::Anchor::Bottom };
    if a.verify_gpu {
        let mut ev = job::evaluator(&pr, smax, &s, &warn);
        let mut rng = nest::Rng::new(a.seed + 7);
        let orders: Vec<Vec<u32>> = (0..ev.capacity().min(64)).map(|_| random_order(&pr, &mut rng)).collect();
        let g = ev.eval(&orders);
        let c: Vec<Vec<u32>> = orders.par_iter().map(|o| nest::eval_one(&pr, o, smax)).collect();
        let same = g.iter().zip(&c).filter(|(x, y)| x == y).count();
        say!("verify: {same} of {} orders identical between {} and CPU", orders.len(), ev.name());
        if same != orders.len() {
            return Err("GPU and CPU evaluators disagree".into());
        }
    }

    let mut trace = a.trace.as_ref().map(|_| job::Trace::new(&pr));
    let stop = AtomicBool::new(false);
    let multi = s.fill.len() > 1;
    let mut report = |pr: &nest::Problem, p: &nest::Progress, _engine: &str| {
        if !p.improved {
            return;
        }
        let sc = p.best.score;
        let left = p.best.keys.iter().filter(|&&k| k == nest::NONE).count();
        let reach = job::sheet_reach(pr, p.best).last().copied().unwrap_or(0.0);
        let free = if pr.objective == nest::Objective::Remnant {
            let r = job::free_rect(pr, p.best, (sc.1 as u32).max(1) - 1).1;
            format!(", largest free rectangle {:.0} x {:.0} mm", r[2], r[3])
        } else {
            String::new()
        };
        let dir = if multi || pr.fill != nest::Fill::Top { format!(" [fill from {}]", pr.fill.name()) } else { String::new() };
        say!(
            "gen {} ({:.2}s, {} nests){dir}: {} sheet(s), last sheet used to {:.1} mm{free}{}",
            p.generation,
            p.elapsed,
            p.evaluated,
            sc.1,
            reach,
            if left > 0 { format!(", {left} cop{} unplaced", if left == 1 { "y" } else { "ies" }) } else { String::new() }
        );
        if let Some(t) = trace.as_mut() {
            t.record(pr, p);
        }
    };
    let (pr, best, engine) = if a.tree {
        let mut ev = fafnest::tree::TreeCpu::new(&pr, smax, rule);
        let name = nest::Evaluator::name(&ev);
        let best = nest::search(&pr, &mut ev, s.time, s.seed, &stop, &mut |p| report(&pr, p, &name));
        drop(ev);
        (pr, best, name)
    } else {
        drop(pr);
        job::solve(&specs, &s, &warn, &stop, &mut report)?
    };
    let secs = t0.elapsed().as_secs_f64();
    say!("{} nests ({:.0} nests/s) on {}", best.evaluated, best.evaluated as f64 / secs.max(1e-9), engine);
    if let (Some(t), Some(path)) = (trace, &a.trace) {
        t.finish(path)?;
        say!("trace: {path}");
    }
    let sing = a.singulate.then(|| fafnest::singulate::Params {
        res: (a.spacing * u / 4.0).clamp(0.05, 0.25),
        scrap_max: a.scrap_max,
        chord_max: a.chord_max,
        keep_radius: a.keep_radius,
        hook: a.hook,
        keep_area: (2.0 * a.keep_radius).powi(2) * 2.5,
        keep_fringe: a.keep_radius,
        ..Default::default()
    });
    for line in job::export_with(&pr, &best, &a.out, a.outline, sing.as_ref())? {
        say!("{line}");
    }
    if json {
        let path = format!("{}/placements.json", a.out);
        print!("{}", std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?);
    }
    let missing = job::unplaced(&pr, &best);
    if missing.len() == pr.items.len() {
        return Err(format!("none of the {} copies fit on the sheet (listed as unplaced in {}/placements.json)", missing.len(), a.out));
    }
    if !missing.is_empty() {
        warn(format!("{} of {} copies did not fit and are listed as unplaced in placements.json: {}", missing.len(), pr.items.len(), missing.join(", ")));
    }
    if !a.no_check {
        job::check(&pr, &best)?;
        say!("check: full-resolution geometry inside the sheet margins and clear of exclusions, no overlaps");
    }
    Ok(())
}
