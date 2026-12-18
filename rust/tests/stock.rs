//! Nesting onto stock of any shape: L-shaped and disc sheets, exclusions, and parts that don't fit (CPU engine).

use fafnest::job::{self, Mode, Settings};
use fafnest::nest::{self, Best};
use fafnest::stock::Stock;
use std::sync::atomic::AtomicBool;

fn root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn ex(p: &str) -> String {
    root().join("examples").join(p).to_string_lossy().to_string()
}

fn svg(name: &str, w: f64, h: f64, body: &str) -> String {
    let dir = std::env::temp_dir().join(format!("fafnest-stock-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join(name);
    std::fs::write(&p, format!("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}mm\" height=\"{h}mm\" viewBox=\"0 0 {w} {h}\">{body}</svg>")).unwrap();
    p.to_string_lossy().to_string()
}

fn nest(specs: &[(String, usize)], s: &Settings) -> (nest::Problem, Best) {
    let (pr, smax) = job::prepare(specs, s, &|_| {}).unwrap();
    let best = {
        let mut ev = job::evaluator(&pr, smax, s, &|_| {});
        nest::search(&pr, ev.as_mut(), s.time, s.seed, &AtomicBool::new(false), &mut |_| {})
    };
    (pr, best)
}

fn settings() -> Settings {
    Settings { mode: Mode::Cpu, time: 0.5, ..Settings::default() }
}

#[test]
fn l_shaped_sheet() {
    // a 250 x 200 mm plate fits the L's bounding box but neither of its arms
    let plate = svg("plate.svg", 250.0, 200.0, "<rect x=\"0\" y=\"0\" width=\"250\" height=\"200\"/>");
    let s = Settings { sheet_svg: Some(ex("stock/l-sheet.svg")), ..settings() };
    let specs = vec![(ex("parts/tab.svg"), 10), (ex("parts/bracket.svg"), 2), (plate, 1)];
    let (pr, best) = nest(&specs, &s);
    assert!(pr.irregular);
    assert!(!pr.fits(2), "the plate must not fit the L");
    assert_eq!(job::unplaced(&pr, &best), vec!["plate.svg #1"]);
    let placed = job::placements(&pr, &best);
    assert_eq!(placed.len(), 12);
    assert_eq!(best.score.1, 1);
    job::check(&pr, &best).unwrap();
}

#[test]
fn disc_sheet_with_a_bore() {
    // one disc blank only: what doesn't fit is reported, the rest stays inside the disc and clear of the bore
    let s = Settings { sheet_svg: Some(ex("stock/disc.svg")), max_sheets: Some(1), ..settings() };
    let specs = vec![(ex("parts/tab.svg"), 40)];
    let (pr, best) = nest(&specs, &s);
    let (placed, left) = (job::placements(&pr, &best), job::unplaced(&pr, &best));
    assert!(placed.len() >= 15 && !left.is_empty(), "{} placed, {} left", placed.len(), left.len());
    assert_eq!(placed.len() + left.len(), 40);
    assert!(placed.iter().all(|p| p.sheet == 0));
    job::check(&pr, &best).unwrap();
    // usable area: the disc minus the bore
    let want = std::f64::consts::PI * (150.0f64.powi(2) - 30.0f64.powi(2));
    assert!((pr.area - want).abs() < 0.01 * want, "{} vs {want}", pr.area);
}

#[test]
fn rectangle_with_an_already_cut_region() {
    let s = Settings { sheet: (300.0, 200.0), exclude: vec![ex("stock/cut.svg")], ..settings() };
    let specs = vec![(ex("parts/gear.svg"), 2), (ex("parts/tab.svg"), 8)];
    let (pr, best) = nest(&specs, &s);
    assert!(pr.irregular);
    assert!(job::unplaced(&pr, &best).is_empty());
    job::check(&pr, &best).unwrap();
    // without the exclusion, the first gear would sit in the (now cut) top-left corner
    let free = nest(&specs, &Settings { exclude: vec![], ..s.clone() });
    let corner = |pr: &nest::Problem, b: &Best| job::placements(pr, b).iter().any(|p| p.sheet == 0 && p.matrix[0][2] < 130.0 && p.matrix[1][2] < 90.0);
    assert!(corner(&free.0, &free.1));
    // a placement over the cut region fails the full-resolution check
    let mut bad = best.clone();
    let k = bad.perm.iter().position(|&i| pr.items[i as usize] == 1).unwrap();
    bad.keys[k] = (pr.vt(1, 0)[1] * pr.w) * pr.vmax; // tab at row 0, x 0, variant 0 of sheet 1: inside the cut
    assert!(job::check(&pr, &bad).is_err());
}

#[test]
fn nothing_fits() {
    let s = Settings { sheet: (100.0, 60.0), time: 5.0, ..settings() };
    let t = std::time::Instant::now();
    let (pr, best) = nest(&[(ex("parts/bracket.svg"), 3)], &s);
    assert!(t.elapsed().as_secs_f64() < 2.0, "search should stop once nothing can be placed");
    assert!(job::placements(&pr, &best).is_empty());
    assert_eq!(job::unplaced(&pr, &best).len(), 3);
    assert_eq!(best.score.1, 0);
    job::check(&pr, &best).unwrap();
}

#[test]
fn sheet_svg_paths() {
    let st = Stock::from_svg(&ex("stock/disc.svg"), None).unwrap();
    assert!(!st.rect && st.exclusions.len() == 1);
    assert_eq!(st.size, (300.0, 300.0));
    // a plain rectangle given as an SVG nests like --sheet, give or take the conservative edge cells
    let sq = svg("square.svg", 300.0, 200.0, "<rect x=\"0\" y=\"0\" width=\"300\" height=\"200\"/>");
    let specs = vec![(ex("parts/tab.svg"), 6)];
    let (a, _) = nest(&specs, &Settings { sheet_svg: Some(sq), ..settings() });
    let (b, _) = nest(&specs, &Settings { sheet: (300.0, 200.0), ..settings() });
    assert_eq!((a.w, a.h, a.origin), (b.w, b.h, b.origin));
    assert!(!b.irregular);
}

#[test]
fn json_sheet_spec_round_trip() {
    let st = Stock::from_json(&ex("stock/offcut.json")).unwrap();
    assert_eq!((st.outline.len(), st.exclusions.len(), st.size), (5, 2, (420.0, 300.0)));
    let s = Settings { sheet_json: Some(ex("stock/offcut.json")), ..settings() };
    let specs = vec![(ex("parts/tab.svg"), 12), (ex("parts/gear.svg"), 2)];
    let (pr, best) = nest(&specs, &s);
    assert!(job::unplaced(&pr, &best).is_empty());
    job::check(&pr, &best).unwrap();
    // placements.json carries the stock; feeding it back gives the same stock
    let out = std::env::temp_dir().join(format!("fafnest-json-{}", std::process::id()));
    job::export(&pr, &best, out.to_str().unwrap(), true).unwrap();
    let again = Stock::from_json(out.join("placements.json").to_str().unwrap()).unwrap();
    assert_eq!((again.size, again.outline.len()), (st.size, st.outline.len()));
    assert_eq!(again.exclusions.iter().map(|(p, c)| (p.len(), *c)).collect::<Vec<_>>(), st.exclusions.iter().map(|(p, c)| (p.len(), *c)).collect::<Vec<_>>());
}
