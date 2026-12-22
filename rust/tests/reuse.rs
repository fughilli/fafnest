//! Stock reuse: fill directions, the largest-free-rectangle objective, and nesting into a remnant.

use fafnest::job::{self, Mode, Settings};
use fafnest::nest::{self, Fill, Objective};
use std::sync::atomic::AtomicBool;

fn ex(p: &str) -> String {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples").join(p).to_string_lossy().to_string()
}

fn settings() -> Settings {
    Settings { sheet: (400.0, 300.0), res: 1.0, mode: Mode::Cpu, time: 0.6, ..Settings::default() }
}

fn parts() -> Vec<(String, usize)> {
    vec![(ex("parts/gear.svg"), 2), (ex("parts/tab.svg"), 6), (ex("parts/bracket.svg"), 2)]
}

#[test]
fn every_fill_direction_hugs_its_edge() {
    for f in Fill::ALL {
        let s = Settings { fill: vec![f], ..settings() };
        let (pr, best, _) = job::solve(&parts(), &s, &|_| {}, &AtomicBool::new(false), &mut |_, _, _| {}).unwrap();
        assert_eq!(pr.fill, f);
        assert!(job::unplaced(&pr, &best).is_empty());
        job::check(&pr, &best).unwrap();
        // bounding box of everything placed: it touches the margin on the fill edge
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for p in job::placements(&pr, &best) {
            for (poly, _) in pr.shapes[p.shape as usize].part.polylines(0.1) {
                for q in poly {
                    let v = fafnest::svg::apply(&p.matrix, q);
                    lo = [lo[0].min(v[0]), lo[1].min(v[1])];
                    hi = [hi[0].max(v[0]), hi[1].max(v[1])];
                }
            }
        }
        let gap = match f {
            Fill::Top => lo[1],
            Fill::Left => lo[0],
            Fill::Bottom => 300.0 - hi[1],
            Fill::Right => 400.0 - hi[0],
        };
        assert!((3.0..5.0).contains(&gap), "{f:?}: {gap} mm from the edge");
    }
}

#[test]
fn free_rectangle_of_an_empty_sheet_is_the_usable_area() {
    let (pr, _) = job::prepare(&[(ex("parts/tab.svg"), 1)], &settings(), &|_| {}).unwrap();
    let (a, r) = pr.free_rect(&[0], &[nest::NONE], 0);
    // usable 394 x 294 mm, measured on 2 mm cells
    assert!(r[2] > 390.0 && r[3] > 290.0 && a > 390.0 * 290.0, "{r:?}");
}

#[test]
fn second_job_nests_into_the_remnant_of_the_first() {
    let dir = std::env::temp_dir().join(format!("fafnest-reuse-{}", std::process::id()));
    let out1 = dir.join("job1").to_string_lossy().to_string();
    let s = Settings { objective: Objective::Remnant, fill: Fill::ALL.to_vec(), max_sheets: Some(1), ..settings() };
    let (pr, best, _) = job::solve(&parts(), &s, &|_| {}, &AtomicBool::new(false), &mut |_, _, _| {}).unwrap();
    job::check(&pr, &best).unwrap();
    job::export(&pr, &best, &out1, false).unwrap();
    let rem = format!("{out1}/remnant-1.json");
    let first = job::placements(&pr, &best);
    // job 2 on the remnant: passes the check against the remnant (which holds job 1's parts as exclusions) and,
    // directly, overlaps none of job 1's parts
    let s2 = Settings { sheet_json: Some(rem), ..s.clone() };
    let (pr2, best2, _) = job::solve(&[(ex("parts/tab.svg"), 8)], &s2, &|_| {}, &AtomicBool::new(false), &mut |_, _, _| {}).unwrap();
    job::check(&pr2, &best2).unwrap();
    assert!(job::placements(&pr2, &best2).len() >= 4);
    assert_eq!(pr2.stock.exclusions.len(), first.iter().map(|p| pr.shapes[p.shape as usize].part.polylines(0.05).len()).sum::<usize>());
    let (fa, _) = job::free_rect(&pr2, &best2, 0);
    let (fa1, _) = job::free_rect(&pr, &best, 0);
    assert!(fa < fa1, "the second job uses some of the free space");
}
