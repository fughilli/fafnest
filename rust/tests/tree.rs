//! The angle-tree evaluator against the plain CPU evaluator and the brute-force reference.

use fafnest::job::{self, Settings};
use fafnest::nest::{self, Rng};
use fafnest::tree::{self, Anchor, TreeCpu};

fn ex(p: &str) -> String {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples").join(p).to_string_lossy().to_string()
}

fn orders(pr: &nest::Problem, n: usize, seed: u64) -> Vec<Vec<u32>> {
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let mut o = pr.items.clone();
            for i in (1..o.len()).rev() {
                o.swap(i, rng.below(i + 1));
            }
            o
        })
        .collect()
}

fn check(s: &Settings, specs: &[(String, usize)]) {
    let (pr, smax) = job::prepare(specs, s, &|_| {}).unwrap();
    for a in [Anchor::Bottom, Anchor::Centre] {
        let t = TreeCpu::new(&pr, smax, a);
        for o in orders(&pr, 3, 5) {
            let (keys, _) = tree::eval_tree(&pr, &t.trees, &o, smax);
            assert_eq!(keys, tree::eval_reference(&pr, &o, smax, a), "{a:?}");
            if a == Anchor::Bottom {
                assert_eq!(keys, nest::eval_one(&pr, &o, smax));
            }
        }
    }
}

#[test]
fn matches_reference_on_a_rectangle() {
    let s = Settings { sheet: (300.0, 200.0), res: 1.0, angles: job::evenly_spaced(24), ..Settings::default() };
    let specs = vec![(ex("parts/gear.svg"), 2), (ex("parts/bracket.svg"), 3), (ex("parts/crescent.svg"), 3), (ex("parts/star.svg"), 4)];
    check(&s, &specs);
}

#[test]
fn matches_reference_on_irregular_stock() {
    let s = Settings { sheet_svg: Some(ex("stock/disc.svg")), res: 1.0, angles: job::evenly_spaced(12), ..Settings::default() };
    let specs = vec![(ex("parts/tab.svg"), 12), (ex("parts/crescent.svg"), 2)];
    check(&s, &specs);
}

#[test]
fn fixed_rotation_genes() {
    // a pool of 36 angles: every evaluator honours a gene that fixes a part's rotation
    let s = Settings { sheet: (300.0, 200.0), res: 1.0, part_angles: 36, ..Settings::default() };
    let specs = vec![(ex("parts/bracket.svg"), 3), (ex("parts/crescent.svg"), 3), (ex("parts/tab.svg"), 4)];
    let (pr, smax) = job::prepare(&specs, &s, &|_| {}).unwrap();
    assert!(pr.has_pool());
    let mut rng = Rng::new(9);
    let t = TreeCpu::new(&pr, smax, Anchor::Bottom);
    for o in orders(&pr, 4, 3) {
        let o: Vec<u32> = o
            .into_iter()
            .map(|e| if rng.unit() < 0.6 { e | (rng.below(pr.counts(e).0 as usize) as u32 + 1) << nest::GENE_SHIFT } else { e })
            .collect();
        let keys = nest::eval_one(&pr, &o, smax);
        assert_eq!(keys, tree::eval_tree(&pr, &t.trees, &o, smax).0);
        assert_eq!(keys, tree::eval_reference(&pr, &o, smax, Anchor::Bottom));
        for (e, k) in o.iter().zip(&keys) {
            let g = e >> nest::GENE_SHIFT;
            if g > 0 && *k != nest::NONE {
                assert_eq!(k % pr.vmax, g - 1, "fixed gene not honoured");
            }
            if g == 0 && *k != nest::NONE {
                assert!(k % pr.vmax < pr.counts(e & nest::SHAPE_MASK).1, "free gene used a pool rotation");
            }
        }
    }
}

#[test]
fn search_with_part_angles_stays_valid() {
    let s = Settings { sheet: (300.0, 200.0), res: 1.0, part_angles: 24, mode: job::Mode::Cpu, time: 1.0, ..Settings::default() };
    let specs = vec![(ex("parts/bracket.svg"), 3), (ex("parts/crescent.svg"), 4), (ex("parts/star.svg"), 3)];
    let (pr, smax) = job::prepare(&specs, &s, &|_| {}).unwrap();
    let mut ev = job::evaluator(&pr, smax, &s, &|_| {});
    let best = nest::search(&pr, ev.as_mut(), s.time, 1, &std::sync::atomic::AtomicBool::new(false), &mut |_| {});
    assert_eq!(best.genes.len(), pr.items.len());
    assert!(job::unplaced(&pr, &best).is_empty());
    job::check(&pr, &best).unwrap();
}

#[test]
fn part_angles_fit_a_part_only_diagonally() {
    // a 290 x 25 mm slat is longer than the 250 mm sheet is wide or tall: only a tilted copy fits
    let dir = std::env::temp_dir().join(format!("fafnest-tree-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let slat = dir.join("slat.svg");
    std::fs::write(&slat, r#"<svg xmlns="http://www.w3.org/2000/svg" width="290mm" height="25mm" viewBox="0 0 290 25"><rect width="290" height="25"/></svg>"#).unwrap();
    let specs = vec![(slat.to_string_lossy().to_string(), 1), (ex("parts/tab.svg"), 4)];
    let run = |part_angles| {
        let s = Settings { sheet: (250.0, 250.0), res: 1.0, part_angles, mode: job::Mode::Cpu, time: 0.5, ..Settings::default() };
        let (pr, smax) = job::prepare(&specs, &s, &|_| {}).unwrap();
        let mut ev = job::evaluator(&pr, smax, &s, &|_| {});
        let best = nest::search(&pr, ev.as_mut(), s.time, 0, &std::sync::atomic::AtomicBool::new(false), &mut |_| {});
        (job::unplaced(&pr, &best).len(), job::check(&pr, &best).is_ok())
    };
    assert_eq!(run(0), (1, true));
    assert_eq!(run(72), (0, true));
}
