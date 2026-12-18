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
