//! Drop-sheet singulation: chords stay in the skeleton, never cross each other or the reusable remnant, and the
//! skeleton ends up in small, unhooked pieces.

use fafnest::geom::{inside, seg_dist};
use fafnest::singulate::{singulate, Params};
use fafnest::stock::Stock;
use fafnest::svg::P;

/// A wavy strip between y = f(x) and f(x) + width, x in [x0, x1], with square notches bitten out of its top edge.
fn strip(x0: f64, x1: f64, f: impl Fn(f64) -> f64, width: f64) -> Vec<P> {
    let mut top = vec![];
    let mut x = x0;
    while x <= x1 + 1e-9 {
        let notch = ((x - x0) / 25.0).fract();
        let dip = if (0.4..0.6).contains(&notch) { 4.0 } else { 0.0 };
        top.push([x, f(x) + dip]);
        x += 0.5;
    }
    let mut bottom: Vec<P> = top.iter().map(|q| [q[0], f(q[0]) + width]).collect();
    bottom.reverse();
    top.extend(bottom);
    top
}

#[test]
fn skeleton_falls_apart_and_the_remnant_stays_whole() {
    let stock = Stock::rect(200.0, 140.0);
    let wave = |x: f64| 20.0 + 8.0 * (x / 9.0).sin();
    let parts = vec![
        strip(10.0, 130.0, wave, 18.0),
        strip(10.0, 130.0, |x| wave(x) + 21.0, 18.0),
        strip(10.0, 130.0, |x| wave(x) + 42.0, 18.0),
        vec![[20.0, 95.0], [70.0, 95.0], [70.0, 130.0], [20.0, 130.0]],
    ];
    let keep = [145.0, 5.0, 50.0, 130.0];
    let p = Params::default();
    let s = singulate(&stock, &parts, Some(keep), &p);

    assert!(!s.chords.is_empty());
    assert!(s.pieces >= 4, "{} pieces", s.pieces);
    assert_eq!(s.unresolved, 0, "hooked pieces near {:?}", s.unresolved_at);
    assert!(s.largest_scrap <= p.scrap_max + 1.0, "{}", s.largest_scrap);

    for (i, [a, b]) in s.chords.iter().enumerate() {
        let len = (b[0] - a[0]).hypot(b[1] - a[1]);
        assert!(len <= p.chord_max + 2.0 * p.overshoot + 1e-6, "chord {i} is {len} mm");
        // through the skeleton only: no interior point inside a part
        for k in 1..50 {
            let t = k as f64 / 50.0;
            let q = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
            if (q[0] - a[0]).hypot(q[1] - a[1]) < 0.05 || (q[0] - b[0]).hypot(q[1] - b[1]) < 0.05 {
                continue;
            }
            for (j, part) in parts.iter().enumerate() {
                assert!(!inside(part, q), "chord {i} crosses part {j} at {q:?}");
            }
            // never into the reusable remnant
            let inner = q[0] > keep[0] + 1.0 && q[0] < keep[0] + keep[2] - 1.0 && q[1] > keep[1] + 1.0 && q[1] < keep[1] + keep[3] - 1.0;
            assert!(!inner, "chord {i} cuts into the remnant at {q:?}");
        }
        // no two chords cross or crowd each other
        for (j, [c, d]) in s.chords.iter().enumerate().skip(i + 1) {
            assert!(seg_dist(*a, *b, *c, *d) >= 0.9, "chords {i} and {j} cross");
        }
    }

    // the reported pieces are the physical ones: every loose piece is traced, and none is bigger than reported
    assert_eq!(s.scrap.len(), s.pieces, "traced {} loose pieces, reported {}", s.scrap.len(), s.pieces);
    let diam = |r: &[[f64; 2]]| r.iter().flat_map(|a| r.iter().map(move |b| (a[0] - b[0]).hypot(a[1] - b[1]))).fold(0.0, f64::max);
    let big = s.scrap.iter().filter(|r| diam(r) > p.scrap_max + 1.0).count();
    assert!(big <= s.oversize + s.unresolved, "{big} loose pieces over scrap_max, {} reported", s.oversize + s.unresolved);

    // the remnant comes out as one piece holding the whole free rectangle
    let r = s.remnant.as_ref().expect("a remnant");
    for q in [[keep[0] + 1.0, keep[1] + 1.0], [keep[0] + keep[2] - 1.0, keep[1] + keep[3] - 1.0], [keep[0] + 1.0, keep[1] + keep[3] - 1.0]] {
        assert!(inside(r, q), "remnant misses {q:?}");
    }
    assert!(s.remnant_area >= keep[2] * keep[3]);
}

#[test]
fn nothing_to_do_on_an_empty_sheet() {
    let stock = Stock::rect(100.0, 80.0);
    let s = singulate(&stock, &[], Some([5.0, 5.0, 90.0, 70.0]), &Params::default());
    assert!(s.chords.is_empty(), "{:?}", s.chords);
    assert_eq!(s.pieces, 0);
    assert!(s.remnant.is_some());
}
