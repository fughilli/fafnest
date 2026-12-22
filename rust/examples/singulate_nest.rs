//! Singulate a nest that already exists: `cargo run --release --example singulate_nest -- placements.json [sheet]`.
//! Reads the placements (part SVGs, matrices, stock) and prints the singulation of one sheet as JSON.

use fafnest::json::Json;
use fafnest::singulate::{singulate, Params};
use fafnest::stock::Stock;
use fafnest::svg::{self, Part};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).ok_or("usage: singulate_nest placements.json [sheet]")?;
    let sheet: f64 = args.get(2).map(|s| s.parse().unwrap_or(1.0)).unwrap_or(1.0);
    let top = Json::parse(&std::fs::read_to_string(path).map_err(|e| e.to_string())?)?;
    let stock = if top.get("stock").is_some() {
        Stock::from_json(path)?
    } else {
        let s = top.get("sheet_mm").and_then(Json::point).ok_or("no sheet_mm")?;
        Stock::rect(s[0], s[1])
    };
    let mut parts = vec![];
    for p in top.get("placements").and_then(Json::arr).ok_or("no placements")? {
        if p.get("sheet").and_then(Json::num) != Some(sheet) {
            continue;
        }
        let file = match p.get("part") { Some(Json::Str(s)) => s.as_str(), _ => return Err("placement without part".into()) };
        let m: Vec<f64> = p.get("matrix").and_then(Json::arr).ok_or("placement without matrix")?.iter().filter_map(Json::num).collect();
        let mx: svg::M3 = [[m[0], m[2], m[4]], [m[1], m[3], m[5]], [0.0, 0.0, 1.0]];
        let part = Part::load(file, None)?;
        if let Some(ring) = part
            .polylines(0.05)
            .into_iter()
            .filter(|(q, c)| *c && q.len() >= 3)
            .map(|(q, _)| q.into_iter().map(|v| svg::apply(&mx, v)).collect::<Vec<_>>())
            .max_by(|a, b| fafnest::geom::ring_area(a).abs().total_cmp(&fafnest::geom::ring_area(b).abs()))
        {
            parts.push(ring);
        }
    }
    let keep = top
        .get("sheets")
        .and_then(Json::arr)
        .and_then(|s| s.get(sheet as usize - 1))
        .and_then(|s| s.get("free_rect_mm"))
        .and_then(Json::arr)
        .map(|v| v.iter().filter_map(Json::num).collect::<Vec<_>>())
        .filter(|v| v.len() == 4 && v[2] > 0.0)
        .map(|v| [v[0], v[1], v[2], v[3]]);
    let s = singulate(&stock, &parts, keep, &Params::default());
    let pts = |r: &[svg::P]| format!("[{}]", r.iter().map(|q| format!("[{:.3}, {:.3}]", q[0], q[1])).collect::<Vec<_>>().join(", "));
    println!(
        "{{\"chords_mm\": [{}], \"length_mm\": {:.1}, \"scrap_pieces\": {}, \"largest_scrap_mm\": {:.1}, \"oversize\": {}, \"unresolved\": {}, \"remnant_mm\": {}, \"scrap_mm\": [{}], \"parts_mm\": [{}], \"keep_rect_mm\": {}}}",
        s.chords.iter().map(|c| pts(c)).collect::<Vec<_>>().join(", "),
        s.length, s.pieces, s.largest_scrap, s.oversize, s.unresolved,
        s.remnant.as_deref().map(pts).unwrap_or("null".into()),
        s.scrap.iter().map(|r| pts(r)).collect::<Vec<_>>().join(", "),
        parts.iter().map(|r| pts(r)).collect::<Vec<_>>().join(", "),
        keep.map(|k| format!("[{}, {}, {}, {}]", k[0], k[1], k[2], k[3])).unwrap_or("null".into())
    );
    Ok(())
}
