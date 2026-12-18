//! Minimal SVG reader (geometry for nesting masks) and writer. The writer splices each part's original
//! element source text verbatim into the sheet under one affine transform, so the output keeps the exact curves.

use std::collections::{BTreeSet, HashSet};
use std::fmt::Write as _;

pub type P = [f64; 2];
pub type M3 = [[f64; 3]; 3];

pub const SVG_NS: &str = "http://www.w3.org/2000/svg";
const INKSCAPE_NS: &str = "http://www.inkscape.org/namespaces/inkscape";
const PX_MM: f64 = 25.4 / 96.0;
const SKIP: &[&str] = &[
    "defs", "clipPath", "mask", "symbol", "marker", "pattern", "metadata", "title", "desc", "style",
    "linearGradient", "radialGradient", "filter", "namedview", "script", "font",
];
const PRESENTATION: &[&str] = &[
    "fill", "fill-rule", "fill-opacity", "stroke", "stroke-width", "stroke-opacity", "stroke-linecap",
    "stroke-linejoin", "stroke-miterlimit", "stroke-dasharray", "opacity", "style", "color", "class",
    "font-family", "font-size", "font-weight", "vector-effect",
];

// ------------------------------------------------------------------ matrices

pub fn ident() -> M3 {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}
pub fn mul(a: &M3, b: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}
pub fn rot3(deg: f64) -> M3 {
    let (s, c) = deg.to_radians().sin_cos();
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}
pub fn translate3(x: f64, y: f64) -> M3 {
    [[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]]
}
pub fn apply(m: &M3, p: P) -> P {
    [m[0][0] * p[0] + m[0][1] * p[1] + m[0][2], m[1][0] * p[0] + m[1][1] * p[1] + m[1][2]]
}

// ------------------------------------------------------------------ numbers

struct Scan<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Scan<'a> {
    fn new(s: &'a str) -> Self {
        Scan { b: s.as_bytes(), i: 0 }
    }
    fn skip(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n' | b',') {
            self.i += 1;
        }
    }
    fn done(&mut self) -> bool {
        self.skip();
        self.i >= self.b.len()
    }
    fn at_cmd(&mut self) -> bool {
        self.skip();
        self.i < self.b.len() && b"MmZzLlHhVvCcSsQqTtAa".contains(&self.b[self.i])
    }
    fn cmd(&mut self) -> u8 {
        self.i += 1;
        self.b[self.i - 1]
    }
    /// Number at the cursor, after separators: `[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?`.
    fn num(&mut self) -> Result<f64, String> {
        self.skip();
        let (b, s) = (self.b, self.i);
        let mut i = s;
        if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
            i += 1;
        }
        let ds = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        let int_digits = i > ds;
        if i < b.len() && b[i] == b'.' {
            let fs = i + 1;
            let mut j = fs;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            if !int_digits && j == fs {
                return Err(self.err());
            }
            i = j;
        } else if !int_digits {
            return Err(self.err());
        }
        if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
            let mut j = i + 1;
            if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
                j += 1;
            }
            let es = j;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            if j > es {
                i = j;
            }
        }
        self.i = i;
        std::str::from_utf8(&b[s..i]).unwrap().parse::<f64>().map_err(|_| self.err())
    }
    fn flag(&mut self) -> Result<bool, String> {
        self.skip();
        match self.b.get(self.i) {
            Some(b'0') => {
                self.i += 1;
                Ok(false)
            }
            Some(b'1') => {
                self.i += 1;
                Ok(true)
            }
            _ => Err(self.err()),
        }
    }
    fn err(&self) -> String {
        let end = (self.i + 20).min(self.b.len());
        format!("bad path data near {:?}", String::from_utf8_lossy(&self.b[self.i..end]))
    }
}

/// Every number in a string (tolerant: skips anything that is not a number).
pub fn numbers(s: &str) -> Vec<f64> {
    let mut sc = Scan::new(s);
    let mut v = Vec::new();
    while !sc.done() {
        let at = sc.i;
        match sc.num() {
            Ok(x) => v.push(x),
            Err(_) => sc.i = at + 1,
        }
    }
    v
}

fn first_number(s: &str) -> Option<(f64, usize)> {
    let mut sc = Scan::new(s);
    sc.num().ok().map(|x| (x, sc.i))
}

/// "210mm" -> 210.0 (mm). Unitless means px. None for missing or percentage lengths.
pub fn length_mm(s: Option<&str>) -> Option<f64> {
    let s = s?.trim();
    let (v, end) = first_number(s)?;
    let unit = s[end..].trim().to_ascii_lowercase();
    let k = match unit.as_str() {
        "" | "px" => PX_MM,
        "mm" => 1.0,
        "cm" => 10.0,
        "in" => 25.4,
        "pt" => 25.4 / 72.0,
        "pc" => 25.4 / 6.0,
        "q" => 0.25,
        _ => return None,
    };
    Some(v * k)
}

pub fn parse_transform(s: Option<&str>) -> M3 {
    let mut m = ident();
    let Some(s) = s else { return m };
    let mut rest = s;
    while let Some(open) = rest.find('(') {
        let name = rest[..open].trim_matches(|c: char| c.is_whitespace() || c == ',').trim();
        let Some(close) = rest[open..].find(')') else { break };
        let v = numbers(&rest[open + 1..open + close]);
        rest = &rest[open + close + 1..];
        let g = |i: usize, d: f64| v.get(i).copied().unwrap_or(d);
        let t = match name {
            "matrix" if v.len() >= 6 => [[v[0], v[2], v[4]], [v[1], v[3], v[5]], [0.0, 0.0, 1.0]],
            "translate" => translate3(g(0, 0.0), g(1, 0.0)),
            "scale" => [[g(0, 1.0), 0.0, 0.0], [0.0, g(1, g(0, 1.0)), 0.0], [0.0, 0.0, 1.0]],
            "rotate" => {
                let r = rot3(g(0, 0.0));
                if v.len() == 3 {
                    mul(&mul(&translate3(v[1], v[2]), &r), &translate3(-v[1], -v[2]))
                } else {
                    r
                }
            }
            "skewX" => [[1.0, g(0, 0.0).to_radians().tan(), 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "skewY" => [[1.0, 0.0, 0.0], [g(0, 0.0).to_radians().tan(), 1.0, 0.0], [0.0, 0.0, 1.0]],
            _ => ident(),
        };
        m = mul(&m, &t);
    }
    m
}

// ------------------------------------------------------------------ path data

#[derive(Clone, Debug)]
pub enum Seg {
    L(P, P),
    Q(P, P, P),
    C(P, P, P, P),
}

#[derive(Clone, Debug)]
pub struct Subpath {
    pub segs: Vec<Seg>,
    pub closed: bool,
}

fn add(a: P, b: P) -> P {
    [a[0] + b[0], a[1] + b[1]]
}
fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1]]
}
fn scale(a: P, k: f64) -> P {
    [a[0] * k, a[1] * k]
}
fn close_to(a: P, b: P) -> bool {
    (a[0] - b[0]).abs() <= 1e-8 + 1e-5 * b[0].abs() && (a[1] - b[1]).abs() <= 1e-8 + 1e-5 * b[1].abs()
}
fn norm(a: P) -> f64 {
    a[0].hypot(a[1])
}

/// SVG elliptical arc (endpoint form) -> cubics spanning at most 45 degrees each (radial error < 5e-6 r).
pub fn arc_to_cubics(p0: P, rx: f64, ry: f64, phi: f64, large: bool, sweep: bool, p1: P) -> Vec<Seg> {
    if close_to(p0, p1) {
        return vec![];
    }
    let (mut rx, mut ry) = (rx.abs(), ry.abs());
    if rx == 0.0 || ry == 0.0 {
        return vec![Seg::L(p0, p1)];
    }
    let (s, c) = phi.to_radians().sin_cos();
    let (dx, dy) = ((p0[0] - p1[0]) / 2.0, (p0[1] - p1[1]) / 2.0);
    let (x1, y1) = (c * dx + s * dy, -s * dx + c * dy);
    let lam = x1 * x1 / (rx * rx) + y1 * y1 / (ry * ry);
    if lam > 1.0 {
        rx *= lam.sqrt();
        ry *= lam.sqrt();
    }
    let num = rx * rx * ry * ry - rx * rx * y1 * y1 - ry * ry * x1 * x1;
    let den = rx * rx * y1 * y1 + ry * ry * x1 * x1;
    let mut co = if den != 0.0 { (num / den).max(0.0).sqrt() } else { 0.0 };
    if large == sweep {
        co = -co;
    }
    let (cxp, cyp) = (co * rx * y1 / ry, -co * ry * x1 / rx);
    let (cx, cy) = (c * cxp - s * cyp + (p0[0] + p1[0]) / 2.0, s * cxp + c * cyp + (p0[1] + p1[1]) / 2.0);
    let ang = |ux: f64, uy: f64, vx: f64, vy: f64| (ux * vy - uy * vx).atan2(ux * vx + uy * vy);
    let t1 = ang(1.0, 0.0, (x1 - cxp) / rx, (y1 - cyp) / ry);
    let mut dt = ang((x1 - cxp) / rx, (y1 - cyp) / ry, (-x1 - cxp) / rx, (-y1 - cyp) / ry);
    if !sweep && dt > 0.0 {
        dt -= std::f64::consts::TAU;
    } else if sweep && dt < 0.0 {
        dt += std::f64::consts::TAU;
    }
    let n = ((dt.abs() / std::f64::consts::FRAC_PI_4 - 1e-9).ceil() as usize).max(1);
    let d = dt / n as f64;
    let k = 4.0 / 3.0 * (d / 4.0).tan();
    let pt = |t: f64| [cx + rx * t.cos() * c - ry * t.sin() * s, cy + rx * t.cos() * s + ry * t.sin() * c];
    let der = |t: f64| [-rx * t.sin() * c - ry * t.cos() * s, -rx * t.sin() * s + ry * t.cos() * c];
    let mut out = Vec::with_capacity(n);
    let mut prev = p0;
    for i in 0..n {
        let (a, b) = (t1 + i as f64 * d, t1 + (i + 1) as f64 * d);
        let e = if i == n - 1 { p1 } else { pt(b) };
        out.push(Seg::C(prev, add(prev, scale(der(a), k)), sub(e, scale(der(b), k)), e));
        prev = e;
    }
    out
}

pub fn parse_path(d: &str) -> Result<Vec<Subpath>, String> {
    let mut sc = Scan::new(d);
    let mut subs: Vec<Subpath> = Vec::new();
    let mut open = false; // a subpath is accepting segments
    let (mut cur, mut start) = ([0.0; 2], [0.0; 2]);
    let mut cmd: Option<u8> = None;
    let (mut last_c, mut last_q): (Option<P>, Option<P>) = (None, None);
    while !sc.done() {
        if sc.at_cmd() {
            cmd = Some(sc.cmd());
        }
        let Some(c) = cmd else { return Err("path data must start with a command".into()) };
        let rel = c.is_ascii_lowercase();
        let up = c.to_ascii_uppercase();
        let base = if rel { cur } else { [0.0; 2] };
        let pt = |sc: &mut Scan| -> Result<P, String> {
            let x = sc.num()?;
            Ok(add(base, [x, sc.num()?]))
        };
        match up {
            b'Z' => {
                if open {
                    let s = subs.last_mut().unwrap();
                    if !close_to(cur, start) {
                        s.segs.push(Seg::L(cur, start));
                    }
                    s.closed = true;
                }
                cur = start;
                open = false;
                cmd = None;
                last_c = None;
                last_q = None;
                continue;
            }
            b'M' => {
                cur = pt(&mut sc)?;
                start = cur;
                subs.push(Subpath { segs: vec![], closed: false });
                open = true;
                cmd = Some(if rel { b'l' } else { b'L' });
                last_c = None;
                last_q = None;
                continue;
            }
            _ => {}
        }
        if !open {
            start = cur;
            subs.push(Subpath { segs: vec![], closed: false });
            open = true;
        }
        let segs = &mut subs.last_mut().unwrap().segs;
        let (mut nc, mut nq) = (None, None);
        let p = match up {
            b'L' => {
                let p = pt(&mut sc)?;
                segs.push(Seg::L(cur, p));
                p
            }
            b'H' => {
                let x = sc.num()?;
                let p = [if rel { cur[0] + x } else { x }, cur[1]];
                segs.push(Seg::L(cur, p));
                p
            }
            b'V' => {
                let y = sc.num()?;
                let p = [cur[0], if rel { cur[1] + y } else { y }];
                segs.push(Seg::L(cur, p));
                p
            }
            b'C' | b'S' => {
                let c1 = if up == b'C' {
                    pt(&mut sc)?
                } else {
                    last_c.map(|l| sub(scale(cur, 2.0), l)).unwrap_or(cur)
                };
                let c2 = pt(&mut sc)?;
                let p = pt(&mut sc)?;
                segs.push(Seg::C(cur, c1, c2, p));
                nc = Some(c2);
                p
            }
            b'Q' | b'T' => {
                let q = if up == b'Q' {
                    pt(&mut sc)?
                } else {
                    last_q.map(|l| sub(scale(cur, 2.0), l)).unwrap_or(cur)
                };
                let p = pt(&mut sc)?;
                segs.push(Seg::Q(cur, q, p));
                nq = Some(q);
                p
            }
            b'A' => {
                let (rx, ry, phi) = (sc.num()?, sc.num()?, sc.num()?);
                let (large, sweep) = (sc.flag()?, sc.flag()?);
                let p = pt(&mut sc)?;
                segs.extend(arc_to_cubics(cur, rx, ry, phi, large, sweep, p));
                p
            }
            _ => return Err(format!("unknown path command {}", up as char)),
        };
        cur = p;
        last_c = nc;
        last_q = nq;
    }
    subs.retain(|s| !s.segs.is_empty());
    Ok(subs)
}

/// Segments -> polyline with chord error <= tol.
pub fn flatten(segs: &[Seg], tol: f64) -> Vec<P> {
    let first = match &segs[0] {
        Seg::L(p, _) | Seg::Q(p, _, _) | Seg::C(p, _, _, _) => *p,
    };
    let mut out = vec![first];
    for s in segs {
        match *s {
            Seg::L(_, p1) => out.push(p1),
            Seg::C(p0, c1, c2, p3) => {
                let d = norm(add(sub(p0, scale(c1, 2.0)), c2)).max(norm(add(sub(c1, scale(c2, 2.0)), p3)));
                let n = if d > 0.0 { ((0.75 * d / tol).sqrt().ceil() as usize).max(1) } else { 1 };
                for i in 1..=n {
                    let t = i as f64 / n as f64;
                    let u = 1.0 - t;
                    let (a, b, c, e) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
                    out.push([
                        a * p0[0] + b * c1[0] + c * c2[0] + e * p3[0],
                        a * p0[1] + b * c1[1] + c * c2[1] + e * p3[1],
                    ]);
                }
            }
            Seg::Q(p0, c, p2) => {
                let d = norm(add(sub(p0, scale(c, 2.0)), p2));
                let n = if d > 0.0 { ((d / (4.0 * tol)).sqrt().ceil() as usize).max(1) } else { 1 };
                for i in 1..=n {
                    let t = i as f64 / n as f64;
                    let u = 1.0 - t;
                    out.push([
                        u * u * p0[0] + 2.0 * u * t * c[0] + t * t * p2[0],
                        u * u * p0[1] + 2.0 * u * t * c[1] + t * t * p2[1],
                    ]);
                }
            }
        }
    }
    out
}

fn attr_num(n: &roxmltree::Node, name: &str) -> f64 {
    n.attribute(name).and_then(first_number).map(|(v, _)| v).unwrap_or(0.0)
}

fn ellipse_d(cx: f64, cy: f64, rx: f64, ry: f64) -> String {
    format!(
        "M{},{} A{},{} 0 1 0 {},{} A{},{} 0 1 0 {},{} Z",
        cx + rx, cy, rx, ry, cx - rx, cy, rx, ry, cx + rx, cy
    )
}

fn element_subpaths(n: &roxmltree::Node) -> Result<Vec<Subpath>, String> {
    let f = |k: &str| attr_num(n, k);
    match n.tag_name().name() {
        "path" => parse_path(n.attribute("d").unwrap_or("")),
        "rect" => {
            let (x, y, w, h) = (f("x"), f("y"), f("width"), f("height"));
            if w <= 0.0 || h <= 0.0 {
                return Ok(vec![]);
            }
            let rxa = n.attribute("rx").map(|_| f("rx"));
            let rya = n.attribute("ry").map(|_| f("ry"));
            let rx = rxa.or(rya).unwrap_or(0.0).min(w / 2.0);
            let ry = rya.or(rxa).unwrap_or(0.0).min(h / 2.0);
            if rx <= 0.0 || ry <= 0.0 {
                return parse_path(&format!("M{},{} h{} v{} h{} Z", x, y, w, h, -w));
            }
            parse_path(&format!(
                "M{},{} H{} A{},{} 0 0 1 {},{} V{} A{},{} 0 0 1 {},{} H{} A{},{} 0 0 1 {},{} V{} A{},{} 0 0 1 {},{} Z",
                x + rx, y, x + w - rx, rx, ry, x + w, y + ry, y + h - ry, rx, ry, x + w - rx, y + h,
                x + rx, rx, ry, x, y + h - ry, y + ry, rx, ry, x + rx, y
            ))
        }
        "circle" => {
            let r = f("r");
            if r > 0.0 { parse_path(&ellipse_d(f("cx"), f("cy"), r, r)) } else { Ok(vec![]) }
        }
        "ellipse" => {
            let (rx, ry) = (f("rx"), f("ry"));
            if rx > 0.0 && ry > 0.0 { parse_path(&ellipse_d(f("cx"), f("cy"), rx, ry)) } else { Ok(vec![]) }
        }
        "line" => parse_path(&format!("M{},{} L{},{}", f("x1"), f("y1"), f("x2"), f("y2"))),
        t @ ("polyline" | "polygon") => {
            let v = numbers(n.attribute("points").unwrap_or(""));
            if v.len() < 4 {
                return Ok(vec![]);
            }
            let mut d = String::from("M");
            for i in (0..v.len() - 1).step_by(2) {
                let _ = write!(d, "{}{},{}", if i > 0 { " L" } else { "" }, v[i], v[i + 1]);
            }
            if t == "polygon" {
                d.push_str(" Z");
            }
            parse_path(&d)
        }
        _ => Ok(vec![]),
    }
}

fn hidden(n: &roxmltree::Node) -> bool {
    n.attribute("display") == Some("none")
        || n.attribute("style").is_some_and(|s| {
            s.split(';').any(|kv| {
                let mut it = kv.splitn(2, ':');
                it.next().map(str::trim) == Some("display") && it.next().map(str::trim) == Some("none")
            })
        })
}

// ------------------------------------------------------------------ parts

pub struct Part {
    pub path: String,
    pub root_matrix: M3,
    pub subpaths: Vec<Subpath>,
    pub skipped: BTreeSet<String>,
    /// document size in mm (viewBox or width/height), if the SVG gives one
    pub size: Option<P>,
    /// for export: root presentation attributes, namespace declarations, child element source, ids
    root_attrs: Vec<(String, String)>,
    ns_decls: Vec<(Option<String>, String)>,
    children: Vec<String>,
    ids: HashSet<String>,
}

impl Part {
    pub fn load(path: &str, user_unit_mm: Option<f64>) -> Result<Part, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let opt = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
        let doc = roxmltree::Document::parse_with_options(&text, opt).map_err(|e| format!("{path}: {e}"))?;
        let root = doc.root_element();
        if root.tag_name().name() != "svg" {
            return Err(format!("{path}: not an SVG document"));
        }
        let vb = numbers(root.attribute("viewBox").unwrap_or(""));
        let s = if let Some(u) = user_unit_mm {
            (u, u)
        } else if vb.len() == 4 && vb[2] > 0.0 && vb[3] > 0.0 {
            let w = length_mm(root.attribute("width"));
            let h = length_mm(root.attribute("height"));
            let sx = w.map(|w| w / vb[2]);
            let sy = h.map(|h| h / vb[3]);
            (sx.or(sy).unwrap_or(PX_MM), sy.or(sx).unwrap_or(PX_MM))
        } else {
            (PX_MM, PX_MM)
        };
        let (tx, ty) = if vb.len() == 4 { (-vb[0], -vb[1]) } else { (0.0, 0.0) };
        let root_matrix = mul(&[[s.0, 0.0, 0.0], [0.0, s.1, 0.0], [0.0, 0.0, 1.0]], &translate3(tx, ty));
        let size = if vb.len() == 4 && vb[2] > 0.0 && vb[3] > 0.0 {
            Some([vb[2] * s.0, vb[3] * s.1])
        } else {
            length_mm(root.attribute("width")).zip(length_mm(root.attribute("height"))).map(|(w, h)| [w, h])
        };

        let mut part = Part {
            path: path.to_string(),
            root_matrix,
            subpaths: vec![],
            skipped: BTreeSet::new(),
            size,
            root_attrs: root
                .attributes()
                .filter(|a| a.namespace().is_none() && PRESENTATION.contains(&a.name()))
                .map(|a| (a.name().to_string(), a.value().to_string()))
                .collect(),
            ns_decls: root
                .namespaces()
                .filter(|n| n.name() != Some("xml"))
                .map(|n| (n.name().map(str::to_string), n.uri().to_string()))
                .collect(),
            children: vec![],
            ids: HashSet::new(),
        };
        for ch in root.children().filter(|c| c.is_element()) {
            if !matches!(ch.tag_name().name(), "metadata" | "namedview" | "title") {
                part.children.push(text[ch.range()].to_string());
                for d in ch.descendants() {
                    if let Some(id) = d.attribute("id") {
                        part.ids.insert(id.to_string());
                    }
                }
            }
        }
        part.walk(root, root_matrix, true)?;
        if part.subpaths.is_empty() {
            return Err(format!("{path}: no geometry found"));
        }
        Ok(part)
    }

    fn walk(&mut self, n: roxmltree::Node, m: M3, top: bool) -> Result<(), String> {
        let t = n.tag_name().name();
        let mut m = m;
        if !top {
            if SKIP.contains(&t) || hidden(&n) {
                return Ok(());
            }
            m = mul(&m, &parse_transform(n.attribute("transform")));
        }
        if matches!(t, "text" | "image" | "use" | "foreignObject") {
            self.skipped.insert(t.to_string());
            return Ok(());
        }
        for sp in element_subpaths(&n).map_err(|e| format!("{}: {e}", self.path))? {
            let segs = sp
                .segs
                .iter()
                .map(|s| match *s {
                    Seg::L(a, b) => Seg::L(apply(&m, a), apply(&m, b)),
                    Seg::Q(a, b, c) => Seg::Q(apply(&m, a), apply(&m, b), apply(&m, c)),
                    Seg::C(a, b, c, d) => Seg::C(apply(&m, a), apply(&m, b), apply(&m, c), apply(&m, d)),
                })
                .collect();
            self.subpaths.push(Subpath { segs, closed: sp.closed });
        }
        for ch in n.children().filter(|c| c.is_element()) {
            self.walk(ch, m, false)?;
        }
        Ok(())
    }

    /// [(points mm, closed)] flattened with chord error <= tol.
    pub fn polylines(&self, tol: f64) -> Vec<(Vec<P>, bool)> {
        self.subpaths.iter().map(|s| (flatten(&s.segs, tol), s.closed)).collect()
    }

    /// The part's source elements with every id (and every reference to one) prefixed.
    fn relabelled(&self, prefix: &str) -> String {
        const MARKERS: &[&str] = &["id=\"", "id='", "url(#", "href=\"#", "href='#"];
        let mut out = String::new();
        for src in &self.children {
            let b = src.as_bytes();
            let mut i = 0;
            let mut last = 0;
            while i < b.len() {
                let hit = MARKERS.iter().find(|mk| {
                    b[i..].starts_with(mk.as_bytes())
                        && (!mk.starts_with("id") || (i > 0 && (b[i - 1].is_ascii_whitespace() || b[i - 1] == b':')))
                });
                if let Some(mk) = hit {
                    let s = i + mk.len();
                    let mut e = s;
                    while e < b.len() && !matches!(b[e], b'"' | b'\'' | b')' | b' ') {
                        e += 1;
                    }
                    if self.ids.contains(&src[s..e]) {
                        out.push_str(&src[last..s]);
                        out.push_str(prefix);
                        last = s;
                    }
                    i = e;
                } else {
                    i += 1;
                }
            }
            out.push_str(&src[last..]);
            out.push('\n');
        }
        out
    }
}

pub fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('"', "&quot;")
}

fn matrix_attr(m: &M3) -> String {
    format!("matrix({:.9} {:.9} {:.9} {:.9} {:.9} {:.9})", m[0][0], m[1][0], m[0][1], m[1][1], m[0][2], m[1][2])
}

/// items: (part, placement matrix in mm, label). Each part's original elements go verbatim into a <g> whose
/// transform is placement * part.root_matrix. `sheet`: elements drawing the sheet (outline, exclusions), if any.
pub fn write_sheet(path: &str, w: f64, h: f64, items: &[(&Part, M3, String)], sheet: Option<&str>) -> std::io::Result<()> {
    let mut s = String::new();
    let _ = writeln!(s, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>");
    let _ = writeln!(
        s,
        "<svg xmlns=\"{SVG_NS}\" xmlns:inkscape=\"{INKSCAPE_NS}\" version=\"1.1\" width=\"{w}mm\" height=\"{h}mm\" viewBox=\"0 0 {w} {h}\">"
    );
    if let Some(d) = sheet {
        s.push_str(d);
    }
    for (i, (part, m, label)) in items.iter().enumerate() {
        let _ = write!(s, " <g id=\"part{}\" inkscape:label=\"{}\" transform=\"{}\"", i + 1, esc(label), matrix_attr(&mul(m, &part.root_matrix)));
        for (pfx, uri) in &part.ns_decls {
            match pfx {
                None => {
                    let _ = write!(s, " xmlns=\"{}\"", esc(uri));
                }
                Some(p) if p == "inkscape" && uri == INKSCAPE_NS => {}
                Some(p) => {
                    let _ = write!(s, " xmlns:{}=\"{}\"", p, esc(uri));
                }
            }
        }
        for (k, v) in &part.root_attrs {
            let _ = write!(s, " {}=\"{}\"", k, esc(v));
        }
        s.push_str(">\n");
        s.push_str(&part.relabelled(&format!("p{}-", i + 1)));
        s.push_str(" </g>\n");
    }
    s.push_str("</svg>\n");
    std::fs::write(path, s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arc_circle() {
        let sp = parse_path("M60,50 A10,10 0 1 0 40,50 A10,10 0 1 0 60,50 Z").unwrap();
        assert_eq!(sp.len(), 1);
        assert!(sp[0].closed);
        for p in flatten(&sp[0].segs, 1e-4) {
            assert!(((p[0] - 50.0).hypot(p[1] - 50.0) - 10.0).abs() < 1e-4);
        }
    }

    #[test]
    fn relative_implicit_and_smooth() {
        let sp = parse_path("m10 10 h10v10 l-5,5-5-5z").unwrap();
        let p = flatten(&sp[0].segs, 0.1);
        assert_eq!(p, vec![[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [15.0, 25.0], [10.0, 20.0], [10.0, 10.0]]);
        let sp = parse_path("M0,0 C0,10 10,10 10,0 S20,-10 20,0 Q25,5 30,0 T40,0").unwrap();
        match (&sp[0].segs[1], &sp[0].segs[3]) {
            (Seg::C(_, c1, _, _), Seg::Q(_, q, _)) => {
                assert_eq!(*c1, [10.0, -10.0]);
                assert_eq!(*q, [35.0, -5.0]);
            }
            _ => panic!(),
        }
        let sp = parse_path("M0,0a5 5 0 105 5").unwrap();
        match sp[0].segs.last().unwrap() {
            Seg::C(_, _, _, e) => assert!(close_to(*e, [5.0, 5.0])),
            _ => panic!(),
        }
    }

    #[test]
    fn transforms_and_lengths() {
        assert_eq!(length_mm(Some("1in")), Some(25.4));
        assert_eq!(length_mm(Some("50%")), None);
        let m = parse_transform(Some("translate(10, 5) rotate(90) scale(2)"));
        let p = apply(&m, [1.0, 0.0]);
        assert!((p[0] - 10.0).abs() < 1e-12 && (p[1] - 7.0).abs() < 1e-12);
    }
}
