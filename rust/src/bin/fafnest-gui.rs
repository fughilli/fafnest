//! fafnest-gui: pick SVG parts, set the sheet, watch the nest improve live, export.

use eframe::egui::{self, Color32, Pos2, Rect, Sense, Stroke, Vec2};
use fafnest::job::{self, Mode, Placed, Settings};
use fafnest::nest::{self, Best, Problem};
use fafnest::svg::{self, P};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn main() -> eframe::Result<()> {
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1280.0, 820.0]).with_title("fafnest: Fast As F#$& Nester"),
        ..Default::default()
    };
    // optional: files to preload (`part.svg[:N]`), `--autorun` to start nesting immediately
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut app = App::default();
    const VALUED: &[&str] = &["--width", "--height", "--spacing", "--time", "--screenshot"];
    let positional = args.iter().enumerate().filter(|(i, a)| !a.starts_with("--") && (*i == 0 || !VALUED.contains(&args[i - 1].as_str())));
    for (_, a) in positional {
        if let Ok((path, copies)) = job::parse_part(a) {
            app.parts.push(PartRow { path, copies });
        }
    }
    let num = |flag: &str, v: &mut f64| {
        if let Some(x) = args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).and_then(|x| x.parse().ok()) {
            *v = x;
        }
    };
    num("--width", &mut app.s.sheet.0);
    num("--height", &mut app.s.sheet.1);
    num("--spacing", &mut app.s.spacing);
    num("--time", &mut app.s.time);
    app.autorun = args.iter().any(|a| a == "--autorun");
    // hidden: --screenshot out.ppm captures the window once the run finishes, then quits
    app.screenshot = args.iter().position(|a| a == "--screenshot").and_then(|i| args.get(i + 1)).cloned();
    eframe::run_native("fafnest", opts, Box::new(|_cc| Ok(Box::new(app))))
}

/// A part's outline triangulated once in its own (mm) coordinates, plus its outline polylines.
struct ShapeArt {
    tris: Vec<P>,
    lines: Vec<(Vec<P>, bool)>,
    label: String,
}

#[derive(Default)]
struct Live {
    status: String,
    error: Option<String>,
    art: Vec<ShapeArt>,
    sheet: (f64, f64),
    margin: f64,
    placed: Vec<Placed>,
    sheets: u64,
    reach: f64,
    evaluated: u64,
    elapsed: f64,
    engine: String,
    running: bool,
    done: Option<(Problem, Best)>,
}

struct PartRow {
    path: String,
    copies: usize,
}

struct App {
    parts: Vec<PartRow>,
    s: Settings,
    inches: bool,
    rotations: u32,
    live: Arc<Mutex<Live>>,
    stop: Arc<AtomicBool>,
    note: String,
    autorun: bool,
    screenshot: Option<String>,
    shot_requested: bool,
}

impl Default for App {
    fn default() -> Self {
        App {
            parts: vec![],
            s: Settings { time: 30.0, ..Settings::default() },
            inches: false,
            rotations: 4,
            live: Arc::new(Mutex::new(Live::default())),
            stop: Arc::new(AtomicBool::new(false)),
            note: String::new(),
            autorun: false,
            screenshot: None,
            shot_requested: false,
        }
    }
}

fn triangulate(lines: &[(Vec<P>, bool)]) -> Vec<P> {
    // biggest closed contour is the outside; other closed contours become holes, except duplicates of the
    // outside (some exporters repeat the outline among the cuts). Falls back to the bare outline.
    let area = |p: &[P]| p.windows(2).map(|w| w[0][0] * w[1][1] - w[1][0] * w[0][1]).sum::<f64>().abs() / 2.0;
    let mut closed: Vec<&Vec<P>> = lines.iter().filter(|(p, c)| *c && p.len() >= 3).map(|(p, _)| p).collect();
    closed.sort_by(|a, b| area(b).partial_cmp(&area(a)).unwrap());
    let Some(outer) = closed.first().copied() else { return vec![] };
    let a0 = area(outer);
    let ring = |r: &Vec<P>| -> Vec<f64> {
        let n = if r.first() == r.last() { r.len() - 1 } else { r.len() };
        r[..n].iter().flat_map(|q| [q[0], q[1]]).collect()
    };
    let tri = |flat: &[f64], holes: &[usize]| -> Vec<P> {
        earcutr::earcut(flat, holes, 2).map(|idx| idx.iter().map(|&i| [flat[2 * i], flat[2 * i + 1]]).collect()).unwrap_or_default()
    };
    let mut flat = ring(outer);
    let mut holes = vec![];
    for r in closed.iter().skip(1).filter(|r| area(r) < 0.98 * a0) {
        holes.push(flat.len() / 2);
        flat.extend(ring(r));
    }
    let t = tri(&flat, &holes);
    if t.is_empty() { tri(&ring(outer), &[]) } else { t }
}

fn color(i: usize) -> Color32 {
    let h = (i as f32 * 0.618_034).fract();
    egui::ecolor::Hsva::new(h, 0.55, 0.92, 1.0).into()
}

fn spawn(specs: Vec<(String, usize)>, s: Settings, live: Arc<Mutex<Live>>, stop: Arc<AtomicBool>) {
    std::thread::spawn(move || {
        let set = |f: &dyn Fn(&mut Live)| f(&mut live.lock().unwrap());
        set(&|l| {
            *l = Live { running: true, status: "preparing parts...".into(), ..Live::default() };
        });
        let warns = Mutex::new(vec![]);
        let res = job::prepare(&specs, &s, &|m| warns.lock().unwrap().push(m));
        let (pr, smax) = match res {
            Ok(v) => v,
            Err(e) => {
                set(&|l| {
                    l.error = Some(e.clone());
                    l.running = false;
                });
                return;
            }
        };
        let art: Vec<ShapeArt> = pr
            .shapes
            .iter()
            .map(|sh| {
                let lines: Vec<(Vec<P>, bool)> = sh.part.polylines(0.1).into_iter().map(|(p, c)| (fafnest::geom::rdp(&p, 0.05), c)).collect();
                ShapeArt { tris: triangulate(&lines), lines, label: sh.label.clone() }
            })
            .collect();
        {
            let mut l = live.lock().unwrap();
            l.art = art;
            l.sheet = pr.sheet;
            l.margin = pr.margin;
            l.status = format!("{} part(s), {} to place, grid {}x{}", pr.shapes.len(), pr.items.len(), pr.w, pr.h);
            if let Some(w) = warns.lock().unwrap().first() {
                l.status = format!("{}  (warning: {w})", l.status);
            }
        }
        let mut ev = job::evaluator(&pr, smax, &s, &|m| warns.lock().unwrap().push(m));
        let engine = ev.name();
        let best = nest::search(&pr, ev.as_mut(), s.time, s.seed, &stop, &mut |p| {
            let mut l = live.lock().unwrap();
            l.evaluated = p.evaluated;
            l.elapsed = p.elapsed;
            l.engine = engine.clone();
            if p.improved {
                l.placed = job::placements(&pr, p.best);
                l.sheets = p.best.score.1;
                l.reach = job::sheet_reach(&pr, p.best).last().copied().unwrap_or(0.0);
            }
        });
        drop(ev);
        let mut l = live.lock().unwrap();
        l.running = false;
        let missing = job::unplaced(&pr, &best);
        l.status = match job::check(&pr, &best) {
            Ok(()) if missing.is_empty() => "done: full-resolution check passed".into(),
            Ok(()) => format!("done: full-resolution check passed; did not fit: {}", missing.join(", ")),
            Err(e) => e,
        };
        l.done = Some((pr, best));
    });
}

impl App {
    fn add_files(&mut self, files: Vec<std::path::PathBuf>) {
        for f in files {
            if f.extension().is_some_and(|e| e.eq_ignore_ascii_case("svg")) {
                self.parts.push(PartRow { path: f.to_string_lossy().to_string(), copies: 1 });
            }
        }
    }

    fn controls(&mut self, ui: &mut egui::Ui) {
        let running = self.live.lock().unwrap().running;
        ui.heading("Parts");
        ui.horizontal(|ui| {
            if ui.button("Add SVGs...").clicked() {
                if let Some(files) = rfd::FileDialog::new().add_filter("SVG", &["svg"]).pick_files() {
                    self.add_files(files);
                }
            }
            if ui.button("Clear").clicked() {
                self.parts.clear();
            }
        });
        ui.label(egui::RichText::new("or drop .svg files on the window").weak());
        egui::ScrollArea::vertical().max_height(260.0).show(ui, |ui| {
            let mut remove = None;
            for (i, p) in self.parts.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut p.copies).range(0..=999).prefix("x"));
                    let name = std::path::Path::new(&p.path).file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                    ui.label(name).on_hover_text(&p.path);
                    if ui.small_button("-").on_hover_text("remove").clicked() {
                        remove = Some(i);
                    }
                });
            }
            if let Some(i) = remove {
                self.parts.remove(i);
            }
        });
        ui.separator();
        ui.heading("Sheet");
        let k = if self.inches { 25.4 } else { 1.0 };
        let unit = if self.inches { "in" } else { "mm" };
        let len = |ui: &mut egui::Ui, label: &str, v: &mut f64, speed: f64| {
            ui.horizontal(|ui| {
                ui.label(label);
                let mut x = *v / k;
                if ui.add(egui::DragValue::new(&mut x).speed(speed / k).range(0.0..=100000.0).suffix(format!(" {unit}"))).changed() {
                    *v = x * k;
                }
            });
        };
        ui.checkbox(&mut self.inches, "inches");
        len(ui, "width", &mut self.s.sheet.0, 1.0);
        len(ui, "height", &mut self.s.sheet.1, 1.0);
        len(ui, "margin", &mut self.s.margin, 0.1);
        len(ui, "spacing", &mut self.s.spacing, 0.05);
        ui.separator();
        ui.heading("Nesting");
        len(ui, "grid cell", &mut self.s.res, 0.01);
        len(ui, "decimation", &mut self.s.tolerance, 0.01);
        ui.horizontal(|ui| {
            ui.label("rotations");
            ui.add(egui::DragValue::new(&mut self.rotations).range(1..=72));
        });
        ui.horizontal(|ui| {
            ui.label("per-part angles");
            ui.add(egui::DragValue::new(&mut self.s.part_angles).range(0..=360))
                .on_hover_text("Let the search give individual parts any of N evenly spaced angles (0 = off)");
        });
        ui.horizontal(|ui| {
            ui.label("time budget");
            ui.add(egui::DragValue::new(&mut self.s.time).range(1.0..=3600.0).suffix(" s"));
        });
        ui.checkbox(&mut self.s.holes, "nest inside holes");
        egui::ComboBox::from_label("engine")
            .selected_text(match self.s.mode {
                Mode::Hybrid => "GPU + CPU",
                Mode::Cpu => "CPU",
                Mode::Gpu => "GPU",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut self.s.mode, Mode::Hybrid, "GPU + CPU");
                ui.selectable_value(&mut self.s.mode, Mode::Gpu, "GPU");
                ui.selectable_value(&mut self.s.mode, Mode::Cpu, "CPU");
            });
        ui.separator();
        ui.horizontal(|ui| {
            let can = !running && self.parts.iter().any(|p| p.copies > 0);
            if ui.add_enabled(can, egui::Button::new("▶ Nest")).clicked() || (can && std::mem::take(&mut self.autorun)) {
                self.s.angles = job::evenly_spaced(self.rotations);
                self.stop.store(false, Ordering::Relaxed);
                let specs = self.parts.iter().filter(|p| p.copies > 0).map(|p| (p.path.clone(), p.copies)).collect();
                spawn(specs, self.s.clone(), self.live.clone(), self.stop.clone());
            }
            if ui.add_enabled(running, egui::Button::new("■ Stop")).clicked() {
                self.stop.store(true, Ordering::Relaxed);
            }
            let has = self.live.lock().unwrap().done.is_some();
            if ui.add_enabled(has, egui::Button::new("Export...")).clicked() {
                if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                    let l = self.live.lock().unwrap();
                    let (pr, best) = l.done.as_ref().unwrap();
                    self.note = match job::export(pr, best, &dir.to_string_lossy(), false) {
                        Ok(lines) => lines.join("\n"),
                        Err(e) => e,
                    };
                }
            }
        });
        if !self.note.is_empty() {
            ui.label(egui::RichText::new(&self.note).small());
        }
    }

    fn canvas(&self, ui: &mut egui::Ui) {
        let l = self.live.lock().unwrap();
        ui.horizontal(|ui| {
            if let Some(e) = &l.error {
                ui.colored_label(Color32::LIGHT_RED, e);
            } else {
                ui.label(&l.status);
            }
        });
        if l.evaluated > 0 {
            ui.label(format!(
                "{} nests in {:.1}s ({:.0}/s)   {} sheet(s), last used to {:.1} mm   {}",
                l.evaluated, l.elapsed, l.evaluated as f64 / l.elapsed.max(1e-6), l.sheets, l.reach, l.engine
            ));
        }
        let (resp, painter) = ui.allocate_painter(ui.available_size(), Sense::hover());
        let area = resp.rect.shrink(12.0);
        painter.rect_filled(resp.rect, 0.0, Color32::from_gray(24));
        if l.sheet.0 <= 0.0 || l.art.is_empty() {
            painter.text(area.center(), egui::Align2::CENTER_CENTER, "add parts and press Nest", egui::FontId::proportional(18.0), Color32::GRAY);
            return;
        }
        let n = l.sheets.max(1) as usize;
        let gap = l.sheet.0 * 0.05;
        let total_w = n as f64 * l.sheet.0 + (n - 1) as f64 * gap;
        let scale = (area.width() as f64 / total_w).min(area.height() as f64 / l.sheet.1) as f32;
        let origin = |k: usize| area.min + Vec2::new(((k as f64) * (l.sheet.0 + gap)) as f32 * scale, 0.0);
        for k in 0..n {
            let o = origin(k);
            let r = Rect::from_min_size(o, Vec2::new(l.sheet.0 as f32 * scale, l.sheet.1 as f32 * scale));
            painter.rect_filled(r, 2.0, Color32::from_gray(40));
            painter.rect_stroke(r.shrink(l.margin as f32 * scale), 0.0, Stroke::new(1.0, Color32::from_gray(60)), egui::StrokeKind::Inside);
        }
        for p in &l.placed {
            let art = &l.art[p.shape as usize];
            let o = origin(p.sheet as usize);
            let tf = |q: P| {
                let v = svg::apply(&p.matrix, q);
                Pos2::new(o.x + v[0] as f32 * scale, o.y + v[1] as f32 * scale)
            };
            let c = color(p.shape as usize);
            let mut mesh = egui::Mesh::default();
            for (i, q) in art.tris.iter().enumerate() {
                mesh.colored_vertex(tf(*q), c.gamma_multiply(0.35));
                mesh.indices.push(i as u32);
            }
            painter.add(egui::Shape::mesh(mesh));
            for (pts, closed) in &art.lines {
                let v: Vec<Pos2> = pts.iter().map(|q| tf(*q)).collect();
                painter.add(if *closed { egui::Shape::closed_line(v, Stroke::new(1.0, c)) } else { egui::Shape::line(v, Stroke::new(1.0, c)) });
            }
            let _ = &art.label;
        }
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let dropped: Vec<std::path::PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().filter_map(|f| f.path.clone()).collect());
        if !dropped.is_empty() {
            self.add_files(dropped);
        }
        egui::SidePanel::left("controls").resizable(false).exact_width(300.0).show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| self.controls(ui));
        });
        egui::CentralPanel::default().show(ctx, |ui| self.canvas(ui));
        let (running, finished) = {
            let l = self.live.lock().unwrap();
            (l.running, l.done.is_some() || l.error.is_some())
        };
        if running || self.screenshot.is_some() {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
        if let Some(path) = self.screenshot.clone() {
            if finished && !self.shot_requested {
                self.shot_requested = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
            }
            let shot = ctx.input(|i| {
                i.raw.events.iter().find_map(|e| match e {
                    egui::Event::Screenshot { image, .. } => Some(image.clone()),
                    _ => None,
                })
            });
            if let Some(img) = shot {
                let mut out = format!("P6\n{} {}\n255\n", img.size[0], img.size[1]).into_bytes();
                for px in &img.pixels {
                    out.extend([px.r(), px.g(), px.b()]);
                }
                let _ = std::fs::write(&path, out);
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
    }
}
