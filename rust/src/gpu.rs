//! wgpu evaluator: nests a whole population of part orders at once. Each member has its own stack of bit-packed
//! sheet grids. One command buffer per generation holds, for every placement step, a `search` dispatch (a
//! workgroup per member x base rotation sweeping rows top-down, rejecting rows by free-run length, scanning x with
//! run skipping and early exit, atomicMin on the packed key), a `stamp` dispatch and a `runs` dispatch (ORs the winner's
//! spacing mask into the grid; `runs` refreshes the touched rows' longest free run). No CPU round trip until the generation ends.
//! Irregular stock (polygon sheets, exclusions) needs nothing special in these kernels: an `init` dispatch copies
//! the empty sheet's blocked cells and free-run table into every sheet before the first step.

use crate::nest::{Evaluator, Problem, NONE};
use wgpu::util::DeviceExt;

const COMMON: &str = r#"
struct Params { step: u32, n_items: u32, W: u32, H: u32, WW: u32, S: u32, VMAX: u32, pop: u32, base: u32, _p0: u32, _p1: u32, _p2: u32 }
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> masks: array<u32>;
@group(0) @binding(2) var<storage, read> vtab: array<u32>;
@group(0) @binding(3) var<storage, read> stab: array<u32>;
@group(0) @binding(4) var<storage, read> order: array<u32>;
"#;

const SEARCH: &str = r#"
@group(0) @binding(5) var<storage, read_write> occ: array<u32>;
@group(0) @binding(6) var<storage, read_write> best: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> nsheets: array<u32>;
@group(0) @binding(8) var<storage, read_write> loss: array<u32>;

// first cell (counted from word orow) where the shifted mask row meets an occupied cell, else 0xffffffff
fn row_hits(orow: u32, mrow: u32, mw: u32, s: u32) -> u32 {
    var prev = 0u;
    for (var k = 0u; k <= mw; k++) {
        var mk = 0u;
        if (k < mw) { mk = masks[mrow + k]; }
        var sh = mk;
        if (s != 0u) { sh = (mk << s) | (prev >> (32u - s)); }
        prev = mk;
        let hit = sh & occ[orow + k];
        if (hit != 0u) { return k * 32u + countTrailingZeros(hit); }
    }
    return 0xffffffffu;
}

fn next_free(row: u32, p: u32) -> u32 {
    var k = p >> 5u;
    if (k >= P.WW) { return p; }
    var bits = ~occ[row + k] & (0xffffffffu << (p & 31u));
    while (bits == 0u) {
        k++;
        if (k >= P.WW) { return k * 32u; }
        bits = ~occ[row + k];
    }
    return k * 32u + countTrailingZeros(bits);
}

fn occupied(row: u32, p: u32) -> bool {
    return ((occ[row + (p >> 5u)] >> (p & 31u)) & 1u) != 0u;
}

// 0 if mask row j at x is free, else the next x worth testing (skips occupied runs under the row's end pixels,
// or under any of its pixels if the row is solid)
fn row_check(row: u32, toff: u32, mw: u32, lroff: u32, h: u32, j: u32, x: u32) -> u32 {
    let hit = row_hits(row + (x >> 5u), toff + j * mw, mw, x & 31u);
    if (hit == 0xffffffffu) { return 0u; }
    let l = masks[lroff + j];
    let r = masks[lroff + h + j];
    var nx = x + 1u;
    if (masks[lroff + 2u * h + j] == r - l + 1u) { nx = max(nx, next_free(row, (x & ~31u) + hit) - l); }
    if (occupied(row, x + l)) { nx = max(nx, next_free(row, x + l) - l); }
    if (occupied(row, x + r)) { nx = max(nx, next_free(row, x + r) - r); }
    return nx;
}

// One workgroup per (member, rotation). Its LANES threads sweep the stacked sheet rows top-down in bands; a
// lane stops as soon as its row can no longer beat the best key found so far by anyone. Rows whose longest
// free run is shorter than some mask row's longest solid run are rejected without scanning.
@compute @workgroup_size(LANES)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let m = wid.z;
    if (m >= P.pop) { return; }
    let bidx = m * P.n_items + P.step;
    // order entry: shape | gene << 16; gene 0 = any base rotation (one workgroup each), g = variant slot g - 1 only
    let entry = order[bidx];
    let shape = entry & 0xffffu;
    let gene = entry >> 16u;
    var vs = wid.y;
    if (gene == 0u) {
        if (vs >= stab[shape * 4u + 2u]) { return; }
    } else {
        if (vs != 0u || gene > stab[shape * 4u + 1u]) { return; }
        vs = gene - 1u;
    }
    let tb = (stab[shape * 4u] + vs) * 12u;
    let toff = vtab[tb];
    let h = vtab[tb + 1u];
    let w = vtab[tb + 2u];
    let mw = vtab[tb + 3u];
    let lroff = vtab[tb + 9u];
    if (w > P.W || h > P.H) { return; }
    let rows = min(nsheets[m] + 1u, P.S) * P.H;
    let xmax = P.W - w;
    var hint = 0u;
    var rhint = 0u;
    for (var yg = lid.x; yg < rows; yg += LANESu) {
        let sheet = yg / P.H;
        let ry = yg - sheet * P.H;
        if (ry + h > P.H) { continue; }
        let kbase = (yg + h) * P.W;
        var cur = atomicLoad(&best[bidx]);
        if (kbase * P.VMAX + vs >= cur) { return; }
        let lrow = (m * P.S + sheet) * P.H + ry;
        if (P.W - loss[lrow + rhint] < masks[lroff + 2u * h + rhint]) { continue; }
        var short = false;
        for (var j = 0u; j < h; j++) {
            if (P.W - loss[lrow + j] < masks[lroff + 2u * h + j]) { rhint = j; short = true; break; }
        }
        if (short) { continue; }
        let rowbase = lrow * P.WW;
        var x = 0u;
        var it = 1u;
        while (x <= xmax) {
            let key = (kbase + x) * P.VMAX + vs;
            if ((it & 15u) == 0u) { cur = atomicLoad(&best[bidx]); }
            it++;
            if (key >= cur) { return; }
            var nx = row_check(rowbase + hint * P.WW, toff, mw, lroff, h, hint, x);
            if (nx != 0u) { x = nx; continue; }
            for (var j = 0u; j < h; j++) {
                if (j == hint) { continue; }
                nx = row_check(rowbase + j * P.WW, toff, mw, lroff, h, j, x);
                if (nx != 0u) { hint = j; break; }
            }
            if (nx == 0u) {
                atomicMin(&best[bidx], key);
                return;
            }
            x = nx;
        }
    }
}
"#;

const STAMP: &str = r#"
@group(0) @binding(5) var<storage, read_write> occ: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> best: array<u32>;
@group(0) @binding(7) var<storage, read_write> nsheets: array<u32>;
@group(0) @binding(8) var<storage, read_write> loss: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let m = gid.z;
    if (m >= P.pop) { return; }
    let bidx = m * P.n_items + P.step;
    let key = best[bidx];
    if (key == 0xffffffffu) { return; }
    let vs = key % P.VMAX;
    let rest = key / P.VMAX;
    let x = rest % P.W;
    let reach = rest / P.W;
    let tb = (stab[(order[bidx] & 0xffffu) * 4u] + vs) * 12u;
    let h = vtab[tb + 1u];
    let soff = vtab[tb + 4u];
    let sh = vtab[tb + 5u];
    let smw = vtab[tb + 7u];
    let spad = vtab[tb + 8u];
    let yg = reach - h;
    let sheet = yg / P.H;
    let ry = yg - sheet * P.H;
    let t = gid.x;
    if (t == 0u) { nsheets[m] = max(nsheets[m], sheet + 1u); }
    let r = t / (smw + 1u);
    let k = t - r * (smw + 1u);
    if (r >= sh) { return; }
    let ty = i32(ry) - i32(spad) + i32(r);
    if (ty < 0 || ty >= i32(P.H)) { return; }
    let x0 = i32(x) - i32(spad);
    let wi = (x0 >> 5u) + i32(k);
    if (wi < 0 || wi >= i32(P.WW)) { return; }
    let s = u32(x0 & 31);
    let mrow = soff + r * smw;
    var mk = 0u;
    if (k < smw) { mk = masks[mrow + k]; }
    var mp = 0u;
    if (k > 0u) { mp = masks[mrow + k - 1u]; }
    var v = mk;
    if (s != 0u) { v = (mk << s) | (mp >> (32u - s)); }
    if (v != 0u) { atomicOr(&occ[((m * P.S + sheet) * P.H + u32(ty)) * P.WW + u32(wi)], v); }
}
"#;

/// After a stamp: refresh `loss` (W - longest free run) for every sheet row the stamp touched.
const RUNS: &str = r#"
@group(0) @binding(5) var<storage, read_write> occ: array<u32>;
@group(0) @binding(6) var<storage, read_write> best: array<u32>;
@group(0) @binding(7) var<storage, read_write> nsheets: array<u32>;
@group(0) @binding(8) var<storage, read_write> loss: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let m = gid.z;
    if (m >= P.pop) { return; }
    let bidx = m * P.n_items + P.step;
    let key = best[bidx];
    if (key == 0xffffffffu) { return; }
    let vs = key % P.VMAX;
    let reach = key / P.VMAX / P.W;
    let tb = (stab[(order[bidx] & 0xffffu) * 4u] + vs) * 12u;
    let h = vtab[tb + 1u];
    let sh = vtab[tb + 5u];
    let spad = vtab[tb + 8u];
    let yg = reach - h;
    let sheet = yg / P.H;
    let ry = yg - sheet * P.H;
    let r = gid.x;
    if (r >= sh) { return; }
    let ty = i32(ry) - i32(spad) + i32(r);
    if (ty < 0 || ty >= i32(P.H)) { return; }
    let lrow = (m * P.S + sheet) * P.H + u32(ty);
    let row = lrow * P.WW;
    var best_run = 0u;
    var cur = 0u;
    var c = 0u;
    while (c < P.W) {
        let word = occ[row + (c >> 5u)];
        if ((c & 31u) == 0u && c + 32u <= P.W && (word == 0u || word == 0xffffffffu)) {
            if (word == 0u) { cur += 32u; } else { cur = 0u; }
            best_run = max(best_run, cur);
            c += 32u;
            continue;
        }
        if (((word >> (c & 31u)) & 1u) == 0u) { cur += 1u; } else { cur = 0u; }
        best_run = max(best_run, cur);
        c += 1u;
    }
    loss[lrow] = P.W - best_run;
}
"#;

/// Irregular stock: copy one empty sheet's occupancy (H rows of WW words at masks[base]) and loss (H words after
/// it) into every sheet of every member.
const INIT: &str = r#"
@group(0) @binding(5) var<storage, read_write> occ: array<u32>;
@group(0) @binding(6) var<storage, read_write> best: array<u32>;
@group(0) @binding(7) var<storage, read_write> nsheets: array<u32>;
@group(0) @binding(8) var<storage, read_write> loss: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let m = gid.z;
    let sheet = gid.y;
    if (m >= P.pop) { return; }
    let n = P.H * P.WW;
    let sbase = (m * P.S + sheet) * P.H;
    for (var i = gid.x; i < n; i += nwg.x * 64u) { occ[sbase * P.WW + i] = masks[P.base + i]; }
    for (var i = gid.x; i < P.H; i += nwg.x * 64u) { loss[sbase + i] = masks[P.base + n + i]; }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    step: u32,
    n_items: u32,
    w: u32,
    h: u32,
    ww: u32,
    s: u32,
    vmax: u32,
    pop: u32,
    base: u32,
    _pad: [u32; 3],
}

const STRIDE: u64 = 256;

pub struct Gpu<'a> {
    pr: &'a Problem,
    device: wgpu::Device,
    queue: wgpu::Queue,
    search: wgpu::ComputePipeline,
    stamp: wgpu::ComputePipeline,
    runs: wgpu::ComputePipeline,
    init: wgpu::ComputePipeline,
    loss: wgpu::Buffer,
    bind: wgpu::BindGroup,
    params: wgpu::Buffer,
    order: wgpu::Buffer,
    occ: wgpu::Buffer,
    best: wgpu::Buffer,
    nsheets: wgpu::Buffer,
    readback: wgpu::Buffer,
    pub pop: usize,
    smax: u32,
    adapter: String,
}

impl<'a> Gpu<'a> {
    /// lanes: threads sweeping the rows of one (order, rotation) pair
    pub fn new(pr: &'a Problem, pop_req: usize, smax: u32, lanes: u32) -> Result<Gpu<'a>, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .ok_or("no GPU adapter found")?;
        let info = adapter.get_info();
        let al = adapter.limits();
        let n = pr.items.len();
        let per_member = smax as u64 * pr.h as u64 * pr.ww as u64 * 4;
        let max_bind = (al.max_storage_buffer_binding_size as u64).min(al.max_buffer_size).min(1 << 30);
        let pop = (pop_req as u64).min(max_bind / per_member.max(1)).min(65535).max(1) as usize;
        if per_member > max_bind {
            return Err(format!("one sheet stack needs {} MB of GPU memory; raise --res", per_member >> 20));
        }
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: al.max_storage_buffer_binding_size,
            max_buffer_size: al.max_buffer_size,
            max_storage_buffers_per_shader_stage: 9,
            ..wgpu::Limits::downlevel_defaults()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor { label: Some("fafnest"), required_features: wgpu::Features::empty(), required_limits: limits, memory_hints: wgpu::MemoryHints::Performance },
            None,
        ))
        .map_err(|e| format!("GPU device: {e}"))?;

        let storage = |ro: bool, b: u32| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: ro }, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<Params>() as u64),
                    },
                    count: None,
                },
                storage(true, 1),
                storage(true, 2),
                storage(true, 3),
                storage(true, 4),
                storage(false, 5),
                storage(false, 6),
                storage(false, 7),
                storage(false, 8),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&bgl], push_constant_ranges: &[] });
        let pipe = |src: &str, label: &str| {
            let desc = wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(format!("{COMMON}{src}").replace("LANES", &lanes.to_string()).into()),
            };
            // SAFETY: every buffer index in these kernels is in bounds by construction (row/word/table offsets are
            // derived from the same tables the CPU evaluator walks with checked indexing; --verify-gpu compares them).
            let module = unsafe { device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) };
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let search = pipe(SEARCH, "search");
        let stamp = pipe(STAMP, "stamp");
        let runs = pipe(RUNS, "runs");
        let fill = pipe(INIT, "init");

        use wgpu::BufferUsages as U;
        let init = |data: &[u32], label: &str| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytemuck::cast_slice(data), usage: U::STORAGE });
        let masks = init(&pr.masks, "masks");
        let vtab = init(&pr.vtab, "vtab");
        let stab = init(&pr.stab, "stab");
        let mk = |size: u64, usage: U, label: &str| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(4), usage, mapped_at_creation: false });
        let params = mk(STRIDE * n as u64, U::UNIFORM | U::COPY_DST, "params");
        let order = mk((pop * n * 4) as u64, U::STORAGE | U::COPY_DST, "order");
        let occ = mk(per_member * pop as u64, U::STORAGE | U::COPY_DST, "occ");
        let best = mk((pop * n * 4) as u64, U::STORAGE | U::COPY_DST | U::COPY_SRC, "best");
        let nsheets = mk(pop as u64 * 4, U::STORAGE | U::COPY_DST, "nsheets");
        let loss = mk(smax as u64 * pr.h as u64 * 4 * pop as u64, U::STORAGE | U::COPY_DST, "loss");
        let readback = mk((pop * n * 4) as u64, U::MAP_READ | U::COPY_DST, "readback");
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &params, offset: 0, size: wgpu::BufferSize::new(std::mem::size_of::<Params>() as u64) }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: masks.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: vtab.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: stab.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: order.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: occ.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: best.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: nsheets.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: loss.as_entire_binding() },
            ],
        });
        Ok(Gpu {
            pr,
            device,
            queue,
            search,
            stamp,
            runs,
            init: fill,
            loss,
            bind,
            params,
            order,
            occ,
            best,
            nsheets,
            readback,
            pop,
            smax,
            adapter: format!("{} ({:?})", info.name, info.backend),
        })
    }
}

impl Evaluator for Gpu<'_> {
    fn capacity(&self) -> usize {
        self.pop
    }

    fn name(&self) -> String {
        format!("GPU {}, {} orders per batch", self.adapter, self.pop)
    }

    fn eval(&mut self, orders: &[Vec<u32>]) -> Vec<Vec<u32>> {
        let pr = self.pr;
        let (n, pop) = (pr.items.len(), orders.len());
        assert!(pop <= self.pop);
        let mut pbytes = vec![0u8; STRIDE as usize * n];
        for step in 0..n {
            let p = Params { step: step as u32, n_items: n as u32, w: pr.w, h: pr.h, ww: pr.ww, s: self.smax, vmax: pr.vmax, pop: pop as u32, base: pr.base_off, _pad: [0; 3] };
            pbytes[step * STRIDE as usize..][..std::mem::size_of::<Params>()].copy_from_slice(bytemuck::bytes_of(&p));
        }
        self.queue.write_buffer(&self.params, 0, &pbytes);
        let flat: Vec<u32> = orders.iter().flatten().copied().collect();
        self.queue.write_buffer(&self.order, 0, bytemuck::cast_slice(&flat));
        self.queue.write_buffer(&self.best, 0, bytemuck::cast_slice(&vec![NONE; pop * n]));

        let mut enc = self.device.create_command_encoder(&Default::default());
        if !pr.irregular {
            let occ_bytes = self.smax as u64 * pr.h as u64 * pr.ww as u64 * 4 * pop as u64;
            enc.clear_buffer(&self.occ, 0, Some(occ_bytes));
            enc.clear_buffer(&self.loss, 0, Some(self.smax as u64 * pr.h as u64 * 4 * pop as u64));
        }
        enc.clear_buffer(&self.nsheets, 0, Some(pop as u64 * 4));
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            if pr.irregular {
                pass.set_bind_group(0, &self.bind, &[0]);
                pass.set_pipeline(&self.init);
                pass.dispatch_workgroups((pr.h * pr.ww).div_ceil(64).min(65535), self.smax, pop as u32);
            }
            // workgroups per member: one per base rotation (a fixed gene uses only the first)
            let vbase = (0..pr.shapes.len() as u32).map(|k| pr.counts(k).1).max().unwrap_or(0).max(1);
            let stamp_groups = pr.max_stamp_words.div_ceil(64).max(1);
            let runs_groups = pr.max_stamp_rows.div_ceil(64).max(1);
            for step in 0..n {
                pass.set_bind_group(0, &self.bind, &[(step as u64 * STRIDE) as u32]);
                pass.set_pipeline(&self.search);
                pass.dispatch_workgroups(1, vbase, pop as u32);
                pass.set_pipeline(&self.stamp);
                pass.dispatch_workgroups(stamp_groups, 1, pop as u32);
                pass.set_pipeline(&self.runs);
                pass.dispatch_workgroups(runs_groups, 1, pop as u32);
            }
        }
        let bytes = (pop * n * 4) as u64;
        enc.copy_buffer_to_buffer(&self.best, 0, &self.readback, 0, bytes);
        self.queue.submit([enc.finish()]);
        let slice = self.readback.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().expect("map readback");
        let keys: Vec<u32> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        self.readback.unmap();
        keys.chunks(n).map(|c| c.to_vec()).collect()
    }
}

/// GPU and all CPU cores at once: each batch is split between them, the split tracking their measured rates
/// so both halves finish together.
pub struct Hybrid<'a> {
    pub gpu: Gpu<'a>,
    pub pr: &'a Problem,
    pub smax: u32,
    pub frac_gpu: f64,
}

impl Evaluator for Hybrid<'_> {
    fn capacity(&self) -> usize {
        self.gpu.pop + rayon::current_num_threads() * 16
    }

    fn name(&self) -> String {
        format!("{} + CPU ({} threads), GPU share {:.0}%", self.gpu.name(), rayon::current_num_threads(), 100.0 * self.frac_gpu)
    }

    fn eval(&mut self, orders: &[Vec<u32>]) -> Vec<Vec<u32>> {
        use rayon::prelude::*;
        let n = orders.len();
        // a GPU batch has a fixed latency (3 dispatches per placement step); tiny shares are not worth it
        let g = ((n as f64 * self.frac_gpu).round() as usize).min(self.gpu.pop);
        if g < 64 {
            return orders.par_iter().map(|o| crate::nest::eval_one(self.pr, o, self.smax)).collect();
        }
        let (go, co) = orders.split_at(g);
        let (pr, smax) = (self.pr, self.smax);
        let gpu = &mut self.gpu;
        let ((mut gr, tg), (cr, tc)) = std::thread::scope(|s| {
            let h = s.spawn(move || {
                let t = std::time::Instant::now();
                let r = gpu.eval(go);
                (r, t.elapsed().as_secs_f64())
            });
            let t = std::time::Instant::now();
            let c: Vec<Vec<u32>> = co.par_iter().map(|o| crate::nest::eval_one(pr, o, smax)).collect();
            let tc = t.elapsed().as_secs_f64();
            (h.join().unwrap(), (c, tc))
        });
        if !co.is_empty() && tc > 0.0 && tg > 0.0 {
            let (rg, rc) = (g as f64 / tg, co.len() as f64 / tc);
            self.frac_gpu = (0.5 * self.frac_gpu + 0.5 * rg / (rg + rc)).clamp(0.02, 0.98);
        }
        gr.extend(cr);
        gr
    }
}
