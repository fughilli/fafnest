# fafnest: Fast As F#$& Nester

Nest SVG parts onto sheets for laser cutting / CNC, as tightly as a raster lets you, as fast as your GPU and
every CPU core can go. Parts are decimated for speed, packed on bit grids, and the result is exported with the
**original full-resolution curves**: every part's source elements are copied verbatim into the sheet under one
affine transform, so arcs stay arcs and engraving layers keep their colours.

![seven lamp kits nesting](media/lamp-7kits-search.gif)

*Seven kits of a braided-coil lamp (147 parts) on one 48 × 30 in sheet, best-so-far layout over a 90 s run.
A hand-made strip layout fit six.*

![one kit, placement order](media/lamp-kit-build.gif)

*One kit (21 parts) on an 8 × 30 in strip, assembled in the order the nester places the parts.*

## Three ways to run it

| | what | speed (21 lamp parts, 8 × 30 in, 0.5 mm grid, Apple M4) |
|---|---|---|
| `fafnest` (Rust CLI) | GPU (wgpu: Metal / Vulkan / DX12) and all CPU cores together | **~2700 nests/s** |
| `fafnest-gui` (Rust) | the same engine with a live view, cross-platform (egui) | same |
| `fafnest-py` (Python) | numpy/scipy FFT reference implementation, small and readable | ~2 nests/s |

A "nest" is one complete placement of every part for one candidate part order; the search evaluates as many
orders as it can in the time budget and keeps the best.

## Install

```sh
# Rust CLI + GUI (stable Rust >= 1.86)
cd rust && cargo install --path .          # installs fafnest and fafnest-gui
cd rust && cargo install --path . --no-default-features   # CPU-only fafnest, no GPU or GUI dependencies

# Python reference
pip install ".[fast]"                      # numpy (+ scipy for faster FFTs)
```

## Use

```sh
fafnest examples/lamp/*.svg --sheet 203.2x762 --spacing 0 --time 20 -o nested
fafnest gear.svg:10 bracket.svg:4 --sheet 24x12 --units in --spacing 0.04 --rotations 8 -o out
fafnest-gui examples/lamp/*.svg            # or start empty and drop SVGs on the window
fafnest-gui parts/*.svg --sheet-svg examples/stock/disc.svg   # also --sheet-json, --exclude, --sheets
```

### Stock of any shape

```sh
# an L-shaped offcut: the outermost closed path of the SVG is the sheet, inner closed paths are holes
fafnest examples/parts/tab.svg:12 examples/parts/star.svg:4 --sheet-svg examples/stock/l-sheet.svg -o out
# a single disc blank with a bore; what doesn't fit on it is reported, not an error
fafnest examples/parts/tab.svg:40 --sheet-svg examples/stock/disc.svg --sheets 1 --outline -o out
# a rectangle that an earlier job already cut into
fafnest examples/parts/gear.svg:2 examples/parts/tab.svg:8 --sheet 300x200 --exclude examples/stock/cut.svg -o out
# for programs: the stock as JSON in, placements.json on stdout
fafnest examples/parts/tab.svg:12 --sheet-json examples/stock/offcut.json --json -o out > result.json
```

The sheet SVG is read like a part SVG (same units handling) and defines the frame: placements and output sheets
use its coordinates, so the result overlays the stock drawing. `--exclude` SVGs (repeatable, same frame as the
sheet, or as the `--sheet WxH` rectangle with its corner at 0,0) add regions to keep clear: every closed path is
filled, open paths block the cells they pass through. With `--sheets N` the nest uses at most N sheets (default:
as many as needed), and copies that don't fit go into the `unplaced` list of `placements.json` with a warning;
when none fit at all, the run exits non-zero. For an irregular stock, `placements.json` also carries the outline
and exclusions (`stock.outline_mm`, `stock.exclude_mm`), and `--outline` draws them into the sheet SVGs.

`--sheet-json` reads the stock as `{"outline_mm": [[x, y], ...], "exclude_mm": [[[x, y], ...], ...]}` (mm,
y down; `exclude_mm` are polygons, optional `lines_mm` open polylines, optional `size_mm` the sheet extent). A
`placements.json` from an earlier run is accepted as well, so a stock can be reused as written.

![a lamp kit and odds and ends on a plywood offcut](media/offcut-build.gif)

*One lamp kit plus a batch of small parts on an irregular plywood offcut with two knot holes and a corner
already cut away (`examples/stock/plywood-offcut.svg`), assembled in placement order.*

### Reusing what is left (cut stock)

Every run also writes `remnant-N.json` per sheet: the sheet's stock with each placed part's outline added as an
exclusion. Pass it back with `--sheet-json` and the next job nests into what the cutter left:

```sh
fafnest examples/lamp/*.svg --sheet-svg examples/stock/plywood-offcut.svg --sheets 1 --objective remnant -o job1
fafnest examples/parts/gear.svg:3 examples/parts/ring.svg:2 --sheet-json job1/remnant-1.json --sheets 1 --objective remnant -o job2
```

`--objective remnant` changes what the search optimises once everything that fits is placed: instead of the
shortest strip, it keeps the **largest free axis-aligned rectangle** on the last sheet as big as possible
(measured on 2 mm cells, at least `spacing` from every part and `margin` from the stock edges, holes and earlier
cuts). A rectangle rather than the free area, because a usable offcut is one you can cut a part out of; a long
sliver around the parts counts for nothing. It also turns on `--fill-from auto`: the engine always packs parts
against one edge, and `auto` runs the search against each of the four edges in turn (a quarter of the time each,
the stock rotated, never mirrored) and keeps the result with the biggest rectangle. `placements.json` reports
the rectangle per sheet (`free_rect_mm`, `free_rect_area_mm2`).

![four jobs reusing one offcut](media/offcut-reuse-chain.gif)

*Four jobs on one offcut, each nested into the previous job's remnant with `--objective remnant`: the lamp kit,
gears and rings, tabs/stars/crescents, then as many tabs as still fit. The dashed rectangle is the largest free
one after each job.*

How much it helps depends on the stock. On a rectangle, top-down packing already leaves a full-width band, and
both objectives fit the same five lamp kits in five successive jobs on a 48 × 24 in sheet. On the offcut above,
after the second job the remnant objective leaves a 201 × 168 mm rectangle (338 cm²) where shortest-strip
leaves a 594 × 48 mm strip (285 cm²).

### Letting the drop sheet fall apart (singulation)

Curvy, notched parts hook into the skeleton that is left around them, so the sheet comes off the bed in one
tangled piece and has to be picked apart. `--singulate` adds short relief cuts ("chords") across the skeleton so
that, once everything is cut, it drops out as small pieces instead:

```sh
fafnest examples/lamp/*.svg examples/parts/gear.svg:3 examples/parts/ring.svg:2 --sheet-svg examples/stock/plywood-offcut.svg \
    --sheets 1 --objective remnant --singulate -o job
```

![singulation: relief chords, then the skeleton drops out and the remnant stays](media/offcut-singulate.gif)

*The nest; the relief chords in cutting order; the skeleton dropping out as scrap; the remnant kept for reuse.*

- Chords are placed at the skeleton's corners and **inflection points** (notch mouths, the necks between curves),
  then wherever else a piece is still too big. Each runs straight across a web of skeleton, part edge to part edge
  or out past the stock edge, and is never longer than `--chord-max`. Chords never cross a part or each other.
- It **works with the remnant**: the largest free rectangle and the open skeleton joined to it (anything a disc
  of `--keep-radius` fits through) are kept for reuse and never chorded. With no free rectangle, the largest such
  open region is kept. Only that one region is kept: any other open region would come loose as a big piece hooked
  round parts, so it is chorded like the rest. The remnant outline in `remnant-N.json` becomes the kept piece, so
  the next job nests into what you actually kept.
- Then it removes every chord it can: a chord stays only if, without it, the pieces its cut line touches would
  join into one wider than `--scrap-max` or wrapped round a part (more than `--hook` of its convex hull covered by
  parts).
- The chords go in the sheet SVG as a separate green group (`id="singulation"`), in a short travel order. **Cut
  them after the parts.** `placements.json` reports them per sheet (`singulation`: chords, length, number and size
  of the scrap pieces, and any piece still hooked round a part, with its position; `remnant_mm` and `scrap_mm` give
  the outline of the kept piece and of every piece that comes loose).

In the animation, 227 chords (1.9 m of cutting) split the skeleton into 199 pieces, with the 932 cm² remnant
left whole. Three loose pieces are up to 94 mm across, where the gap to the next part is wider than `--chord-max`;
they are reported, and none is hooked. `rust/examples/singulate_nest.rs` (from `rust/`: `cargo run --release --example
singulate_nest -- job/placements.json`) singulates a nest that already exists.

Each input SVG is one rigid part; `part.svg:N` places N copies. Output: `sheet-1.svg`, `sheet-2.svg`, ... plus
`placements.json` (part, copy, sheet, rotation, and the 2×3 matrix applied to it, in mm). Units come from the
SVG's `width`/`height` and `viewBox` (unitless = 96 dpi px; override with `--user-unit`).

| option | default | |
|---|---|---|
| `--sheet WxH`, `--units mm\|cm\|in` | mm | sheet size |
| `--sheet-svg FILE` | | sheet of any shape (instead of `--sheet`): outermost closed path = outline, inner paths = holes |
| `--exclude FILE` | | SVG of regions to keep clear (already cut, clamps, defects); repeatable |
| `--sheet-json FILE` | | sheet of any shape as JSON (`outline_mm`, `exclude_mm`) |
| `--sheets N` | any | use at most N sheets; copies that don't fit are reported as unplaced |
| `--margin` | 3 mm | keep-out band along the sheet edges, holes and exclusions |
| `--spacing` | 1 mm | minimum gap between parts (0 = parts may touch and share a kerf) |
| `--res` | 0.5 mm | raster cell; smaller packs tighter and runs slower |
| `--tolerance` | 0.25 mm | decimation tolerance of the nesting proxy |
| `--rotations N` / `--angles a,b,..` | 4 | rotations to try |
| `--objective length\|remnant` | length | shortest strip, or the largest free rectangle left over (for reuse; Rust only) |
| `--fill-from EDGE` | top (auto with remnant) | edge to pack against: top, left, bottom, right, or auto (best of four; Rust only) |
| `--part-angles N` | 0 (off) | let the search give individual parts any of N evenly spaced angles (Rust only) |
| `--singulate` | off | add relief chords so the drop sheet falls apart; cut them after the parts (Rust only) |
| `--scrap-max` / `--chord-max` | 60 / 40 mm | largest scrap piece; longest chord |
| `--keep-radius` | 15 mm | skeleton regions a disc this size fits through are kept for reuse, not chorded |
| `--hook` | 0.3 | a scrap piece whose convex hull is more than this fraction parts counts as hooked |
| `--holes` | off | let small parts nest inside other parts' holes |
| `--time` | 10 s | search budget |
| `--cpu` / `--gpu-only` | hybrid | pick the engine |
| `--json` | | print `placements.json` on stdout, progress on stderr |
| `--trace trace.json` | | record every improvement (for animations) |

After nesting, the result is **checked on the full-resolution geometry** (curves flattened to 0.01 mm): every
part inside the margins (at least `margin` from the sheet outline and from every hole and exclusion) and no two
parts overlapping. A failed check exits non-zero.

## How it works

1. **Decimate.** Curves are flattened (arcs become ≤45° cubics, then chords within `tolerance/2`) and simplified
   with Ramer-Douglas-Peucker (point-to-segment distance, another `tolerance/2`).
2. **Rasterise conservatively.** Each rotation of each part becomes a bitmap: pixel-centre fill of the closed
   contours plus every pixel any edge passes through (exact supercover), then grown by `tolerance` so it covers
   the full-resolution part. A second copy grown by `spacing` is what gets stamped into the sheet, so neighbours
   keep the gap exactly. Rotations with identical masks are dropped.
3. **Stock.** Each sheet's occupancy grid starts from the stock: a cell is free only if it lies wholly inside the
   outline and outside every exclusion. Cells only partly inside are occupied, and the margin is applied by growing
   the outside and the exclusions with the same exact dilation as the part masks, so the raster never admits a
   position the full-resolution check would reject. A plain `--sheet WxH` starts empty, as before.
4. **Place.** Parts go down one at a time. For the next part, every rotation and every grid position is a
   candidate; the winner is first-fit over sheets, then lowest reach (row + height), then leftmost.
   - *Python:* the collision test for all positions at once is a cross-correlation of the sheet's occupancy grid
     with the part mask, computed with real FFTs; zero entries are free positions.
   - *Rust:* sheets are bit-packed `u32` rows; a candidate is tested word by word (shifted mask AND occupancy),
     starting from the mask row that collided last time. Two exact prunings do most of the work:
     a per-sheet-row table of the longest free run rejects whole rows when any mask row's longest solid run
     cannot fit, and when a mask row's end pixel lands on an occupied run the scan jumps past that run
     (`countTrailingZeros` on the inverted word). A solid mask row (no gaps) jumps past whichever occupied run
     it meets first, so the scan also clears interior obstacles (a bore, an exclusion, a placed part) at once.
   - On an irregular sheet the same rule fills from the lowest free row up. A part with no free position on an
     empty sheet is dropped from the search; one that runs out of sheets (`--sheets`) is left unplaced, and an
     order's score counts unplaced area first, then sheets, then reach.
5. **Search part orders.** A (μ+λ) evolution: a population of orders is nested in one batch, the best few are
   mutated (swaps, moves, reversals) into the next generation. Generation size adapts so a generation takes about
   a second, so big jobs still iterate.
   - *Per-part angles* (`--part-angles N`): each part also carries a rotation gene: either "the placement rule
     picks among `--rotations`" or one fixed angle from the pool of N. Mutations reset a gene, pick any angle,
     nudge it to a neighbouring angle, or give a whole group of look-alike parts (a set of ribs) one shared tilt,
     optionally alternating with its half turn so they can nest as a parallel array. A fixed gene costs one
     rotation per placement, so a big pool stays cheap to evaluate; the CPU, GPU and hybrid engines all honour it.
6. **Export.** Each part's original SVG elements go into the sheet under `matrix(placement × viewBox scale)`, with
   ids prefixed per copy so `url(#...)` references don't collide.

### GPU

The GPU evaluator nests a whole population at once: every order has its own stack of bit-packed sheets in GPU
memory, and one command buffer per generation holds three dispatches per placement step: `search` (a
workgroup per order × rotation sweeps rows top-down, lanes scan x with the same prunings, early exit against the
best key so far, `atomicMin` on a packed 32-bit key), `stamp` (ORs the winner's spacing mask into the grid) and
`runs` (refreshes the free-run table of the touched rows). There is no CPU round trip until the generation is
done. `--verify-gpu` checks that GPU and CPU give identical keys for random orders. For an irregular stock, one
extra `init` dispatch per generation copies the empty sheet's blocked cells and free-run table into every sheet
(in place of clearing them); the search kernels are unchanged.

Honest numbers: this greedy, branchy search suits CPUs well, and on an M4 the GPU alone (~1200 nests/s) is
slower than the ten CPU cores (~2000 nests/s). The default hybrid mode splits every generation between both,
sized by their measured rates, for ~2700 nests/s. Tiny generations stay on the CPU, since a GPU batch has a fixed
latency of three dispatches per part.

## Animations

```sh
fafnest examples/lamp/*.svg --sheet 203.2x762 --spacing 0 --time 20 --trace trace.json
python3 tools/animate.py trace.json -o media/lamp      # needs rsvg-convert and ffmpeg
```

writes `lamp-search.mp4/.gif` (the best nest morphing between improvements, with the real search clock) and
`lamp-build.mp4/.gif` (the final nest assembled in placement order). Sheets of any shape are drawn with their
holes and earlier cuts. For stock reuse, record a trace per job and chain them:

```sh
python3 tools/animate.py --chain job1/trace.json job2/trace.json job3/trace.json -o media/reuse   # reuse-chain.mp4/.gif
```

For singulation, record a trace of a `--singulate` run and pass its `placements.json`:

```sh
fafnest ... --singulate --trace trace.json -o job
python3 tools/animate.py trace.json --singulation job/placements.json -o media/offcut   # offcut-singulate.mp4/.gif
```

![GUI](media/gui.png)

![GUI nesting onto an offcut with exclusions](media/gui-stock.png)

## Limitations

- Rotations only, no mirroring (parts with engraving must not be flipped anyway).
- `<text>`, `<image>` and `<use>` are ignored when building the nesting mask (they are still exported).
  Convert text to paths if it reaches outside the part outline.
- CSS class names in `<style>` blocks are not namespaced per part.
- With `--holes`, every closed contour inside a part is treated as a hole; don't use it when parts carry
  closed engraving shapes.
- All sheets of a run are the same stock; mixing offcuts of different shapes takes one run per offcut.
- Interior obstacles (a bore, an exclusion in the middle of the sheet) still slow the scan for parts whose mask
  rows have gaps (hollow or strongly curved outlines): such a row straddling an obstacle steps cell by cell.
- Placement is greedy bottom-left; trying more rotations is not always better (a tilted part can reach less
  far now and waste space later).
- `--part-angles` places parts that only fit tilted (a slat longer than the sheet is wide goes in diagonally),
  but on the lamp kit it has not beaten plain 4 rotations: 30 s searches over 5 seeds averaged 709 mm without
  it and 712-718 mm with pools of 40 or 360 angles, shared rib tilts included.

## Repository

- `rust/`: the `fafnest` and `fafnest-gui` crate (library + binaries).
- `fafnest/`: the Python reference package (`python -m fafnest` / `fafnest-py`).
- `examples/lamp/`: 21 laser-cut parts of a braided-coil lamp (cut red, engrave blue). `examples/make_parts.py`
  generates synthetic test parts. `examples/stock/`: an L-shaped sheet, a disc blank with a bore, and the cut
  regions of a used 300 × 200 mm sheet.
- `tools/animate.py`: trace → MP4/GIF.

MIT licensed.
