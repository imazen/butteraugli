# Encoders and Repeated Scoring

How to amortize reference-side precomputation across many candidate encodes,
score planar linear-light buffers or ISO/IEC 18181-1 XYB directly, bound peak
RAM on multi-megapixel images with strips, score sub-regions, integrate with
`zenpsy`, and wire cooperative cancellation or progress reporting.

## Reusing a reference (`ButteraugliReference`)

For comparing many distorted images against one reference, precompute the
reference once with `ButteraugliReference`, then call a `compare` method per
candidate — the reference-side XYB pyramid and visual masks are reused.

| Build the reference | Compare a candidate | Feature |
|---------------------|---------------------|---------|
| `new(&[u8], w, h, params)` (sRGB) | `compare(&[u8])` | always |
| `new_linear(&[f32], w, h, params)` | `compare_linear(&[f32])` | always |
| `new_linear_planar(r, g, b, w, h, stride, params)` | `compare_linear_planar(r, g, b, stride)` | always |
| `from_srgb(ImgRef<RGB8>, params)` | `compare_srgb(ImgRef<RGB8>)` | `imgref` *(default)* |
| `from_linear(ImgRef<RGB<f32>>, params)` | `compare_linear_imgref(ImgRef<RGB<f32>>)` | `imgref` *(default)* |

```rust
use butteraugli::{ButteraugliParams, ButteraugliReference};

let reference = ButteraugliReference::new(&ref_rgb, width, height, ButteraugliParams::default())?;
for candidate in candidates {
    let result = reference.compare(&candidate)?;
    println!("{:.4}", result.score);
}
```

- **Budgeting memory:** `ButteraugliReference::estimated_reference_bytes(width,
  height, &params)` returns the a-priori heap cost of a reference's persistent
  precompute *before* building it. On a live reference, `precompute_bytes()`
  reports the persistent precompute footprint and `memory_bytes()` the full
  retained footprint (precompute + strip source + idle buffer pool). `width()`,
  `height()`, and `params()` read back its configuration.
- **Reclaiming memory:** `shrink_to_fit()` drains the cached scratch buffer pool
  (one re-allocation on the next `compare`, no loss of the warm-reference
  speedup). `drop_strip_source()` releases the retained reference-side source
  when no strip comparison will follow (subsequent `compare_strip*` calls then
  return `InvalidParameter`). See [Performance and Memory](PERFORMANCE.md) for
  scratch-cache tuning.

## Planar linear-light input (`linear-planes`)

If you already hold three `f32` planes of linear-light RGB — an encoder scoring
a reconstruction, a GPU backend checking parity, or a sweep harness — enable
`linear-planes` and use `butteraugli::linear_planes` rather than interleaving
into `ImgRef<RGB<f32>>`. It works with or without `imgref`.

```toml
butteraugli = { version = "0.10", features = ["linear-planes"] }
```

```rust
use butteraugli::linear_planes::{LinearPlanes, Resolution, Scorer, StripMode, Walk};

// Strided planes: `stride` is in pixels, >= width. Construction validates
// dimensions, stride, buffer lengths and finiteness, and states the colour
// space (linear-light, sRGB/Rec.709 primaries, D65, 1.0 -> intensity_target nits).
let reference = LinearPlanes::with_stride(&r, &g, &b, width, height, stride)?;

// Precompute the reference once; score many distorted images against it.
let scorer = Scorer::builder()
    .with_intensity_target(80.0)             // nits that linear 1.0 maps to
    .with_resolution(Resolution::MultiScale) // libjxl butteraugli_main parity
    .with_walk(Walk::WholeImage)             // or Walk::Strip(StripMode::new(256))
    .with_diffmap(true)
    .build(&reference)?;

let distorted = LinearPlanes::with_stride(&dr, &dg, &db, width, height, stride)?;
let scores = scorer.score(&distorted)?;
println!("max-norm {} / 3-norm {}", scores.max_norm, scores.pnorm_3);

// Recycle the diffmap buffer across iterations instead of allocating per call:
let mut diffmap = Vec::new();
let scores = scorer.score_into(&distorted, &mut diffmap)?;
```

Scores are bit-identical to the equivalent `ButteraugliReference` calls
(`new_linear_planar` + `compare_linear_planar` for `Walk::WholeImage`,
`compare_linear_strip_with_config` / `butteraugli_linear_strip_with_config` for
`Walk::Strip`) — `tests/linear_planes_parity.rs` asserts exact `f64` equality.
Read diffmaps in all feature configs via `scores.diffmap_data()`,
`scores.diffmap_dimensions()`, or `scores.into_diffmap_vec()` (plus
`scores.diffmap` when `imgref` is enabled).

## Region scoring against a cached parent

With the default-on `imgref` feature,
`ButteraugliReference::compare_region_linear_planes_with` (and its `*_with_pulse`
twin) scores a candidate against zero-copy slices of the parent's cached
frequency and mask planes — also available without `imgref` via the `zenpsy`
adapter's `PrepareRegion`.

- Requires an in-bounds region at least 8×8 and, for a multiresolution parent,
  an even `(x, y)` origin (`validate_region` checks this upfront).
- Each caller owns a `ButteraugliScratch`; concurrent region calls do not use
  the parent scratch pool.
- Region filtering uses local boundaries, so results differ from fresh
  reference-crop preparation and from cropping a whole-frame diffmap. No crop
  pixels are retained or recomputed.

## Fast analytic JPEG XL XYB bridge (`jxl-xyb`)

Enable `jxl-xyb` (works with or without `imgref`) to feed standard ISO/IEC
18181-1 XYB planes directly through `jxl_xyb::JxlXyb` and
`ButteraugliReference::{new_jxl_xyb, compare_jxl_xyb}`.

- **Fast analytic bridge:** reconstructs raw Butteraugli absorbances
  algebraically from standard ISO/IEC 18181-1 XYB using libjxl's
  `opsin_params.h` default opsin matrix and bias only, with no CMS, then applies
  Butteraugli's dynamic adaptation.
- **Accuracy vs RGB round-trip:** **not bit-identical** to
  `XYB -> linear RGB -> butteraugli`; within `2e-4` on score and `pnorm_3`, and
  `2e-3` on diffmap pixels per its test.
- **Explicit refusals:** refuses custom opsin matrices, quantized/scaled encoder
  XYB (undo encoder scaling first), and `Numerics::LibjxlExact`.

See [Accuracy and libjxl Parity](ACCURACY.md#xyb-note) for how Butteraugli's
internal XYB differs from JPEG XL / jpegli XYB.

## Strip mode for very large images

The strip API bounds peak memory by walking the image in horizontal strips at
equivalent wall time:

- One-shot (`imgref` feature, default): `butteraugli_strip` /
  `butteraugli_linear_strip` (plus `*_with_config` and `*_with_stop` variants).
- Cached reference: `ButteraugliReference::compare_strip` /
  `compare_linear_strip` (always available) and `compare_strip_srgb` /
  `compare_strip_linear_imgref` (`imgref` feature), plus their `*_with_config` /
  `*_with_stop` twins. These require a reference built via `new` / `new_linear` /
  `from_srgb` / `from_linear` — the planar constructor does not retain
  interleaved source.
- Planar (`linear-planes` feature): `ScorerBuilder::with_walk(Walk::Strip(StripMode::new(rows)))`.

Strip scores match the full-image path to within `~1e-2` (the `strip_parity`
test tolerance; FIR finite support makes interior diffmaps bit-identical, so the
small residual is only `f64` sum-associativity in the cross-strip reduction).
At 40 MP a heaptrack run measured peak heap dropping from 7.43 GB to 1.94 GB
(3.8×; butteraugli 0.9.3 notes), and a committed max-RSS A/B
([`benchmarks/strip_vs_full_mem_2026-06-23.tsv`](../benchmarks/strip_vs_full_mem_2026-06-23.tsv))
shows ~2.8–3.0× lower peak RSS across 16–36 MP with bit-identical scores. Tune
the halo overlap via `ButteraugliStripConfig::with_halo_rows`
(`HALO_ROWS_DEFAULT` = 64; `MIN_STRIP_HEIGHT` = 8).

## `zenpsy` adapter (`zenpsy`)

Enable `zenpsy` (works with or without `imgref`) to use Butteraugli through the
shared [`zenpsy-api`](https://docs.rs/zenpsy-api) 0.1 trait contract (generic
usage, `EvalOpts`, and CMS conversion live in the
[`zenpsy-api` guide](https://github.com/imazen/zenpixels/blob/main/zenpsy-api/README.md)):

- **Adapter types:** `ButteraugliMetric` (`ButteraugliMetric::with_params(ButteraugliParams)`),
  `PreparedButteraugli` (`PrepareReference`), and `ButteraugliRegion` (`PrepareRegion`,
  zero-copy parent-cache slicing).
- **Score & map keys:** primary `"butteraugli_max"`, secondary
  `"butteraugli_pnorm3"`, and opt-in diagnostic map `ButteraugliMetric::MAP_KEY`
  (`"butteraugli.diffmap"`). Map generation is controlled per call by `EvalOpts`
  (score-only by default, overriding `ButteraugliParams::with_compute_diffmap`).
- **Accepted inputs & threading:** BT.709 `RGB8_SRGB` or linear BT.709
  `RGBF32_LINEAR` packed/planar frames (≥ 8×8; refuses ICC, wide-gamut, alpha,
  or HDR — see [SCORING.md](SCORING.md#color-managed-zenpixels-frames-zenpsy)).
  `EvalOpts::max_threads` caps parallelism (running serially when the current
  rayon pool is larger), bit-identical.

## Cooperative cancellation (`enough::Stop`)

Comparison methods with a `_with_stop` suffix take a trailing `&dyn enough::Stop`
token. They check it before expensive input preparation, between pipeline
stages, at strip boundaries, and at row intervals inside image-processing
kernels. Passing `enough::Unstoppable` skips kernel polling. A triggered stop
returns `Err(ButteraugliError::Cancelled(reason))`.

| Non-cancellable | Cancellable twin | Feature |
|-----------------|------------------|---------|
| `butteraugli` | `butteraugli_with_stop` | `imgref` *(default)* |
| `butteraugli_linear` | `butteraugli_linear_with_stop` | `imgref` *(default)* |
| `butteraugli_strip` | `butteraugli_strip_with_stop` | `imgref` *(default)* |
| `butteraugli_linear_strip` | `butteraugli_linear_strip_with_stop` | `imgref` *(default)* |
| `ButteraugliReference::compare` | `compare_with_stop` | always |
| `ButteraugliReference::compare_linear` | `compare_linear_with_stop` | always |
| `ButteraugliReference::compare_linear_planar` | `compare_linear_planar_with_stop` | always |
| `ButteraugliReference::compare_srgb` | `compare_srgb_with_stop` | `imgref` *(default)* |
| `ButteraugliReference::compare_linear_imgref` | `compare_linear_imgref_with_stop` | `imgref` *(default)* |
| `ButteraugliReference::compare_strip` | `compare_strip_with_stop` | always |
| `ButteraugliReference::compare_linear_strip` | `compare_linear_strip_with_stop` | always |
| `ButteraugliReference::compare_strip_srgb` | `compare_strip_srgb_with_stop` | `imgref` *(default)* |
| `ButteraugliReference::compare_strip_linear_imgref` | `compare_strip_linear_imgref_with_stop` | `imgref` *(default)* |

The non-`_with_stop` functions are literally their `_with_stop` twin called with
`enough::Unstoppable`. The [`enough`](https://crates.io/crates/enough) crate is
re-exported as `butteraugli::enough`.

For a token you can trip from another thread (a deadline, a newer request, or
Ctrl-C), use [`almost-enough`](https://crates.io/crates/almost-enough), which
provides `Stopper` (Relaxed atomics) and `SyncStopper` (Release/Acquire):

```toml
[dependencies]
butteraugli = "0.10"
almost-enough = "0.4"
```

```rust
use almost_enough::Stopper;
use butteraugli::{butteraugli_with_stop, ButteraugliError, ButteraugliParams};

let stop = Stopper::new();
let worker_stop = stop.clone();

let handle = std::thread::spawn(move || {
    butteraugli_with_stop(
        img1.as_ref(),
        img2.as_ref(),
        &ButteraugliParams::default(),
        &worker_stop,
    )
});

stop.cancel();

match handle.join().unwrap() {
    Ok(result) => println!("score {:.4}", result.score),
    Err(ButteraugliError::Cancelled(why)) => eprintln!("cancelled: {why:?}"),
    Err(e) => eprintln!("error: {e}"),
}
```

A pre-cancelled token (`Stopper::cancelled()`) makes the first per-scale check
bail before any per-pixel work runs.

## Progress reporting (`how-far::Pulse`)

With the default-on `imgref` feature,
`ButteraugliReference::new_linear_planes_with_pulse`,
`compare_linear_planes_with_pulse`, and `compare_region_linear_planes_with_pulse`
accept `&dyn how_far::Pulse`. Each active full/half scale reports exact counts
of ingested channel rows (input preparation units rather than total kernel
cost). Pass `how_far::NoPulse` when no progress or cancellation is needed. The
`zenpsy` adapter forwards each operation's pulse directly with or without
`imgref`.
