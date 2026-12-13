# <img src="https://raw.githubusercontent.com/imazen/butteraugli/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> butteraugli

<!-- crates.io:skip-start -->
[![CI](https://img.shields.io/github/actions/workflow/status/imazen/butteraugli/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/butteraugli/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/butteraugli?style=flat-square)](https://crates.io/crates/butteraugli)
[![docs.rs](https://img.shields.io/docsrs/butteraugli/latest?style=flat-square)](https://docs.rs/butteraugli/latest/butteraugli/)
[![deps.rs](https://deps.rs/crate/butteraugli/latest/status.svg?style=flat-square)](https://deps.rs/crate/butteraugli)
[![MSRV](https://img.shields.io/badge/MSRV-1.89-52525b?style=flat-square)](https://github.com/imazen/butteraugli/blob/main/Cargo.toml)
[![codecov](https://img.shields.io/codecov/c/github/imazen/butteraugli/main?style=flat-square)](https://codecov.io/gh/imazen/butteraugli)
[![crates.io dependents](https://img.shields.io/crates/dependents/butteraugli?style=flat-square)](https://crates.io/crates/butteraugli/reverse_dependencies)
[![crates.io downloads](https://img.shields.io/crates/d/butteraugli?style=flat-square)](https://crates.io/crates/butteraugli)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/butteraugli-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/butteraugli-light.svg">
    <img alt="Imazen-Supported butteraugli spec plate" src="https://www.imazen.io/badges/butteraugli.svg">
  </picture>
</a>

A pure-Rust port of **butteraugli**, the perceptual image-difference metric
originated by Jyrki Alakuijala and maintained in [libjxl](https://github.com/libjxl/libjxl).
It scores how different two images *look* to a person, where pixel metrics like
PSNR and MSE do not.

- **Matches libjxl:** scores agree with libjxl's `butteraugli_main` to within FMA rounding noise.
- **Pure Rust, 100% safe:** no C dependencies and no unsafe code in the library.
- **Fast everywhere:** runtime SIMD dispatch (AVX-512 / AVX2 / SSE4.2 / NEON / WASM)
  via [`archmage`](https://crates.io/crates/archmage).

## Quick start

```toml
[dependencies]
butteraugli = "0.10"
```

```rust
use butteraugli::{butteraugli, ButteraugliParams, Img, RGB8};

// Two equally-sized images as packed RGB8 pixels (sRGB, gamma-encoded).
let reference: Vec<RGB8> = decode_reference();
let distorted: Vec<RGB8> = decode_distorted();

let r = Img::new(reference, width, height);
let d = Img::new(distorted, width, height);

let result = butteraugli(r.as_ref(), d.as_ref(), &ButteraugliParams::default())?;

println!("butteraugli score: {:.4}", result.score); // < 1.0 good, > 2.0 visible
```

`Img`, `ImgRef`, `ImgVec`, `RGB`, and `RGB8` are re-exported from the crate
root when the default-on `imgref` feature is enabled, so you don't need to add
`imgref` or `rgb` to your own `Cargo.toml`. If your decoder hands you a flat
`Vec<u8>`, see [From a flat `Vec<u8>`](#from-a-flat-vecu8-of-rgb-bytes) below;
if you want zero `imgref`/`rgb` dependencies (`default-features = false`), use
the slice+stride [`ButteraugliReference`](#repeated-comparisons-and-bounded-memory)
API (or `linear-planes`, `jxl-xyb`, or `zenpsy`) directly.

## What is butteraugli?

Butteraugli estimates the perceived difference between two images using a model
of human vision. Unlike simple pixel-wise metrics (PSNR, MSE), it accounts for:

- **Opsin dynamics**: photosensitive chemical responses in the retina
- **XYB color space**: a hybrid opponent / trichromatic representation
- **Visual masking**: how image features hide or reveal differences
- **Multi-scale analysis**: UHF, HF, MF, and LF frequency bands

### Quality thresholds

| Score | Interpretation |
|-------|----------------|
| < 1.0 | Images appear identical to most viewers |
| 1.0 – 2.0 | Subtle differences may be noticeable |
| > 2.0 | Visible differences between images |

The score is the **max-norm** (worst-region, p = ∞) distance: `0.0` for
identical input, lower is better, unbounded above. Because it models absolute
luminance and a fixed pixels-per-degree, scores are **not** comparable across
different image resolutions. The public constants `BUTTERAUGLI_GOOD` (1.0) and
`BUTTERAUGLI_BAD` (2.0) name the two thresholds above.

## Command-line tool

The [`butteraugli-cli`](https://github.com/imazen/butteraugli/tree/main/butteraugli-cli)
crate installs a `butteraugli` binary:

```bash
cargo install butteraugli-cli
```

```bash
# Compare two images (REFERENCE first, then DISTORTED; same dimensions required)
butteraugli original.png compressed.jpg
# Butteraugli score: 1.2345

butteraugli -q original.png compressed.jpg          # add a quality rating
butteraugli --json original.png compressed.jpg      # machine-readable output
butteraugli --pnorm original.png compressed.jpg     # also print the libjxl 3-norm
butteraugli --diffmap diff.png original.png compressed.jpg   # save a heatmap
butteraugli --quiet original.png compressed.jpg     # just the number

butteraugli --intensity-target 250 hdr_a.png hdr_b.png   # HDR (display nits)
butteraugli --hf-asymmetry 1.5 original.png compressed.jpg  # penalize ringing > blur
butteraugli --help
```

## Library usage

### Input formats

| Function | Input type | Color space | Feature | Use case |
|----------|------------|-------------|---------|----------|
| `butteraugli` | `ImgRef<RGB8>` | sRGB (gamma-encoded) | `imgref` *(default)* | Standard 8-bit images |
| `butteraugli_linear` | `ImgRef<RGB<f32>>` | Linear RGB | `imgref` *(default)* | HDR, 16-bit, float pipelines |
| `ButteraugliReference::new` / `compare` | `&[u8]` | sRGB (gamma-encoded) | always | Flat RGB slices, `default-features = false` |
| `ButteraugliReference::new_linear` / `new_linear_planar` | `&[f32]` | Linear RGB | always | Flat or strided planar f32, `default-features = false` |

The `ImgRef` one-shot APIs support stride (padding) and reflect (mirror)-pad
images smaller than 8×8 (down to 1×1) up to butteraugli's 8×8 floor, cropping
the diffmap back to the input size. `ButteraugliReference` and the strip APIs
below require at least 8×8.

If your pixels are **planar** linear-light `f32` (three separate R/G/B planes)
rather than interleaved, see [Planar linear-light
input](#planar-linear-light-input) — the `linear-planes` feature scores them
directly, with no interleave step.

**Scaling contract:** linear `1.0` maps to `intensity_target` nits (default
`80.0` — the SDR convention used by libjxl's `butteraugli_main`). Values above
`1.0` are accepted and map proportionally above `intensity_target`. For HDR,
scale your linear data so `1.0` is the mastering/display peak and set
`.with_intensity_target(peak_nits)`. The sRGB u8 path decodes with the sRGB EOTF
to linear before the same scaling. Post-matrix opsin absorbances are clamped to
libjxl's positive minimum biases (raw negative RGB inputs are not individually
clamped to `0.0`); NaN/Inf inputs are rejected with
`ButteraugliError::NonFiniteResult`.

### From a flat `Vec<u8>` of RGB bytes

Most decoders hand you a packed row-major `Vec<u8>` (3 bytes per pixel), not a
`Vec<RGB8>`. Turn the bytes into `RGB8` pixels with `RGB8::new` and wrap them
with `Img::new`:

```rust
use butteraugli::{butteraugli, ButteraugliParams, Img, RGB8};

// `orig` and `dist` are `&[u8]`, row-major, exactly `width * height * 3` bytes.
fn score(orig: &[u8], dist: &[u8], width: usize, height: usize)
    -> Result<f64, butteraugli::ButteraugliError>
{
    let to_pixels = |bytes: &[u8]| -> Vec<RGB8> {
        bytes
            .chunks_exact(3)
            .map(|px| RGB8::new(px[0], px[1], px[2]))
            .collect()
    };

    let img1 = Img::new(to_pixels(orig), width, height);
    let img2 = Img::new(to_pixels(dist), width, height);

    let result = butteraugli(img1.as_ref(), img2.as_ref(), &ButteraugliParams::default())?;
    Ok(result.score)
}
```

If your rows carry padding (a row stride larger than `width * 3`), keep the flat
buffer and build a borrowed view with `ImgRef::new_stride(buf, width, height,
stride_in_pixels)` instead of copying into a packed `Vec` — the linear path has a
matching `ImgRef<RGB<f32>>` form. Both the sRGB and linear APIs walk stride
natively at no extra cost on the tightly-packed path.

#### RGBA input

There is no RGBA entry point — butteraugli compares three color channels and
ignores alpha. If your buffer is 4 bytes per pixel, drop the alpha while building
the pixels with `chunks_exact(4)` and keep the first three lanes:

```rust
use butteraugli::RGB8;
let to_pixels = |bytes: &[u8]| -> Vec<RGB8> {
    bytes
        .chunks_exact(4) // RGBA in, RGB8 out
        .map(|px| RGB8::new(px[0], px[1], px[2]))
        .collect()
};
```

Using `chunks_exact(3)` on RGBA bytes does *not* fail — it silently misaligns
every pixel after the first and produces a meaningless score, so match the chunk
size to your actual layout. (Premultiplied alpha is not unpremultiplied for you;
convert to straight RGB first if your pipeline premultiplies.)

### Difference map

```rust
let params = ButteraugliParams::default().with_compute_diffmap(true);
let result = butteraugli(img1.as_ref(), img2.as_ref(), &params)?;

if let Some(diffmap) = result.diffmap_data() {
    let max_diff = diffmap.iter().fold(0.0f32, |a, &b| a.max(b));
    println!("Maximum local difference: {:.4}", max_diff);
}
```

`result.diffmap_data()`, `result.diffmap_dimensions()`, and
`result.into_diffmap_vec()` work in all feature configurations (including
`default-features = false`). With the default-on `imgref` feature enabled,
`result.diffmap` also exposes `Option<ImgVec<f32>>` directly.

### Aggregations

`result.score` is the **max-norm** distance — the historical butteraugli score
behind the `<1.0 = good`, `>2.0 = bad` thresholds. `result.pnorm_3` is the libjxl
3-norm aggregation reported by `butteraugli_main --pnorm` and used in the
Cloudinary CID22 paper — useful for codec rate-distortion sweeps where averaging
tail and bulk distortion is more informative than max alone. Both are produced in
a single fused reduction pass and available regardless of whether
`compute_diffmap` was enabled (no extra allocation).

```rust
println!("max-norm:  {:.4}", result.score);     // or result.max_norm()
println!("3-norm:    {:.4}", result.pnorm_3);
println!("p=4 norm:  {:?}", result.pnorm(4.0)); // requires compute_diffmap = true
```

The CLI exposes the 3-norm via `butteraugli --pnorm`; JSON output always includes
a `pnorm_3` field.

### Custom parameters

```rust
let params = ButteraugliParams::new()
    .with_hf_asymmetry(1.5)        // penalize artifacts > blur
    .with_intensity_target(250.0)  // HDR display (nits)
    .with_compute_diffmap(true);
```

### Repeated comparisons and bounded memory

For comparing many distorted images against one reference, precompute the
reference once with `ButteraugliReference`, then call a `compare` method per
candidate — the reference-side XYB pyramid and masks are reused.

| Build the reference | Compare a candidate | Feature |
|---------------------|---------------------|---------|
| `new(&[u8], w, h, params)` (sRGB) | `compare(&[u8])` | always |
| `new_linear(&[f32], w, h, params)` | `compare_linear(&[f32])` | always |
| `new_linear_planar(r, g, b, w, h, stride, params)` | `compare_linear_planar(r, g, b, stride)` | always |
| `from_srgb(ImgRef<RGB8>, params)` | `compare_srgb(ImgRef<RGB8>)` | `imgref` *(default)* |
| `from_linear(ImgRef<RGB<f32>>, params)` | `compare_linear_imgref(ImgRef<RGB<f32>>)` | `imgref` *(default)* |

For the planar row, the `linear-planes` feature wraps the same code path in a
typed builder that validates dimensions, stride and finiteness up front and
makes the resolution/strip modes explicit — see [Planar linear-light
input](#planar-linear-light-input). Scores are bit-identical either way.

```rust
use butteraugli::{ButteraugliParams, ButteraugliReference};

let reference = ButteraugliReference::new(&ref_rgb, width, height, ButteraugliParams::default())?;
for candidate in candidates {
    let result = reference.compare(&candidate)?;
    println!("{:.4}", result.score);
}
```

**Budgeting memory.** `ButteraugliReference::estimated_reference_bytes(width,
height, &params)` returns the a-priori heap cost of a reference's persistent
precompute *before* you build it — so a caller on a memory budget (e.g. an
encoder's quantization loop) can reserve or reject up front instead of risking an
OOM. On a live reference, `precompute_bytes()` reports the persistent precompute
footprint and `memory_bytes()` the full retained footprint (precompute + strip
source + idle buffer pool). `width()`, `height()`, and `params()` read back the
reference's configuration.

**Tuning scratch retention.** The [speed and memory choices](#speed-and-memory)
apply to repeated whole-image comparisons. Automatic retention scales with the
image up to 256 MiB; an explicit byte budget overrides it, and zero disables
idle caching. This does not limit active working memory or peak RSS.

**Reclaiming memory.** `shrink_to_fit()` drains the cached buffer pool (one
re-allocation on the next `compare`, no loss of the warm-reference speedup);
`drop_strip_source()` releases the retained reference-side source when you know no
strip comparison will follow (subsequent `compare_strip*` calls then return
`InvalidParameter`).

**Scoring a region against a cached parent.** With the default-on `imgref` feature, `ButteraugliReference::compare_region_linear_planes_with` scores a candidate against zero-copy slices of the parent's cached frequency/mask planes (also available without `imgref` via the `zenpsy` adapter's `PrepareRegion`). It requires an in-bounds region at least 8×8 and, for a multiresolution parent, an even `(x, y)` origin. Each caller owns a `ButteraugliScratch`; concurrent region calls do not use the parent scratch pool. Region filtering uses local boundaries, so results differ from fresh reference-crop preparation and from cropping a whole-frame diffmap. No crop pixels are retained or recomputed.

**Strip mode for very large images.** The strip API bounds peak memory by walking
the image in horizontal strips, at equivalent wall time:

- One-shot (`imgref` feature, default): `butteraugli_strip` /
  `butteraugli_linear_strip` (plus `*_with_config` and `*_with_stop` variants).
- Cached reference: `ButteraugliReference::compare_strip` /
  `compare_linear_strip` (always available) and `compare_strip_srgb` /
  `compare_strip_linear_imgref` (`imgref` feature), plus their `*_with_config` /
  `*_with_stop` twins. These require a reference built via `new` / `new_linear` /
  `from_srgb` / `from_linear` — the planar constructor doesn't retain interleaved
  source.

Strip scores match the full-image path to within `~1e-2` (the `strip_parity` test
tolerance; the FIR finite support makes interior diffmaps bit-identical, so the
small residual is only f64 sum-associativity in the cross-strip reduction). At
40 MP a heaptrack run measured peak heap dropping from 7.43 GB to 1.94 GB (3.8×;
butteraugli 0.9.3 notes), and a committed max-RSS A/B
([`benchmarks/strip_vs_full_mem_2026-06-23.tsv`](https://github.com/imazen/butteraugli/blob/main/benchmarks/strip_vs_full_mem_2026-06-23.tsv))
shows ~2.8–3.0× lower peak RSS across 16–36 MP with bit-identical scores. Tune
the halo overlap via `ButteraugliStripConfig::with_halo_rows`
(`HALO_ROWS_DEFAULT` = 64; `MIN_STRIP_HEIGHT` = 8).

### Cooperative cancellation

The comparison methods below take a trailing `&dyn enough::Stop` token.
They check it before expensive input preparation, between pipeline stages, at
strip boundaries, and at row intervals inside image-processing kernels. Passing
`enough::Unstoppable` skips the kernel polling. A stop returns
`Err(ButteraugliError::Cancelled(reason))`.

| Non-cancellable | Cancellable twin |
|-----------------|------------------|
| `butteraugli` | `butteraugli_with_stop` |
| `butteraugli_linear` | `butteraugli_linear_with_stop` |
| `butteraugli_strip` | `butteraugli_strip_with_stop` |
| `butteraugli_linear_strip` | `butteraugli_linear_strip_with_stop` |
| `ButteraugliReference::compare` | `compare_with_stop` |
| `ButteraugliReference::compare_linear` | `compare_linear_with_stop` |
| `ButteraugliReference::compare_linear_planar` | `compare_linear_planar_with_stop` |
| `ButteraugliReference::compare_srgb` | `compare_srgb_with_stop` |
| `ButteraugliReference::compare_linear_imgref` | `compare_linear_imgref_with_stop` |
| `ButteraugliReference::compare_strip` | `compare_strip_with_stop` |
| `ButteraugliReference::compare_linear_strip` | `compare_linear_strip_with_stop` |
| `ButteraugliReference::compare_strip_srgb` | `compare_strip_srgb_with_stop` |
| `ButteraugliReference::compare_strip_linear_imgref` | `compare_strip_linear_imgref_with_stop` |

The `ButteraugliReference::compare*` slice+stride methods work in all feature
configurations (including `default-features = false`); the `butteraugli*` free
functions and `*_srgb` / `*_imgref` methods require the default-on `imgref`
feature. The non-`_with_stop` functions are exactly their `_with_stop` twin
called with `enough::Unstoppable`, the no-op token — so there is no behavioral
or perf difference between `butteraugli(a, b, &p)` and `butteraugli_with_stop(a, b, &p,
&enough::Unstoppable)`. The [`enough`](https://crates.io/crates/enough) crate is
re-exported as `butteraugli::enough`, so you can name `Stop` / `Unstoppable` /
`StopReason` without adding it to your own `Cargo.toml`.

For a token you can actually trip from another thread (a deadline, a "newer
request arrived" signal, a Ctrl-C handler), pull in
[`almost-enough`](https://crates.io/crates/almost-enough), which provides
`Stopper` — an `Arc`-backed, `Clone`-able, `Send + Sync` cancellation flag. Hand a
clone to the worker, keep one for yourself, and call `.cancel()` when you want the
comparison to bail:

```toml
[dependencies]
butteraugli = "0.10"
enough = "0.4"            # only if you name the Stop trait directly
almost-enough = "0.4"     # the Stopper / SyncStopper cancellation tokens
```

```rust
use almost_enough::Stopper;
use butteraugli::{butteraugli_with_stop, ButteraugliParams, ButteraugliError};

let stop = Stopper::new();
let worker_stop = stop.clone(); // clones share one flag; any clone can cancel

let handle = std::thread::spawn(move || {
    butteraugli_with_stop(img1.as_ref(), img2.as_ref(),
        &ButteraugliParams::default(), &worker_stop)
});

// ... later, from elsewhere — e.g. a newer request landed, or a deadline hit:
stop.cancel();

match handle.join().unwrap() {
    Ok(result)                            => println!("score {:.4}", result.score),
    Err(ButteraugliError::Cancelled(why)) => eprintln!("cancelled: {why:?}"),
    Err(e)                                => eprintln!("error: {e}"),
}
```

`Stopper` uses Relaxed atomics; reach for `almost_enough::SyncStopper` (same
shape) if you need Release/Acquire ordering to publish other writes alongside the
cancel. Both satisfy `&dyn enough::Stop`. A pre-cancelled token
(`Stopper::cancelled()`) makes the very first per-scale check bail before any
per-pixel work runs.

## Speed and memory

For one reference and many candidates, use `ButteraugliReference` or the
`linear-planes` feature's `ScorerBuilder`: both reuse reference-side analysis.
Scratch-cache settings change allocation behavior, not scores or diffmap pixels.

| Choice | API | Speed and RAM characteristics |
|---|---|---|
| **Automatic (default)** | `ButteraugliParams::default()` | Budget 24 padded image planes, capped at **256 MiB per reference**. Smaller images get an image-sized reuse cache; large images stop growing retained scratch. |
| **Fast reuse** | `.with_scratch_cache_bytes(bytes)` | A larger budget permits more reuse between candidates and can reduce allocation/zero-fill work. Up to 48 buffers; memory is allocated as needed. Tune the bytes for your image sizes and number of simultaneous references. |
| **Low retained memory** | `.with_scratch_cache_bytes(0)` | Keep the reference precompute, retain no idle scratch. Comparisons allocate scratch again, so this trades reuse for lower retained RAM. Active working memory remains. |
| **Lower peak working memory** | `butteraugli_strip(..., rows)` or `ScorerBuilder::with_walk(Walk::Strip(...))` | Process strips plus halo rows instead of full-image working planes. Smaller strips reduce those planes but repeat halo work. See [strip modes and score limits](#repeated-comparisons-and-bounded-memory). |

```rust
use butteraugli::{ButteraugliParams, ButteraugliReference};

let automatic = ButteraugliParams::default();
let lowmem = ButteraugliParams::default().with_scratch_cache_bytes(0);
// Illustrative explicit budget, not a measured optimum for every image:
let fast = ButteraugliParams::default().with_scratch_cache_bytes(512 * 1024 * 1024);
let reference = ButteraugliReference::new(&ref_rgb, width, height, fast)?;
let result = reference.compare(&candidate_rgb)?;
```

With `linear-planes`, the same override is
`ScorerBuilder::new().with_scratch_cache_bytes(bytes).build(&reference_planes)`.
`scratch_cache_bytes()` returns `None` for automatic sizing or `Some(bytes)` for
an override. One-shot and strip calls ignore this cache setting. Whole-image
construction uses its smaller eight-buffer pool before configuring the reuse
cache; cloning preserves the policy with an empty cache. Explicit budgets have
no minimum and are never rounded up: `1` byte retains no scratch buffers because
no nonempty float buffer fits.

**Cache bytes are not peak RSS.** The limit counts idle float-buffer capacities,
not persistent reference data, active scratch, inputs, outputs, or allocator and
cache bookkeeping. Budget each concurrent reference separately. Use
`estimated_planar_peak_bytes(width, height, &params)` for planar admission
accounting, `memory_bytes()` / `precompute_bytes()` to inspect retained storage,
and `shrink_to_fit()` to release idle scratch between batches.

The automatic policy is a bounded starting point, not a claim of optimal speed;
see the [configuration record](https://github.com/imazen/butteraugli/blob/main/benchmarks/cache_tuning_2026-10-12.md).

## Numerical mode

`Numerics::Fast` is the default. For comparisons against libjxl v0.12,
select `ButteraugliParams::new().with_numerics(Numerics::LibjxlExact)`
(or `linear_planes::ScorerBuilder::with_numerics`). Exact uses the pinned
AVX2 oracle's arithmetic on every SIMD tier and always uses FIR, including
with `iir-blur`. It costs more CPU time; last bits can still differ from C++.
See [parity and performance](https://github.com/imazen/butteraugli/blob/main/benchmarks/libjxl-exact.md).

## Progress and cancellation

With the default-on `imgref` feature,
`ButteraugliReference::new_linear_planes_with_pulse`,
`compare_linear_planes_with_pulse`, and
`compare_region_linear_planes_with_pulse` accept `&dyn how_far::Pulse`.
Each active full/half scale reports exact counts of ingested channel rows;
these units describe input preparation rather than total kernel cost. Pass
`how_far::NoPulse` when no progress or cancellation is needed. Existing
stop-based entry points remain available in all feature configurations, and the
optional `zenpsy` adapter forwards each operation's pulse directly (with or
without `imgref`).

## Errors and result types

Every fallible entry point returns `Result<ButteraugliResult, ButteraugliError>`.

`ButteraugliError` is `#[non_exhaustive]` and implements both `Display` and
`std::error::Error`, so it slots into `?`, `anyhow`, `thiserror`, and friends. Its
variants cover dimension mismatch / too-small / overflow inputs, a
`NonFiniteResult` for NaN/Inf pixels, an `InvalidParameter` for out-of-range
params or strip misuse, and `Cancelled(enough::StopReason)` from the cancellation
tokens above. New variants may be added in future releases — match with a `_ =>
…` arm.

`ButteraugliResult` carries:

| Field / method | Type | Meaning |
|----------------|------|---------|
| `score` | `f64` | Max-norm distance (the historical score; `<1.0` good, `>2.0` bad). |
| `max_norm()` | `f64` | Same value as `score`, named for unambiguous call sites. |
| `pnorm_3` | `f64` | libjxl 3-norm aggregation (`butteraugli_main --pnorm`). Always populated. |
| `pnorm(p)` | `f64 -> Option<f64>` | libjxl p-norm of the diffmap. `p == 3.0` reuses `pnorm_3` for free; other `p` returns `None` unless `compute_diffmap` was enabled. |
| `diffmap_data()` | `Option<&[f32]>` | Tightly packed row-major per-pixel difference map (`width * height`); available in all feature configs. |
| `diffmap_dimensions()` | `Option<(usize, usize)>` | `(width, height)` of the difference map, if present; available in all feature configs. |
| `into_diffmap_vec()` | `Option<Vec<f32>>` | Owned tightly packed difference map buffer; available in all feature configs. |
| `diffmap` | `Option<ImgVec<f32>>` | Per-pixel difference map (`imgref` feature, default); `Some` only when `compute_diffmap` was set. |

The struct is also `#[non_exhaustive]`; construct it only via the comparison
functions, and read it by field/method.

## Features

- **`rayon`** *(default)*: multi-threaded blur and Malta passes.
- **`avx512`** *(default)*: AVX-512 runtime dispatch (used only when the CPU supports it).
- **`imgref`** *(default)*: optional `imgref` + `rgb` typed wrappers (`butteraugli`,
  `butteraugli_linear`, `butteraugli_strip`, `from_srgb`, `from_linear`,
  `compare_srgb*`, `*_imgref`, `new_linear_planes*`, `compare*_linear_planes_with*`,
  `ButteraugliResult::diffmap`, `linear_planes::Scores::diffmap`, and root
  `Img`/`ImgRef`/`ImgVec`/`RGB`/`RGB8` re-exports). Disable via
  `default-features = false` to drop `imgref` and `rgb` completely; the
  slice+stride `ButteraugliReference` API, `linear-planes`, `jxl-xyb`, and
  `zenpsy` all work without it.
- **`iir-blur`**: O(N) recursive Gaussian instead of FIR convolution; faster on
  non-AVX-512 hardware but not score-parity with libjxl — off by default.
- **`linear-planes`**: the [`linear_planes`](https://docs.rs/butteraugli/latest/butteraugli/linear_planes/)
  module — a documented, supported API for callers that already hold planar
  linear-light `f32` planes. Works with or without `imgref`. See
  [Planar linear-light input](#planar-linear-light-input).
- **`zenpsy`**: optional `zenpsy-api` 0.1 adapter (`zenpixels` 0.6 frames, re-exported as
  `zenpsy_api::zenpixels`) with owned reference preparation,
  pooled diagnostic lending, score-only defaults, and parent-cache regions.
  Works with or without `imgref`. Accepts BT.709 sRGB `RGB8` or linear BT.709
  `RGBF32` packed/planar input (minimum 8×8) and refuses ICC/wide-gamut/alpha/HDR
  frames; convert arbitrary frames with `zenpixels-convert` first — see
  [Color-managed `zenpixels` frames](#color-managed-zenpixels-frames-zenpsy).
  The opt-in map key is `butteraugli.diffmap`; `max_threads` is a worker
  ceiling (runs serially when the current pool is larger), bit-identical.
- **`jxl-xyb`**: **fast analytic bridge** from standard ISO/IEC 18181-1 XYB
  through `jxl_xyb::JxlXyb` and `ButteraugliReference::{new_jxl_xyb, compare_jxl_xyb}`
  (default opsin matrix and bias only, libjxl `opsin_params.h` constants, no CMS;
  works with or without `imgref`). **Not bit-identical** to
  `XYB -> linear RGB -> butteraugli` (within `2e-4` on score and `pnorm_3`, and
  `2e-3` on diffmap pixels per its test); refuses custom opsin matrices,
  quantized/scaled encoder XYB, and `Numerics::LibjxlExact`.

## Planar linear-light input

If you already hold three `f32` planes of linear-light RGB — an encoder scoring
a reconstruction, a GPU backend checking parity, a harness scoring many
distorted images against one reference — enable `linear-planes` and use
`butteraugli::linear_planes` rather than interleaving into `ImgRef<RGB<f32>>`.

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
    .with_intensity_target(80.0)          // nits that linear 1.0 maps to
    .with_resolution(Resolution::MultiScale) // libjxl butteraugli_main parity
    .with_walk(Walk::WholeImage)          // or Walk::Strip(StripMode::new(256))
    .with_diffmap(true)
    .build(&reference)?;

let distorted = LinearPlanes::with_stride(&dr, &dg, &db, width, height, stride)?;
let scores = scorer.score(&distorted)?;
println!("max-norm {} / 3-norm {}", scores.max_norm, scores.pnorm_3);

// Recycle the diffmap buffer across iterations instead of allocating per call:
let mut diffmap = Vec::new();
let scores = scorer.score_into(&distorted, &mut diffmap)?;
```

Scores are bit-identical to the equivalent default-API calls
(`ButteraugliReference::new_linear_planar` + `compare_linear_planar` for
`Walk::WholeImage`, `ButteraugliReference::compare_linear_strip_with_config` /
`butteraugli_linear_strip_with_config` for `Walk::Strip`) —
`tests/linear_planes_parity.rs` asserts exact `f64` equality, not a tolerance.

## Color-managed `zenpixels` frames (`zenpsy`)

`butteraugli` takes no runtime CMS or `zenpixels-convert` dependency. With the
`zenpsy` feature enabled, `ButteraugliMetric` accepts BT.709 sRGB `RGB8` and
linear BT.709 `RGBF32` frames and **refuses** ICC-tagged, wide-gamut, alpha, or
HDR inputs rather than silently misinterpreting them.

To score arbitrary `zenpixels` frames (such as Display P3, Adobe RGB,
ICC-tagged `RGBA16`, or CMYK), explicitly **refuse untagged or unknown colour
spaces** and convert to linear BT.709 `RGBF32` via
[`zenpixels-convert`](https://crates.io/crates/zenpixels-convert) with the
pure-Rust `cms-lcms` backend first (compilable example in
`butteraugli/examples/zenpixels_cms.rs`):

```toml
[dependencies]
butteraugli = { version = "0.10", default-features = false, features = ["rayon", "zenpsy"] }
zenpixels-convert = { version = "0.6", features = ["cms-lcms"] }
```

```rust
use std::sync::Arc;
use butteraugli::ButteraugliMetric;
use butteraugli::zenpsy_api::{EvalOpts, Evaluation, FrameView, Metric};
use zenpixels_convert::icc_profiles;
use zenpixels_convert::{
    AlphaMode, AlphaPolicy, Color, ColorServices, ColorSpace, ConvertExt, ConvertPolicy, Lcms,
    PixelBuf, PixelFormat, PixelView, Primaries, RenderingIntent, SampleLayout, Transfer, formats,
};

/// Refuse frames whose colour space is untagged or unknown instead of silently
/// guessing sRGB/BT.709.
fn require_known_color(color: &ColorSpace) -> Result<(), &'static str> {
    match color {
        ColorSpace::Untagged { .. } => Err("refusing untagged frame: declare a color space"),
        ColorSpace::Rgb { primaries, transfer, .. }
            if matches!(primaries, Primaries::Unknown) || matches!(transfer, Transfer::Unknown) =>
        {
            Err("refusing RGB frame with unknown primaries or transfer")
        }
        ColorSpace::RgbCustom { transfer, .. } | ColorSpace::Gray { transfer, .. }
            if matches!(transfer, Transfer::Unknown) =>
        {
            Err("refusing frame with unknown transfer function")
        }
        ColorSpace::Cmyk { icc: None, .. } => Err("refusing CMYK frame without an ICC profile"),
        _ => Ok(()),
    }
}

fn to_linear_bt709(
    view: &PixelView<'_>,
    cms_policy: &ConvertPolicy,
    matte_policy: &ConvertPolicy,
) -> Result<PixelBuf, Box<dyn std::error::Error>> {
    require_known_color(view.format().color())?;
    if view.format().color().alpha() != AlphaMode::None {
        // Step 1: CMS-convert colour channels to linear BT.709 keeping alpha.
        let linear_rgba = view.convert_to(&formats::RGBAF32_LINEAR, cms_policy)?;
        // Step 2: Composite alpha onto an explicit linear matte (Butteraugli is RGB-only).
        Ok(linear_rgba.convert_to(&formats::RGBF32_LINEAR, matte_policy)?)
    } else {
        Ok(view.convert_to(&formats::RGBF32_LINEAR, cms_policy)?)
    }
}

// Configure real CMS evaluation via pure-Rust `Lcms` (`with_icc_substitution(false)`
// ensures ICC profiles are never substituted or silently ignored).
let services = ColorServices::with_cms_binding(Lcms::binding());
let cms_policy = ConvertPolicy::working_linear()
    .with_color_services(&services)
    .with_icc_substitution(false);
let matte_policy =
    ConvertPolicy::working_linear().with_alpha(AlphaPolicy::CompositeOnto(Color::BLACK));

// Example: Display P3 ICC-tagged 16-bit RGBA frames.
let p3_icc = ColorSpace::from_icc(
    Arc::from(icc_profiles::DISPLAY_P3_V4),
    AlphaMode::Straight,
    RenderingIntent::RelativeColorimetric,
)?;
let fmt = PixelFormat::new(SampleLayout::RGBA16, p3_icc)?;
let ref_buf = PixelBuf::from_typed(ref_rgba16, width, height, fmt.clone())?;
let dist_buf = PixelBuf::from_typed(dist_rgba16, width, height, fmt)?;

let ref_linear = to_linear_bt709(&ref_buf.as_view(), &cms_policy, &matte_policy)?;
let dist_linear = to_linear_bt709(&dist_buf.as_view(), &cms_policy, &matte_policy)?;

let mut metric = ButteraugliMetric::new();
let out = metric.evaluate(
    &FrameView::Packed(ref_linear.as_view()),
    &FrameView::Packed(dist_linear.as_view()),
    EvalOpts::new(),
)?;
println!("butteraugli max: {:.4}", out.scores().next().unwrap().value);
```

## Performance

SIMD-accelerated via [`archmage`](https://crates.io/crates/archmage) with runtime
dispatch — the binary picks the widest ISA the CPU supports at run time, so the
same build is fast everywhere:

| Target | CPU support |
|--------|-------------|
| x86-64-v4 | AVX-512 (Skylake-X, Zen 4+) |
| x86-64-v3 | AVX2/FMA (Haswell+, Zen 1+) |
| x86-64-v2 | SSE4.2 (Nehalem+) |
| ARM64 | NEON (Apple Silicon, Cortex-A75+) |
| WASM SIMD128 | Browser / WASI runtimes with SIMD |

No C dependencies. The library itself is 100% safe Rust in every feature combination.

<!-- crates.io:skip-start -->

### Speed vs libjxl C++

A/B harness ([`butteraugli-bench`](https://github.com/imazen/butteraugli/tree/main/butteraugli-bench),
[zenbench](https://github.com/imazen/zenbench)) comparing this crate against
`libjxl::ButteraugliDiffmap` through an FFI shim. Both sides receive identical
pre-linearized planar f32 buffers — only the butteraugli pipeline is timed, I/O
and sRGB→linear are outside the measured region. AMD Ryzen 9 7950X (Zen 4),
synthetic gradient pair, commit `af27826`:

| Image | Rust (rayon, 32T) | Rust (1 thread) | libjxl C++ (1 thread) |
|-------|:-:|:-:|:-:|
| 512×512 | 17.8 ms | 23.4 ms | 46.3 ms |
| 1280×720 | 66.9 ms | 84.6 ms | 255.8 ms |
| 1920×1080 | 197.1 ms | 228.9 ms | 594.0 ms |
| 3840×2160 | 998.0 ms | 845.4 ms | 2629.2 ms |

Single-threaded, this crate runs ~2–3× faster than the C++ pipeline on this
hardware; rayon adds further headroom at HD and below. Full methodology, build
flags, and reproduction steps are in
[`benchmarks/README.md`](https://github.com/imazen/butteraugli/blob/main/benchmarks/README.md).
Numbers were produced **without** `-C target-cpu=native` (runtime dispatch is
what ships).

## Accuracy

Validated against libjxl's `butteraugli_main` on sRGB photographs (no ICC
profiles or gAMA/cHRM chunks) across multiple sizes and JPEG quality levels. The
`tests/reference_parity.rs` suite gates every commit against a corpus of >100
reference cases; representative samples:

| Image | Size | Quality | C++ libjxl | Rust | Relative diff |
|-------|------|---------|-----------|------|--------------|
| baby | 576×576 | Q75 | 3.0873 | 3.0873 | 0.0000% |
| bulb | 576×576 | Q75 | 2.3174 | 2.3174 | 0.0003% |
| city | 576×576 | Q75 | 3.8511 | 3.8511 | 0.0000% |
| guitar | 576×576 | Q75 | 6.5399 | 6.5399 | 0.0000% |
| photo A | 1024×1024 | Q25 | 11.3686 | 11.3686 | 0.0000% |
| photo A | 1024×1024 | Q50 | 4.9663 | 4.9663 | 0.0000% |
| photo A | 1024×1024 | Q90 | 1.8161 | 1.8161 | 0.0007% |
| photo B | 1024×1024 | Q75 | 2.9628 | 2.9628 | 0.0003% |
| photo C | 1024×1024 | Q50 | 3.1502 | 3.1502 | 0.0000% |
| photo D | 1022×818 | Q50 | 5.4199 | 5.4199 | 0.0000% |

**All test pairs: < 0.001% relative difference vs libjxl `butteraugli_main`.**
Residual differences are FMA rounding noise from hardware fused multiply-add
instructions.

<!-- crates.io:skip-end -->

> **ICC profiles:** `butteraugli` takes no runtime CMS dependency; raw byte and
> `imgref` entry points assume BT.709/sRGB (or linear BT.709). libjxl's
> `butteraugli_main` applies ICC profile and `gAMA`/`cHRM` transforms via its
> CMS before scoring. For ICC-tagged or wide-gamut inputs (Display P3, Adobe RGB,
> ProPhoto RGB, RGBA16, CMYK), convert to linear BT.709 `RGBF32` via
> `zenpixels-convert` (`cms-lcms`) first — see
> [Color-managed `zenpixels` frames](#color-managed-zenpixels-frames-zenpsy).
> Profiles are never silently ignored when using that path (and unknown or
> untagged colour spaces are refused up front).

## API comparison with C++ libjxl

| Feature | C++ butteraugli | This crate |
|---------|-----------------|------------|
| Input format | Linear RGB float | sRGB u8 or linear RGB f32 (plus `zenpixels` via `zenpsy`) |
| Color space | Linear RGB only | sRGB (auto-converted) or linear BT.709 |
| ICC profiles | CMS transforms to linear sRGB | Convert via `zenpixels-convert` (CMS) first — profiles are never silently ignored on that path (core crate has no CMS dep) |
| Channel layout | Planar | Slice+stride planar/interleaved always; optional `imgref` (`default` feature) and `zenpsy` |
| Stride support | Manual | Built-in via `ButteraugliReference::*_planar` / `LinearPlanes::with_stride` (always) and `ImgRef::new_stride()` (`imgref` feature) |

### XYB note

Butteraugli's internal "XYB" is **not** the same color space as JPEG XL / jpegli
XYB. Key differences:

- **Matrix coefficients**: different opsin absorbance weights (e.g. row 2 is
  `[0.02, 0.02, 0.205]` vs jpegli's `[0.243, 0.205, 0.552]`).
- **Nonlinearity**: log-based Gamma function (FastLog2f), not cube root.
- **Dynamic adaptation**: blurs the input, computes per-pixel sensitivity ratios,
  and modulates the opsin-transformed signal — jpegli XYB has no equivalent step.
- **Biases**: large additive biases (`~1.76, ~1.76, ~12.23`) vs jpegli's small
  bias (`~0.0038`).

Provide RGB input unless using the opt-in `jxl-xyb` feature. `jxl-xyb` is a
**fast analytic bridge** from standard ISO/IEC 18181-1 XYB (default opsin matrix
and bias only, libjxl `opsin_params.h` constants, no CMS): it reconstructs raw
Butteraugli absorbances algebraically, then applies dynamic adaptation. It is
**not bit-identical** to `XYB -> linear RGB -> butteraugli` (within `2e-4` on
score and `pnorm_3`, and `2e-3` on diffmap pixels per its test), and it refuses
custom opsin matrices, quantized/scaled encoder XYB (undo encoder scaling
first), and `Numerics::LibjxlExact`.


## References

- [JPEG XL reference implementation (libjxl)](https://github.com/libjxl/libjxl) — canonical source for butteraugli
- [Original google/butteraugli repository](https://github.com/google/butteraugli) (archived)

This crate ports from libjxl's `lib/extras/butteraugli.cc`, where butteraugli
development continued after the original
[google/butteraugli](https://github.com/google/butteraugli) repository was
archived. Scores are validated against libjxl's `butteraugli_main`, not the
archived standalone version. With deep thanks to Jyrki Alakuijala and the JPEG XL
/ libjxl authors at Google, and to Cloudinary, whose CID22 work popularized the
3-norm aggregation.

## Development

```bash
cargo fmt --all -- --check
cargo clippy --lib --tests -- -D warnings
cargo test --lib
cargo test --test conformance
```

See [`CHANGELOG.md`](https://github.com/imazen/butteraugli/blob/main/CHANGELOG.md)
for release history and [`benchmarks/README.md`](https://github.com/imazen/butteraugli/blob/main/benchmarks/README.md)
for benchmark methodology.

## AI-generated code notice

Developed with Claude (Anthropic) and validated against C++ libjxl
`butteraugli_main` to within FMA rounding noise on real photographs.

## License & Support
**Imazen-Supported:** Tier 1 — Core Production · **API (Semver):** Settled

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Need our dual-licensed `zen*` codecs or imaging servers in closed-source or SaaS projects? One [All Products Pack](https://www.imazen.io/pricing) commercial-permissive license covers all of them (starting at $1 for qualifying startups/OSS).

[BSD-3-Clause](https://github.com/imazen/butteraugli/blob/main/LICENSE) — the same
license as the upstream [libjxl](https://github.com/libjxl/libjxl) butteraugli
implementation this port is derived from. Copyright the JPEG XL Project Authors;
see [`LICENSE`](https://github.com/imazen/butteraugli/blob/main/LICENSE) for the
full text.

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · **butteraugli** · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[ultrahdr]: https://github.com/imazen/ultrahdr
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
