# Performance and Memory

Runtime SIMD dispatch, measured throughput against C++ libjxl, scratch-cache
retention and RAM budgeting, threading behaviour, and local verification
commands.

## Runtime SIMD dispatch

SIMD-accelerated via [`archmage`](https://crates.io/crates/archmage) with
runtime dispatch — the binary selects the widest ISA the CPU supports at run
time, so the same build is fast everywhere:

| Target | CPU support |
|--------|-------------|
| x86-64-v4 | AVX-512 (Skylake-X, Zen 4+) |
| x86-64-v3 | AVX2/FMA (Haswell+, Zen 1+) |
| x86-64-v2 | SSE4.2 (Nehalem+) |
| ARM64 | NEON (Apple Silicon, Cortex-A75+) |
| WASM SIMD128 | Browser / WASI runtimes with SIMD |

No C dependencies. The library itself is 100% safe Rust (`#![forbid(unsafe_code)]`)
in every feature combination.

## Speed vs libjxl C++

A/B harness ([`butteraugli-bench`](../butteraugli-bench),
[zenbench](https://github.com/imazen/zenbench)) comparing this crate against
`libjxl::ButteraugliDiffmap` through an FFI shim. Both sides receive identical
pre-linearized planar `f32` buffers — only the butteraugli pipeline is timed;
I/O and sRGB→linear are outside the measured region. AMD Ryzen 9 7950X (Zen 4),
synthetic gradient pair, commit `af27826`:

| Image | Rust (rayon, 32T) | Rust (1 thread) | libjxl C++ (1 thread) |
|-------|:-:|:-:|:-:|
| 512×512 | 17.8 ms | 23.4 ms | 46.3 ms |
| 1280×720 | 66.9 ms | 84.6 ms | 255.8 ms |
| 1920×1080 | 197.1 ms | 228.9 ms | 594.0 ms |
| 3840×2160 | 998.0 ms | 845.4 ms | 2629.2 ms |

Single-threaded, this crate runs ~2–3× faster than the C++ pipeline on this
hardware; `rayon` adds further headroom at HD and below. Numbers were produced
**without** `-C target-cpu=native` (runtime dispatch is what ships). Full
methodology, build flags, and reproduction steps are in
[`benchmarks/README.md`](../benchmarks/README.md).

## Scratch cache and memory budgeting

For one reference and many candidates, use `ButteraugliReference` or the
`linear-planes` feature's `ScorerBuilder`: both reuse reference-side analysis.
Scratch-cache settings change allocation behaviour, never scores or diffmap
pixels.

| Choice | API | Speed and RAM characteristics |
|--------|-----|-------------------------------|
| **Automatic (default)** | `ButteraugliParams::default()` | Budget 24 padded image planes, capped at **256 MiB per reference**. Smaller images get an image-sized reuse cache; large images stop growing retained scratch. |
| **Fast reuse** | `.with_scratch_cache_bytes(bytes)` | A larger budget permits more reuse between candidates and can reduce allocation/zero-fill work (up to 48 buffers; allocated as needed). Tune for your image sizes and concurrent references. |
| **Low retained memory** | `.with_scratch_cache_bytes(0)` | Keep the reference precompute, retain no idle scratch. Comparisons re-allocate scratch, trading reuse for lower retained RAM. Active working memory remains. |
| **Lower peak working memory** | `butteraugli_strip(..., rows)` or `ScorerBuilder::with_walk(Walk::Strip(...))` | Process strips plus halo rows instead of full-image working planes. Smaller strips reduce active planes at the cost of repeated halo work. See [Strip mode](ENCODERS.md#strip-mode-for-very-large-images). |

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
an explicit override. One-shot and strip calls ignore this cache setting.
Whole-image construction uses its smaller 8-buffer pool before configuring the
reuse cache; cloning preserves the policy with an empty cache. Explicit budgets
have no minimum and are never rounded up: `1` byte retains no scratch buffers
because no nonempty float buffer fits.

**Cache bytes are not peak RSS.** The limit counts idle float-buffer capacities,
not persistent reference data, active scratch, inputs, outputs, or allocator
bookkeeping. Budget each concurrent reference separately. Use:

- `ButteraugliReference::estimated_reference_bytes(w, h, &params)` for a-priori
  reference precompute size (`12` aligned planes per active scale).
- `ButteraugliReference::estimated_planar_peak_bytes(w, h, &params)` for planar
  admission accounting (computed from the same closed-form per-phase model as
  the optional `zenpsy` resource planner: `plan_prepare` / `plan_score`).
- `reference.precompute_bytes()` and `reference.memory_bytes()` to inspect
  retained storage on a live reference.
- `reference.shrink_to_fit()` to release idle scratch between batches and
  `reference.drop_strip_source()` when no strip comparisons will follow.

Closed-form host-heap footprint for default multi-resolution `Numerics::Fast`
with zero-copy linear planar `f32` inputs (automatic scratch cache, ≤256 MiB;
packed `RGB8`/`RGBF32` inputs add `12 B/px` live unpack scratch, and
`single_resolution(true)` drops the ~25% half-scale level):

| Image | Retained ref | Prepare peak (1T / par est–bnd) | Warm eval scratch (1T / par est–bnd) | Planar admission peak |
|---|:-:|:-:|:-:|:-:|
| 512×512 | 15.6 MiB | 17.4 / 16.6–17.4 MiB | 21.5 / 27.6–29.6 MiB | 54.1 MiB |
| 1920×1080 | 118.7 MiB | 128.5 / 134.5–136.5 MiB | 158.4 / 208.6–219.8 MiB | 414.3 MiB |
| 3840×2160 | 476.2 MiB | 515.9 / 539.7–555.6 MiB | 635.2 / 834.6–875.9 MiB | 1352.1 MiB |
| 4096×4096 | 964.5 MiB | 1076.9 / 1093.0–1157.3 MiB | 1300.9 / 1494.0–1818.2 MiB | 2782.7 MiB |

See [`benchmarks/cache_tuning_2026-10-12.md`](../benchmarks/cache_tuning_2026-10-12.md)
for the cache-tuning record and
[`benchmarks/strip_vs_full_mem_2026-06-23.tsv`](../benchmarks/strip_vs_full_mem_2026-06-23.tsv)
for full-vs-strip peak RSS measurements.

## Threading

- The default `rayon` feature parallelizes blur and Malta passes on rayon's
  global pool (control thread count via `RAYON_NUM_THREADS` or a custom
  `rayon::ThreadPool::install`).
- Disable `rayon` (`default-features = false`, optionally adding `imgref` and
  `avx512`) for deterministic single-threaded execution with zero rayon
  dependency.
- In the `zenpsy` adapter, `EvalOpts::max_threads` caps worker count (running
  serially when the current pool exceeds the ceiling). Scores are bit-identical
  across thread counts.

## Development and verification

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p butteraugli --lib
cargo test -p butteraugli --test conformance
cargo test -p butteraugli --no-default-features
```

See [`CHANGELOG.md`](../CHANGELOG.md) for release history and
[`benchmarks/README.md`](../benchmarks/README.md) for benchmark methodology.
