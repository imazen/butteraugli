# Changelog

[![commits since latest release](https://img.shields.io/github/commits-since/imazen/butteraugli/latest?style=flat-square)](https://github.com/imazen/butteraugli/releases)

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### QUEUED BREAKING CHANGES

None.

## [0.10.1] - Unreleased

### Added
- Upgrade optional `zenpsy-api` dependency and `zenpsy-testkit` dev-dependency to `0.1.3`.
- Implement `Metric::preferred_input_format() -> InputFormatPreference::LinearRgbF32Planar` on `ButteraugliMetric`.
- Implement `WarmReference::evaluate_shared(&self)` on `PreparedButteraugli` and `ButteraugliRegion` for concurrent read-only evaluation against a shared prepared reference.
- Support native Display P3 and BT.2020 SDR inputs (`RGB8`, `RGB16`, `RGBF32` sRGB and linear) in the `zenpsy` adapter (`#41`).
- Support `MapRequest::NamedSet` and `skip_scores` map-only evaluation in the `zenpsy` adapter (`#39`).

### Changed
- Avoid initializing Rayon's global thread pool when `EvalOpts::with_max_threads(Some(n))` runs serially (`n == 1`, or outside a Rayon pool whose default size exceeds `n`), and report zero `context_init` bytes for serial thread caps. Apps that configure a smaller global Rayon pool via `build_global()` without setting `RAYON_NUM_THREADS` can retain parallelism under `max_threads` by calling inside `pool.install(..)` or setting `RAYON_NUM_THREADS`.
- Tighten `unpack_bytes` resource planning for non-BT.709 and RGB16/sRGB inputs (`#42`) and update `butteraugli-bench` to `linear-srgb 0.7.1` (`#40`).

### Fixed
- Reject finite wide-gamut linear samples that overflow `f32` during primaries conversion to BT.709 as `ErrorKind::InvalidInput` (`#42`).

## [0.10.0] - 2026-12-14

### Breaking changes

See [`docs/MIGRATION_0.10.md`](docs/MIGRATION_0.10.md) for consumer migration details. Everything prepared for the unpublished `0.9.4` line ships in `0.10.0`.

- **`unsafe-performance` and `forbid-unsafe` features removed.** The crate now builds unconditionally under `#![forbid(unsafe_code)]` with bit-identical scores and diffmaps; the safe Malta and FIR implementations matched or beat the previous opt-in unsafe path in 7 of 8 workloads (`benchmarks/safe_parity_2026-12-11.md`). **Fix:** remove both feature names from `Cargo.toml`.
- **`internals` feature removed.** Seven internal modules (`blur`, `consts`, `image`, `malta`, `mask`, `opsin`, `psycho`) and three unused `consts::XYB_*` constants are no longer public. **Fix:** use the supported `linear-planes` feature or the default-surface `ButteraugliReference` planar methods.
- **`ButteraugliReference::compare*` honors `compute_diffmap = false`.** Warm-reference comparisons now return `diffmap: None` and skip the full-resolution diffmap allocation when `compute_diffmap` is false (the default), matching the one-shot functions and `linear-planes` `Scorer` with bit-identical `score` and `pnorm_3`. **Fix:** opt in via `.with_compute_diffmap(true)` if you read `result.diffmap`; buffer and lending variants still produce maps.
- **`imgref` and `rgb` are now optional behind a default-on `imgref` feature.** Callers using default features are unaffected. Under `default-features = false`, `ImgRef`/`ImgVec`/`Img`/`RGB`/`RGB8` APIs and re-exports require `"imgref"`; the unconditional slice+stride `ButteraugliReference` API, `linear-planes`, `jxl-xyb`, `zenpsy`, and the new `diffmap_data()` / `diffmap_dimensions()` / `into_diffmap_vec()` / `pnorm(p)` accessors all work without `imgref`.

### Added

- **Optional `zenpsy` feature (`zenpsy-api 0.1.1` / `zenpixels 0.6.0` adapter):** `ButteraugliMetric`, `PreparedButteraugli`, and `ButteraugliRegion` implementing `Metric`, `PrepareReference`, `WarmReference`, and `PrepareRegion`.
  - Zero-copy single-slab linear planar borrowing with bit-identical banded planar fallback; explicit refusal of ICC/wide-gamut/alpha/HDR frames (with a compilable `examples/zenpixels_cms.rs` CMS example using dev-only `zenpixels-convert`).
  - Score-only default (`butteraugli_max`, `butteraugli_pnorm3`) and opt-in borrowed or owned diffmap (`butteraugli.diffmap` / `ButteraugliMetric::MAP_KEY`), advisory `EvalOpts::with_max_threads`, and `how-far` pulse progress and cancellation.
  - Closed-form per-phase resource planning (`plan_resources`, `plan_prepare`, `plan_eval`, `plan_region` unified with `estimated_reference_bytes` and `estimated_planar_peak_bytes` in `butteraugli/src/plan.rs`).
  - `zenpsy-api 0.1.1` metadata declarations: `ScoreScale::PerceptualDistance`, `SpatialPooling::Max` / `SpatialPooling::Lp(3)`, `MapNormalization::Density`, `score_specs()`, `map_specs()`, and `min_size()`, verified by `zenpsy_testkit::check_map_semantics`.
- **Optional `linear-planes` feature (`butteraugli::linear_planes`):** supported typed strided planar linear-light `f32` API (`LinearPlanes`, `LinearColorSpace`, `ScorerBuilder`, `Scorer`, `Resolution`, `Walk`, `StripMode`, `Scores`) bit-identical to the default API.
- **Optional `jxl-xyb` feature:** fast analytic bridge from standard ISO/IEC 18181-1 XYB (default opsin matrix and bias, no CMS; within `2e-4` score/pnorm and `2e-3` diffmap; refuses custom opsin matrices and `Numerics::LibjxlExact`).
- **Opt-in `Numerics::LibjxlExact` (`ButteraugliParams::with_numerics`):** matches libjxl v0.12 FIR operation order (`Numerics::Fast` remains the default).
- **Optional default-on `imgref` feature & unconditional diffmap accessors:** `diffmap_data()`, `diffmap_dimensions()`, and `into_diffmap_vec()` on `ButteraugliResult` and `linear_planes::Scores`; `ButteraugliResult::pnorm(p)` no longer requires `imgref`.
- **Parent-cache region evaluation & pooled map lending:** `ButteraugliReference` region slicing with caller-owned `ButteraugliScratch`, pooled strided planar map lending, and streaming score-only reductions.
- **Cooperative cancellation & `how-far` progress reporting:** `*_with_stop` (`&dyn enough::Stop`, re-exported `butteraugli::enough`, `ButteraugliError::Cancelled`) across one-shot, warm-reference, planar, and strip paths, polled between stages and every 64 rows (804 ms → 23 ms worst inter-poll gap at 2048×2048); pulse-aware planar, lending, and region APIs report exact active-scale row progress via `how-far`.
- **Memory introspection & scratch-cache budgeting:** `ButteraugliReference::{estimated_reference_bytes, estimated_planar_peak_bytes, precompute_bytes, memory_bytes, shrink_to_fit, drop_strip_source}` and `ButteraugliParams::with_scratch_cache_bytes` (automatic default: 24 padded planes, capped at 256 MiB per reference; `0` disables caching).
- **Sub-8px reflect-padding:** one-shot comparisons reflect-pad images with an axis shorter than 8 pixels instead of rejecting them, computing `score` and `pnorm_3` over the original extent.

### Changed

- **100% safe Rust & faster FIR/Malta kernels:** unconditional `#![forbid(unsafe_code)]`, fixed-width Malta row windows, interleaved multi-accumulator FIR SIMD convolutions, cache-set-aware 64-byte aligned strides, deferred `PsychoImage` plane allocations, and local Malta padding reuse — bit-identical scores and diffmaps.
- **Dependencies & MSRV:** upgraded `archmage` and `magetypes` to `0.9.33`, `enough` to `0.4.5`, and `colored` to `3.1.1` (CLI); pinned full `x.y.z` minimums across the workspace; MSRV `1.89`.
- **Packaging:** excluded `tests/` and `examples/` from published `.crate` packages (`butteraugli` ships 25 files, 174.7 KiB compressed) and moved auto-generated C++ reference tables out of the library into `tests/common/`.
- **Documentation & API snapshots:** overhauled `README.md` (Quick Start with `ImgRef`, `ButteraugliReference`, `zenpixels`, and CLI; Viridian spec plate; green live badges), split badge-free `README.crates.md`, added `docs/{SCORING,ENCODERS,ACCURACY,PERFORMANCE,MIGRATION_0.10}.md`, and added versioned `docs/public-api/` snapshots.
- **CI & release workflows:** added non-default feature matrices, WASM, 32-bit/ARM cross targets, and MSRV `1.89` checks; set `doc = false` on the `butteraugli-cli` binary to prevent parallel `cargo doc` races; removed retired `macos-15-intel` release target.

### Removed

- Dead crate-private `src/xyb.rs` module and its three unused `XYB_*` constants, plus the unpublished Margarine research harness (moved to `zenmetrics`) and a no-op `test_cpp_butteraugli_comparison` stub.

### Fixed

- **Warm-reference +18% peak-heap regression at 16–40 MP:** `ButteraugliReference::new` / `from_srgb` now retain compact sRGB `Vec<u8>` instead of 4× linear `Vec<f32>`, `from_linear` avoids duplicate source allocation, scratch pool growth is bounded, and pooled scratch buffers stay reusable after cancellation or lock poisoning.
- **Restored stride-aware `iir-blur` passes** lost in `0.9.3`, and documented that `iir-blur` + strip mode is not interior-exact (infinite impulse response; `2.7e-7`–`1.2e-5` relative max-norm divergence).
- **Edge-case & API correctness:** aligned half-resolution sampling phase for odd strip halos, matched sub-8px score/`pnorm_3` extent to the cropped diffmap, rejected overflowing scores/p-norms, returned stride errors for undersized planar strides, reported both dimensions on mismatch, fixed `avx512` feature propagation in published metadata, and included `LICENSE` in `butteraugli-cli`.

## [0.9.3] - 2026-05-28

### Added
- `butteraugli_strip` and `butteraugli_linear_strip` — strip-wise butteraugli with bounded peak memory for very large images. Processes the image in horizontal strips (default halo of 64 rows for the chained FIR Gaussian + Malta + mask blur stack) and aggregates the max-norm + libjxl 3-norm reductions across strips. Scores match the full-image path to within `~1e-2` on identical and `~1e-3` on different inputs at 1024² (FIR finite-support guarantees bit-identical interior diffmaps; aggregation differences arise only from f64 sum associativity). At 40 MP (7680×5120 heaptrack), peak heap drops from 7.43 GB to 1.94 GB (3.8× reduction) at equivalent wall time.
- `ButteraugliReference::compare_strip` (sRGB u8 dist), `compare_linear_strip` (f32 linear dist), `compare_strip_srgb` (ImgRef<RGB8>), `compare_strip_linear_imgref` (ImgRef<RGB<f32>>) — cached-ref strip APIs. Strip-walks the dist side; the ref-side blurs are recomputed per strip so dist and ref share FIR boundary handling. Requires the reference to have been built via `new` or `new_linear` (the planar constructor doesn't retain interleaved source).
- `ButteraugliStripConfig` with `halo_rows` knob for callers that want to trade per-strip overhead for tighter parity.
- `HALO_ROWS_DEFAULT` (64) and `MIN_STRIP_HEIGHT` (8) public constants.
- Hidden `ButteraugliReference::source_linear_rgb` accessor returning the retained interleaved linear-RGB source as `Option<&[f32]>`; used by the strip walker. Marked `#[doc(hidden)]` because external callers should not depend on the representation.

### Changed
- `ButteraugliReference::new` and `new_linear` now retain a clone of the interleaved linear-RGB source so `compare_strip` can slice strip-shaped windows from it. Memory cost: `width * height * 3 * 4 B` per reference (~480 MB at 40 MP). The planar constructor (`new_linear_planar`) is unchanged and does NOT retain the source — `compare_strip` on a planar-constructed reference returns `InvalidParameter`.

### Removed
- W44-PHASE3-B7d strip-tile kernel-level work (`blur_strip.rs`, `malta_strip.rs`, `psycho_strip.rs`, and the `ImageF::strip_view` primitive). The Day 6 honest-stop A/B confirmed the bottom-up kernel approach was slower at every size; the top-down strip walker above is the shipping replacement.

## [0.9.2] - 2026-05-01

### Added
- `ButteraugliResult.pnorm_3` — libjxl 3-norm aggregation, matching
  `lib/extras/metrics.cc:ComputeDistanceP` at p=3 (the value reported by
  `butteraugli_main --pnorm` and used in the Cloudinary CID22 paper). The
  average of three p-norms at exponents 3, 6, 12. Precomputed in the same
  fused pass as the max-norm score; always populated regardless of
  `compute_diffmap`, with no extra allocation (the transient internal
  diffmap is freed before return when the user didn't request it). Cost:
  +2.1M callgrind instructions on 512×512 (~0.3% of total); scales linearly,
  so negligible at 4K/8K. Avoids materializing a 33 MB / 132 MB diffmap
  back to the caller just to derive a 3-norm. Closes #6.
- `ButteraugliResult::pnorm(p) -> Option<f64>` — short-circuits to
  `pnorm_3` for `p ≈ 3.0`; for other `p` values requires
  `compute_diffmap = true` (returns `None` otherwise).
- `ButteraugliResult::max_norm()` — explicit alias for the `score` field
  so call sites can be unambiguous when `pnorm_3` is in play.
- `butteraugli --pnorm` CLI flag — adds `3-norm: X.XXXXXX` line to text
  and quality output. JSON output always includes the `pnorm_3` field
  regardless of the flag.
- `iir-blur` cargo feature — Charalampidis 2016 recursive Gaussian as an O(N)
  per-pixel alternative to the FIR separable convolution (8e32de6, 4284aa5).
  Off by default. Real-photo parity vs FIR: 0.1–5% relative score deviation
  (mean ~2%, GB82 corpus Q75 576×576). Tiny synthetic images deviate widely
  because the IIR uses zero-padding while FIR uses clamp-to-edge — unsuitable
  for parity-sensitive workflows. Speed: matches FIR on Zen 4 with AVX-512;
  ~22% faster on hardware without v4 (most ARM, older x86). The CLI accepts
  the same `iir-blur` feature for consistent dispatch.

## [0.6.2] - 2026-02-15

### Fixed
- Eliminated all clippy warnings (removed unused macros, fixed manual slice copy, suppressed intentional unsafe-performance lints)

## [0.6.1] - 2026-02-15

### Changed
- Updated README with verified parity numbers (< 0.0003% vs libjxl on 21 real photographs)
- Fixed `cargo install` instructions (separate `butteraugli-cli` crate)

## [0.5.1] - 2026-02-14

### Changed
- Updated `archmage` and `magetypes` dependencies from 0.4 to 0.7

## [0.5.0] - 2026-02-14

### Changed
- **Breaking:** Removed `clear_buffer_pool()` from public API. Buffer pools are now
  instance-owned by `ButteraugliReference` and freed automatically on drop. Standalone
  API functions (`butteraugli()`, `butteraugli_linear()`) create a local pool per call.
- Planar linear RGB API (`ButteraugliReference::new_linear_planar`,
  `compare_linear_planar`) avoids interleave/de-interleave overhead when the caller
  already has planar channel data.
- `single_resolution` mode on `ButteraugliParams` skips the half-resolution pass
  for ~25% faster approximate results.

### Performance
- Eliminated ~400 MB temporary allocation in `xyb_low_freq_to_vals`
- Added ImageF buffer pool (reuses allocations within a comparison, avoids
  mmap/munmap churn)
- Fixed vertical-pass cache thrashing in `blur_mirrored_5x5`
- AVX-512 and AVX2 SIMD via `archmage`/`magetypes` for blur convolution
- ARM64 (NEON) autovectorization via `multiversed` presets

### Added
- `ButteraugliReference::new_linear_planar` and `compare_linear_planar` for
  stride-aware planar f32 input
- `ButteraugliParams::with_single_resolution` to skip the half-res pass
- 32-bit (i686) and WASM (wasm32-unknown-unknown, wasm32-wasip1) CI targets

## [0.4.0] - 2025-12-27

### Changed
- **Breaking:** Redesigned public API around `imgref::ImgRef` and `rgb::RGB8`/`RGB<f32>`
  types for ergonomic stride-aware image handling.
- New primary entry points: `butteraugli()` and `butteraugli_linear()`.
- Old `compute_butteraugli`/`compute_butteraugli_linear` deprecated.
- Added `ButteraugliReference` for precomputed reference data (~40-50% speedup
  when comparing multiple distorted images against the same reference).

## [0.3.2] - 2025-12-26

### Changed
- Removed `unsafe-perf` feature; all SIMD code is 100% safe Rust via the `wide` crate.
- Reference precomputation (`ButteraugliReference`) with multiversion SIMD dispatch.
- Aligned SIMD backing store (`simd_aligned`) for cache-friendly access.
- Mirrored boundary handling for kernel-size-5 blur (fixes accuracy).

## [0.3.0] - 2025-12-26

### Performance
- ~2.5x speedup matching C butteraugli performance.
- Safe SIMD via `wide` crate (always-on, no feature flag needed).
- Malta filter optimization.

## [0.2.1] - 2025-12-25

### Added
- Pixel layout diagram in README for clearer input format documentation

## [0.2.0] - 2025-12-25

### Added
- `compute_butteraugli_linear` function for linear RGB f32 input (HDR/16-bit workflows)
- `srgb_to_linear` helper function for manual color space conversion
- Comprehensive documentation of XYB color space differences vs jpegli
- Input requirements documentation (minimum size, channel layout)

### Changed
- Improved API idiomaticity
- Better documentation of C++ API differences

## [0.1.0] - 2025-12-24

### Added
- Initial release
- Pure Rust implementation of butteraugli perceptual quality metric
- `compute_butteraugli` function for sRGB u8 input
- Multi-resolution analysis (SubSample2x)
- Malta convolution filter
- MaskY, MaskDcY, MaskPsychoImage, CombineChannelsToDiffmap
- SIMD optimizations via `wide` crate
- 195 synthetic test cases validated against C++ libjxl
- `ButteraugliParams` for customization (hf_asymmetry, xmul, intensity_target)
- `score_to_quality` and `butteraugli_fuzzy_class` helper functions
- Optional diffmap output for per-pixel analysis

### Technical Details
- Accurate port of FastLog2f rational polynomial from C++
- Correct Y-channel MaximumClamp order in frequency separation
- Matched C++ blur and multiresolution behavior
