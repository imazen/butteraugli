# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.10.0] - unreleased


### Breaking changes

Migration guide with the consumer inventory and exact diffs:
`docs/MIGRATION_0.10.md`. Everything prepared for the never-published 0.9.4
line ships here too — 0.9.4 was skipped straight to 0.10.0 because of these
breaks.

- **`unsafe-performance` and `forbid-unsafe` cargo features removed.** The
  crate now builds unconditionally under `#![forbid(unsafe_code)]` and
  preserves scores and diffmap pixels. The safe implementation matched or
  beat the previous opt-in implementation in seven of eight workloads in
  the [safe-performance audit](benchmarks/safe_parity_2026-12-11.md).
  **Fix:** delete both names from your feature lists.
- **`internals` cargo feature removed.** Seven implementation-detail modules
  (`blur`, `consts`, `image`, `malta`, `mask`, `opsin`, `psycho` — ~125 public
  items) are no longer reachable. The 2026-08-28 audit of every repo that
  path-patches this crate found zero external consumers (the same-named
  feature some of them enable belongs to `butteraugli-gpu`, a different
  crate). Planar linear-light scoring is served by the supported
  `linear-planes` feature; `butteraugli-bench` moved onto a `#[doc(hidden)]`
  crate-private `__bench` surface. **Fix:** use `linear-planes`, or the
  default-surface `ButteraugliReference` planar methods.
- **`ButteraugliReference::compare*` now honours `compute_diffmap = false`.**
  The warm-reference compare methods previously built and returned the
  full-resolution diffmap regardless of the flag; they now return
  `diffmap: None` and skip that allocation entirely when it is false (the
  default), matching the one-shot free functions and the `linear-planes`
  `Scorer`. Scores and `pnorm_3` are bit-identical to the diffmap-producing
  calls (`tests/diffmap_contract.rs` pins this across method families, both
  numerics modes, even/odd geometry and padded strides). **Fix:** callers that
  read `result.diffmap` must opt in with `.with_compute_diffmap(true)` — the
  encoder consumers already do (`docs/MIGRATION_0.10.md` §2). The
  map-producing buffer/lending variants (`compare_linear_planar_into`,
  `compare_linear_planes_with*`, region lending) still produce maps.
  `compare_jxl_xyb` also observes the flag when returning results and uses
  an internal working map in either mode.
- **`imgref` and `rgb` are now optional, gated behind a default-on `imgref`
  feature.** Crate internals moved to crate-owned strided views so non-gated
  code has zero dependency on `imgref` or `rgb`. Every public item naming
  `ImgRef`/`ImgVec`/`Img`/`RGB`/`RGB8` (`butteraugli`, `butteraugli_linear`,
  `butteraugli_strip`, `butteraugli_linear_strip` + `*_with_stop`/`*_with_config`,
  `ButteraugliReference::{from_srgb, from_linear, compare_srgb*,
  compare_linear_imgref*, compare_strip_srgb*, compare_strip_linear_imgref*,
  new_linear_planes*, compare_linear_planes_with*,
  compare_region_linear_planes_with*}`, `ButteraugliResult::diffmap`,
  `linear_planes::Scores::diffmap`, and root `Img`/`ImgRef`/`ImgVec`/`RGB`/`RGB8`
  re-exports) is now behind `#[cfg(feature = "imgref")]`. Callers using default
  features are unaffected. **Fix (for `default-features = false` callers only):**
  add `"imgref"` to your feature list if you use the `ImgRef`/`RGB` APIs, or
  switch to the unconditional slice+stride `ButteraugliReference` API
  (`new`, `compare`, `new_linear`, `compare_linear`, `new_linear_planar`,
  `compare_linear_planar*`, `compare_*strip*`), `linear-planes`, `jxl-xyb`, or
  `zenpsy`, and read diffmaps via the new unconditional `diffmap_data()`,
  `diffmap_dimensions()`, or `into_diffmap_vec()` accessors.
- **`consts::XYB_OPSIN_ABSORBANCE_MATRIX`, `consts::XYB_OPSIN_ABSORBANCE_BIAS`
  and `consts::XYB_NEG_OPSIN_ABSORBANCE_BIAS_CBRT` removed** — moot now that
  `internals` itself is gone; listed because 0.9.3 exposed them through it.

`cargo semver-checks` 0.52.0 against published 0.9.3 (run with `--release-type
minor`, because a declared major bump makes the tool skip lint evaluation by
design):

- `--default-features` (208 checks: 207 pass, 1 fail): only `feature_missing`
  on `unsafe-performance` and `internals` (`forbid-unsafe` never existed in a
  published release). **Zero breaks in the default public surface.**
- `--only-explicit-features` (`default-features = false`, 208 checks: 204 pass,
  4 fail): `feature_missing` (`unsafe-performance`, `internals`),
  `function_missing` on the 6 `ImgRef` free functions published in 0.9.3
  (`butteraugli`, `butteraugli_linear`, `butteraugli_strip*`,
  `butteraugli_linear_strip*`), `inherent_method_missing` on the 6 `ImgRef`
  `ButteraugliReference` methods (`from_srgb`, `from_linear`, `compare_srgb`,
  `compare_linear_imgref`, `compare_strip_srgb`, `compare_strip_linear_imgref`),
  and `struct_pub_field_missing` on `ButteraugliResult::diffmap` (plus the
  `Img`/`ImgRef`/`ImgVec`/`RGB`/`RGB8` root re-exports, all now under the
  default-on `imgref` feature).
- `--all-features` (208 checks: 203 pass, 5 fail): `feature_missing`
  (`unsafe-performance`, `internals`), `module_missing` on the 7 removed
  `internals` modules, `function_missing` on 27 functions,
  `pub_module_level_const_missing` on 48 consts, and `struct_missing` on 5
  structs — every one of them inside those removed `internals` modules.

The `compute_diffmap` contract change is behavioural and invisible to
semver-checks; it is listed above.

### Added

- Optional default-on **`imgref`** cargo feature (`dep:imgref`, `dep:rgb`):
  `default-features = false` drops both `imgref` and `rgb` from the dependency
  graph while keeping the full slice+stride `ButteraugliReference` API,
  `linear-planes`, `jxl-xyb`, and `zenpsy` working.
- Unconditional `diffmap_data()`, `diffmap_dimensions()`, and
  `into_diffmap_vec()` accessors on `ButteraugliResult` and
  `linear_planes::Scores` (available in all feature configurations;
  `ButteraugliResult::pnorm(p)` also works without `imgref`).
- Compilable `zenpixels-convert` (`cms-lcms`) colour-management example
  (`butteraugli/examples/zenpixels_cms.rs`, `ButteraugliMetric` doctest, and
  README section; `zenpixels-convert` is a dev-dependency only — zero new
  runtime dependencies) showing explicit refusal of untagged/unknown colour
  spaces and CMS conversion of Display P3 ICC `RGBA16` frames to linear BT.709
  `RGBF32` before calling the `zenpsy` adapter.
- Clarified `jxl-xyb` docs (`Cargo.toml`, module doc, `README.md`): explicitly
  documented as a fast analytic bridge from standard ISO/IEC 18181-1 XYB
  (default opsin matrix/bias only, libjxl `opsin_params.h` constants, no CMS),
  not bit-identical to `XYB -> linear RGB -> butteraugli` (within `2e-4`
  score/pnorm, `2e-3` diffmap per its test), refusing custom opsin matrices,
  quantized/scaled encoder XYB, and `Numerics::LibjxlExact`.
- CI: added `--no-default-features` and
  `--no-default-features --features rayon,zenpsy,jxl-xyb,linear-planes`
  feature-matrix lanes (clippy, tests, doctests, rustdoc `-D warnings`, and
  building/running `examples/zenpixels_cms`), plus `--no-default-features`
  WASM and MSRV checks.

- Pulse-aware planar reference preparation, full-frame lending and parent-cache
  regions report exact active-scale channel-row progress through `how-far`;
  existing stop-based APIs remain compatible.

- Parent-cache region evaluation with independently owned scratch, pooled
  strided planar map lending, and streaming score-only reductions.
- Optional `zenpsy` adapter (crates.io `zenpsy-api` 0.1.0, `zenpixels` 0.6
  frames) with owned references and actual parent-cache `PrepareRegion`;
  single-slab linear planes are borrowed zero-copy, banded planes are packed
  with bit-identical results. Scores are `butteraugli_max` and
  `butteraugli_pnorm3`; the opt-in per-pixel map is `butteraugli.diffmap`
  (`ButteraugliMetric::MAP_KEY`). `EvalOpts::with_max_threads(n)` is an
  advisory ceiling: native fork-join stays on the calling thread unless the
  current rayon pool has at most `n` workers, with bit-identical results.
  Optional `jxl-xyb` bridge with explicit source/viewing targets.

- Add opt-in `Numerics::LibjxlExact`; the default `Fast` mode stays unchanged
  (`186b648b`). See [numerical parity](benchmarks/libjxl-exact.md).

- Add `ButteraugliParams::with_scratch_cache_bytes` and the matching planar
  scorer builder setting to bound idle scratch by bytes. Zero disables the
  comparison cache; the automatic default budgets 24 padded planes, capped at
  256 MiB per reference. Scores and pixels are unchanged. The estimate includes
  configured cache storage.

- Cooperative-cancellation polling throughout the comparison pipeline.
  `*_stop` variants of the blur, Malta, opsin, mask, and
  frequency-separation stages are threaded through `compute_diffmap_*` and
  the `compare_*_with_stop` paths; `stop` is checked between pipeline
  stages and at 64-row granularity inside row loops, never inside
  per-pixel loops, and `Option<&dyn Stop>` collapsing keeps `Unstoppable`
  free of poll branches. Measured on a 2048×2048 sRGB pair: worst
  inter-poll gap 804 ms → 23 ms with an unchanged score. The new entry
  points (`gaussian_blur_stop`, `blur_mirrored_5x5_stop`,
  `blur_with_border_stop`, `malta_diff_map_stop`, `opsin_dynamics_image_stop`,
  `linear_rgb_to_xyb_butteraugli_stop`, `linear_planar_to_xyb_butteraugli_stop`,
  `compute_mask_from_hf_uhf_stop`, `precompute_reference_mask_stop`,
  `apply_mask_correction_precomputed_stop`, `gaussian_blur_iir_stop`) are
  visible only on the `#[doc(hidden)]` crate-private `__bench` surface or
  under `iir-blur`; the public surface is unchanged.


- Pre-allocation planar-reference and comparison storage estimate, including concurrent scratch and retained pool buffers (`6df767d1`).



- **`linear-planes` cargo feature** (off by default) — `butteraugli::linear_planes`,
  a small, documented, *supported* API for callers that already hold planar
  linear-light `f32` planes: encoders scoring a reconstruction against a source,
  GPU backends checking parity against the CPU reference, batch harnesses
  scoring many distorted images against one reference. Six types:
  - `LinearPlanes` — a borrowed three-plane strided view. Construction
    (`new` / `with_stride`) validates dimensions (≥ 8 px per axis), stride
    (measured in **pixels**, ≥ width), per-plane buffer length and finiteness,
    so a constructed value is always scorable. Carries a `LinearColorSpace`
    that states the contract explicitly: linear-light, sRGB / Rec.709
    primaries, D65 white point, `1.0` ↦ `intensity_target` nits, values above
    `1.0` allowed for HDR.
  - `ScorerBuilder` / `Scorer` — precompute the reference once, score many
    distorted images. `score`, `score_with_stop` (cooperative cancellation),
    `score_into` (recycles a caller-owned diffmap `Vec<f32>`), plus
    `reference_bytes` / `width` / `height` / `params` introspection. `Scorer`
    is `Send + Sync` and scores through `&self`.
  - `Resolution::{MultiScale, SingleScale}` and
    `Walk::{WholeImage, Strip(StripMode)}` — the multi-resolution and
    strip-walk modes as explicit, documented options instead of a boolean and
    a separate function family. `StripMode` carries `rows` and `halo_rows`.
  - `Scores { max_norm, pnorm_3, diffmap }` — both aggregations always
    populated, per-pixel diffmap only when requested.

  The module adds no arithmetic of its own: `Walk::WholeImage` forwards to
  `ButteraugliReference::new_linear_planar` + `compare_linear_planar`, and
  `Walk::Strip` to the same strip walker `butteraugli_linear_strip_with_config`
  drives, with identical arguments. `tests/linear_planes_parity.rs` pins that
  with `assert_eq!` on `f64` — bit-identity, not a tolerance — across default
  params, padded stride, single-scale, HDR intensity target, both strip
  variants, and pixel-for-pixel diffmap equality (18 tests, plus 12 unit tests
  in the module). `Scorer` routes to the crate-internal compare body rather
  than the public `compare_linear_planar*` methods, because `LinearPlanes`
  already proved every plane holds `stride * height` finite samples at
  construction — re-scanning them per score call cost +3.6% at 1024x1024
  (measured 2026-08-28); with the redundant scan removed the new API is within
  noise of the default one (-0.7% on the same measurement).
  (ba5f52f, fa0792a, HEAD)
- `ButteraugliReference::compare_linear_planar_with_stop` — cancellable variant
  of `compare_linear_planar`, completing the `*_with_stop` family. The planar
  compare was the only one without one. Additive to the default surface. (ba5f52f)
- CI: a `Features` matrix job that clippy-lints (`-D warnings`) and tests each
  gated feature combination (`linear-planes`, `internals`, `unsafe-performance`,
  `iir-blur`, and the three-way combination), and a `linear-planes parity` job
  that runs the parity suite on ubuntu / macOS ARM / macOS Intel / Windows /
  windows-11-arm plus the i686 and armv7 QEMU cross lanes (32-bit pointer width
  exercises `LinearPlanes`' `checked_mul` stride arithmetic). The `test` matrix
  only ever built the default feature set, which is how the 0.9.3 `iir-blur`
  regression shipped undetected.
- `docs/MIGRATION_0.10.md` — full inventory of what `jxl-encoder`, `zenmetrics`
  and `zenpipe` import from this crate, and the exact (optional) diffs to move
  `jxl-encoder`'s `CpuButteraugliBackend` onto `linear_planes`.
- `docs/RELEASE_0.10.md` — the release checklist and the maintainer-only steps
  (tag, GitHub release, publish order).

- `butteraugli_linear_strip_with_stop` — the linear-RGB strip entry point gained
  the cancellable variant its sRGB sibling already had, so every strip function
  now has one. (86ab07d, #14)
- `benchmarks/` — committed strip-vs-full memory/speed harness with a 16-36 MP
  A/B, and a per-kernel NEON-vs-scalar SIMD tier-isolation bench in
  `butteraugli-bench/benches/kernel_tiers.rs` (every NEON kernel measured against
  a forced-scalar arm; no losers). Dev-only, not published. (285a93f, e0fea53,
  41360d8)
- Memory introspection on `ButteraugliReference` (additive, no behavior change):
  `estimated_reference_bytes(width, height, &params)` returns the a-priori heap cost
  of a reference's persistent multi-resolution precompute (full + optional half-res
  psycho pyramid + masks) from dimensions alone, *before* the reference is built;
  `precompute_bytes(&self)` / `memory_bytes(&self)` report the actual persistent
  precompute and the full retained footprint (precompute + strip-walker source +
  idle pool) of a live reference. `estimated_reference_bytes` is pinned exactly to
  the real allocation by a test across the `need_half` gate and both constructors.
  Lets a caller (e.g. an encoder's quantization loop) reserve the reference's
  dominant allocation on a memory budget so an over-cap encode fails gracefully
  instead of OOM-killing the host (imazen/jxl-encoder#93).
- Cooperative cancellation: `butteraugli_with_stop`, `butteraugli_linear_with_stop`,
  and `butteraugli_strip_with_stop` mirror `butteraugli` / `butteraugli_linear` /
  `butteraugli_strip` but take a trailing `stop: &dyn enough::Stop` token. The token
  is checked at the outermost per-scale boundary of the core compute (one-shot) and
  once per strip at the top of the strip loop — never inside the per-pixel
  psycho/blur/malta/mask/opsin kernels — so a cancellation is honoured at scale /
  strip granularity with zero hot-loop overhead. A new additive
  `ButteraugliError::Cancelled(enough::StopReason)` variant is returned on cancel
  (the enum is `#[non_exhaustive]`, so this is non-breaking). The non-`_with_stop`
  functions delegate to the `_with_stop` versions with `enough::Unstoppable` (zero
  cost). The `enough` crate is re-exported (`butteraugli::enough`) so callers can
  name `Stop` / `Unstoppable` / `StopReason` without a direct dependency.
  The warm-reference `ButteraugliReference` batch API (the codec-sweep hot path:
  precompute the reference once, compare many distorted images) is covered too —
  `compare_with_stop`, `compare_linear_with_stop`, `compare_srgb_with_stop`,
  `compare_linear_imgref_with_stop` check the token at the warm-ref core's outermost
  per-scale boundary (before the full-res + half-res `maybe_join` dispatch), and
  `compare_strip_with_stop`, `compare_linear_strip_with_stop`,
  `compare_strip_srgb_with_stop`, `compare_strip_linear_imgref_with_stop` thread it
  into the already-per-strip-checked strip walker. Same non-breaking delegation: the
  existing methods call the `_with_stop` versions with `enough::Unstoppable`.
- `ButteraugliReference::drop_strip_source(&mut self)` — drops the retained reference-side source data (sRGB u8 or linear f32) so subsequent `compare_strip` / `compare_linear_strip` / `compare_strip_srgb` / `compare_strip_linear_imgref` calls return `InvalidParameter`. The non-strip `compare` / `compare_linear` / `compare_linear_planar` paths are unaffected. Use when the caller has determined that no strip dispatch will follow on this reference and wants to reclaim the per-pixel retention. (ae33373)
- `ButteraugliReference::shrink_to_fit(&mut self)` — drains the persistent `BufferPool`, releasing any cached transient buffers held between `compare` calls at the cost of one re-allocation on the next `compare` call. Cached XYB pyramid / mask / source data is retained (the warm-ref speedup over a cold `butteraugli()` call still applies). (ae33373)
- Versioned public-API surface snapshot at `docs/public-api/butteraugli.txt`, regenerated on every `cargo test` by `butteraugli/tests/public_api_doc.rs` (`ZEN_API_DOC=check` verifies in the CI lint job, `=off` skips); `justfile` recipes `fmt` / `api-doc` / `api-doc-check`. Dev-only — not part of the published package.


### Changed

- Make the library unconditionally `#![forbid(unsafe_code)]`; every feature
  combination runs the same safe implementation. The interim 0.9.x-line no-op
  shims for `unsafe-performance`/`forbid-unsafe` are gone again — both names
  are removed in this release (see breaking changes).
- Rework the Malta line-kernel interior accesses around fixed-width row
  windows. Bounds are established once per scalar pixel or SIMD chunk instead
  of relying on unchecked indexing, while duplicate HF pattern energies are
  reused at their original accumulation positions. Scores and diffmaps remain
  bit-identical.
- Use cache-set-aware aligned image-plane strides (still 64-byte row-aligned).
  Only strides whose 64-byte cache-line group count can overflow one L1 set in
  the longest vertical kernel window receive one extra group; other rectangular
  strides stay unpadded. The padding is never read and results are
  bit-identical.
- Interleave independent x positions in the FIR horizontal and vertical SIMD
  convolutions so multiple accumulators cover FMA latency. Each output pixel
  retains the same ordered kernel-chain arithmetic, preserving bit-identical
  scores and diffmaps.

- The optional `zenpsy` adapter forwards operation pulses directly; shared
  `zenpsy-testkit` 0.1.0 contracts check progress, cancellation and native capabilities.

- Upgrade `archmage` and `magetypes` to `0.9.33`.
- Move unpublished Margarine research, measurements, and CI to zenmetrics (`ad386c42` in that repository); Butteraugli arithmetic is unchanged.
- Bump `enough` / `almost-enough` to `0.4.5`, `zenbench` to `0.1.11`, and `zenutils-apidoc` to `0.1.1` (alongside `archmage` / `magetypes` `0.9.32`), and update `Cargo.lock` / `apidoc/Cargo.lock`.
- Refresh `docs/public-api` snapshots with `zenutils-apidoc 0.1.1` (moving `#[doc(hidden)]` `pub use RGB` to `butteraugli.internal.txt`; no public API changes) and resolve Rust 1.100.0 clippy lints in `examples/libjxl_parity.rs`.


- Refreshed `Cargo.lock` within the existing requirements, third-party only (30be543). `magetypes` (0.9.26) and `zenbench` (0.1.7) were pinned back to the versions the lock already held — they are zen-family crates whose requirements are being re-governed elsewhere — and every other zen-family entry was already at its ceiling. Third-party movers include `cc` 1.2.57 → 1.4.4, `rayon` 1.11.0 → 1.12.0, `libc` 0.2.183 → 0.2.189, `imgref` 1.12.0 → 1.12.3, `bytemuck` 1.25.0 → 1.25.2, `clap` 4.6.0 → 4.6.6, `flate2` 1.1.9 → 1.1.10, `fs4` 0.13.1 → 1.1.0, `shlex` 1.3.0 → 2.0.1. **Every score-parity suite was run before and after with identical results** — `reference_parity` (5), `cross_arch_parity` (2), `strip_parity` (4), `conformance` (11), `linear_planes_parity` (20) — so no score moved. `png`, `approx` and `proptest`, the crates that feed pixels and tolerances into those tests, did not move at all.
- Bumped `colored` 2.1 → 3.1.1 (97e9ce9). CLI-only dependency; compiles with no source change, and 3.1.1's `rust-version` of 1.80 is below the workspace's 1.89. Note that `cargo outdated` did not surface this — over this workspace it reported only the `butteraugli-bench` section and never listed `butteraugli` or `butteraugli-cli`, so the gap was found by checking each direct requirement against the crates.io API by hand.
- Third-party requirements are now written as full `x.y.z` rather than truncated (7f1aa4d): `clap` `"4.5"` → `"4.6.6"`, `image` `"0.25"` → `"0.25.10"`, `serde` `"1.0"` → `"1.0.229"`, `serde_json` `"1.0"` → `"1.0.151"`, `imgref` `"1.10"` → `"1.12.3"`, `rgb` `"0.8"` → `"0.8.53"` and `rayon` `"1.10"` → `"1.12.0"` at the workspace root; `png`, `approx`, `chrono`, `mozjpeg`, `jpeg-decoder` and `proptest` in `butteraugli`; `cc` and `bytemuck` in `butteraugli-bench`. Fifteen lines, each set to the version already resolved and tested against, so `Cargo.lock` is byte-identical after the edit. It raises the declared floor on a few (`imgref`, `rayon`, `proptest` most), which is additive rather than a semver break. **Every score-parity suite was re-run on this state** — `reference_parity` (5), `cross_arch_parity` (2), `strip_parity` (4), `conformance` (11), `linear_planes_parity` (20) — all identical, which matters here because `png`, `approx` and `proptest` are exactly the crates that feed pixels and tolerances into those tests.
- Exclude `tests/` directories from published packages for both `butteraugli` and `butteraugli-cli`; local `cargo test` is unaffected (3f0e69a)
- `ButteraugliReference::source_linear_rgb` (`#[doc(hidden)]`) now returns `None` for `new()`-built references — they store sRGB u8 instead of linear f32 after the memory fix below. The strip walker uses the new `source_linear_rgb_owned` accessor (also `#[doc(hidden)]`) which materialises the linear bytes from whichever storage form was retained — clones when `new_linear()`-built, LUT-converts when `new()`-built. External callers should not depend on either accessor's signature. (ae33373)
- Docs: crate-level "Input scaling and `intensity_target`" section documenting the exact contract (linear 1.0 → `intensity_target` nits, default 80 = SDR; >1.0 accepted for HDR; negatives clamped; NaN/Inf rejected); corrected stale "minimum 8x8" / phantom `cli`-feature claims; README badges, strip-API section, complete feature list. (0e58cab, 6afdf90, 84777ad)
- Docs (`butteraugli-cli` README): "Interpreting the score" now states the quantitative meaning of the printed number — 0 = identical, lower = better, **unbounded above**, and that it is the **max-norm (p = ∞)** aggregation (worst region, not average) with `--pnorm` for the libjxl 3-norm — plus that scores depend on the assumed viewing luminance (`--intensity-target`, default 80 nits) and a fixed pixels-per-degree, so they are not comparable across different image resolutions. Also makes the `REFERENCE`-then-`DISTORTED` argument order, the same-dimensions requirement, and the accepted PNG/JPEG input formats explicit. (4536677)
- Tests: the two corpus-dependent conformance tests are now gated behind a new test-only `corpus-tests` feature instead of silently skipping at runtime when `JPEGLI_TESTDATA` is absent; with the feature on, missing data fails loudly. CI compiles them (`--no-run`) so they can't rot. (9e46e3a, a9e913e)
- Docs: README overhaul — added a `## Quick start`; documented the new `ButteraugliReference` memory introspection (`estimated_reference_bytes` / `precompute_bytes` / `memory_bytes`) and lifecycle (`shrink_to_fit` / `drop_strip_source`) methods plus the `from_srgb` / `from_linear` constructors and the full strip/cancellation API surface; refreshed the badge row (MSRV, `#license`); rendered the crosslink footer; split a badge-free `README.crates.md` for crates.io (`readme = "../README.crates.md"`); and added `benchmarks/README.md` documenting the committed speed (vs libjxl C++) and strip-vs-full memory A/B methodology.


### Removed

- Dead crate-private `src/xyb.rs` module deleted — it implemented the JPEG XL *codec's* cbrt-based XYB transform, not butteraugli's own opsin transform (`opsin.rs`), had zero callers anywhere in the repo, and its docs misleadingly described the cbrt transform as "used by butteraugli". Its three `XYB_*` consts in `consts.rs` (referenced only by it) went with it; they were reachable through `internals` in 0.9.3 and are listed in the breaking-changes section above. (28280ff)
- `butteraugli::reference_data` (`#[doc(hidden)]`, 10.9k lines of auto-generated C++ reference scores) moved out of the library into `tests/common/` — it was consumed only by `tests/reference_parity.rs` and shipped as dead weight in the published crate (139 KB → 96 KB package). It was documented as internal test infrastructure; no known external consumer. (1d049e6)
- `test_cpp_butteraugli_comparison` stub removed from the conformance suite — it never performed the C++ comparison its name promised (TODO body, unused cjpegli handle, println-only). Real parity coverage: `tests/reference_parity.rs` (908 `butteraugli_main` cases) + the cpp-parity suites. (9e46e3a)


### Fixed

- For one-shot comparisons with an axis shorter than 8 pixels, compute the
  max score and `pnorm_3` over the original image extent. Both now describe
  the same pixels as the cropped diffmap, with either diffmap setting.
- Reject overflowing scores and p-norms, return a stride error for undersized
  planar strides, and report both sizes on reference dimension mismatches.
- Keep the half-resolution sampling phase aligned when a strip uses an odd
  halo. Early cancellation skips input conversion, and a cancelled comparison
  returns completed scratch buffers to the cache.
- Retain packed sRGB bytes in `ButteraugliReference::from_srgb` and eliminate
  the duplicate source allocation in `from_linear`.
- Honor the `avx512` feature in published dependency metadata and include
  the license in the CLI package.

- `ButteraugliReference::estimated_planar_peak_bytes` now charges a documented
  1/8 concurrency margin on its plane-scratch term. The
  [RAM audit](benchmarks/ram_audit_2026-12-12.md) reports process-wide peaks,
  including caller-owned inputs. The estimate covers library-owned storage.
- Align AVX-512 Malta helper gates with the dispatch feature so no-default
  builds pass strict unused-code linting.
- Classify subminimum and invalid adapter regions as input errors.

- Remove the `macos-15-intel` target from `.github/workflows/release.yml` and pass `CROSS_CONTAINER_OPTS: --security-opt seccomp=unconfined` on the `test-cross` job in `.github/workflows/ci.yml`.


- Reuse only matching buffer capacities so half-resolution comparisons cannot retain full-resolution planes; tighten the pre-allocation estimate without changing scores (`7e96691e`).


- **`iir-blur` stride fix restored after being lost in the 0.9.3 merge.** The W44-phase3-B8 fix (24cf66a: stride-aware row addressing in the IIR passes so stale pooled padding can't leak into the visible region) was silently reverted by merge 6e3a7bd — 0.9.3 shipped with `--features iir-blur` nondeterministic across `compare_linear_planar` calls and failing its own regression tests. blur_iir.rs restored from the fix commit (including the `iir_stride_vs_width_repro` test that vanished with it); iir-blur lib tests 87 pass + 2 fail → 90 pass. Default FIR path: zero source change. (e4f96e7)
- clippy `-D warnings` now green across every feature combo (default, `iir-blur`, `internals`, `unsafe-performance`, all-combined) — CI only linted the default set, so the gated combos had rotted. Includes removing the never-called `ImageF::{get,set,row,row_mut}_unchecked` accessors (`unsafe-performance`-gated; Malta uses its own pre-validated slice access). (a263d2a)
- CI: `cargo fmt` over the unformatted reflect-pad commit; `Self::`-qualified the two broken `compare_linear_planar` intra-doc links that failed the Documentation job; `strip_parity` suite (11 tests) added to the CI test matrix — it was never wired in when the 0.9.3 strip API shipped. (0e58cab, 6afdf90, a9e913e)
- **+18% warm-ref peak-heap regression at 16-40 MP** introduced in 0.9.3. (ae33373) The 0.9.3 strip-API work added a 12 B/pixel linear-f32 source clone to every `new()`/`new_linear()`-built `ButteraugliReference`, on top of a `BufferPool` cap of 48 that allowed the persistent reference pool to retain up to ~3.2 GB of full-image planes at 16 MP. CPU sweep on 2026-05-28 (`benchmarks/heaptrack/summary*.tsv`) measured warm-ref peak heap 3.81 GB vs cold 3.26 GB at 16 MP (+16.9 %), 8.71 GB vs 7.34 GB at 40 MP (+18.7 %). This release fixes this in two steps that together restore warm-ref ≤ cold-path peak heap at every measured size:
  - `new()`-built references now retain the original `Vec<u8>` sRGB bytes (3 B/pixel) instead of cloning the pre-converted linear `Vec<f32>` (12 B/pixel). `compare_strip` re-derives the linear bytes on demand via the same `SRGB_TO_LINEAR_LUT` it already applies to the distorted side. `new_linear()`-built references store the input as `Vec<f32>` as before (no compression opportunity beyond clone elision). At 16 MP this saves 192 MB of persistent footprint per reference; at 40 MP, 480 MB.
  - `BufferPool::put` cap reduced 48 → 8 buffers. The original 48-cap was sized for the parallel join's worst-case concurrent buffer count plus headroom, but in practice the persistent reference's pool fills to its cap between compares and holds those buffers through the next compare's peak. 8 is sufficient to skip the mmap/munmap churn within a single `compare` call (validated by three-trial heaptrack measurement) while preventing the persistent pool footprint from dominating heap.
- Post-fix three-trial median peak heap on the `cpu-profile` driver:

  | size | cold | warm-ref (0.9.3) | warm-ref (this release) | Δ vs cold |
  | --- | --- | --- | --- | --- |
  | 4 MP   | 814.61 MB | 836.77 MB (+2.7 %)  | **799.02 MB** | **-1.9 %** |
  | 16 MP  | 3.26 GB   | 3.81 GB   (+16.9 %) | **3.23 GB**   | **-0.9 %** |
  | 40 MP  | 7.79 GB   | 8.71 GB   (+11.8 %) | **7.83 GB**   | **+0.5 %** |

  Wall time is unchanged from 0.9.3 (within run-to-run variance). The warm-ref path remains slower than cold-path on a single compare (the precompute cost is wasted on N=1) and faster per-amortized-call at N ≥ 2, as designed.
- rustdoc: dropped two `precompute` doc links that pointed at private items and
  failed the Documentation job. (6a7b473)
- clippy + rustdoc green on current stable across architectures: 12
  `needless_borrow` in the aarch64 NEON gaussian paths (invisible to CI's x86
  lint), `dead_code` on `malta::load_16` (its only callers are the
  `#[cfg(target_arch = "x86_64")]` 16-wide Malta paths, so the helper now
  carries the same gate), `chunks_exact_to_as_chunks` in the cold example/test
  PNG→RGB8 conversions, and an unresolved intra-doc link to the
  feature-gated `linear_planes` module. `manual_midpoint` and the library's
  `chunks_exact_to_as_chunks` sites carry crate-level allows with the reason
  inline: `f32::midpoint` is not bit-identical to `(a + b) * 0.5` below
  `2 * f32::MIN_POSITIVE` and these are the libjxl-parity formulas, and the
  `chunks_exact` sites are the callgrind-tuned SIMD inner loops. (1df644c,
  245f576)
- 7 clippy `allow` attributes that suppressed nothing were removed. (bafd741)
- `dead_code` on `malta::load_8`: its callers are all gated to x86_64 (AVX2),
  aarch64 (NEON) or wasm32 (simd128), so the helper now carries the same gate
  instead of sitting dead on i686 and armv7 — both supported CI targets. Same
  fix as `load_16` above; i686, armv7, x86_64, aarch64 and both wasm targets now
  compile the library warning-free with every feature combination.
- Repo hygiene: the transient `Cargo.toml.original.txt` apidoc-runner backup is
  gone and gitignored; CI cancels superseded runs via a concurrency group.
  (2110bd9, 6f18ef4)


### Documentation

- **`iir-blur` + strip mode is not interior-exact, and was never documented as
  such.** `strip.rs`'s Parity section claimed unconditionally that "strip-mode
  produces a diffmap that is bit-identical to the full-image diffmap inside the
  strip's interior region", justified by butteraugli's blurs being FIR (finite
  impulse response). That justification silently fails under `iir-blur`: the
  Charalampidis recursive Gaussian has an *infinite* impulse response, so no
  halo bounds it and each strip's filter state differs from the whole-image
  state. Measured with the default 64-row halo on synthetic 64x128 / 128x256 /
  256x512 pairs at 16/32/64-row strips, via the **default API**
  (`butteraugli_linear` vs `butteraugli_linear_strip`, so this is a property of
  the strip walker, not of any new code):

  | blur | max-norm rel. diff | 3-norm rel. diff |
  | --- | --- | --- |
  | FIR (default) | `0.0` (exact) | `1.3e-12` – `9.0e-12` |
  | `iir-blur` | `2.7e-7` – `1.2e-5` | `8.9e-7` – `5.2e-6` |

  The divergence shrinks as the strip grows, as an IIR tail truncation should.
  No behaviour changed — the docs on `strip.rs`, `HALO_ROWS_DEFAULT` and the
  `iir-blur` feature now state the FIR precondition and carry the numbers, and
  `linear-planes,iir-blur` joined the CI Features matrix (the combination had no
  coverage at all, which is why nothing caught this; `strip_parity.rs`'s ~1e-2
  tolerance is far too loose to see it). Whether the strip walker should reject
  or warn under `iir-blur` is left to the maintainer.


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
