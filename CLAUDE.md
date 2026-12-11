# butteraugli — Project Guide

Pure Rust port of libjxl's butteraugli perceptual image quality metric.

## Pulse progress

Planar reference preparation and full/region comparison accept additive
`*_with_pulse` entry points. Planar lending/region stop entry points retain
signatures and use borrowing `how_far::StopOnly` views; other stop APIs remain
compatible. Progress units count actual input
channel-row copies at the active full/half scales, not total kernel cost.
Only leaf scale handles advance; split parents check cancellation without
reporting units. `Paced::finish` flushes final batches and checks cancellation.
`NoPulse` has no live hot-loop reporter. Sequential Exact and adapter phases
also bypass phase planning whenever reporting is disabled, forwarding the
original pulse so borrowed stop policies remain active. Fast keeps parallel scale execution;
Exact retains sequential scale preparation. The adapter forwards `opts.pulse()`
directly and the shared testkit sweeps every discovered checkpoint for both
Cancelled and TimedOut with progress required. Subminimum regions report
TooSmall; other native-invalid region requests report InvalidInput.

## Parent-cache regions and optional ingress

`compare_region_linear_planes_with` shares immutable cached UHF/HF/MF/LF and
mask allocations at full and half resolution. Region origins must be even when
the parent has a half scale; extents use ceiling division. Candidate filtering
has local region boundaries, so fresh-crop and global-map-crop equivalence is
not promised. Each caller supplies scratch; parent scratch is untouched.
Region evaluation configures and trims that scratch to the current parent's
explicit budget or automatic budget based on parent dimensions before lending
it, including when the caller reuses scratch across parents or unwinds.
`precompute_bytes` / `estimated_reference_bytes` count plane payloads, as before;
the `zenpsy` adapter's `reference_memory` also estimates shared backing metadata,
pool descriptors and wrapper storage, with candidate scratch reported unknown.

`zenpsy` targets crates.io `zenpsy-api` 0.1.0 (zenpixels 0.6) `FrameView` ingress and
implementer helpers; zensim's `src/zenpsy.rs` is the sibling reference adapter.
Map key `butteraugli.diffmap` follows zensim's `<family>.diffmap`. `max_threads`
goes through `diff::with_thread_ceiling`: a thread-local flag makes `maybe_join`
run inline when the current rayon pool exceeds the ceiling (no pool is built).
Linear planar input is borrowed only when each plane is one f32-aligned slab
(`as_strided_samples`); banded planes take the packing path, bit-identical. It
accepts RGB8 sRGB and packed/planar linear RGBF32; rejects pending orientation,
HDR metadata, unsupported interpretations and sub-8px geometry. Diagnostics are
opt-in; both numerics lend the native pooled map, including on consumer errors.
`jxl-xyb` supports default standardized JXL opsin and Fast numerics, with raw
absorbance blur/downsampling. Algebraically commuting the transform and blur
introduces rounding differences; SDR/HDR tests bound scores and every map cell.

## Known Bugs

- **2026-12-05 disabled reporting phase planning (fixed):** Exact preparation,
  Exact comparison and adapter cold scoring previously allocated Stages plans
  for NoPulse/StopOnly. The sequential reporting helper now bypasses planning
  when `may_report()` is false; no-planning and borrowed-stop tests cover the
  native core/adapter hooks, while diagnostic sweeps cover enabled reporting.

- **2026-12-05 conformance/lint fixes:** shared region contracts exposed
  subminimum/alignment requests reported as InvalidConfig; the adapter now
  returns TooSmall/InvalidInput. Strict no-default linting also exposed an
  unused AVX-512 Malta loader; the helper and V4 callers now share the feature
  gate. Shared testkit checks and the three lint configurations cover both.

- **2026-12-04 region scratch budget (fixed):** region calls initially installed
  an unconfigured caller pool, bypassing zero/tiny/automatic parent cache limits.
  Configure and trim before the pool loan; native and adapter tests cover reuse
  across parents and recovery after score-only/map consumer panics.

- **2026-10-18 native ARM64 validation:** Exact numerical fingerprints and
  the pinned C++ oracle pass on mac/NEON and scalar permutations (7/7).
  Fast frozen-main fingerprints are x86-64-gated and remain unvalidated on ARM64.
  Workspace `cargo test` with an external `CARGO_TARGET_DIR` fails all 11 CLI
  tests: `butteraugli-cli/tests/cli.rs::butteraugli_bin` hard-codes the repo's
  `target` directory. No code or expectations changed.
  [Commands and evidence](benchmarks/mac_validation_2026-10-18/README.md).

- **2026-10-12 release audit: warm-reference throughput regressed versus 0.9.3.**
  With equal default features and explicit thread pools, the original current
  eight-buffer cache was 40.6–44.8% slower at 1080p/eight threads, and
  23.2–29.5% slower at 4K/eight threads. A cap-48 diagnostic removes the
  1080p regression; the landed bounded larger-plane-retention fix reduces it to
  18.9–20.3% there and 10.5–13.1% at 4K. The latter is a partial fix, not
  parity with published throughput. All 908 captured distorted-pair scores
  remain exactly identical to 0.9.3. Data, scope, peak-RSS records and
  commands: [`benchmarks/version_audit_2026-10-12.md`](benchmarks/version_audit_2026-10-12.md).

- **2026-10-12 configurable cache review:** [PR 17](https://github.com/imazen/butteraugli/pull/17)
  adds an explicit byte budget and an automatic 24-padded-plane budget capped
  at 256 MiB per reused reference (subsequent user request). Performance
  tuning is deferred by user request because the host is busy. The new cache
  allows padded-shape reuse only after reference construction, for both
  automatic and explicit budgets. [Contract and exploratory records](benchmarks/cache_tuning_2026-10-12.md).

- **API inventory caveat (adaptive-default follow-up):** the rustdoc/public-api
  exporter omits the unchanged generic `RGB` root re-export. Default semver
  checking still passes, and `tests/public_api_exports.rs` exercises that export
  against the linear reference API with exact scores/pixels. Do not treat this
  generated omission as a source API removal. The all-feature semver failures
  remain the same three existing `internals` constants.

For the production library, parity with libjxl `butteraugli_main` verified at <0.0003% on
21 real photograph pairs (GB82 576x576 + large images 1024-2048px, Q50/Q75/Q90).

## Planar pre-allocation accounting (2026-09-08)

`ButteraugliReference::estimated_planar_peak_bytes` covers a planar reference's
construction and sequential warm comparisons, including concurrent scales,
six concurrent Malta filters and row/border padding. The pool reuses only exact
capacities, so half-scale active buffers cannot retain full-scale allocations.
The source-derived envelope counts 25 active scratch planes per scale (3 XYB,
10 psycho, six two-buffer Malta calls), plus the pool cap and reference planes.
It excludes caller input/output and allocator overhead/retained freed pages;
it is an image-buffer admission estimate, not a hard RSS ceiling.
`estimated_reference_bytes` still describes only persistent precompute, and
`memory_bytes` only currently retained storage. Neither measures active scratch.
`planar_memory_estimate` tests resolution boundaries, overflow and repeated
strided comparisons; these retained-storage tests do not measure transient RSS.

## Release state (2026-08-28 audit — supersedes the 2026-06-10 one)

- **Latest published = 0.9.3** (crates.io + GH release v0.9.3). The in-tree workspace
  version is 0.9.4 (bumped in 3e41f32) but 0.9.4 has NEVER been published — no tag, no
  GH release, not on crates.io. zenmetrics already pins `butteraugli = "0.9.4"` with a
  path patch, so publishing 0.9.4 unblocks its crates.io resolution.
- **0.9.4 is prepped but not released.** Full checklist, every verification command with
  its measured result, and the maintainer-only steps: `docs/RELEASE_0.9.4.md`.
- **cargo-semver-checks vs 0.9.3 is NOT unconditionally clean** — the 2026-06-10 note
  claiming "additive only" was measured on the default feature set only:
  - `--default-features`: 196/196 pass, "no semver update required". The default
    surface is compatible.
  - all features: 1 major failure, `pub_module_level_const_missing` —
    `consts::XYB_OPSIN_ABSORBANCE_MATRIX`, `XYB_OPSIN_ABSORBANCE_BIAS`,
    `XYB_NEG_OPSIN_ABSORBANCE_BIAS_CBRT`, removed by c645a39. They were `pub` in
    `consts` and reachable under `internals`. Ship/restore/0.10.0 options are laid out
    in `docs/RELEASE_0.9.4.md` §2.3; the maintainer decides.
  - **Always run semver-checks BOTH ways on this crate.** The gated surface is where
    the breaks are.
- CHANGELOG: `[Unreleased]` now holds only `QUEUED BREAKING CHANGES`; everything since
  0.9.3 lives under `[0.9.4] - unreleased`. Sections for 0.7.0–0.9.1 were never written;
  GH release notes exist for those tags if backfill is ever wanted.

## `linear-planes` vs `internals` (2026-08-28)

- **No external consumer enables this crate's `internals` feature.** Verified by
  read-only grep of `~/work/zen/jxl-encoder`, `~/work/zen/zenmetrics` and
  `~/work/zen/zenpipe`. The only `features = ["internals"]` anywhere is this repo's own
  `butteraugli-bench`. The `internals` that zenmetrics-api / zenmetrics-cli /
  jxl-encoder enable is **butteraugli-gpu's** feature of the same name — a different
  crate. Don't conflate them; the full inventory is `docs/MIGRATION_0.9.4.md` §1.
- `linear-planes` (new in 0.9.4, off by default) is the supported replacement for the
  planar linear-light use case: `butteraugli::linear_planes` — `LinearPlanes`
  (typed strided view + stated colour space), `ScorerBuilder`/`Scorer`,
  `Resolution`, `Walk`/`StripMode`, `Scores`. It adds **no arithmetic**; every mode
  forwards to an existing path with identical arguments.
  `tests/linear_planes_parity.rs` pins bit-identity with `assert_eq!` on `f64` — if you
  touch that module, those 15 tests are the contract, and a tolerance is never the fix.
- `internals` is queued for removal in 0.10 (CHANGELOG `QUEUED BREAKING CHANGES`).
  Moving `butteraugli-bench` off it is the prerequisite.

## Gotcha: outer `///` docs on a `pub mod` declaration break the module's intra-doc links

`lib.rs` declares `pub mod linear_planes;` with a `//` comment, not `///`, on purpose.
rustdoc merges an outer doc written at the `pub mod X;` declaration with the module's
own `//!` block and resolves the **whole merged block in the parent scope** — so every
`[`Walk`]` / `[`Scorer`]` link inside `linear_planes.rs`'s module docs became
"no item named ... in scope" (24 of them). Caught by the apidoc runner, not by
`cargo doc` on default features (the module is feature-gated off). If you add docs to a
gated module, put them in the module file.

## Incident: 0.9.3 merge dropped the iir-blur stride fix (found+fixed 2026-06-10)

The strip-api branch's B8 fix (579e91a — stride-aware IIR row addressing, fixes
pool-reuse nondeterminism) was lost when 6e3a7bd merged the squashed branch state:
main's blur_iir.rs came out byte-identical to the PRE-fix version while the fix's
regression tests survived. 0.9.3 shipped with `--features iir-blur` failing its own
lib tests. Restored in ae506088 by taking 579e91a's file wholesale. Lesson: after any
squash-then-merge, diff the merged tree against the branch tip — surviving tests with
a vanished fix is exactly what `git log --oneline <merge>..<branch>` won't show.

## Test discipline notes

- `corpus-tests` cargo feature (added 63a13de) gates the two conformance tests that
  need `JPEGLI_TESTDATA`; without the feature they don't exist, with it missing data
  fails loudly. CI compiles them with `--no-run`. No silent runtime skips.
- The C++ reference table lives at `tests/common/reference_data.rs` (moved out of
  `src/` in 601bd9a — it shipped 290 KB of dead weight in the published crate).
  Regenerate via `cargo test --test capture_cpp_scores -- --ignored`.
- clippy `-D warnings` is green across default / iir-blur / internals /
  linear-planes / unsafe-performance / all-combined. CI now has a **`Features`
  matrix job** that lints (`-D warnings`), tests, and `cargo doc`s each combination,
  plus a **`linear-planes parity`** job on all five OS runners and the i686/armv7 QEMU
  lanes — so gated code no longer rots between releases (that gap is how the 0.9.3
  iir-blur regression shipped). Still worth running locally when touching gated code.
- **Cross-arch clippy matters here.** CI's Lint job runs on x86 only, so aarch64-only
  lints (12 `needless_borrow` in the NEON gaussian paths) went unseen. Cross-check with
  `cargo clippy -p butteraugli --lib --features internals,linear-planes,unsafe-performance
  --target x86_64-unknown-linux-gnu` from an ARM box, and plain
  `cargo clippy --workspace --all-targets` natively.
- `manual_midpoint` and (library-only) `chunks_exact_to_as_chunks` are allowed
  crate-wide with the reason inline in `lib.rs`. `f32::midpoint` is **not** bit-identical
  to `(a + b) * 0.5` below `2 * f32::MIN_POSITIVE`, and those sites are the
  libjxl-parity formulas; the `chunks_exact` sites are the callgrind-tuned SIMD inner
  loops. Neither allow should be removed without per-site proof / a callgrind A/B.

## FIR Blur — At LLVM Ceiling (2026-04-17)

The FIR `convolve_horizontal_interior_*` and `convolve_vertical_*` functions
look naive (single accumulator, full-kernel loop, no symmetry exploitation).
This is intentional. **Adding any of the libjxl manual-unroll tricks makes it
SLOWER** in callgrind — LLVM is already auto-optimizing them.

Investigation results (callgrind, single 512×512 compare, FIR baseline 295M
instructions in `gaussian_blur_dispatch_v3`):

| Variant attempted                                         | Total instr | Verdict |
|-----------------------------------------------------------|------------|---------|
| Baseline (single accumulator, full-kernel loop)           | 295M       | best    |
| 4 round-robin accumulators (no symmetry)                  | 370M       | -25%    |
| 4 accumulators + kernel symmetry (libjxl case-33 style)   | 357M       | -21%    |

LLVM appears to already split the `sum` reduction into multiple accumulators
during loop unrolling. Adding explicit accumulators or symmetry pairs
introduces extra bookkeeping (zero-init, final reduction add) that LLVM can't
constant-fold away.

Compared to libjxl/butteraugli.cc:
- libjxl uses **transpose-based double convolution** (`Convolution(Convolution(in,k),k)`)
- Our session-3 restructure eliminated the transpose for ~20% speedup
- libjxl's case-33 manual unroll is a SCALAR optimization; LLVM does equivalent
  for our SIMD loops automatically

**Don't try to "improve" the FIR inner loop** without first measuring callgrind.
Algorithmic wins (IIR via `iir-blur`, fewer blur calls) are the only paths
forward for FIR speedup.

## IIR Blur Feature (2026-04-17)

`iir-blur` cargo feature provides Charalampidis 2016 recursive Gaussian as an
alternative to the FIR convolution. **Off by default.** See `src/blur_iir.rs`.

Real-photo parity (GB82 Q75 576×576 vs FIR baseline):
- mean ~2%, max 5.1% (bulb), all underestimate
- 4/10 images within 1%
- Tiny synthetic images blow up (zero-padding vs clamp-to-edge boundary) — flagged in
  the feature gate doc. Don't use IIR for parity testing or tiny-image regression
  suites; use it for encoder rate-distortion search where relative ordering matters
  more than absolute scores.

Performance (Zen 4, 512×512 compare_linear_planar):
- FIR (default+avx512): 10.3 ms
- IIR (default+avx512+iir-blur): 10.2 ms — basically equal
- IIR has no v4 (AVX-512) path yet — only v3, NEON, wasm128, scalar via magetypes.
  Adding a manual v4 path with `magetypes::simd::v4::f32x16` is the next available
  optimization if Zen 4 IIR becomes a priority.

Callgrind (single 512×512 compare):
- FIR blur: 295M instructions (46% of total)
- IIR blur: 247M instructions (-16%, 42% of total)
- IIR H pass: 199M (autoversioned scalar, FMA-enabled)
- IIR V pass: 48M (SIMD across 8 columns, IIR state in registers)
- IIR is 7% fewer total instructions but Zen 4's AVX-512 throughput on FIR
  cancels the win at wall-clock.

## Parity Status (2026-02-14)

### FIXED: Subsampling in sRGB u8 instead of linear float

**Commit:** `0f396af`

The Rust port subsampled sRGB u8 pixel data (averaging gamma-compressed values and
truncating to u8). The C++ subsamples `Image3F` in linear float space. Fix: convert
sRGB → linear f32 before subsampling, subsample in linear space.

### RESOLVED: "Single-level multiresolution" was a misdiagnosis

The C++ `Make()` recurses, but `Diffmap()` only ever uses ONE sub-level via
`DiffmapOpsinDynamicsImage()`. The Rust single-level behavior is correct.

Exhaustive code tracing confirmed: `DiffmapOpsinDynamicsImage` calls
`SeparateFrequencies` + `DiffmapPsychoImage` — no recursion. The recursive
tree is built but only the immediate child is used during diffmap computation.

### RESOLVED: 5-25% gap was a test artifact, not an algorithm bug

The apparent 5-25% score gap on real photographs was caused by **PNG gamma metadata
mismatch** in the test images, not by any butteraugli algorithm difference.

**Root cause:** The Q75 JPEG → PNG conversion tool (ImageMagick) embedded `gAMA: 0.45455`
and `cHRM` chunks in the distorted PNGs. The reference lossless PNGs had no such
metadata. libjxl's CMS reads these chunks and applies a different color transfer
function to each image, inflating the perceived difference.

The Rust code's PNG decoder ignores gamma metadata and applies standard sRGB transfer
to both images — giving the **correct** butteraugli score.

**Proof:** Stripping gamma metadata from all Q75 PNGs made C++ scores match Rust
within 0.0003% on all 10 test images:

| Image    | C++ (gamma) | C++ (stripped) | Rust    | Old gap | New gap  |
|----------|-------------|----------------|---------|---------|----------|
| baby     | 3.3165      | 3.0873         | 3.0872  | 6.9%    | 0.0000%  |
| bulb     | 2.8715      | 2.3174         | 2.3174  | 19.3%   | 0.0003%  |
| city     | 4.0689      | 3.8511         | 3.8511  | 5.4%    | 0.0000%  |
| dog      | 3.1956      | 2.5060         | 2.5060  | 21.6%   | 0.0001%  |
| flowers  | 3.2353      | 2.4274         | 2.4274  | 25.0%   | 0.0001%  |
| girl     | 5.1367      | 4.8268         | 4.8268  | 6.0%    | 0.0000%  |
| grass    | 2.8591      | 2.4344         | 2.4344  | 14.9%   | 0.0001%  |
| guitar   | 6.8867      | 6.5399         | 6.5399  | 5.0%    | 0.0000%  |
| haze     | 2.3533      | 2.1042         | 2.1042  | 10.6%   | 0.0001%  |
| house    | 3.9174      | 3.0071         | 3.0071  | 23.2%   | 0.0000%  |

**Lesson for test methodology:** When comparing perceptual metrics, ensure BOTH images
have identical color metadata. PNG gAMA/cHRM chunks cause CMS-aware decoders (libjxl)
to apply different transfer functions. Strip metadata or use identical encoding pipelines.

## Parity Testing Post-Mortem

### How the sRGB subsampling bug survived the test suite

1. **Loose tolerances masked real bugs.** Tests used 20-30% relative tolerance with
   `|| diff < 0.5` escape hatches. Rule: max 2% tolerance on real images, no escape hatches.

2. **Small synthetic images hide architectural bugs.** Tests used 32x32 and 64x64 images.
   The sRGB subsampling error is smaller on synthetic images because they mostly live in
   the linear range of the sRGB curve. Rule: test with real photographs at 512x512+.

3. **Reference tests were #[ignore] with manual setup.** Rule: ship a small test image
   pair with baked-in C++ reference scores. No env vars, no external binaries.

4. **FFI tolerances absorbed the diff.** The FFI tests did call the correct C++ path,
   but 20-30% tolerance on tiny images meant the bug was "close enough" to pass.
   Rule: if a test needs 20% tolerance, the implementation has a bug — find it.

## Testing Standards

### Butteraugli parity requirements

1. **Real images, real sizes.** At least 5 photographs at 512x512+ in CI.
2. **Tight tolerances.** Max 2% relative difference vs libjxl `butteraugli_main`.
3. **No escape hatches.** No `|| diff < X` clauses. No "allow N% to fail."
4. **Test the right tool.** Reference is `butteraugli_main` from libjxl (recursive
   Comparator), NOT standalone `butteraugli-c` (different codebase).
5. **Match color metadata.** Both images must have identical PNG gAMA/cHRM chunks
   (or both have none) to avoid CMS-induced differences.

## Architecture Notes

### Multiresolution structure

C++ `Make()` builds a recursive tree but `Diffmap()` only uses one sub-level.
Rust correctly matches this single-sub-level behavior.

```
Diffmap(rgb1):
  1. OpsinDynamicsImage(rgb1) → xyb1
  2. DiffmapPsychoImage(xyb1) → result (full-res diffmap)
  3. If sub_:
     a. SubSample2x(rgb1) → rgb1_sub (linear float)
     b. DiffmapOpsinDynamicsImage(rgb1_sub) → subresult (NOT recursive)
     c. AddSupersampled2x(subresult, 0.5, result)
```

### AddSupersampled2x

```
dest[y][x] *= (1.0 - 0.3 * 0.5);  // kHeuristicMixingValue = 0.3, weight = 0.5
dest[y][x] += 0.5 * src[y/2][x/2];
```

### C++ entry points

| Entry point | Multiresolution | Used by |
|------------|----------------|---------|
| `ButteraugliComparator::Make` + `Diffmap` | Recursive tree, single sub-level used | `butteraugli_main`, jxl encoder |
| `ButteraugliInterfaceInPlace` | Single level | Legacy API |
| `ButteraugliDiffmap` | Recursive (via Comparator) | Most callers |

## Performance Notes

### Optimization session 7 (2026-03-08)

Autoversioned remaining non-SIMD functions: add_supersampled_2x, subsample_channel_2x,
compute_score_from_diffmap.

| Optimization | Instructions (single call V3) | Reduction |
|-------------|------------------------------|-----------|
| Baseline (post-session-6) | 648.1M | — |
| Autoversioned add_supersampled_2x (pair loop) | 643.9M | -0.65% (3.9M → 0.3M) |
| Multi-lane max reduction (compute_score) | 643.8M | score: 1.26M → 256K (-80%) |
| Autoversioned subsample_channel_2x_interior | 642.2M | subsample: 1.87M → 0.84M (-55%) |

Key techniques:
- add_supersampled_2x: Process dest pixels in pairs sharing same src pixel. LLVM generates
  vshufps/vpermpd for 2:1 deinterleave + vfmadd213ps for blend+weight FMA.
- compute_score: 8 independent max accumulators break loop-carried dependency.
  LLVM uses vmaxps (4-wide packed max) instead of scalar vmaxss + NaN handling.
- subsample_channel: zip+chunks_exact(2) for per-channel SIMD. LLVM uses vhaddps
  for horizontal pair sums + vshufps for row deinterleave.

### Optimization session 6 (2026-03-08)

Stack-allocated kernels, register-accumulate vertical blur, mask copy elimination,
zip patterns for bounds check elimination, pool reuse from construction.

| Optimization | Instructions (single call V3) | Reduction |
|-------------|------------------------------|-----------|
| Baseline (post-session-5) | ~649.5M | — |
| Stack-allocated kernel + scaled kernel | ~648.5M | minor (allocation elimination) |
| Register-accumulate vertical blur | 648.5M | 0% (LLVM already optimized) |
| Mask copy elimination (1MB) | 648.5M | minor (memory traffic only) |
| Zip patterns in l2_diff_asymmetric | 648.1M | l2_diff_asymmetric -21.4% |
| Pool reuse from construction | — | wall-clock first-call improvement |

Profiling methodology: Single-threaded callgrind_single example (1 reference + 1 compare).

Confirmed algorithmic optimization ceiling reached:
- blur v3: 297M (46.2%) — unrolled 4×, zero bounds checks in hot loop
- malta v3: 118M (18.3%) — 8-wide SIMD, zero-padded borders
- blur_5x5 v3: 18M (2.8%)
- opsin v3: 16M (2.5%) — fully vectorized (vdivps, vfmadd, vmaxps)
- All remaining functions < 1.3% each, all autoversioned

Assembly verification confirms optimal codegen:
- Blur vertical interior: LLVM unrolls kernel loop 4×, no bounds checks inside loop
- Opsin inner loop: 6× vdivps (3 log2f + 3 sensitivity) + FMA chains
- combine_channels_to_diffmap_fused: vdivps + vsqrtps (mask + DC diff fused)
- All process_uhf_hf_x/y: vmaxps/vminps/vandps vectorized

Further gains require: `unsafe-performance` (~6% memset elimination), IIR blur (breaks parity),
or major architectural changes (streaming/tiling).

### Optimization session 5 (2026-03-08)

Malta zero-padding to eliminate border handling, f32 mask computation.

| Optimization | Instructions (bench V3) | Reduction |
|-------------|----------------------|-----------|
| Baseline (post-session-4) | 9,269M | — |
| Malta zero-padding (eliminate extract_window) | 8,657M | -6.6% |
| f32 mask + border-only zeroing | 8,391M | -3.1% |

Total: 9,269M → 8,391M = 878M / 9.5% reduction.

Key techniques:
- Zero-pad Malta diff image with 4px borders so ALL pixels use fast SIMD interior path.
  Eliminates extract_window (369M) and scalar malta_unit border path (97M).
- Border-only zeroing: only zero the border strips (~2% of padded image) instead of
  the entire image. Interior gets overwritten by the copy.
- Convert mask_y/mask_dc_y from f64 to f32 inline in combine_channels_to_diffmap_fused.
  The f64 division blocked SIMD vectorization. f32 precision is sufficient (34M → 25M per call).

Remaining profile (V3 callgrind, bench 512x512, 21 iterations):
- blur v3: 3,298M (39.3%) — algorithmic minimum, V4 runs natively
- malta v3: 2,590M (30.9%) — algorithmic minimum, V4 runs natively
- memset: 521M (6.2%) — pool allocation zeroing, needs `unsafe-performance`
- blur_5x5 v3: 309M (3.7%) — opsin preprocessing
- opsin v3: 269M (3.2%) — gamma/log2
- srgb_to_linear: 196M (2.3%) — one-shot only
- malta_compute_scaled_diffs v3: 173M (2.1%)
- All other functions < 1.5% each

### Optimization session 4 (2026-03-08)

Reference mask precomputation, branch-free autoversioned per-pixel transforms,
fuzzy erosion SIMD, Malta first-pass extraction.

| Optimization | Instructions (one-shot V3) | Reduction |
|-------------|--------------------------|-----------|
| Baseline (post-session-3) | 2.123B | — |
| Mask precompute + fuzzy erosion split | ~2.07B | ~2.5% |
| DC diff fusion (combine_channels) | ~2.05B | ~1% |
| Psycho autoversion (subtract, range) | ~2.02B | ~1.5% |
| Fused UHF/HF single-pass (process_uhf_hf_x/y) | 1.587B | -21.7% |
| Fuzzy erosion SIMD (update_min3 branch-free) | 1.552B | -2.2% |
| Branch-free l2_diff_asymmetric | 1.531B | -1.4% |
| Malta first-pass autoversion | 1.513B | -1.2% |

Total: 2.123B → 1.513B = 28.7% reduction.

Key techniques:
- Branch-free patterns: copysign+max replaces if/else chains, enabling SIMD vectorization
- update_min3: f32::min/max sorting network replaces branchy 3-element insertion sort
- Malta diff copysign trick: `sv1 = v1 * copysign(1, v0)` unifies sign-dependent logic
- Fused single-pass: read data once, write multiple outputs (UHF + HF from same blur)
- Valgrind 3.18 doesn't support AVX-512; callgrind shows V3 but V4 runs natively

### Optimization session 3 (2026-03-08)

V-pass row-major restructure, mask copy elimination, psycho pass fusion, LF swap.

| Optimization | Instructions (512x512) | Reduction |
|-------------|----------------------|-----------|
| Baseline (post-session-2) | 13.36B | — |
| V-pass row-major + chunks_exact BCE | 10.68B | -20.1% (blur 5.69B→3.33B) |
| Mask copy elimination | ~10.6B | minor |
| Psycho pass fusion (HF/MF/UHF) | ~10.6B | minor |
| LF swap (mem::swap vs copy) | 10.96B* | -18% total |

*Final measurement slightly higher due to callgrind noise; real improvement ~18%.

Key technique: Restructured V-pass from column-major (x outer, kernel inner) to
row-major (kernel outer, x inner). This amortizes kernel weight splat across all
x positions and enables `chunks_exact(8)` for bounds-check-free SIMD. LLVM preserved
the row-major order, generating 2-way unrolled inner loops with memory-source FMA.

### Optimization session 2 (2026-03-08)

Non-transposing H+V blur, V-pass row pointer pre-collection, AVX-512 dispatch fix.

| Optimization | Instructions (flower_big 512x341) | Wall clock (512x512) |
|-------------|----------------------------------|---------------------|
| Baseline (post-session-1) | 758M | ~44ms |
| Non-transposing H+V blur | ~703M (-7.3%) | ~41ms |
| V-pass row pointer pre-collection | 522M (-25.8%) | ~39ms |
| AVX-512 dispatch fix | 522M (same, v4 at runtime) | 32ms (-17%) |

Key fix: butteraugli's Cargo.toml didn't forward `avx512` feature to archmage,
so `#[cfg(feature = "avx512")]` in the incant macro was always false. The v4
dispatch functions existed but were never compiled. Adding `avx512 = ["archmage/avx512",
"magetypes/avx512"]` as a default feature activated AVX-512 runtime dispatch.

Zen 4 note: AVX-512 uses 256-bit execution units (zmm split to 2×ymm μops),
so f32x16 doesn't improve throughput over 2×f32x8. But it helps through reduced
loop overhead (fewer iterations) and wider stores.

### Optimization session (2026-02-14)

Total instruction reduction: 14.16B → 8.60B (39.3%) on 512x512.

| Optimization | Before → After | Reduction |
|-------------|---------------|-----------|
| SIMD Malta (AVX2 f32x8) | 2.09B → 1.50B | -28% |
| Border convolution batch+zip | 1.64B → 0.58B | -64.6% |
| FMA + pre-sliced SIMD interior | 4.51B → 2.26B | -49.8% |
| Malta FMA + pattern dedup | 1.50B → 1.48B | -1.7% |
| Buffer pool (earlier commits) | 0.85B → 0.44B | -47.8% memset |
| blur_mirrored_5x5 (earlier) | — | -80.5% |

All optimizations are correctness-preserving: max 7e-6 difference vs unoptimized
(FMA rounding noise only).

### Key SIMD lessons

- `f32::mul_add` only compiles to FMA inside `#[rite]`/`#[arcane]` contexts. Outside
  them it calls `fmaf` library function — 12% slower than no FMA at all.
- Pre-slicing for bounds check elimination: create one validated slice covering all
  SIMD loads in a chunk, then subslice within it.
- `iter().zip()` eliminates per-element bounds checks vs indexed access.
- Malta HF patterns 13-16 have identical offsets to 8,7,6,5. Cache `sum*sum` and
  reuse at the original accumulation positions (not `2*sum*sum` — different FP result).
- **archmage feature gates**: `incant!` wraps v4 code in `#[cfg(feature = "avx512")]`
  which checks the CONSUMING crate's features, not archmage's. Must forward feature.
