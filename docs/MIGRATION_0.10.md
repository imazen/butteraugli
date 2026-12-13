# butteraugli 0.10.0 — breaking release: consumer inventory and migration

Status: **0.10.0 is breaking.** It ships everything prepared for the
never-published 0.9.4 line (which was skipped) plus the breaking changes below.
This document is the consumer-facing inventory of what breaks, what each
consumer must do, and the (still optional) `linear-planes` migration
proposals.

Audited at butteraugli 0.10.0 candidate line, 2026-12-13. Consumer
call sites re-verified read-only against the branches listed in §2.4.

## 0. What breaks, and the required actions

| break | who is affected | required action |
|---|---|---|
| `unsafe-performance` feature removed | callers listing it in `features` | delete the feature name. The crate now unconditionally forbids unsafe code. |
| `forbid-unsafe` feature removed | nobody — it only ever existed in the unpublished 0.9.4 line | — |
| `internals` feature removed | nobody external (audit §1.1) | use `linear-planes` or the default planar API |
| `compare*` honours `compute_diffmap = false` | callers reading `result.diffmap` without opting in | set `.with_compute_diffmap(true)` — see §2 |
| `imgref` + `rgb` moved behind default-on `imgref` feature | **only** `default-features = false` callers using `ImgRef`/`RGB` APIs, root `Img`/`RGB` re-exports, or `result.diffmap` | add `"imgref"` to `features`, or use the slice+stride `ButteraugliReference` API + `diffmap_data()`/`into_diffmap_vec()` — see §7 |

None of these breaks changes a single score or diffmap pixel.

## 1. What consumers actually import today

The consumer audit checked imports and Cargo feature declarations in
`jxl-encoder`, `zenmetrics` and `zenpipe`.

### 1.1 The headline finding: nobody enables `internals`

**No consumer of this crate enables the `internals` cargo feature.** The only
`butteraugli = { ..., features = ["internals"] }` in any of the three repos is
in this repository's own `butteraugli-bench/Cargo.toml`, which uses it to reach
`blur::`, `malta::` and `image::` for the per-kernel tier benchmarks.

The `internals` mentions in `zenmetrics` are a *different feature with the same
name*: `butteraugli-gpu` (`zenmetrics/crates/butteraugli-gpu`) declares its own
`internals` feature that exposes `compute_with_reference_from_linear_planes`,
and `zenmetrics-api` / `zenmetrics-cli` / `jxl-encoder` enable
**`butteraugli-gpu/internals`**, never `butteraugli/internals`. The
linear-planes API those crates care about
(`set_reference_from_linear_planes` / `compute_from_linear_planes` / the
multi-resolution strip walker of zenmetrics#47) is `butteraugli-gpu`'s GPU
surface; on the CPU side the equivalent has always been public in the default
surface (`ButteraugliReference::new_linear_planar` +
`compare_linear_planar`).

Consequence: the CPU crate's seven `internals` modules (`blur`, `consts`,
`image`, `malta`, `mask`, `opsin`, `psycho` — 125 public items) have exactly
one consumer, and it is in-repo. Nothing outside pins them.

### 1.2 Dependency declarations

| repo | manifest | declaration | features |
|---|---|---|---|
| jxl-encoder | `jxl-encoder/Cargo.toml` | `butteraugli = { version = "0.9", optional = true }` | default |
| jxl-encoder | `Cargo.toml` (workspace `[patch]`) | `butteraugli = { path = "../../butteraugli/butteraugli" }` | — |
| jxl-encoder | `zenjxl-tuning-runner/Cargo.toml` | `butteraugli = { version = "0.9.2", optional = true }` | default |
| zenmetrics | `Cargo.toml` (workspace dep) | `butteraugli = { version = "0.9.4" }` | default |
| zenmetrics | `Cargo.toml` (`[patch.crates-io]`) | `butteraugli = { path = "../../butteraugli/butteraugli" }` | — |
| zenmetrics | `crates/zenmetrics-api/Cargo.toml` | `butteraugli = { workspace = true, optional = true }` | default |
| zenmetrics | `crates/zenmetrics-orchestrator/Cargo.toml` | `butteraugli = { workspace = true, optional = true }` | default |
| zenmetrics | `crates/zenmetrics-cli/Cargo.toml` | `butteraugli = { version = "0.9.2", optional = true }` | default |
| zenmetrics | `crates/butteraugli-gpu/Cargo.toml` | `butteraugli = { workspace = true }` (**dev**-dependency) | default |
| zenmetrics | `benchmarks/heaptrack/drivers/cpu_profile/Cargo.toml` | `butteraugli = { path = "../../../../../../butteraugli/butteraugli" }` | default |
| zenpipe | — | **no dependency on butteraugli** | — |

`zenmetrics`'s workspace dep already pins `0.9.4`, which does not exist on
crates.io — that pin resolves only through the `[patch.crates-io]` path entry.
Update the requirement to `0.10` before removing that patch.

### 1.3 Items imported

Every item below is in the **default** (non-feature) surface of 0.9.3 and
0.9.4. The list is exhaustive across both repos.

| item | used by |
|---|---|
| `butteraugli()` | jxl-encoder (`src/api_tests.rs`, `tests/it/clic2025.rs`, `zenjxl-tuning-runner/src/metrics.rs`), zenmetrics (`zenmetrics-api/src/cpu_dispatch.rs`, `zenmetrics-orchestrator/src/cpu_adapter.rs`, `zenmetrics-cli/src/jobexec.rs`, `butteraugli-gpu` examples/tests, heaptrack drivers) |
| `butteraugli_linear()` | jxl-encoder (≈100 `examples/*.rs`, `src/vardct/tile_distmap.rs`, several `tests/it/*.rs`), zenmetrics (`cpu_dispatch.rs`, `jobexec.rs`) |
| `butteraugli_strip()` | zenmetrics (`cpu_adapter.rs`, heaptrack drivers, `butteraugli-gpu/examples/strip_drift_corpus.rs`) |
| `srgb_to_linear()` | jxl-encoder (≈60 examples) |
| `ButteraugliParams` + `new` / `with_intensity_target` / `with_hf_asymmetry` / `with_compute_diffmap` / `default` | both repos, everywhere |
| `ButteraugliResult::{score, pnorm_3, diffmap}` | both repos |
| `ButteraugliReference::new` | zenmetrics (`cpu_dispatch.rs:678`, `cpu_adapter.rs:482`) |
| `ButteraugliReference::new_linear_planar` | jxl-encoder (`src/vardct/perceptual_backend.rs:604`, `examples/w44_111_metric_divergence.rs`) |
| `ButteraugliReference::compare_linear_planar` | jxl-encoder (`perceptual_backend.rs`, `JXL_W44_B7_DISABLE` A/B path) |
| `ButteraugliReference::compare_linear_planar_into` | jxl-encoder (`perceptual_backend.rs`, production buttloop path) |
| `ButteraugliReference::estimated_reference_bytes` | jxl-encoder (`src/vardct/perceptual_loop.rs`, `tests/it/alloc_budget.rs`) |
| `RGB8` re-export | jxl-encoder (`zenjxl-tuning-runner/src/metrics.rs`) |

No consumer touches `blur::`, `consts::`, `image::`, `malta::`, `mask::`,
`opsin::` or `psycho::`.

---

## 2. What consumers must do for 0.10.0

### 2.1 Version requirement

All version pins need bumping: `0.9` / `0.9.2` / `0.9.4` → `0.10`. The
`zenmetrics` workspace pin of the never-published `0.9.4` resolves unpatched
only once `0.10` is on crates.io **and** the pin is raised to `0.10` — the
`[patch.crates-io]` path entry stays necessary until then.

### 2.2 Feature flags

Delete `unsafe-performance` / `forbid-unsafe` / `internals` from any
`features` list. The 2026-12-12 static check of the jxl-encoder adaptive-RDO
branches (§2.4) found none of them enabling any of the three — the hits for
`internals` in those repos are `butteraugli-gpu`'s own same-named feature and
jxl-encoder's internal `__internals`, both unrelated to this crate.

If a consumer disables default features (`default-features = false`) and still
calls the `ImgRef`/`RGB` APIs (`butteraugli()`, `butteraugli_linear()`,
`butteraugli_strip()`, `from_srgb`, `compare_srgb`, `*_imgref`,
`*_linear_planes_with*`, root `Img`/`RGB` re-exports, or `result.diffmap`), add
`"imgref"` to `features`. Default-features consumers (including `jxl-encoder`
and `zenmetrics`) get `imgref` automatically — see §7.

### 2.3 `compute_diffmap` audit

Anywhere a warm `ButteraugliReference` comparison's `diffmap` is read, the
params must opt in. Every consumer site already does (§5) — but any *new*
call site written against the old always-`Some` behaviour will silently get
`None`. The failure mode is loud at runtime (`None` unwrap / missing heatmap),
not silent numeric corruption.

### 2.4 Verified jxl-encoder upgrade

Raise the `butteraugli` requirements in `jxl-encoder/Cargo.toml` and
`zenjxl-tuning-runner/Cargo.toml` to `0.10`. Point the workspace patch at the
same candidate revision until the crate is published, then remove the patch.
Five revisions built successfully and produced byte-identical encodes on
three inputs each against their previous pin.

### 2.5 What 0.10.0 adds beyond the breaks

Everything prepared for the 0.9.4 line ships here: the `linear-planes`
feature, `compare_linear_planar_with_stop`, memory introspection and scratch
budgets, the warm-ref peak-heap fix, cancellation polling, the optional
`zenpsy` adapter (crates.io `zenpsy-api` 0.1 frames over `zenpixels` 0.6) and
the `jxl-xyb` bridge, plus the safe-parity performance rework — same or better
than the `baa8655` `unsafe-performance` build in 7 of 8 benchmark cells, with the
remaining cell (rayon 1920x1080 one-shot) documented in
`benchmarks/safe_parity_2026-12-11.md`. Scores are bit-identical throughout.

Two things, both additive, came in with the 0.9.4 line specifically:

1. **`ButteraugliReference::compare_linear_planar_with_stop`** — in the default
   surface. Completes the `*_with_stop` family; the planar path was the only
   compare method without a cancellable variant.
2. **The `linear-planes` cargo feature** — off by default. Enables
   `butteraugli::linear_planes`, a six-type documented API over the same code
   paths: `LinearPlanes`, `LinearColorSpace`, `Resolution`, `Walk` /
   `StripMode`, `ScorerBuilder` / `Scorer`, `Scores`.

Scores from `linear_planes` are **bit-identical** to the equivalent default-API
calls; `butteraugli/tests/linear_planes_parity.rs` asserts that with
`assert_eq!` on `f64` (no tolerance), including pixel-for-pixel diffmap
equality, across default params, padded stride, single-scale, HDR intensity
target, and both strip variants.

---

## 3. Proposed migration — `jxl-encoder`

The only call site where the new API buys anything is
`jxl-encoder/jxl-encoder/src/vardct/perceptual_backend.rs`
(`CpuButteraugliBackend`). What it gains: input validation moves to a typed
constructor that names the colour space and checks stride/finiteness once, and
the `padded_width` stride stops being an untyped `usize` threaded through the
trait.

**Required first:** enable the feature.

```diff
--- a/jxl-encoder/Cargo.toml
+++ b/jxl-encoder/Cargo.toml
-butteraugli = { version = "0.9", optional = true }
+butteraugli = { version = "0.10", optional = true, features = ["linear-planes"] }
```

### 3.1 `set_reference`

```diff
--- a/jxl-encoder/src/vardct/perceptual_backend.rs
+++ b/jxl-encoder/src/vardct/perceptual_backend.rs
     fn set_reference(
         &mut self,
         ref_r: &[f32],
         ref_g: &[f32],
         ref_b: &[f32],
         width: usize,
         height: usize,
     ) -> Result<()> {
-        let r = butteraugli::ButteraugliReference::new_linear_planar(
-            ref_r,
-            ref_g,
-            ref_b,
-            width,
-            height,
-            width, // tight stride
-            self.params.clone(),
-        )
-        .map_err(|e| crate::error::Error::InvalidInput(format!("butteraugli reference: {e}")))?;
-        self.reference = Some(r);
+        use butteraugli::linear_planes::{LinearPlanes, Scorer};
+        // Tight stride by the trait contract (`set_reference` takes no stride).
+        let planes = LinearPlanes::new(ref_r, ref_g, ref_b, width, height)
+            .map_err(|e| crate::error::Error::InvalidInput(format!("butteraugli reference: {e}")))?;
+        let scorer = Scorer::builder()
+            .with_intensity_target(self.params.intensity_target())
+            .with_hf_asymmetry(self.params.hf_asymmetry())
+            .with_xmul(self.params.xmul())
+            .with_diffmap(true) // the buttloop always needs the per-block diffmap
+            .build(&planes)
+            .map_err(|e| crate::error::Error::InvalidInput(format!("butteraugli reference: {e}")))?;
+        self.reference = Some(scorer);
         Ok(())
     }
```

and the field type:

```diff
-    reference: Option<butteraugli::ButteraugliReference>,
+    reference: Option<butteraugli::linear_planes::Scorer>,
```

### 3.2 `compare_with_reference` — wrap the distorted planes once

The `JXL_W44_B7_DISABLE` A/B branch comes *before* the production path in the
function body, and both need the wrapped planes, so build them once above the
branch — right after the `self.reference` lookup:

```diff
         let bref = self
             .reference
             .as_ref()
             .ok_or_else(|| crate::error::Error::InvalidInput("CPU backend: no reference".into()))?;
+        let dist = butteraugli::linear_planes::LinearPlanes::with_stride(
+            dist_r, dist_g, dist_b, width, height, padded_width,
+        )
+        .map_err(|e| crate::error::Error::InvalidInput(format!("butteraugli compare: {e}")))?;
```

Then the production path becomes:

```diff
-        let (score, _pnorm_3) = bref
-            .compare_linear_planar_into(dist_r, dist_g, dist_b, padded_width, diffmap_out)
-            .map_err(|e| crate::error::Error::InvalidInput(format!("butteraugli compare: {e}")))?;
+        let score = bref
+            .score_into(&dist, diffmap_out)
+            .map_err(|e| crate::error::Error::InvalidInput(format!("butteraugli compare: {e}")))?
+            .max_norm;
         debug_assert_eq!(diffmap_out.len(), width * height);
```

Note that `padded_width` is the distorted side's stride; the reference was
built tight (`stride == width`) in `set_reference`. `Scorer` only requires the
two to agree on `width`/`height`, not on stride, so this is correct — and it is
covered by `whole_image_matches_reference_api_padded_stride` in the parity
suite.

### 3.3 `compare_with_reference` — the `JXL_W44_B7_DISABLE` A/B path

```diff
-            let r = bref
-                .compare_linear_planar(dist_r, dist_g, dist_b, padded_width)
-                .map_err(|e| { ... })?;
-            let dm = r.diffmap.ok_or_else(|| { ... })?;
-            let buf = dm.into_buf();
+            let scores = bref
+                .score(&dist)
+                .map_err(|e| { ... })?;
+            let dm = scores.diffmap.ok_or_else(|| { ... })?;
+            let buf = dm.into_buf();
             debug_assert_eq!(buf.len(), width * height);
             *diffmap_out = buf;
-            return Ok(BackendCompareResult { score: r.score });
+            return Ok(BackendCompareResult { score: scores.max_norm });
```

Note that as of 0.10.0 the default API's `ButteraugliReference::compare_*`
also honours `compute_diffmap` (§5), so both surfaces behave the same way:
`None` unless opted in. Any call site relying on the pre-0.10 always-`Some`
behaviour without `.with_compute_diffmap(true)` gets `None` now — the
`set_reference` diff above opts in, which the buttloop requires.

### 3.4 What must NOT change

- `ButteraugliReference::estimated_reference_bytes(w, h, &params)` in
  `perceptual_loop.rs` / `tests/it/alloc_budget.rs`. `Scorer` has
  `reference_bytes(&self)` (post-construction) but there is no pre-construction
  estimate on the new type; keep using `estimated_reference_bytes`. Both types
  size the same precompute, so the budget check stays valid.
- The ~100 `examples/*.rs` and `tests/it/*.rs` sites using
  `butteraugli_linear` / `butteraugli` / `srgb_to_linear`. They take
  interleaved input; `linear_planes` is for planar callers and offers them
  nothing.
- `GpuButteraugliBackend`. It talks to `butteraugli-gpu`, not this crate.

**Expected result:** byte-identical encodes. The parity suite proves the score
path is unchanged; the diff above changes only how the arguments are packaged.
Validate with `tests/it/buttloop_target_parity.rs` and
`tests/it/zenjxl_regression_gate.rs` before landing.

---

## 4. Proposed migration — `zenmetrics`

**Recommendation: none.** Every zenmetrics call site takes interleaved
`ImgRef<RGB8>` or `&[u8]` sRGB — `cpu_dispatch.rs`, `cpu_adapter.rs`,
`jobexec.rs` all feed `butteraugli()`, `butteraugli_linear()`,
`butteraugli_strip()` or `ButteraugliReference::new()`. None of them holds
planar linear-light f32, so `linear-planes` would mean interleave→planar
conversion for no gain.

Two changes are worth making, both trivial:

```diff
--- a/crates/zenmetrics-cli/Cargo.toml
+++ b/crates/zenmetrics-cli/Cargo.toml
-butteraugli = { version = "0.9.2", optional = true }
+butteraugli = { workspace = true, optional = true }
```

`zenmetrics-cli` pins `0.9.2` directly instead of using the workspace dep at
`0.10`; cargo unifies them today only because the `[patch.crates-io]` path
entry overrides both. Once 0.10 is on crates.io, the workspace dep is the
honest declaration.

```diff
--- a/Cargo.toml
+++ b/Cargo.toml
 # butteraugli: the local sibling ... 
-butteraugli  = { path = "../../butteraugli/butteraugli" }
+# (drop the [patch.crates-io] entry once 0.10 is published)
```

`butteraugli-gpu`'s CPU-parity examples and tests (`parity_vs_cpu.rs`,
`parity_real_image.rs`, `diffmap_inspect.rs`, `strip_drift_corpus.rs`) compare
GPU output against `butteraugli::butteraugli()` on sRGB input. If any of those
is ever reworked to compare against the CPU on *linear planes* — which is what
`butteraugli_gpu::set_reference_from_linear_planes` actually consumes —
`linear_planes::Scorer` is the surface to use, and it removes the sRGB-u8
round-trip that currently accounts for the documented 0.02% GPU/CPU drift
(`perceptual_backend.rs` module docs, W44-RECON-DEEP/A7). That is a real
follow-up, not a migration.

---

## 5. `compute_diffmap` — resolved in 0.10.0

`ButteraugliResult::diffmap` is documented as "only present if
`compute_diffmap` was true". In 0.9.3 that held for the free functions but
**not** for the warm-reference methods: `ButteraugliReference::compare*` built
and returned `Some(diffmap)` unconditionally, so score-only callers paid for a
full `width * height * 4 B` allocation they never asked for.

**0.10.0 implements the documented contract.** `compare`, `compare_linear`,
`compare_srgb`, `compare_linear_imgref` and `compare_linear_planar` (plus
their `_with_stop` variants) now return `diffmap: None` when the flag is
false, and skip the full-resolution diffmap allocation entirely — the channel
combination reduces row-by-row instead. Scores and `pnorm_3` are bit-identical
to the diffmap-producing calls in both numerics modes
(`tests/diffmap_contract.rs`). The map-producing buffer/lending variants
(`compare_linear_planar_into`, `compare_linear_planes_with*`,
`compare_region_linear_planes_with*`) still always produce a map — lending a
map is their purpose.

**Required consumer action:** anywhere a `ButteraugliReference` is built and
`result.diffmap` is read, `.with_compute_diffmap(true)` must be set on the
params. Audit of the adaptive-RDO consumer branches (2026-12-12, read-only):
every diffmap consumer already sets it —
`perceptual_backend.rs` (2 sites), `ssim2_rdo.rs`, `tile_distmap.rs` — so no
jxl-encoder call site needs a code change, only the version bump in §2.4.

---

## 6. `internals` — removed in 0.10.0

`internals` is gone, along with the seven implementation-detail modules it
exported (`blur`, `consts`, `image`, `malta`, `mask`, `opsin`, `psycho` — ~125
public items). The audit in §1.1 found zero external consumers; the only
in-repo consumer (`butteraugli-bench`) now uses a `#[doc(hidden)]`
crate-private `__bench` surface that is not part of the public API and carries
no compatibility promise.

If you are reaching for `internals` to score planar linear-light data, use
`linear-planes` instead — that is the entire reason it exists.

---

## 7. Optional default-on `imgref` feature (`default-features = false`)

In 0.10.0, `imgref` and `rgb` become optional dependencies gated behind a
default-on `imgref` feature (`default = ["rayon", "avx512", "imgref"]`). Crate
internals use crate-owned strided views, so disabling default features removes
both `imgref` and `rgb` from the dependency graph completely.

**Who is affected:**

- **Default-features callers** (every audited `jxl-encoder` and `zenmetrics`
  manifest in §1.2): **no change required.** All `ImgRef`/`RGB` functions,
  methods, struct fields, and root re-exports remain available by default.
- **`default-features = false` callers using `ImgRef`/`RGB` APIs:** add
  `"imgref"` to your `features` list:

```toml
# Before (0.9.x, if you disabled rayon/avx512 via default-features = false):
butteraugli = { version = "0.9", default-features = false }

# After (0.10.0, to keep butteraugli()/ImgRef/RGB8/result.diffmap):
butteraugli = { version = "0.10", default-features = false, features = ["imgref"] }
```

- **`default-features = false` callers that want zero `imgref`/`rgb` deps:**
  use the unconditional slice+stride API (`ButteraugliReference::new`,
  `compare`, `new_linear`, `compare_linear`, `new_linear_planar`,
  `compare_linear_planar*`, `compare_*strip*`), `linear-planes`, `jxl-xyb`, or
  `zenpsy`, and access diffmaps via `result.diffmap_data()`,
  `result.diffmap_dimensions()`, or `result.into_diffmap_vec()` (available in
  all feature configurations, alongside `result.pnorm(p)`).
