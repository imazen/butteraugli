# Safe-performance parity audit (2026-12-11/12)

Measures the `perf/safe-parity` branch (safe-only implementation, FIR FMA-latency
interleaving, conditional cache-alias stride padding) against both main variants:
`baa8655` default features ("main-safe") and `baa8655 --features unsafe-performance`
("main-unsafe"). Scores, p-norms and diffmaps are bit-identical across all three
builds; see the exactness evidence at the end.

## Provenance and methodology

- Host: dedicated quiet benchmark machine, AMD Ryzen 9 5900XT (16 cores / 32 threads, Zen 3, AVX2 runtime
  dispatch), Linux 7.0.0-31-generic, load ~0.5 before the run.
- rustc 1.99.1, default release profile, thin LTO per workspace config, **no**
  `target-cpu=native` (empty RUSTFLAGS), identical harness source for all variants.
- Harness: `butteraugli/examples/bench.rs <w> <h> <iters> one-shot` — one warmup
  call, then timed one-shot `butteraugli()` calls, synthetic gradient pair.
- Single-thread: `RAYON_NUM_THREADS=1 taskset -c 31`. Rayon: default global pool
  (32 workers), matching normal library use.
- Three rounds per cell with rotated variant order per round
  (safe/unsafe/branch, unsafe/branch/safe, branch/safe/unsafe) to cancel
  ordering and thermal drift. Raw rows: [safe_parity_2026-12-11.csv](safe_parity_2026-12-11.csv).
- Iterations per timed run: 512² single 10 / rayon 20; 1920×1080 single 5 / rayon 8;
  2048² single 3 / rayon 4; 4096² single 1 / rayon 2.

## Results — median ms per one-shot iteration (lower is better)

| mode   | size       | main-safe | main-unsafe | branch  | branch vs unsafe | branch vs safe |
|--------|------------|----------:|------------:|--------:|-----------------:|---------------:|
| single | 512×512    |     46.57 |       43.27 |   37.96 |     **−12.3%**   |     **−18.5%** |
| single | 1920×1080  |    366.92 |      325.54 |  306.90 |      **−5.7%**   |     **−16.4%** |
| single | 2048×2048  |   1090.44 |     1010.07 |  746.48 |     **−26.1%**   |     **−31.5%** |
| single | 4096×4096  |   5506.46 |     5275.45 | 3496.35 |     **−33.7%**   |     **−36.5%** |
| rayon  | 512×512    |     28.17 |       21.96 |   20.43 |      **−7.0%**   |     **−27.5%** |
| rayon  | 1920×1080  |    214.80 |      190.61 | 211.82  |     **+11.1%** ⚠ |       −1.4%    |
| rayon  | 2048×2048  |    540.23 |      494.13 |  493.58 |       **±0.0%**  |      **−8.6%** |
| rayon  | 4096×4096  |   2300.67 |     2278.85 | 2031.92 |     **−10.8%**   |     **−11.7%** |

Per-round spread was small except where noted: rayon 1920×1080 branch rounds were
207.25/211.82/213.29 ms vs main-unsafe 189.73/190.61/192.62 ms — consistent, not
noise. Rayon 512² has one branch outlier (27.48 ms round 2); the other rounds are
20.18/20.43 ms.

## Verdict

Seven of eight cells meet or beat the unsafe build, most by large margins. One
residual: **rayon at 1920×1080 is ~11% (≈20 ms/iteration) slower than
main-unsafe**, though still slightly faster than today's default main-safe build.

## Root cause of the 1920×1080 rayon residual

`perf record` on the branch at that size (rayon, 16 threads, 5157 samples)
attributes **12.60% of cycles to `__memset_avx2_unaligned_erms`** — user-space
zero-initialization of freshly allocated scratch planes — plus 3.61% to the
kernel's `kernel_init_pages` zeroing fresh page frames. `unsafe-performance`
skips the user-space initialization with `Vec::set_len` because the planes are
fully overwritten before any read. In safe Rust the write happens twice per
plane (zero-fill, then compute overwrite). Supporting evidence:

- heaptrack at 1920×1080: per one-shot call, ~46 full-plane (8.29 MB) and
  ~40 half-plane (2.07 MB) pooled scratch allocations — roughly 470 MB of
  zero-filled scratch per iteration — peak heap ~380 MB.
- `MALLOC_MMAP_THRESHOLD=200000000` (force fresh zero-page mmaps instead of
  heap reuse) does **not** close the gap — branch 209–213 ms with and without —
  so the cost is intrinsic userspace zero-fill, not glibc heap-reuse policy.
- The gap appears only where no other win masks it: at 2048²/4096² the
  cache-alias stride padding and the FIR interleaving wins are large enough to
  reach parity or better despite the same zero-fill cost; at 1920×1080 (not
  alias-prone) nothing masks it, and only in rayon mode, where FMA-bound compute
  is already parallelized and memory traffic dominates the critical path.

### Rejected mitigation experiments (all bit-exact, measured on the benchmark host)

| experiment | result |
|---|---|
| Fewer independent FIR accumulators (4 instead of 8 per row group) | slightly worse single-thread, no rayon change — rejected |
| Row-paired vertical convolution (load each input row once for two output rows) | −4–5% single-thread, no rayon improvement — does not close the residual; adds a large AVX2-only code path, rejected as out of scope |
| Configure one-shot pools with large retention budgets | much worse (cache-cold reuse) — rejected |
| Write blur output directly into pre-owned planes (`blur_into`) | much worse single-thread (disturbs pool recirculation/layout) — rejected |
| Parallel zero-fill via rayon `collect` | no rayon gain, slight single gain — rejected |
| Push-based subsample construction (skip one zero-fill pass) | ~1% — within noise, rejected as not worth diff churn |

### Options for closing the residual (future work, out of scope here)

1. **Strip/streaming frequency separation** — process images in horizontal strips
   so scratch planes become small ring buffers. This is the only safe-Rust way to
   eliminate most first-touch zero-fill: total scratch bytes drop by an order of
   magnitude, and the write-once/overwrite duplication shrinks proportionally.
   Large architectural change; must preserve exact row-window arithmetic.
2. **Fused separable blur** — fuse horizontal+vertical passes over tiles so the
   full-plane temp disappears; same bit-exactness constraints, moderate complexity.
3. Accept the residual: the safe build is faster than today's unsafe build in
   7 of 8 measured cells and never slower than today's default safe build.

## Bit-exactness evidence

- `tests/exact_numerics.rs::fast_outputs_match_frozen_main_bits` pins score,
  p-norm-3 and diffmap hashes frozen from `baa8655` for 16×16, 17×19, 65×49,
  96×49, 97×49, 160×49, 161×49 inputs, separately per SIMD tier where the tiers
  differ on main itself (v4 pins differ at the two smallest sizes). The wide
  cases cover the independent-lane convolution groups and odd-width tails.
- Full feature matrix (`default`, `linear-planes`, `iir-blur`, `corpus-tests`,
  `zenpsy`, `zenpsy,jxl-xyb,linear-planes`, `internals`, doctests) green on the
  exact benchmarked commit, including reference/cross-arch/strip/linear-planes
  parity suites unchanged.
