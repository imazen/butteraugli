//! Closed-form, per-phase heap memory accounting for butteraugli.
//!
//! Single source of truth shared by:
//! - [`crate::ButteraugliReference::estimated_reference_bytes`]
//! - [`crate::ButteraugliReference::estimated_planar_peak_bytes`]
//! - The optional `zenpsy` resource planner (`ButteraugliMetric`,
//!   `PreparedButteraugli`, `ButteraugliRegion`).
//!
//! All byte counts derive directly from the crate's actual allocation
//! schedule: `checked_aligned_stride` row padding (including cache-alias
//! avoidance at multiples of 256 pixels), Malta's `(w+8)×(h+8)` border-padded
//! planes, `BufferPool` exact-shape vs `reuse_padding` (`<= needed + needed/8`)
//! reuse rules, `automatic_scratch_cache_bytes`, `MIN_PIXELS_FOR_BLUR_PARALLEL`,
//! the 6-branch Malta join tree, and `LibjxlExact` vs `Fast` staging order.

use crate::ButteraugliParams;
use crate::diff::MIN_SIZE_FOR_SUBSAMPLE;
use crate::image::{
    MAX_CONFIGURED_POOL_BUFFERS, MAX_POOL_BUFFERS, automatic_scratch_cache_bytes,
    checked_aligned_stride, padded_plane_bytes,
};

/// Minimum pixel count (`w * h`) at which frequency-separation blurs run in
/// parallel across channels (`psycho.rs: MIN_PIXELS_FOR_BLUR_PARALLEL`).
const MIN_PIXELS_FOR_BLUR_PARALLEL: u64 = 768 * 768;

/// Maximum concurrent Malta filter branches per resolution scale.
#[cfg(feature = "zenpsy")]
const MAX_SCALE_THREADS: u16 = if cfg!(feature = "rayon") { 6 } else { 1 };

/// Maximum concurrent Malta filter branches across both scales when
/// `join_scales` runs full-res and half-res concurrently (up to 6 each).
const MAX_DUAL_SCALE_THREADS: u16 = if cfg!(feature = "rayon") { 12 } else { 1 };

/// Heap bytes of one frozen `Arc<Vec<f32>>` header (`ArcInner`: strong + weak
/// atomic counts + `Vec<f32>` header).
const ARC_VEC_HEADER_BYTES: u64 = (2 * size_of::<usize>() + size_of::<Vec<f32>>()) as u64;

/// Heap bytes allocated by `std::sync::Mutex` on first lock (`BufferPool` holds
/// one `Mutex<Vec<Vec<f32>>>`). On Apple platforms `std`'s pthread mutex boxes a
/// 64-byte `pthread_mutex_t`; Linux futex, Windows SRWLOCK, and WASM are inline.
#[cfg(target_vendor = "apple")]
const MUTEX_HEAP_BYTES: u64 = 64;
#[cfg(not(target_vendor = "apple"))]
const MUTEX_HEAP_BYTES: u64 = 0;

/// Heap bytes reserved by `BufferPool::configure(Some(_))` for the pool's
/// `Vec<Vec<f32>>` descriptor array.
pub(crate) const CONFIGURED_POOL_TABLE_BYTES: u64 =
    (MAX_CONFIGURED_POOL_BUFFERS * size_of::<Vec<f32>>()) as u64;

/// Heap bytes of an unconfigured construction pool's `Vec<Vec<f32>>` table.
const DEFAULT_POOL_TABLE_BYTES: u64 = (MAX_POOL_BUFFERS * size_of::<Vec<f32>>()) as u64;

/// Small upper-bound allowance for `exact::blur`'s 1D Gaussian kernel vectors
/// (`kernel` + scaled `sk`, max sigma ≈ 7.15 -> radius 16 -> 33 floats × 2 = 264 B).
const EXACT_KERNEL_VEC_BYTES: u64 = 264;

/// Maximum heap bytes of an `Assessment` score vector (`2 × (ScoreSpec, f64)` +
/// transient `Vec<f64>` of length 2). Included in `eval_scratch` upper bounds
/// only on tiny images whose `row_buf` is smaller than this score metadata.
#[cfg(feature = "zenpsy")]
const SCORE_ASSESSMENT_SLACK_BYTES: u64 =
    (2 * size_of::<(zenpsy_api::ScoreSpec, f64)>() + 16) as u64;
#[cfg(not(feature = "zenpsy"))]
const SCORE_ASSESSMENT_SLACK_BYTES: u64 = 256;

/// Whether `blur_mirrored_5x5_stop` falls back to the transposing scalar kernel
/// (`blur_mirrored_5x5_scalar`), which allocates a `height × width` temporary.
#[inline]
pub(crate) fn uses_transposed_blur() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use archmage::SimdToken;
        archmage::X64V3Token::summon().is_none()
    }
    #[cfg(target_arch = "aarch64")]
    {
        false
    }
    #[cfg(target_arch = "wasm32")]
    {
        !cfg!(target_feature = "simd128")
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    )))]
    {
        true
    }
}

/// Default rayon thread pool size without initializing the global pool.
#[cfg(any(feature = "zenpsy", feature = "rayon"))]
#[cfg_attr(not(feature = "zenpsy"), allow(dead_code))]
pub(crate) fn default_pool_threads() -> usize {
    #[cfg(feature = "rayon")]
    {
        let configured = std::env::var("RAYON_NUM_THREADS")
            .ok()
            .and_then(|val| val.parse::<usize>().ok())
            .or_else(|| {
                std::env::var("RAYON_RS_NUM_CPUS")
                    .ok()
                    .and_then(|val| val.parse::<usize>().ok())
            });
        configured
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism().map_or(1, core::num::NonZeroUsize::get)
            })
            .min(rayon::max_num_threads())
    }
    #[cfg(not(feature = "rayon"))]
    {
        1
    }
}

/// Resolve `(est_threads, bound_threads)` for `EvalOpts::max_threads`, matching
/// `crate::diff::with_thread_ceiling` (which runs serially whenever the active
/// rayon pool exceeds `max_threads`).
///
/// - `est_threads`: expected active worker parallelism on the default pool.
/// - `bound_threads`: worst-case active worker parallelism (including callers
///   executing inside a custom `rayon::ThreadPool` sized `<= max_threads`).
#[cfg(feature = "zenpsy")]
pub(crate) fn resolve_threads(max_threads: Option<core::num::NonZeroUsize>) -> (u16, u16) {
    if !cfg!(feature = "rayon") {
        return (1, 1);
    }
    let scale_max = MAX_SCALE_THREADS as usize;
    let dual_max = MAX_DUAL_SCALE_THREADS as usize;
    let pool = default_pool_threads();
    if let Some(cap) = max_threads {
        let c = cap.get();
        if c == 1 {
            (1, 1)
        } else {
            let est = if c < pool {
                1
            } else {
                pool.min(c).min(scale_max)
            };
            let bnd = c.min(dual_max);
            (est as u16, bnd as u16)
        }
    } else {
        let est = pool.min(scale_max).max(1) as u16;
        (est, MAX_DUAL_SCALE_THREADS)
    }
}

/// One-time process-global heap initialization (`context_init`).
///
/// Butteraugli's own sRGB lookup tables live in `.bss` (`LazyLock<[f32; 256]>`),
/// using 0 heap bytes. When `rayon` is enabled and `max_threads` does not force
/// serial execution before pool creation, the first call lazily creates rayon's
/// global thread pool registry (`~5 KiB + 7.15 KiB * pool_threads`).
#[cfg(feature = "zenpsy")]
pub(crate) fn context_init_bytes(max_threads: Option<core::num::NonZeroUsize>) -> (u64, u64, bool) {
    #[cfg(feature = "rayon")]
    {
        let threads = default_pool_threads();
        if max_threads.is_some_and(|n| n.get() == 1 || n.get() < threads) {
            return (0, 0, true);
        }
        let threads = threads as u64;
        let est = 5_000u64.saturating_add(7_150u64.saturating_mul(threads));
        let bnd = 8_192u64.saturating_add(8_192u64.saturating_mul(threads));
        (est, bnd, false)
    }
    #[cfg(not(feature = "rayon"))]
    {
        let _ = max_threads;
        (0, 0, true)
    }
}

/// Checked aligned stride in `u64` matching `crate::image::checked_aligned_stride`.
#[inline]
fn aligned_stride_u64(w: u64) -> Option<u64> {
    if w == 0 {
        return Some(0);
    }
    let units = w.div_ceil(16);
    units
        .checked_add(u64::from(units.is_multiple_of(16)))?
        .checked_mul(16)
}

#[inline]
fn plane_bytes_u64(w: u64, h: u64) -> Option<u64> {
    aligned_stride_u64(w)?.checked_mul(h)?.checked_mul(4)
}

#[inline]
fn malta_bytes_u64(w: u64, h: u64) -> Option<u64> {
    let pw = w.checked_add(8)?;
    let ph = h.checked_add(8)?;
    aligned_stride_u64(pw)?.checked_mul(ph)?.checked_mul(4)
}

#[inline]
fn transposed_bytes_u64(w: u64, h: u64) -> Option<u64> {
    aligned_stride_u64(h)?.checked_mul(w)?.checked_mul(4)
}

#[inline]
fn padded_plane_bytes_u64(w: u64, h: u64) -> Option<u64> {
    let pw = w.checked_add(8)?;
    let ph = h.checked_add(8)?;
    let rows = aligned_stride_u64(pw)?.checked_mul(ph)?;
    let transposed = aligned_stride_u64(ph)?.checked_mul(pw)?;
    rows.max(transposed).checked_mul(4)
}

#[inline]
fn automatic_cache_bytes_u64(w: u64, h: u64) -> Option<u64> {
    Some(
        padded_plane_bytes_u64(w, h)?
            .saturating_mul(24)
            .min(256 * 1024 * 1024),
    )
}

/// Per-scale byte geometry for one resolution level.
#[derive(Clone, Copy, Debug)]
struct ScaleGeom {
    w: u64,
    px: u64,
    /// Aligned `ImageF` plane bytes (`aligned_stride(w) * h * 4`).
    pf: u64,
    /// Malta border-padded `ImageF` bytes (`aligned_stride(w+8) * (h+8) * 4`).
    mf: u64,
    /// Transposed `ImageF` bytes (`aligned_stride(h) * w * 4`), only allocated
    /// by `blur_mirrored_5x5_scalar`.
    pt: u64,
    /// Whether `BufferPool::take` with `reuse_padding = true` can satisfy a
    /// `pf` request using a cached `mf` buffer (`mf <= pf + pf / 8`).
    reuse_malta_as_pf: bool,
}

impl ScaleGeom {
    fn new(w: u64, h: u64) -> Option<Self> {
        let px = w.checked_mul(h)?;
        let pf = plane_bytes_u64(w, h)?;
        let mf = malta_bytes_u64(w, h)?;
        let pt = transposed_bytes_u64(w, h)?;
        // Mirror `BufferPool::take`: `needed + needed / 8` in elements (`f32`).
        let pf_elems = pf / 4;
        let mf_elems = mf / 4;
        let reuse_malta_as_pf = mf_elems <= pf_elems.saturating_add(pf_elems / 8);
        Some(Self {
            w,
            px,
            pf,
            mf,
            pt,
            reuse_malta_as_pf,
        })
    }

    /// Extra plane bytes held in pool if scalar transposed blur is active and
    /// produces a non-reusable shape.
    #[inline]
    fn scalar_transposed_extra(self, scalar: bool) -> u64 {
        if scalar && self.pt != self.pf {
            self.pt
        } else {
            0
        }
    }

    /// Peak working planes during reference preparation of this single scale
    /// beyond the 12 retained planes (`1 * pf` serial, `2 * pf` when parallel
    /// blur activates at `w * h >= 768 * 768`).
    #[inline]
    fn prepare_extra(self, parallel: bool, scalar: bool) -> Option<u64> {
        let blur_planes = if parallel && self.px >= MIN_PIXELS_FOR_BLUR_PARALLEL {
            2
        } else {
            1
        };
        let base = self.pf.checked_mul(blur_planes)?;
        base.checked_add(self.scalar_transposed_extra(scalar))
    }

    /// Single-scale evaluation peak (excluding `row_buf` and `sub` planes).
    fn eval_peak(
        self,
        exact: bool,
        threads: u16,
        pool_cap: u64,
        scalar: bool,
        typical: bool,
    ) -> Option<u64> {
        let t = u64::from(threads.clamp(1, 6));
        let core = if t == 1 {
            if exact {
                self.pf.checked_mul(16)?.checked_add(self.mf)?
            } else if pool_cap >= self.mf {
                let pf_cnt = if self.reuse_malta_as_pf { 15 } else { 16 };
                self.pf.checked_mul(pf_cnt)?.checked_add(self.mf)?
            } else {
                let malta = self.pf.checked_mul(14)?.checked_add(self.mf)?;
                let mask = self.pf.checked_mul(16)?;
                malta.max(mask)
            }
        } else {
            // Parallel Malta: 10 (ps2) + up to 6 outputs + t padded planes.
            // On smaller frames, Malta finishes faster than rayon can wake all
            // 6 workers; `typical` uses the measured work-stealing saturation
            // curve, while upper bounds always charge all `t` workers.
            let eff_t = if typical {
                let area_cap = if self.px < 3_000 {
                    1
                } else if self.px < 20_000 {
                    2
                } else if self.px < 60_000 {
                    3
                } else if self.px < 200_000 {
                    4
                } else {
                    5
                };
                t.min(area_cap)
            } else {
                t
            };
            if eff_t == 1 {
                // Single active worker on tiny parallel frames behaves like 1T.
                if exact {
                    self.pf.checked_mul(16)?.checked_add(self.mf)?
                } else if pool_cap >= self.mf {
                    let pf_cnt = if self.reuse_malta_as_pf { 15 } else { 16 };
                    self.pf.checked_mul(pf_cnt)?.checked_add(self.mf)?
                } else {
                    let malta = self.pf.checked_mul(14)?.checked_add(self.mf)?;
                    let mask = self.pf.checked_mul(16)?;
                    malta.max(mask)
                }
            } else {
                let pf_cnt = if typical && self.reuse_malta_as_pf && eff_t >= 5 {
                    16
                } else if typical && self.reuse_malta_as_pf && eff_t >= 3 {
                    15
                } else {
                    16
                };
                self.pf
                    .checked_mul(pf_cnt)?
                    .checked_add(self.mf.checked_mul(eff_t)?)?
            }
        };
        // On repeated warm calls (`warm2`), `reuse_padding` can promote cached
        // `mf` planes into `ps2`, causing Malta to allocate fresh `mf` planes
        // (`+min(t, pool_cap / mf) * (mf - pf)`).
        let promotion = if !typical && self.reuse_malta_as_pf && pool_cap >= self.mf {
            let slots = (pool_cap / self.mf).min(t);
            slots.checked_mul(self.mf.saturating_sub(self.pf))?
        } else {
            0
        };
        let extra_t = if scalar && self.pt != self.pf && (pool_cap >= self.pt || t > 1) {
            self.pt
        } else {
            0
        };
        core.checked_add(promotion)?.checked_add(extra_t)
    }
}

/// Complete geometry for a full-frame or region plan.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FrameGeom {
    full: ScaleGeom,
    half: Option<ScaleGeom>,
    /// Unaligned single-channel subsample plane bytes (`hw * hh * 4`), or `0`.
    sub_plane: u64,
    /// Whether `hw < aligned_stride(hw)`, preventing `pool` from reusing
    /// `sub_r/g/b` buffers as `ph` planes.
    sub_unaligned: bool,
    /// Effective pool byte budget (`min(budget, 48 * max_buf)`), where `budget`
    /// is computed from the cache owner's dimensions (frame dims for whole
    /// frames, parent dims for regions).
    pool_cap: u64,
    /// Raw configured budget clamped to `48 * owner_padded_plane_bytes`, used
    /// by `ButteraugliReference::estimated_planar_peak_bytes`.
    owner_configured_cap: u64,
    exact: bool,
    scalar: bool,
}

impl FrameGeom {
    /// Construct geometry for a whole frame (`w × h`).
    pub(crate) fn whole(w: u64, h: u64, params: &ButteraugliParams) -> Option<Self> {
        let has_half = !params.single_resolution()
            && w >= MIN_SIZE_FOR_SUBSAMPLE as u64
            && h >= MIN_SIZE_FOR_SUBSAMPLE as u64;
        Self::with_owner(w, h, has_half, w, h, params)
    }

    /// Construct geometry for a region (`w × h`) inheriting `has_half` and the
    /// automatic scratch-cache budget from its parent (`owner_w × owner_h`).
    #[cfg(feature = "zenpsy")]
    pub(crate) fn region(
        w: u64,
        h: u64,
        parent_has_half: bool,
        owner_w: u64,
        owner_h: u64,
        params: &ButteraugliParams,
    ) -> Option<Self> {
        Self::with_owner(w, h, parent_has_half, owner_w, owner_h, params)
    }

    fn with_owner(
        w: u64,
        h: u64,
        has_half: bool,
        owner_w: u64,
        owner_h: u64,
        params: &ButteraugliParams,
    ) -> Option<Self> {
        let full = ScaleGeom::new(w, h)?;
        let (half, sub_plane, sub_unaligned) = if has_half {
            let hw = w.div_ceil(2);
            let hh = h.div_ceil(2);
            let sg = ScaleGeom::new(hw, hh)?;
            let sp = hw.checked_mul(hh)?.checked_mul(4)?;
            let unaligned = aligned_stride_u64(hw)? > hw;
            (Some(sg), sp, unaligned)
        } else {
            (None, 0, false)
        };
        let budget = match params.scratch_cache_bytes() {
            Some(b) => b as u64,
            None => automatic_cache_bytes_u64(owner_w, owner_h)?,
        };
        let scalar = uses_transposed_blur();
        let max_buf = full.mf.max(full.pf).max(if scalar { full.pt } else { 0 });
        let pool_cap = budget.min(max_buf.saturating_mul(MAX_CONFIGURED_POOL_BUFFERS as u64));
        let owner_padded = padded_plane_bytes_u64(owner_w, owner_h)?;
        let owner_configured_cap =
            budget.min(owner_padded.saturating_mul(MAX_CONFIGURED_POOL_BUFFERS as u64));
        Some(Self {
            full,
            half,
            sub_plane,
            sub_unaligned,
            pool_cap,
            owner_configured_cap,
            exact: params.numerics() == crate::Numerics::LibjxlExact,
            scalar,
        })
    }

    /// Exact precomputed plane payload (`12 * (pf + ph)`), matching
    /// `ButteraugliReference::precompute_bytes()`.
    pub(crate) fn reference_payload_bytes(&self) -> Option<u64> {
        let full = self.full.pf.checked_mul(12)?;
        let half = match self.half {
            Some(h) => h.pf.checked_mul(12)?,
            None => 0,
        };
        full.checked_add(half)
    }

    /// Exact persistent heap bytes retained by a `PreparedButteraugli` after
    /// `shrink_to_fit()`: `12 * (pf + ph)` payload + frozen `Arc<Vec<f32>>`
    /// headers + configured `BufferPool` descriptor vector.
    pub(crate) fn retained_bytes(&self) -> Option<u64> {
        let payload = self.reference_payload_bytes()?;
        let scales = if self.half.is_some() { 2u64 } else { 1 };
        let arc_headers = scales.checked_mul(12)?.checked_mul(ARC_VEC_HEADER_BYTES)?;
        payload
            .checked_add(arc_headers)?
            .checked_add(CONFIGURED_POOL_TABLE_BYTES)?
            .checked_add(MUTEX_HEAP_BYTES)
    }

    /// Preparation peak `(estimate, upper_bound, is_exact)` for zero-copy
    /// linear planar input.
    pub(crate) fn prepare_peak_planar(
        &self,
        est_threads: u16,
        bnd_threads: u16,
    ) -> Option<(u64, u64, bool)> {
        let ret = self.retained_bytes()?;
        let exact_ov = if self.exact {
            EXACT_KERNEL_VEC_BYTES
        } else {
            0
        };

        let calc = |threads: u16, is_bound: bool| -> Option<u64> {
            let par = threads >= 2;
            let full_extra = self.full.prepare_extra(par, self.scalar)?;
            let Some(half) = self.half else {
                // Single scale: peak is ret + full_extra (+ exact kernel vecs).
                return ret.checked_add(full_extra)?.checked_add(exact_ov);
            };
            if self.exact {
                // `new_exact_with_pulse` builds full then half sequentially on
                // one shared pool, holding interleaved `sub` (`3 * sub_plane`)
                // during half preparation.
                let half_extra = half.prepare_extra(par, false)?;
                let sub = self.sub_plane.checked_mul(3)?;
                // Allow tiny rayon task/Vec metadata slack on parallel exact.
                let slack = if is_bound && par { 2_048 } else { 0 };
                ret.checked_add(full_extra)?
                    .checked_add(half_extra)?
                    .checked_add(sub)?
                    .checked_add(exact_ov)?
                    .checked_add(slack)
            } else {
                // `from_validated_linear_planes_with_pulse` runs full and half
                // via `join_scales` with separate 8-buffer pools.
                // When `hw < aligned_stride(hw)`, `opsin` evicts 1 of the 3
                // `sub` planes when `pool_half` reaches 8, leaving `2 * sub`
                // idle in `pool_half` through half's peak.
                let sub_kept = if self.sub_unaligned {
                    self.sub_plane.checked_mul(2)?
                } else {
                    0
                };
                if !par {
                    // Serial: full completes first (keeping `full_extra` in
                    // `pool_full`), then half runs.
                    let half_extra = half.prepare_extra(false, self.scalar)?;
                    // Pool metadata delta during construction is smaller than
                    // `CONFIGURED_POOL_TABLE_BYTES` already in `ret`.
                    let meta = if is_bound {
                        DEFAULT_POOL_TABLE_BYTES
                    } else {
                        0
                    };
                    ret.checked_add(full_extra)?
                        .checked_add(half_extra)?
                        .checked_add(sub_kept)?
                        .checked_add(meta)
                } else if !is_bound {
                    // Parallel typical: half (~4x smaller) finishes and drops
                    // `pool_half` before full reaches its peak.
                    ret.checked_add(full_extra)
                } else {
                    // Parallel proven upper bound: half and full peak together.
                    let half_extra = half.prepare_extra(true, self.scalar)?;
                    ret.checked_add(full_extra)?
                        .checked_add(half_extra)?
                        .checked_add(sub_kept)?
                        .checked_add(2_048)
                }
            }
        };

        let est = calc(est_threads, false)?;
        let bnd = calc(bnd_threads, true)?.max(est);
        // Deterministic serial single-scale Fast prepare is exact to the byte.
        let is_exact = self.half.is_none() && !self.exact && est_threads == 1 && bnd_threads == 1;
        Some((est, bnd, is_exact))
    }

    /// Effective comparison pool byte cap (`min(budget, 48 * max_buf)`).
    #[cfg(feature = "zenpsy")]
    #[inline]
    pub(crate) fn pool_cap(&self) -> u64 {
        self.pool_cap
    }

    /// Warm evaluation scratch `(estimate, upper_bound)` for zero-copy linear
    /// planar candidate input (covering both cold-pool call #1 and warm-pool
    /// call #2+ steady state).
    pub(crate) fn warm_eval_scratch_planar(
        &self,
        est_threads: u16,
        bnd_threads: u16,
        want_map: bool,
        is_region: bool,
    ) -> Option<(u64, u64)> {
        let row_buf = if want_map {
            0
        } else {
            self.full.w.checked_mul(4)?
        };
        let exact_ov = if self.exact {
            EXACT_KERNEL_VEC_BYTES
        } else {
            0
        };
        let region_pool_ov = if is_region {
            CONFIGURED_POOL_TABLE_BYTES.saturating_add(MUTEX_HEAP_BYTES)
        } else {
            0
        };

        let calc = |threads: u16, is_bound: bool| -> Option<u64> {
            let typical = !is_bound;
            let full_peak =
                self.full
                    .eval_peak(self.exact, threads, self.pool_cap, self.scalar, typical)?;
            let Some(half) = self.half else {
                // Single scale.
                let tail = if is_bound {
                    let par_slack = if threads >= 2 { 2_048 } else { 0 };
                    row_buf
                        .max(SCORE_ASSESSMENT_SLACK_BYTES)
                        .checked_add(par_slack)?
                } else {
                    row_buf
                };
                return full_peak
                    .checked_add(tail)?
                    .checked_add(exact_ov)?
                    .checked_add(region_pool_ov);
            };

            let half_peak =
                half.eval_peak(self.exact, threads, self.pool_cap, self.scalar, typical)?;
            let sub3 = self.sub_plane.checked_mul(3)?;

            // On repeated warm calls (`warm2`), when `full.pf > pool_cap`
            // (e.g. a small explicit budget like 1 MiB on a 512x512 frame),
            // `BufferPool::put` refuses oversized full planes without evicting
            // cached half planes, so up to `min(half_peak, pool_cap)` half-scale
            // bytes remain in the pool throughout `full`.
            let warm2_uncollected_half =
                if is_bound && self.pool_cap > 0 && self.full.pf > self.pool_cap {
                    full_peak.checked_add(half_peak.min(self.pool_cap))?
                } else {
                    0
                };

            let body = if self.exact {
                // `exact::compare_reference_with_pulse` runs full & half
                // sequentially on the shared pool and allocates interleaved
                // `sub_in` (`3 * sub_plane`) while half runs.
                if want_map {
                    let full_cached = full_peak.saturating_sub(self.full.pf).min(self.pool_cap);
                    let during_half = self
                        .full
                        .pf
                        .checked_add(full_cached)?
                        .checked_add(sub3)?
                        .checked_add(half_peak)?;
                    full_peak.max(during_half).max(warm2_uncollected_half)
                } else {
                    let cand_live = self.full.pf.checked_mul(10)?;
                    let cand_idle = self.full.pf.checked_mul(2)?.min(self.pool_cap);
                    let during_half = cand_live
                        .checked_add(cand_idle)?
                        .checked_add(sub3)?
                        .checked_add(half_peak)?;
                    let half_cached = half_peak.saturating_sub(half.pf).min(self.pool_cap);
                    let during_full = full_peak.checked_add(half.pf)?.checked_add(half_cached)?;
                    let warm2_half = if is_bound {
                        let retained_full = full_peak.min(self.pool_cap);
                        let combined_full = cand_live.max(retained_full);
                        combined_full.checked_add(sub3)?.checked_add(half_peak)?
                    } else {
                        0
                    };
                    during_half
                        .max(during_full)
                        .max(warm2_half)
                        .max(warm2_uncollected_half)
                }
            } else if threads == 1 {
                // Serial Fast: full finishes before half starts.
                let sub_poolable = if self.sub_unaligned { sub3 } else { 0 };
                let half_idle_floor = half.pf.checked_mul(2)?.checked_add(half.mh_or_pf())?;
                if want_map {
                    let full_cached = full_peak.saturating_sub(self.full.pf).min(self.pool_cap);
                    let sub_room = self
                        .pool_cap
                        .saturating_sub(full_cached.saturating_add(half_idle_floor));
                    let sub_surv = if is_bound {
                        sub_poolable.min(self.pool_cap.saturating_sub(full_cached))
                    } else {
                        sub_poolable.min(sub_room)
                    };
                    let during_half = self
                        .full
                        .pf
                        .checked_add(full_cached)?
                        .checked_add(half_peak)?
                        .checked_add(sub_surv)?;
                    full_peak.max(during_half).max(warm2_uncollected_half)
                } else {
                    let live_full = self.full.pf.checked_mul(13)?;
                    let full_idle = full_peak.saturating_sub(live_full).min(self.pool_cap);
                    let sub_room = self
                        .pool_cap
                        .saturating_sub(full_idle.saturating_add(half_idle_floor));
                    let sub_surv = if is_bound {
                        sub_poolable.min(self.pool_cap.saturating_sub(full_idle))
                    } else {
                        sub_poolable.min(sub_room)
                    };
                    let during_half = live_full
                        .checked_add(full_idle)?
                        .checked_add(half_peak)?
                        .checked_add(sub_surv)?;
                    full_peak.max(during_half).max(warm2_uncollected_half)
                }
            } else {
                // Parallel Fast (`join_scales` runs full and half concurrently
                // on the shared pool).
                let sub_poolable = if self.sub_unaligned { sub3 } else { 0 };
                let half_idle = half_peak.saturating_sub(half.pf);
                let half_cached = half_idle.checked_add(sub_poolable)?.min(self.pool_cap);
                let full_plus_half_cache =
                    full_peak.checked_add(half.pf)?.checked_add(half_cached)?;
                if is_bound {
                    let live_full = if want_map {
                        self.full.pf
                    } else {
                        self.full.pf.checked_mul(13)?
                    };
                    let full_cached = full_peak.saturating_sub(live_full).min(self.pool_cap);
                    let during_half = live_full
                        .checked_add(full_cached)?
                        .checked_add(half_peak)?
                        .checked_add(sub_poolable.min(self.pool_cap.saturating_sub(full_cached)))?;
                    // Under parallel `join_scales`, full and half execute
                    // concurrently regardless of `pool_cap` (including small
                    // non-zero budgets like 1 MiB where full+half active planes
                    // overlap in real time). Worst-case concurrent Malta
                    // threads across both scales cannot exceed `threads` (full
                    // takes up to 6, half takes remaining clamped to 1..=6).
                    let half_t = threads.saturating_sub(6).clamp(1, 6);
                    let half_overlap =
                        half.eval_peak(false, half_t, self.pool_cap, self.scalar, false)?;
                    let sub_overlap = sub_poolable.min(self.pool_cap);
                    let concurrent_overlap = full_peak
                        .checked_add(half_overlap)?
                        .checked_add(sub_overlap)?;
                    full_plus_half_cache
                        .max(during_half)
                        .max(concurrent_overlap)
                        .max(warm2_uncollected_half)
                } else if self.pool_cap == 0 {
                    // Typical `c0` parallel: on tiny images (`px < 3_000`),
                    // `join_scales` runs full and half simultaneously; on
                    // larger images half (~4x smaller) finishes before full's
                    // Malta peak, leaving only `1*ph` (`sub_diffmap`) live.
                    if self.full.px < 3_000 {
                        let half_1t = half.eval_peak(false, 1, 0, self.scalar, true)?;
                        full_peak.checked_add(half_1t)?
                    } else {
                        full_peak.checked_add(half.pf)?
                    }
                } else {
                    let opsin_put = self.full.pf.checked_mul(6)?;
                    let half_after_opsin = if opsin_put >= self.pool_cap {
                        half_cached / 2
                    } else {
                        half_cached
                    };
                    let est_main = full_peak
                        .checked_add(half.pf)?
                        .checked_add(half_after_opsin)?;
                    let live_full = if want_map {
                        self.full.pf
                    } else {
                        self.full.pf.checked_mul(13)?
                    };
                    let full_idle = full_peak.saturating_sub(live_full).min(self.pool_cap);
                    let est_seq = live_full.checked_add(full_idle)?.checked_add(half_peak)?;
                    est_main.max(est_seq)
                }
            };

            let tail = if is_bound {
                let par_slack = if threads >= 2 { 2_048 } else { 0 };
                row_buf
                    .max(SCORE_ASSESSMENT_SLACK_BYTES)
                    .checked_add(par_slack)?
            } else {
                row_buf
            };
            body.checked_add(tail)?
                .checked_add(exact_ov)?
                .checked_add(region_pool_ov)
        };

        let est = calc(est_threads, false)?;
        let bnd = calc(bnd_threads, true)?.max(est);
        Some((est, bnd))
    }

    /// Conservative admission peak for `ButteraugliReference::estimated_planar_peak_bytes`:
    /// covers reference construction (`prepare_peak`) AND persistent reference
    /// plus worst-case 6-thread planar comparison (score-only or diffmap),
    /// while respecting the configured `scratch_cache_bytes` admission budget.
    pub(crate) fn planar_admission_peak_bytes(&self) -> Option<u64> {
        let ret = self.retained_bytes()?;
        let bnd_t = MAX_DUAL_SCALE_THREADS;
        let (_, prep_bnd, _) = self.prepare_peak_planar(1, bnd_t)?;
        let (_, eval_score_bnd) = self.warm_eval_scratch_planar(1, bnd_t, false, false)?;
        let (_, eval_map_bnd) = self.warm_eval_scratch_planar(1, bnd_t, true, false)?;
        let eval_bnd = eval_score_bnd.max(eval_map_bnd);
        // On `ButteraugliReference`, a caller may reuse the pool up to its
        // configured `scratch_cache_bytes` limit across mixed/repeated calls
        // alongside live score-only state (`13 * pf`).
        let live_plus_cache = self
            .full
            .pf
            .checked_mul(13)?
            .checked_add(self.owner_configured_cap)?;
        let worst_eval = eval_bnd.max(live_plus_cache);
        let warm_total = ret.checked_add(worst_eval)?;
        Some(prep_bnd.max(warm_total))
    }
}

impl ScaleGeom {
    #[inline]
    fn mh_or_pf(self) -> u64 {
        self.mf.max(self.pf)
    }
}

/// Exact precomputed reference plane payload (`12 * (pf + ph)`), backing
/// [`crate::ButteraugliReference::estimated_reference_bytes`].
pub(crate) fn estimated_reference_bytes(
    width: usize,
    height: usize,
    params: &ButteraugliParams,
) -> usize {
    if width == 0 || height == 0 {
        return 0;
    }
    let scale = |w: usize, h: usize| -> usize {
        let stride = checked_aligned_stride(w).unwrap_or(usize::MAX);
        let plane = stride.saturating_mul(h).saturating_mul(size_of::<f32>());
        12usize.saturating_mul(plane)
    };
    let mut total = scale(width, height);
    let need_half = !params.single_resolution()
        && width >= MIN_SIZE_FOR_SUBSAMPLE
        && height >= MIN_SIZE_FOR_SUBSAMPLE;
    if need_half {
        total = total.saturating_add(scale(width.div_ceil(2), height.div_ceil(2)));
    }
    total
}

/// Conservative planar admission peak backing
/// [`crate::ButteraugliReference::estimated_planar_peak_bytes`].
pub(crate) fn estimated_planar_peak_bytes(
    width: usize,
    height: usize,
    params: &ButteraugliParams,
) -> Option<usize> {
    if width == 0 || height == 0 {
        return Some(0);
    }
    // Preserve strict `usize` overflow checks on native `padded_plane_bytes`
    // and `automatic_scratch_cache_bytes` so huge dimensions return `None`.
    let _ = padded_plane_bytes(width, height)?;
    let _ = automatic_scratch_cache_bytes(width, height)?;
    let geom = FrameGeom::whole(width as u64, height as u64, params)?;
    let bytes = geom.planar_admission_peak_bytes()?;
    usize::try_from(bytes).ok()
}

/// Input unpack cost for `zenpsy_compat::input()`.
#[cfg(feature = "zenpsy")]
pub(crate) fn unpack_bytes(spec: &zenpsy_api::FrameSpec) -> Option<(u64, u64)> {
    use zenpsy_api::{
        FrameLayoutSpec, StorageKind,
        zenpixels::{ColorSpace, Primaries, SampleLayout, Transfer},
    };
    if spec.is_linear_srgb_f32_planar() && spec.storage() != StorageKind::Banded {
        return Some((0, 0));
    }
    let px = spec.pixels()?;
    // `Input::Owned([Vec<f32>; 3])`: 3 planes × w × h × 4 bytes live through
    // the entire pipeline call.
    let owned_planes = px.checked_mul(12)?;
    // Only BT.709 RGB8 sRGB, BT.709 RGBF32 linear, and banded BT.709 planar
    // allocate a temporary buffer inside `helpers::extract_rgb`; RGB16,
    // RGBF32 sRGB, and Display P3/BT.2020 convert row-by-row directly into
    // `owned_planes` with zero temporary buffer.
    let extract_tmp = match spec.layout() {
        FrameLayoutSpec::Packed(f)
            if f.layout() == SampleLayout::RGB8
                && f.color().primaries() == Some(Primaries::Bt709)
                && f.color().transfer() == Some(Transfer::Srgb) =>
        {
            px.checked_mul(3)?
        }
        FrameLayoutSpec::Packed(f)
            if f.layout() == SampleLayout::RGBF32
                && f.color().primaries() == Some(Primaries::Bt709)
                && f.color().transfer() == Some(Transfer::Linear) =>
        {
            px.checked_mul(12)?
        }
        FrameLayoutSpec::Planar(p)
            if p.color().and_then(ColorSpace::primaries) == Some(Primaries::Bt709) =>
        {
            px.checked_mul(12)?
        }
        _ => 0,
    };
    let extract_peak = owned_planes.checked_add(extract_tmp)?;
    Some((owned_planes, extract_peak))
}

/// Exact heap bytes owned by `helpers::Assessment` for `OutputDelivery`.
#[cfg(feature = "zenpsy")]
pub(crate) fn owned_output_bytes(
    px: u64,
    want_map: bool,
    delivery: zenpsy_api::OutputDelivery,
) -> Option<u64> {
    use zenpsy_api::{OutputDelivery, ScoreSpec, helpers::MapData};
    if delivery == OutputDelivery::Lending {
        return Some(0);
    }
    let scores_vec = (2 * size_of::<(ScoreSpec, f64)>()) as u64;
    if !want_map {
        return Some(scores_vec);
    }
    let map_pixels = px.checked_mul(size_of::<f32>() as u64)?;
    let map_vec = size_of::<MapData>() as u64;
    map_pixels.checked_add(scores_vec)?.checked_add(map_vec)
}
