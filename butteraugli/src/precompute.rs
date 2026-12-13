//! Precomputed reference data for fast repeated butteraugli comparisons.
//!
//! When comparing multiple distorted images against the same reference image,
//! precompute the reference data once and reuse it for ~40-50% speedup.
//!
//! # Example
//!
//! ```
//! use butteraugli::{ButteraugliReference, ButteraugliParams};
//!
//! // Load reference image (8-bit sRGB)
//! let width = 64;
//! let height = 64;
//! let reference_rgb: Vec<u8> = vec![128; width * height * 3];
//!
//! // Precompute reference data once
//! let reference = ButteraugliReference::new(&reference_rgb, width, height, ButteraugliParams::default())
//!     .expect("valid image");
//!
//! // Compare against multiple distorted images
//! for quality in [90, 80, 70] {
//!     let distorted_rgb: Vec<u8> = vec![120; width * height * 3]; // simulated distortion
//!     let result = reference.compare(&distorted_rgb).expect("valid distorted image");
//!     println!("Quality {}: butteraugli score = {:.3}", quality, result.score);
//! }
//! ```

// Module-level because #[autoversion] clones the functions per SIMD tier and
// the generated variants don't inherit item-level allows.
#![allow(clippy::too_many_arguments)]

use enough::Stop;

use crate::diff::maybe_join;
use crate::image::{BufferPool, Image3F, ImageF, PlaneView};
use crate::mask::PrecomputedMask;
use crate::opsin::{linear_planar_to_xyb_butteraugli_stop, linear_rgb_to_xyb_butteraugli_stop};
use crate::psycho::{PsychoImage, separate_frequencies_owned};
use crate::{ButteraugliError, ButteraugliParams, ButteraugliResult, check_finite_f32};

fn validate_linear_planes(
    planes: [PlaneView<'_, f32>; 3],
    width: usize,
    height: usize,
) -> Result<(), ButteraugliError> {
    if width < 8 || height < 8 {
        return Err(ButteraugliError::InvalidDimensions { width, height });
    }
    if let Some(bad) = planes
        .iter()
        .find(|p| p.width() != width || p.height() != height)
    {
        return Err(ButteraugliError::DimensionMismatch {
            w1: width,
            h1: height,
            w2: bad.width(),
            h2: bad.height(),
        });
    }
    for p in planes {
        for row in p.rows() {
            check_finite_f32(row, "linear plane active row")?;
        }
    }
    Ok(())
}

/// Minimum image dimension for multi-resolution processing.
const MIN_SIZE_FOR_MULTIRESOLUTION: usize = 8;

/// Minimum size for computing half-resolution (matches C++ threshold).
use crate::diff::MIN_SIZE_FOR_SUBSAMPLE;

/// Precomputed data for a single resolution level.
#[derive(Clone)]
struct ScaleData {
    /// Frequency-decomposed psychovisual image
    psycho: PsychoImage,
    /// Precomputed reference-side mask (blur + fuzzy_erosion)
    mask: PrecomputedMask,
}

impl ScaleData {
    fn new(mut psycho: PsychoImage, mut mask: PrecomputedMask) -> Self {
        for p in psycho.uhf.iter_mut().chain(psycho.hf.iter_mut()) {
            p.freeze();
        }
        for c in 0..3 {
            psycho.mf.plane_mut(c).freeze();
            psycho.lf.plane_mut(c).freeze();
        }
        mask.mask.freeze();
        mask.blurred.freeze();
        Self { psycho, mask }
    }
    fn region(&self, x: usize, y: usize, w: usize, h: usize) -> Self {
        let crop = |p: &ImageF| p.cached_region(x, y, w, h);
        let triple = |p: &Image3F| {
            Image3F::from_planes(crop(p.plane(0)), crop(p.plane(1)), crop(p.plane(2)))
        };
        Self {
            psycho: PsychoImage {
                uhf: core::array::from_fn(|c| crop(&self.psycho.uhf[c])),
                hf: core::array::from_fn(|c| crop(&self.psycho.hf[c])),
                mf: triple(&self.psycho.mf),
                lf: triple(&self.psycho.lf),
            },
            mask: PrecomputedMask {
                mask: crop(&self.mask.mask),
                blurred: crop(&self.mask.blurred),
            },
        }
    }

    /// Heap bytes backing one resolution level: the 10-plane psycho
    /// pyramid + the 2-plane mask = 12 `ImageF` at this scale.
    #[must_use]
    fn byte_size(&self) -> usize {
        self.psycho.byte_size() + self.mask.byte_size()
    }

    /// A-priori byte estimate for a level at `width × height`, matching the
    /// layout `byte_size` measures (`stride = round_up(width, 16)`, 12
    /// planes). Kept in lockstep with [`Self::byte_size`] by
    /// `estimated_reference_bytes_matches_precompute`.
    #[must_use]
    fn estimated_byte_size(width: usize, height: usize) -> usize {
        // ImageF uses the shared cache-aware aligned stride — see `ImageF::new`.
        let stride = crate::image::checked_aligned_stride(width).unwrap_or(usize::MAX);
        let plane = stride
            .saturating_mul(height)
            .saturating_mul(core::mem::size_of::<f32>());
        // PsychoImage(uhf2 + hf2 + mf3 + lf3 = 10) + PrecomputedMask(2).
        12usize.saturating_mul(plane)
    }
}

/// Retained reference-side source data for the strip walker.
///
/// The strip walker (`compare_strip`, `compare_linear_strip`) needs to
/// slice strip-shaped windows from the reference source. Storing the
/// original sRGB bytes (`Srgb`) costs `width * height * 3` bytes —
/// 4× less than storing the pre-converted linear `Vec<f32>` (`Linear`)
/// that 0.9.3 retained for every `new()`-built reference. The
/// per-strip sRGB→linear conversion (LUT-based, identical to the
/// distorted-side conversion the strip walker already runs) recovers
/// the linear bytes on demand without inflating the persistent
/// footprint. The 4× savings closes most of the 0.9.3 warm-ref
/// peak-heap regression (192 MB → 48 MB at 16 MP, 480 MB → 120 MB at
/// 40 MP).
#[derive(Clone)]
enum ReferenceSource {
    /// sRGB u8 bytes from `new()`. Stored as the original input — 3
    /// bytes per pixel.
    Srgb(Vec<u8>),
    /// Linear f32 from `new_linear()`. 12 bytes per pixel; no
    /// compression opportunity beyond clone elision since the input was
    /// already linear.
    Linear(Vec<f32>),
}

impl ReferenceSource {
    /// Heap bytes retained for the strip-walker source copy.
    #[must_use]
    fn byte_size(&self) -> usize {
        match self {
            ReferenceSource::Srgb(v) => v.capacity(),
            ReferenceSource::Linear(v) => v.capacity() * core::mem::size_of::<f32>(),
        }
    }
}

/// Precomputed butteraugli reference data for fast repeated comparisons.
///
/// This struct stores precomputed frequency decomposition and XYB conversion
/// for the reference image, allowing you to quickly compare multiple distorted
/// images against the same reference without recomputing reference-side data.
///
/// Uses single-level multiresolution matching C++ `ButteraugliComparator::Diffmap`:
/// the full-resolution diffmap plus one half-resolution sub-level.
///
/// A persistent `BufferPool` is maintained across compare calls. After the first
/// comparison, all subsequent comparisons reuse previously allocated temporary
/// buffers, eliminating mmap/munmap overhead and reducing memset to only the
/// buffers that need zeroing (accumulators).
///
/// Ideal for:
/// - Simulated annealing optimization
/// - Batch quality assessment
/// - Encoder tuning loops
pub struct ButteraugliReference {
    /// Full resolution precomputed data
    full: ScaleData,
    /// Half resolution precomputed data (single sub-level for multiresolution)
    half: Option<ScaleData>,
    /// Original image dimensions
    width: usize,
    height: usize,
    /// Parameters used for precomputation
    params: ButteraugliParams,
    /// Persistent buffer pool — reused across compare calls to avoid re-allocation
    pool: BufferPool,
    /// Retained reference-side source data for the strip walker.
    ///
    /// `None` when the reference was constructed via
    /// `new_linear_planar` (planar-only path that doesn't retain the
    /// interleaved source). `Some(Srgb(_))` for `new` constructions
    /// (stores the original u8 bytes — 3 B/pixel). `Some(Linear(_))`
    /// for `new_linear` constructions (12 B/pixel — no compression
    /// opportunity since the input was already linear). 0.9.3 stored
    /// linear f32 for both u8 and f32 constructors, costing 12 B/pixel
    /// even for the sRGB path that already had cheaper u8 bytes
    /// available — the 4× sRGB→linear blow-up dominated the warm-ref
    /// heap regression sized by the CPU sweep on 2026-05-28.
    source: Option<ReferenceSource>,
}

impl Clone for ButteraugliReference {
    fn clone(&self) -> Self {
        Self {
            full: self.full.clone(),
            half: self.half.clone(),
            width: self.width,
            height: self.height,
            params: self.params.clone(),
            pool: self.pool.clone(), // empty cache, preserving its configured limits
            source: self.source.clone(),
        }
    }
}

/// Caller-owned reusable candidate scratch for independent region evaluations.
/// No reference pixels or cropped reference planes are copied into this storage.
#[derive(Debug, Default)]
pub struct ButteraugliScratch {
    pool: BufferPool,
}
impl ButteraugliScratch {
    #[cfg(all(test, feature = "zenpsy"))]
    pub(crate) fn retained_bytes(&self) -> usize {
        self.pool.retained_bytes()
    }

    /// Release retained candidate buffers.
    pub fn clear(&mut self) {
        self.pool.clear();
    }
}

impl ButteraugliReference {
    /// Precompute reference data from an sRGB u8 image.
    ///
    /// Internally converts sRGB to linear RGB, then delegates to the linear path.
    /// This ensures subsampling at all resolution levels happens in linear space.
    ///
    /// # Arguments
    /// * `rgb` - Reference image (sRGB u8, 3 bytes per pixel, row-major RGB order)
    /// * `width` - Image width in pixels
    /// * `height` - Image height in pixels
    /// * `params` - Butteraugli comparison parameters
    ///
    /// # Errors
    /// Returns an error if:
    /// - Buffer size doesn't match dimensions
    /// - Image is smaller than 8x8 pixels
    pub fn new(
        rgb: &[u8],
        width: usize,
        height: usize,
        params: ButteraugliParams,
    ) -> Result<Self, ButteraugliError> {
        params.validate()?;

        let expected_size = width
            .checked_mul(height)
            .and_then(|wh| wh.checked_mul(3))
            .ok_or(ButteraugliError::DimensionOverflow { width, height })?;

        if width < MIN_SIZE_FOR_MULTIRESOLUTION || height < MIN_SIZE_FOR_MULTIRESOLUTION {
            return Err(ButteraugliError::InvalidDimensions { width, height });
        }

        if rgb.len() != expected_size {
            return Err(ButteraugliError::InvalidBufferSize {
                expected: expected_size,
                actual: rgb.len(),
            });
        }

        // Convert sRGB u8 → linear f32 and delegate.
        // Subsampling must happen in linear space, not gamma-compressed sRGB.
        let linear = crate::exact::srgb_bytes(rgb, params.numerics());
        // 0.9.4 memory fix: retain the original u8 bytes (3 B/pixel)
        // for the strip walker instead of the 12 B/pixel linear f32
        // clone that 0.9.3 stashed. The strip walker re-derives the
        // linear bytes on demand using the same LUT path it already
        // applies to the distorted side.
        let src = Some(ReferenceSource::Srgb(rgb.to_vec()));
        // Skip re-validation and finiteness scan — LUT output is always finite.
        Self::new_linear_trusted_stop(&linear, width, height, params, src, &enough::Unstoppable)
    }

    /// Precompute reference data from a linear RGB f32 image.
    ///
    /// Creates full-resolution data plus a single half-resolution sub-level,
    /// matching C++ `ButteraugliComparator::Diffmap` behavior.
    ///
    /// # Arguments
    /// * `rgb` - Reference image (linear RGB f32, 3 floats per pixel, row-major, 0.0-1.0 range)
    /// * `width` - Image width in pixels
    /// * `height` - Image height in pixels
    /// * `params` - Butteraugli comparison parameters
    ///
    /// # Errors
    /// Returns an error if:
    /// - Buffer size doesn't match dimensions
    /// - Image is smaller than 8x8 pixels
    pub fn new_linear(
        rgb: &[f32],
        width: usize,
        height: usize,
        params: ButteraugliParams,
    ) -> Result<Self, ButteraugliError> {
        params.validate()?;
        let expected_size = width
            .checked_mul(height)
            .and_then(|wh| wh.checked_mul(3))
            .ok_or(ButteraugliError::DimensionOverflow { width, height })?;
        if width < MIN_SIZE_FOR_MULTIRESOLUTION || height < MIN_SIZE_FOR_MULTIRESOLUTION {
            return Err(ButteraugliError::InvalidDimensions { width, height });
        }
        if rgb.len() != expected_size {
            return Err(ButteraugliError::InvalidBufferSize {
                expected: expected_size,
                actual: rgb.len(),
            });
        }
        check_finite_f32(rgb, "linear rgb")?;
        // Linear-RGB callers don't have a cheaper representation to
        // stash (f32 is already the smallest non-lossy form). Retain a
        // clone for the strip walker only after validation succeeds.
        let src = Some(ReferenceSource::Linear(rgb.to_vec()));
        Self::new_linear_trusted_stop(rgb, width, height, params, src, &enough::Unstoppable)
    }

    /// Internal constructor after dimensions, buffer length, params, and
    /// finiteness have already been validated.
    fn new_linear_trusted_stop(
        rgb: &[f32],
        width: usize,
        height: usize,
        params: ButteraugliParams,
        source: Option<ReferenceSource>,
        stop: &dyn Stop,
    ) -> Result<Self, ButteraugliError> {
        stop.check().map_err(ButteraugliError::Cancelled)?;

        let need_half = !params.single_resolution()
            && width >= MIN_SIZE_FOR_SUBSAMPLE
            && height >= MIN_SIZE_FOR_SUBSAMPLE;
        let intensity_target = params.intensity_target();

        // Run full-res and half-res in parallel (each with its own BufferPool).
        // The full-res pool is returned and reused for compare calls.
        if params.numerics() == crate::Numerics::LibjxlExact {
            return Self::new_exact(
                crate::exact::Input::Interleaved(rgb),
                width,
                height,
                params,
                source,
                stop,
            );
        }

        let stop_opt = stop.may_stop().then_some(stop);
        let (rfull, rhalf) = maybe_join(
            || -> Result<(ScaleData, BufferPool), enough::StopReason> {
                let pool = BufferPool::new();
                let xyb = linear_rgb_to_xyb_butteraugli_stop(
                    rgb,
                    width,
                    height,
                    intensity_target,
                    &pool,
                    &stop_opt,
                )?;
                let psycho = separate_frequencies_owned(xyb, &pool, &stop_opt)?;
                let mask = crate::mask::precompute_reference_mask_stop(
                    &psycho.hf,
                    &psycho.uhf,
                    &pool,
                    &stop_opt,
                )?;
                Ok((ScaleData::new(psycho, mask), pool))
            },
            || -> Result<Option<ScaleData>, enough::StopReason> {
                if need_half {
                    stop_opt.check()?;
                    let pool = BufferPool::new();
                    let (sub_rgb, sw, sh) =
                        subsample_linear_rgb_2x_stop(rgb, width, height, &pool, &stop_opt)?;
                    let sub_xyb_res = linear_rgb_to_xyb_butteraugli_stop(
                        &sub_rgb,
                        sw,
                        sh,
                        intensity_target,
                        &pool,
                        &stop_opt,
                    );
                    pool.put(sub_rgb); // B7b: return subsample buffer to pool
                    let sub_xyb = sub_xyb_res?;
                    let sub_psycho = separate_frequencies_owned(sub_xyb, &pool, &stop_opt)?;
                    let sub_mask = crate::mask::precompute_reference_mask_stop(
                        &sub_psycho.hf,
                        &sub_psycho.uhf,
                        &pool,
                        &stop_opt,
                    )?;
                    Ok(Some(ScaleData::new(sub_psycho, sub_mask)))
                } else {
                    Ok(None)
                }
            },
        );
        let (full, mut reuse_pool) = rfull.map_err(ButteraugliError::Cancelled)?;
        let half = rhalf.map_err(ButteraugliError::Cancelled)?;

        let cache_bytes = params
            .scratch_cache_bytes()
            .or_else(|| crate::image::automatic_scratch_cache_bytes(width, height))
            .ok_or(ButteraugliError::DimensionOverflow { width, height })?;
        reuse_pool.configure(Some(cache_bytes));
        Ok(Self {
            full,
            half,
            width,
            height,
            params,
            pool: reuse_pool,
            source,
        })
    }

    fn new_exact(
        input: crate::exact::Input<'_>,
        width: usize,
        height: usize,
        params: ButteraugliParams,
        source: Option<ReferenceSource>,
        stop: &dyn Stop,
    ) -> Result<Self, ButteraugliError> {
        Self::new_exact_with_pulse(
            input,
            width,
            height,
            params,
            source,
            &how_far::StopOnly::borrowed(stop),
        )
    }

    fn new_exact_with_pulse(
        input: crate::exact::Input<'_>,
        width: usize,
        height: usize,
        params: ButteraugliParams,
        source: Option<ReferenceSource>,
        pulse: &dyn how_far::Pulse,
    ) -> Result<Self, ButteraugliError> {
        pulse.check().map_err(ButteraugliError::Cancelled)?;
        let has_half = !params.single_resolution()
            && width >= MIN_SIZE_FOR_SUBSAMPLE
            && height >= MIN_SIZE_FOR_SUBSAMPLE;
        let parts = crate::progress::specs(height);
        let mut stages =
            crate::progress::Sequential::new(pulse, &parts[..if has_half { 2 } else { 1 }]);
        let result = (|| {
            let mut pool = BufferPool::new();
            let scale = |input: crate::exact::Input<'_>,
                         width,
                         height,
                         leaf: &dyn how_far::Pulse|
             -> Result<ScaleData, ButteraugliError> {
                let psycho =
                    crate::exact::prepare_with_pulse(input, width, height, &params, &pool, leaf)
                        .map_err(ButteraugliError::Cancelled)?;
                let mask = crate::mask::precompute_reference_mask_stop_numerics::<true>(
                    &psycho.hf,
                    &psycho.uhf,
                    &pool,
                    leaf,
                )
                .map_err(ButteraugliError::Cancelled)?;
                Ok(ScaleData::new(psycho, mask))
            };
            let full = stages.run(|leaf| scale(input, width, height, leaf))?;
            let half = if has_half {
                Some(stages.run(|leaf| {
                    let sub = input
                        .subsample_stop(width, height, leaf)
                        .map_err(ButteraugliError::Cancelled)?;
                    scale(
                        crate::exact::Input::Interleaved(&sub),
                        width.div_ceil(2),
                        height.div_ceil(2),
                        leaf,
                    )
                })?)
            } else {
                None
            };
            let cache_bytes = params
                .scratch_cache_bytes()
                .or_else(|| crate::image::automatic_scratch_cache_bytes(width, height))
                .ok_or(ButteraugliError::DimensionOverflow { width, height })?;
            pool.configure(Some(cache_bytes));
            Ok(Self {
                full,
                half,
                width,
                height,
                params,
                pool,
                source,
            })
        })();
        how_far::Complete::complete(stages, result)
    }

    /// Creates a new reference from planar linear RGB data.
    ///
    /// Takes three separate channel slices (R, G, B) with the given stride.
    /// This avoids the interleave/de-interleave overhead when the caller
    /// already has planar data (e.g., from an encoder's reconstruction buffer).
    ///
    /// # Arguments
    /// * `r`, `g`, `b` - Per-channel planar data (stride * height elements each)
    /// * `width` - Image width in pixels
    /// * `height` - Image height in pixels
    /// * `stride` - Pixels per row (>= width, for alignment padding)
    /// * `params` - Butteraugli parameters
    ///
    /// # Errors
    /// Returns an error if:
    /// - Image is smaller than 8x8 pixels
    /// - Any channel buffer is too small for the given stride and height
    pub fn new_linear_planar(
        r: &[f32],
        g: &[f32],
        b: &[f32],
        width: usize,
        height: usize,
        stride: usize,
        params: ButteraugliParams,
    ) -> Result<Self, ButteraugliError> {
        params.validate()?;

        if width < MIN_SIZE_FOR_MULTIRESOLUTION || height < MIN_SIZE_FOR_MULTIRESOLUTION {
            return Err(ButteraugliError::InvalidDimensions { width, height });
        }

        if stride < width {
            return Err(ButteraugliError::InvalidParameter {
                name: "stride",
                value: stride as f64,
                reason: "stride must be at least image width",
            });
        }

        let min_size = stride
            .checked_mul(height)
            .ok_or(ButteraugliError::DimensionOverflow { width, height })?;
        if r.len() < min_size || g.len() < min_size || b.len() < min_size {
            return Err(ButteraugliError::InvalidBufferSize {
                expected: min_size,
                actual: r.len().min(g.len()).min(b.len()),
            });
        }

        check_finite_f32(&r[..min_size], "planar r")?;
        check_finite_f32(&g[..min_size], "planar g")?;
        check_finite_f32(&b[..min_size], "planar b")?;

        Self::from_validated_linear_planes(
            [r, g, b].map(|p| PlaneView::new_stride(p, width, height, stride)),
            params,
        )
    }

    /// Prepare independently strided linear sRGB/BT.709 D65 planes. A sample
    /// value of 1.0 means `params.intensity_target()` cd/m². Only active rows
    /// must exist and be finite; row padding is ignored. No input packing is
    /// performed. The returned state owns its native precomputation.
    ///
    /// # Errors
    /// Refuses mismatched geometry, axes below 8, invalid parameters or
    /// nonfinite active samples. Color interpretation is the caller's contract.
    #[cfg(feature = "imgref")]
    pub fn new_linear_planes(
        planes: [imgref::ImgRef<'_, f32>; 3],
        params: ButteraugliParams,
    ) -> Result<Self, ButteraugliError> {
        Self::new_linear_planes_with_pulse(
            planes,
            params,
            &how_far::StopOnly::borrowed(&enough::Unstoppable),
        )
    }

    /// Prepare independently strided reference planes with scale/row progress.
    /// Reported units are ingested channel rows at each active scale.
    ///
    /// # Errors
    /// Refuses invalid inputs/parameters, cancellation and nonfinite data.
    #[cfg(feature = "imgref")]
    pub fn new_linear_planes_with_pulse(
        planes: [imgref::ImgRef<'_, f32>; 3],
        params: ButteraugliParams,
        pulse: &dyn how_far::Pulse,
    ) -> Result<Self, ButteraugliError> {
        Self::new_linear_planes_with_pulse_inner(planes.map(PlaneView::from_imgref), params, pulse)
    }

    #[cfg_attr(not(any(feature = "imgref", feature = "zenpsy")), allow(dead_code))]
    pub(crate) fn new_linear_planes_with_pulse_inner(
        planes: [PlaneView<'_, f32>; 3],
        params: ButteraugliParams,
        pulse: &dyn how_far::Pulse,
    ) -> Result<Self, ButteraugliError> {
        pulse.check().map_err(ButteraugliError::Cancelled)?;
        params.validate()?;
        let (width, height) = (planes[0].width(), planes[0].height());
        validate_linear_planes(planes, width, height)?;
        Self::from_validated_linear_planes_with_pulse(planes, params, pulse)
    }

    fn from_validated_linear_planes(
        planes: [PlaneView<'_, f32>; 3],
        params: ButteraugliParams,
    ) -> Result<Self, ButteraugliError> {
        Self::from_validated_linear_planes_with_stop(planes, params, &enough::Unstoppable)
    }

    fn from_validated_linear_planes_with_stop(
        planes: [PlaneView<'_, f32>; 3],
        params: ButteraugliParams,
        stop: &dyn Stop,
    ) -> Result<Self, ButteraugliError> {
        Self::from_validated_linear_planes_with_pulse(
            planes,
            params,
            &how_far::StopOnly::borrowed(stop),
        )
    }

    fn from_validated_linear_planes_with_pulse(
        planes: [PlaneView<'_, f32>; 3],
        params: ButteraugliParams,
        pulse: &dyn how_far::Pulse,
    ) -> Result<Self, ButteraugliError> {
        pulse.check().map_err(ButteraugliError::Cancelled)?;
        let (width, height) = (planes[0].width(), planes[0].height());
        if params.numerics() == crate::Numerics::LibjxlExact {
            return Self::new_exact_with_pulse(
                crate::exact::Input::Planes(planes),
                width,
                height,
                params,
                None,
                pulse,
            );
        }

        let need_half = !params.single_resolution()
            && width >= MIN_SIZE_FOR_SUBSAMPLE
            && height >= MIN_SIZE_FOR_SUBSAMPLE;
        let intensity_target = params.intensity_target();

        // Run full-res and half-res in parallel (each with its own BufferPool).
        // The full-res pool is returned and reused for compare calls, so the
        // first compare_linear_planar call reuses pre-warmed buffers instead
        // of allocating + zeroing fresh memory.
        let (rfull, rhalf) = crate::progress::join_scales(
            pulse,
            height,
            need_half,
            |scale| -> Result<(ScaleData, BufferPool), enough::StopReason> {
                let stop_opt = scale.may_stop().then_some(scale as &dyn Stop);
                let pool = BufferPool::new();
                let xyb = crate::opsin::linear_planes_to_xyb_butteraugli_with_pulse(
                    planes,
                    intensity_target,
                    &pool,
                    scale,
                )?;
                let psycho = separate_frequencies_owned(xyb, &pool, &stop_opt)?;
                let mask = crate::mask::precompute_reference_mask_stop(
                    &psycho.hf,
                    &psycho.uhf,
                    &pool,
                    &stop_opt,
                )?;
                Ok((ScaleData::new(psycho, mask), pool))
            },
            |scale| -> Result<Option<ScaleData>, enough::StopReason> {
                let stop_opt = scale.may_stop().then_some(scale as &dyn Stop);
                if need_half {
                    stop_opt.check()?;
                    let pool = BufferPool::new();
                    let (sub_r, sub_g, sub_b, sw, sh) =
                        subsample_planar_rgb_views_2x(planes, &pool);
                    let sub_xyb_res = crate::opsin::linear_planes_to_xyb_butteraugli_with_pulse(
                        [&sub_r[..], &sub_g[..], &sub_b[..]].map(|p| PlaneView::new(p, sw, sh)),
                        intensity_target,
                        &pool,
                        scale,
                    );
                    // B7b: return subsample buffers to pool for reuse
                    pool.put(sub_r);
                    pool.put(sub_g);
                    pool.put(sub_b);
                    let sub_xyb = sub_xyb_res?;
                    let sub_psycho = separate_frequencies_owned(sub_xyb, &pool, &stop_opt)?;
                    let sub_mask = crate::mask::precompute_reference_mask_stop(
                        &sub_psycho.hf,
                        &sub_psycho.uhf,
                        &pool,
                        &stop_opt,
                    )?;
                    Ok(Some(ScaleData::new(sub_psycho, sub_mask)))
                } else {
                    Ok(None)
                }
            },
        );
        let (full, mut reuse_pool) = rfull.map_err(ButteraugliError::Cancelled)?;
        let half = rhalf.map_err(ButteraugliError::Cancelled)?;

        let cache_bytes = params
            .scratch_cache_bytes()
            .or_else(|| crate::image::automatic_scratch_cache_bytes(width, height))
            .ok_or(ButteraugliError::DimensionOverflow { width, height })?;
        reuse_pool.configure(Some(cache_bytes));
        Ok(Self {
            full,
            half,
            width,
            height,
            params,
            pool: reuse_pool,
            // Planar constructor doesn't have interleaved source;
            // the strip walker will surface a clear error if
            // compare_strip is called on a planar-constructed
            // reference.
            source: None,
        })
    }

    /// Validate a parent-cache rectangle. Regions are at least 8×8. When the
    /// parent has a half scale, origins must be even to preserve its phase.
    /// Odd extents use ceil(width/2), ceil(height/2), including at parent edges.
    ///
    /// # Errors
    /// Refuses empty, small, overflowing, out-of-bounds or misaligned regions.
    pub fn validate_region(
        &self,
        rect: (usize, usize, usize, usize),
    ) -> Result<(), ButteraugliError> {
        let (x, y, w, h) = rect;
        if w < 8
            || h < 8
            || x.checked_add(w).is_none_or(|r| r > self.width)
            || y.checked_add(h).is_none_or(|r| r > self.height)
            || (self.half.is_some() && (!x.is_multiple_of(2) || !y.is_multiple_of(2)))
        {
            return Err(ButteraugliError::InvalidParameter {
                name: "region",
                value: x as f64,
                reason: "requires an in-bounds region >=8x8 and even origins for a half-scale cache",
            });
        }
        Ok(())
    }

    /// Score candidate region planes against slices of this parent's cached
    /// UHF/HF/MF/LF and masks. No reference decomposition or pixel copy occurs.
    /// Candidate filtering uses region boundaries; this is not a crop of a
    /// whole-frame diffmap and is not a freshly prepared reference crop.
    /// The callback borrows a pooled map until return; scratch is per caller.
    /// Before each evaluation, retained scratch is trimmed to this parent's
    /// effective cache budget, including when reused across different parents.
    ///
    /// # Errors
    /// Refuses invalid/alignment/bounds, candidate geometry, nonfinite samples,
    /// cancellation or nonfinite scores.
    #[cfg(feature = "imgref")]
    pub fn compare_region_linear_planes_with<T>(
        &self,
        rect: (usize, usize, usize, usize),
        planes: [imgref::ImgRef<'_, f32>; 3],
        scratch: &mut ButteraugliScratch,
        stop: &dyn Stop,
        consume: impl FnOnce(f64, f64, imgref::ImgRef<'_, f32>) -> T,
    ) -> Result<T, ButteraugliError> {
        self.compare_region_linear_planes_with_pulse(
            rect,
            planes,
            scratch,
            &how_far::StopOnly::borrowed(stop),
            consume,
        )
    }

    /// Score against parent-cache slices while reporting active-scale channel rows.
    ///
    /// # Errors
    /// Same errors as [`Self::compare_region_linear_planes_with`].
    #[cfg(feature = "imgref")]
    pub fn compare_region_linear_planes_with_pulse<T>(
        &self,
        rect: (usize, usize, usize, usize),
        planes: [imgref::ImgRef<'_, f32>; 3],
        scratch: &mut ButteraugliScratch,
        pulse: &dyn how_far::Pulse,
        consume: impl FnOnce(f64, f64, imgref::ImgRef<'_, f32>) -> T,
    ) -> Result<T, ButteraugliError> {
        self.compare_region_with_mode(
            rect,
            planes.map(PlaneView::from_imgref),
            scratch,
            true,
            pulse,
            |s, p, m| consume(s, p, m.expect("requested map").into_imgref()),
        )
    }

    #[cfg(all(test, feature = "imgref"))]
    pub(crate) fn compare_region_linear_planes_with_mode<T>(
        &self,
        rect: (usize, usize, usize, usize),
        planes: [imgref::ImgRef<'_, f32>; 3],
        scratch: &mut ButteraugliScratch,
        want_map: bool,
        stop: &dyn Stop,
        consume: impl FnOnce(f64, f64, Option<imgref::ImgRef<'_, f32>>) -> T,
    ) -> Result<T, ButteraugliError> {
        self.compare_region_with_mode(
            rect,
            planes.map(PlaneView::from_imgref),
            scratch,
            want_map,
            &how_far::StopOnly::borrowed(stop),
            |s, p, m| consume(s, p, m.map(PlaneView::into_imgref)),
        )
    }

    #[cfg_attr(not(any(feature = "imgref", feature = "zenpsy")), allow(dead_code))]
    pub(crate) fn compare_region_with_mode<T>(
        &self,
        rect: (usize, usize, usize, usize),
        planes: [PlaneView<'_, f32>; 3],
        scratch: &mut ButteraugliScratch,
        want_map: bool,
        pulse: &dyn how_far::Pulse,
        consume: impl FnOnce(f64, f64, Option<PlaneView<'_, f32>>) -> T,
    ) -> Result<T, ButteraugliError> {
        pulse.check().map_err(ButteraugliError::Cancelled)?;
        self.validate_region(rect)?;
        let (x, y, w, h) = rect;
        validate_linear_planes(planes, w, h)?;
        let cache_bytes = self
            .params
            .scratch_cache_bytes()
            .or_else(|| crate::image::automatic_scratch_cache_bytes(self.width, self.height))
            .ok_or(ButteraugliError::DimensionOverflow {
                width: self.width,
                height: self.height,
            })?;
        // Configure before lending: trim scratch warmed by a different parent
        // and keep recycling bounded even when the consumer unwinds.
        scratch.pool.configure(Some(cache_bytes));
        let mut region = Self {
            full: self.full.region(x, y, w, h),
            half: self
                .half
                .as_ref()
                .map(|s| s.region(x / 2, y / 2, w.div_ceil(2), h.div_ceil(2))),
            width: w,
            height: h,
            params: self.params.clone(),
            pool: core::mem::take(&mut scratch.pool),
            source: None,
        };
        // Restore caller scratch even when the lending consumer unwinds.
        struct Loan<'a> {
            region: &'a mut ButteraugliReference,
            scratch: &'a mut ButteraugliScratch,
        }
        impl Drop for Loan<'_> {
            fn drop(&mut self) {
                core::mem::swap(&mut self.region.pool, &mut self.scratch.pool);
            }
        }
        let loan = Loan {
            region: &mut region,
            scratch,
        };
        loan.region
            .compare_linear_planes_with_mode(planes, want_map, pulse, consume)
    }

    /// Prepare standardized JXL XYB directly through raw Butteraugli absorbances.
    /// No intermediate linear RGB image or redundant decomposition is built.
    ///
    /// # Errors
    /// Refuses invalid parameters, unsupported exact numerics or nonfinite math.
    #[cfg(feature = "jxl-xyb")]
    pub fn new_jxl_xyb(
        input: &crate::jxl_xyb::JxlXyb<'_>,
        params: ButteraugliParams,
    ) -> Result<Self, ButteraugliError> {
        let (width, height) = input.size();
        let mut pool = BufferPool::new();
        let (full, half) = crate::jxl_xyb::prepare(input, &params, &pool)?;
        let make = |psycho: PsychoImage| {
            let mask = crate::mask::precompute_reference_mask(&psycho.hf, &psycho.uhf, &pool);
            ScaleData::new(psycho, mask)
        };
        let (full, half) = (make(full), half.map(make));
        pool.configure(
            params
                .scratch_cache_bytes()
                .or_else(|| crate::image::automatic_scratch_cache_bytes(width, height)),
        );
        Ok(Self {
            full,
            half,
            width,
            height,
            params,
            pool,
            source: None,
        })
    }

    /// Compare standardized JXL XYB using the direct raw-absorbance bridge.
    ///
    /// This path always builds a full-resolution working diffmap to reduce the
    /// scores. With `compute_diffmap = false`, it recycles that map instead of
    /// exporting it; unlike the zenpsy adapter's score-only path, it does not
    /// use a streaming reduction that avoids the full-resolution working map.
    ///
    /// # Errors
    /// Refuses geometry mismatch, unsupported numerics and nonfinite math.
    #[cfg(feature = "jxl-xyb")]
    pub fn compare_jxl_xyb(
        &self,
        input: &crate::jxl_xyb::JxlXyb<'_>,
    ) -> Result<ButteraugliResult, ButteraugliError> {
        let (w2, h2) = input.size();
        if (w2, h2) != (self.width, self.height) {
            return Err(ButteraugliError::DimensionMismatch {
                w1: self.width,
                h1: self.height,
                w2,
                h2,
            });
        }
        let (full, half) = crate::jxl_xyb::prepare(input, &self.params, &self.pool)?;
        let mut dm = compute_diffmap_with_precomputed(
            &self.full.psycho,
            &full,
            &self.full.mask,
            &self.params,
            &self.pool,
            &enough::Unstoppable,
        )
        .map_err(ButteraugliError::Cancelled)?;
        full.recycle(&self.pool);
        if let (Some(a), Some(b)) = (&self.half, half) {
            let sub = compute_diffmap_with_precomputed(
                &a.psycho,
                &b,
                &a.mask,
                &self.params,
                &self.pool,
                &enough::Unstoppable,
            )
            .map_err(ButteraugliError::Cancelled)?;
            b.recycle(&self.pool);
            add_supersampled_2x(&sub, 0.5, &mut dm);
            sub.recycle(&self.pool);
        }
        let (score, pnorm_3) = compute_score_from_diffmap(&dm);
        if !score.is_finite() || !pnorm_3.is_finite() {
            dm.recycle(&self.pool);
            return Err(ButteraugliError::NonFiniteResult);
        }
        if self.params.compute_diffmap() {
            Ok(ButteraugliResult::from_image(score, pnorm_3, Some(dm)))
        } else {
            dm.recycle(&self.pool);
            Ok(ButteraugliResult::score_only(score, pnorm_3))
        }
    }

    /// Compare a distorted sRGB image against the precomputed reference.
    ///
    /// This is faster than `compute_butteraugli` when comparing multiple
    /// distorted images against the same reference because the reference-side
    /// XYB conversion and frequency decomposition are already done.
    ///
    /// # Arguments
    /// * `rgb` - Distorted image (sRGB u8, 3 bytes per pixel, row-major RGB order)
    ///
    /// # Errors
    /// Returns an error if:
    /// - Buffer size doesn't match reference dimensions
    pub fn compare(&self, rgb: &[u8]) -> Result<ButteraugliResult, ButteraugliError> {
        self.compare_with_stop(rgb, &enough::Unstoppable)
    }

    /// Cancellable variant of [`Self::compare`].
    ///
    /// `stop` is checked before input conversion / finiteness checks, between
    /// pipeline stages, and at 64-row intervals inside kernel passes; a
    /// cancelled token returns [`ButteraugliError::Cancelled`].
    /// [`enough::Unstoppable`] makes this behave identically to [`Self::compare`]
    /// at zero cost.
    ///
    /// # Errors
    /// As [`Self::compare`], plus [`ButteraugliError::Cancelled`] if `stop`
    /// signals cancellation.
    pub fn compare_with_stop(
        &self,
        rgb: &[u8],
        stop: &dyn Stop,
    ) -> Result<ButteraugliResult, ButteraugliError> {
        let expected_size = self.width * self.height * 3;

        if rgb.len() != expected_size {
            return Err(ButteraugliError::InvalidBufferSize {
                expected: expected_size,
                actual: rgb.len(),
            });
        }

        stop.check().map_err(ButteraugliError::Cancelled)?;

        let result = self.compare_impl(rgb, stop)?;
        if !result.score.is_finite() || !result.pnorm_3.is_finite() {
            return Err(ButteraugliError::NonFiniteResult);
        }
        Ok(result)
    }

    /// Compare a distorted linear RGB image against the precomputed reference.
    ///
    /// # Arguments
    /// * `rgb` - Distorted image (linear RGB f32, 3 floats per pixel, row-major, 0.0-1.0 range)
    ///
    /// # Errors
    /// Returns an error if:
    /// - Buffer size doesn't match reference dimensions
    pub fn compare_linear(&self, rgb: &[f32]) -> Result<ButteraugliResult, ButteraugliError> {
        self.compare_linear_with_stop(rgb, &enough::Unstoppable)
    }

    /// Cancellable variant of [`Self::compare_linear`].
    ///
    /// `stop` is checked before finiteness checks, between pipeline stages,
    /// and at 64-row intervals inside kernel passes; a cancelled token returns
    /// [`ButteraugliError::Cancelled`]. [`enough::Unstoppable`] makes this
    /// behave identically to [`Self::compare_linear`] at zero cost.
    ///
    /// # Errors
    /// As [`Self::compare_linear`], plus [`ButteraugliError::Cancelled`] if
    /// `stop` signals cancellation.
    pub fn compare_linear_with_stop(
        &self,
        rgb: &[f32],
        stop: &dyn Stop,
    ) -> Result<ButteraugliResult, ButteraugliError> {
        let expected_size = self.width * self.height * 3;

        if rgb.len() != expected_size {
            return Err(ButteraugliError::InvalidBufferSize {
                expected: expected_size,
                actual: rgb.len(),
            });
        }

        stop.check().map_err(ButteraugliError::Cancelled)?;

        check_finite_f32(rgb, "compare linear rgb")?;

        let result = self.compare_linear_impl(rgb, stop)?;
        if !result.score.is_finite() || !result.pnorm_3.is_finite() {
            return Err(ButteraugliError::NonFiniteResult);
        }
        Ok(result)
    }

    /// Compare a distorted planar linear RGB image against the precomputed reference.
    ///
    /// Takes three separate channel slices with stride, avoiding the
    /// interleave/de-interleave overhead of `compare_linear`.
    ///
    /// # Arguments
    /// * `r`, `g`, `b` - Per-channel planar data (stride * height elements each)
    /// * `stride` - Pixels per row (>= width)
    ///
    /// # Errors
    /// Returns an error if any channel buffer is too small for the given stride and height.
    pub fn compare_linear_planar(
        &self,
        r: &[f32],
        g: &[f32],
        b: &[f32],
        stride: usize,
    ) -> Result<ButteraugliResult, ButteraugliError> {
        if stride < self.width {
            return Err(ButteraugliError::InvalidParameter {
                name: "stride",
                value: stride as f64,
                reason: "stride must be at least image width",
            });
        }
        // Mirror the checked_mul in `new_linear_planar` — a stride coming from
        // an adversarial caller can otherwise overflow the per-channel buffer
        // size on 32-bit targets, panicking before the buffer length check.
        let min_size =
            stride
                .checked_mul(self.height)
                .ok_or(ButteraugliError::DimensionOverflow {
                    width: self.width,
                    height: self.height,
                })?;
        if r.len() < min_size || g.len() < min_size || b.len() < min_size {
            return Err(ButteraugliError::InvalidBufferSize {
                expected: min_size,
                actual: r.len().min(g.len()).min(b.len()),
            });
        }

        check_finite_f32(&r[..min_size], "compare planar r")?;
        check_finite_f32(&g[..min_size], "compare planar g")?;
        check_finite_f32(&b[..min_size], "compare planar b")?;

        // Non-cancellable entry point — `Unstoppable` is zero-cost.
        let result = self.compare_linear_planar_impl(r, g, b, stride, &enough::Unstoppable)?;
        if !result.score.is_finite() || !result.pnorm_3.is_finite() {
            return Err(ButteraugliError::NonFiniteResult);
        }
        Ok(result)
    }

    /// Cancellable variant of [`Self::compare_linear_planar`].
    ///
    /// `stop` is checked before finiteness checks, between pipeline stages,
    /// and at 64-row intervals inside kernel passes; a cancelled token returns
    /// [`ButteraugliError::Cancelled`]. [`enough::Unstoppable`] makes this
    /// behave identically to [`Self::compare_linear_planar`] at zero cost.
    ///
    /// # Errors
    /// As [`Self::compare_linear_planar`], plus [`ButteraugliError::Cancelled`]
    /// if `stop` signals cancellation.
    pub fn compare_linear_planar_with_stop(
        &self,
        r: &[f32],
        g: &[f32],
        b: &[f32],
        stride: usize,
        stop: &dyn enough::Stop,
    ) -> Result<ButteraugliResult, ButteraugliError> {
        if stride < self.width {
            return Err(ButteraugliError::InvalidParameter {
                name: "stride",
                value: stride as f64,
                reason: "stride must be at least image width",
            });
        }
        let min_size =
            stride
                .checked_mul(self.height)
                .ok_or(ButteraugliError::DimensionOverflow {
                    width: self.width,
                    height: self.height,
                })?;
        if r.len() < min_size || g.len() < min_size || b.len() < min_size {
            return Err(ButteraugliError::InvalidBufferSize {
                expected: min_size,
                actual: r.len().min(g.len()).min(b.len()),
            });
        }

        stop.check().map_err(ButteraugliError::Cancelled)?;

        check_finite_f32(&r[..min_size], "compare planar r")?;
        check_finite_f32(&g[..min_size], "compare planar g")?;
        check_finite_f32(&b[..min_size], "compare planar b")?;

        let result = self.compare_linear_planar_impl(r, g, b, stride, stop)?;
        if !result.score.is_finite() || !result.pnorm_3.is_finite() {
            return Err(ButteraugliError::NonFiniteResult);
        }
        Ok(result)
    }

    /// Compare a distorted planar linear RGB image, writing the diffmap
    /// into a caller-owned `Vec<f32>`.
    ///
    /// This is the buffer-recycling variant of [`Self::compare_linear_planar`] —
    /// the caller passes a persistent `Vec<f32>` that is reused across
    /// successive compares (e.g. across butteraugli-loop iterations in an
    /// encoder), avoiding the per-call fresh `width * height * 4 B`
    /// allocation that [`ButteraugliResult::diffmap_data`] / `diffmap`
    /// return paths produce.
    ///
    /// On entry, `diffmap_out` may be any size; it is resized to
    /// `self.width() * self.height()` and overwritten with the diffmap.
    /// Returns the score + p-norm components; the diffmap lives in
    /// `diffmap_out` after the call.
    ///
    /// Bit-identical to `compare_linear_planar` modulo the buffer
    /// management (B7a, 2026-05-23).
    ///
    /// # Errors
    /// Same as [`Self::compare_linear_planar`].
    pub fn compare_linear_planar_into(
        &self,
        r: &[f32],
        g: &[f32],
        b: &[f32],
        stride: usize,
        diffmap_out: &mut Vec<f32>,
    ) -> Result<(f64, f64), ButteraugliError> {
        if stride < self.width {
            return Err(ButteraugliError::InvalidParameter {
                name: "stride",
                value: stride as f64,
                reason: "stride must be at least image width",
            });
        }
        let min_size =
            stride
                .checked_mul(self.height)
                .ok_or(ButteraugliError::DimensionOverflow {
                    width: self.width,
                    height: self.height,
                })?;
        if r.len() < min_size || g.len() < min_size || b.len() < min_size {
            return Err(ButteraugliError::InvalidBufferSize {
                expected: min_size,
                actual: r.len().min(g.len()).min(b.len()),
            });
        }

        check_finite_f32(&r[..min_size], "compare planar r")?;
        check_finite_f32(&g[..min_size], "compare planar g")?;
        check_finite_f32(&b[..min_size], "compare planar b")?;

        // Non-cancellable entry point — `Unstoppable` is zero-cost.
        let (score, pnorm_3) = self.compare_linear_planar_impl_into(
            r,
            g,
            b,
            stride,
            diffmap_out,
            &enough::Unstoppable,
        )?;
        if !score.is_finite() || !pnorm_3.is_finite() {
            return Err(ButteraugliError::NonFiniteResult);
        }
        Ok((score, pnorm_3))
    }

    /// Interleaved linear-RGB source data, if retained AND already
    /// stored in linear form.
    ///
    /// `Some(buf)` when the reference was built via `new_linear`
    /// (linear bytes stored as-is); `None` for `new` (stores u8 sRGB —
    /// strip walker must call [`Self::source_linear_rgb_owned`] to
    /// materialise the linear form on demand) and for
    /// `new_linear_planar` (planar constructor does not retain
    /// interleaved source).
    ///
    /// `#[doc(hidden)]` because the buffer's layout is an
    /// implementation detail shared between the precompute and
    /// strip modules. External callers should not rely on the
    /// signature.
    ///
    /// 0.9.4 behavior change: pre-0.9.4 this returned `Some(_)` for
    /// both `new` and `new_linear`-built references. After the memory
    /// fix, `new`-built references store the cheaper u8 form — the
    /// strip walker uses [`Self::source_linear_rgb_owned`] instead,
    /// which is a no-op clone when the source is already linear and a
    /// LUT-based conversion when the source is u8.
    #[doc(hidden)]
    #[must_use]
    pub fn source_linear_rgb(&self) -> Option<&[f32]> {
        match self.source.as_ref()? {
            ReferenceSource::Linear(buf) => Some(buf.as_slice()),
            ReferenceSource::Srgb(_) => None,
        }
    }

    /// Owned linear-RGB source for the strip walker — materialises the
    /// linear bytes from whichever storage form was retained.
    ///
    /// Returns `None` only when the reference was constructed via
    /// `new_linear_planar` (planar constructor doesn't retain
    /// interleaved source data at all).
    ///
    /// Allocates `width * height * 3 * 4 B` when the source is the u8
    /// sRGB form (`new()`-built); zero-copies via clone when the source
    /// is already linear f32 (`new_linear()`-built). The strip walker
    /// invokes this once per `compare_strip` call and drops the result
    /// when the per-call walk completes, so the linear buffer is alive
    /// only during the strip-walk window — not retained across calls.
    ///
    /// `#[doc(hidden)]` for the same reasons as
    /// [`Self::source_linear_rgb`].
    #[doc(hidden)]
    #[must_use]
    pub fn source_linear_rgb_owned(&self) -> Option<Vec<f32>> {
        match self.source.as_ref()? {
            ReferenceSource::Linear(buf) => Some(buf.clone()),
            ReferenceSource::Srgb(bytes) => {
                Some(crate::exact::srgb_bytes(bytes, self.params.numerics()))
            }
        }
    }

    /// Drops the retained reference-side source data, freeing the
    /// per-pixel retention cost.
    ///
    /// After calling this, [`Self::compare_strip`] /
    /// [`Self::compare_linear_strip`] and the `_srgb` /
    /// `_linear_imgref` variants will return
    /// [`ButteraugliError::InvalidParameter`] for the `reference`
    /// argument — the non-strip [`Self::compare`] /
    /// [`Self::compare_linear`] / [`Self::compare_linear_planar`]
    /// paths are unaffected.
    ///
    /// Use this when the caller has determined that no strip
    /// dispatch will follow on this reference and wants to reclaim
    /// the `width * height * 3` (u8) or `width * height * 12` (f32)
    /// bytes that the source clone occupies.
    pub fn drop_strip_source(&mut self) {
        self.source = None;
    }

    /// Frees the persistent buffer pool, releasing any cached buffers
    /// held between `compare` calls.
    ///
    /// `compare` calls following `shrink_to_fit` will re-allocate
    /// transient buffers from the OS instead of reusing pooled ones,
    /// which trades a one-time allocation cost (~tens of ms at 16 MP)
    /// for the pool footprint (~tens to hundreds of MB at 16 MP+).
    ///
    /// Cached precomputed reference data (XYB pyramid, masks, retained
    /// source) is NOT affected — the warm-ref speedup over a cold
    /// `butteraugli()` call still applies.
    pub fn shrink_to_fit(&mut self) {
        self.pool.clear();
    }

    /// Width of the reference image.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Height of the reference image.
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Parameters used for this reference.
    #[must_use]
    pub fn params(&self) -> &ButteraugliParams {
        &self.params
    }

    /// A-priori estimate of the heap bytes a reference's **persistent
    /// precompute** will occupy, computed from dimensions + params alone —
    /// *before* the reference is built. This is the multi-resolution psycho
    /// pyramid + masks (full level, plus the half-resolution level when
    /// `params` enables multi-resolution and the image is large enough); it
    /// is the dominant, long-lived allocation of a `ButteraugliReference`
    /// and the figure a memory budget should reserve before constructing one
    /// inside a quantization loop.
    ///
    /// Exact for the planar / linear / sRGB constructors' precompute: equal
    /// to the full+half `ScaleData` byte total an actual reference reports
    /// (validated by the `estimated_reference_bytes_matches_precompute`
    /// test). It does NOT include the retained strip-walker source or the
    /// comparison scratch or idle buffer pool. Use
    /// [`Self::estimated_planar_peak_bytes`] for pre-allocation admission of
    /// planar comparisons; [`Self::memory_bytes`] reports retained storage only.
    ///
    /// `0` for degenerate sizes (`width == 0 || height == 0`).
    #[must_use]
    pub fn estimated_reference_bytes(
        width: usize,
        height: usize,
        params: &ButteraugliParams,
    ) -> usize {
        if width == 0 || height == 0 {
            return 0;
        }
        let mut total = ScaleData::estimated_byte_size(width, height);
        // Mirror the `need_half` gate in `new_linear_planar` /
        // `new`: a half-resolution level is built unless single-resolution
        // is requested and only when both dims clear the subsample floor.
        let need_half = !params.single_resolution()
            && width >= MIN_SIZE_FOR_SUBSAMPLE
            && height >= MIN_SIZE_FOR_SUBSAMPLE;
        if need_half {
            total += ScaleData::estimated_byte_size(width.div_ceil(2), height.div_ceil(2));
        }
        total
    }

    /// Conservative image-buffer estimate for a planar reference and one
    /// planar comparison at a time, including reference construction scratch.
    ///
    /// Reserve this **before** [`Self::new_linear_planar`] and keep the
    /// reservation through the last comparison. It includes the reference
    /// pyramid, active scratch and idle pool buffers, with both resolution
    /// levels and all six Malta filters allowed to execute concurrently.
    /// Input planes, the caller's output vector, allocator bookkeeping and
    /// retained freed pages are excluded: this is not a process RSS limit.
    /// Concurrent comparisons on the same reference need separate accounting.
    /// Interleaved constructors and strip comparisons are outside this contract.
    /// Exact planar input is copied directly into image planes; its estimate
    /// additionally covers half-resolution RGB subsampling and transposed FIR scratch.
    /// Persistent reference storage has the same twelve-plane layout in both modes.
    ///
    /// Pool reuse stays within each scale (including nearby padding), so each is charged
    /// at its own largest plane size, including Malta's four-pixel border and
    /// SIMD row padding. Idle buffers are charged at full resolution. This
    /// favors safe admission over a tight prediction of typical memory use.
    /// Returns `None` on arithmetic overflow, and `Some(0)` for empty dimensions.
    #[must_use]
    pub fn estimated_planar_peak_bytes(
        width: usize,
        height: usize,
        params: &ButteraugliParams,
    ) -> Option<usize> {
        if width == 0 || height == 0 {
            return Some(0);
        }
        // All ImageF buffers align rows to 16 floats. Include transposed blur
        // scratch as well as Malta's PAD=4 border on each edge.
        let plane = crate::image::padded_plane_bytes;
        let full = plane(width, height)?;
        let half = if !params.single_resolution()
            && width >= MIN_SIZE_FOR_SUBSAMPLE
            && height >= MIN_SIZE_FOR_SUBSAMPLE
        {
            plane(width.div_ceil(2), height.div_ceil(2))?
        } else {
            0
        };
        // ScaleData: ten PsychoImage planes and two PrecomputedMask planes.
        let reference = full.checked_add(half)?.checked_mul(12)?;
        // Per scale, the compare peak retains XYB(3) + PsychoImage(10),
        // alongside six concurrent Malta calls with two live buffers each
        // (diffs+padded OR padded+output). Other phases fit below this:
        // frequency separation adds at most three two-buffer blurs; opsin
        // holds RGB(3), blurred RGB(3), XYB(3), and half input RGB(3).
        // Construction's separate pools are also covered by this envelope.
        let scales = if half == 0 { 1usize } else { 2 };
        // Construction still uses the default cache; an explicit limit applies
        // only to the returned comparison pool. Include the larger of the two.
        let default_cache = full.checked_mul(crate::image::MAX_POOL_BUFFERS)?;
        let limit = params
            .scratch_cache_bytes()
            .or_else(|| crate::image::automatic_scratch_cache_bytes(width, height))?;
        let cache_bytes = default_cache
            .max(limit.min(full.checked_mul(crate::image::MAX_CONFIGURED_POOL_BUFFERS)?));
        let cache_buffers = crate::image::MAX_CONFIGURED_POOL_BUFFERS;
        let scratch_planes = full.checked_add(half)?.checked_mul(3 + 10 + 6 * 2)?;
        // The plane count assumes perfect sequential reuse of scratch.
        // Under rayon concurrency, pipeline phases overlap and concurrent
        // workers can hold distinct planes live at once. Add a 1/8 concurrency
        // margin to the scratch term. The admission estimate is conservative
        // for the scorer geometries checked in benchmarks/ram_audit_2026-12-12.
        let scratch = scratch_planes
            .checked_add(scratch_planes / 8)?
            .checked_add(cache_bytes)?;
        // Each construction scale owns a pool of at most MAX_POOL_BUFFERS
        // Vec descriptors; compare shares the full scale's pool.
        let pool_metadata = scales
            .checked_mul(cache_buffers)?
            .checked_mul(core::mem::size_of::<Vec<f32>>())?;
        let exact_extra = if params.numerics() == crate::Numerics::LibjxlExact {
            // Exact uses a half-resolution interleaved RGB subsample and
            // transposed FIR buffers; charge three additional planes per scale.
            full.checked_add(half)?.checked_mul(3)?
        } else {
            0
        };
        reference
            .checked_add(scratch)?
            .checked_add(pool_metadata)?
            .checked_add(exact_extra)
    }

    /// Heap bytes of the **persistent precompute** actually held by this
    /// live reference (full + optional half `ScaleData`). This is what
    /// [`Self::estimated_reference_bytes`] predicts a-priori.
    #[must_use]
    pub fn precompute_bytes(&self) -> usize {
        self.full.byte_size() + self.half.as_ref().map_or(0, ScaleData::byte_size)
    }

    /// Total heap bytes this reference currently retains: the persistent
    /// precompute ([`Self::precompute_bytes`]) plus the retained
    /// strip-walker source and any idle buffers cached in the internal
    /// buffer pool. Useful for memory introspection / budget accounting
    /// across batches.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.precompute_bytes()
            + self.source.as_ref().map_or(0, ReferenceSource::byte_size)
            + self.pool.retained_bytes()
    }

    /// Precompute reference data from an `ImgRef<RGB8>` (sRGB).
    ///
    /// Convenience wrapper around [`new`](Self::new) that accepts `imgref` types.
    ///
    /// # Errors
    /// Returns an error if the image is smaller than 8x8 pixels.
    #[cfg(feature = "imgref")]
    pub fn from_srgb(
        img: imgref::ImgRef<rgb::RGB8>,
        params: ButteraugliParams,
    ) -> Result<Self, ButteraugliError> {
        params.validate()?;
        let (width, height) = (img.width(), img.height());
        let expected_size = width
            .checked_mul(height)
            .and_then(|wh| wh.checked_mul(3))
            .ok_or(ButteraugliError::DimensionOverflow { width, height })?;
        if width < MIN_SIZE_FOR_MULTIRESOLUTION || height < MIN_SIZE_FOR_MULTIRESOLUTION {
            return Err(ButteraugliError::InvalidDimensions { width, height });
        }
        // Pack tight sRGB bytes (3 B/px) so the retained strip source matches
        // `new()` instead of keeping a 4x larger linear `Vec<f32>` alive.
        let mut srgb = Vec::with_capacity(expected_size);
        for row in img.rows() {
            for px in row {
                srgb.push(px.r);
                srgb.push(px.g);
                srgb.push(px.b);
            }
        }
        let linear = crate::exact::srgb_bytes(&srgb, params.numerics());
        Self::new_linear_trusted_stop(
            &linear,
            width,
            height,
            params,
            Some(ReferenceSource::Srgb(srgb)),
            &enough::Unstoppable,
        )
    }

    /// Precompute reference data from an `ImgRef<RGB<f32>>` (linear RGB).
    ///
    /// Convenience wrapper around [`new_linear`](Self::new_linear) that accepts `imgref` types.
    ///
    /// # Errors
    /// Returns an error if the image is smaller than 8x8 pixels.
    #[cfg(feature = "imgref")]
    pub fn from_linear(
        img: imgref::ImgRef<rgb::RGB<f32>>,
        params: ButteraugliParams,
    ) -> Result<Self, ButteraugliError> {
        params.validate()?;
        let (width, height) = (img.width(), img.height());
        width
            .checked_mul(height)
            .and_then(|wh| wh.checked_mul(3))
            .ok_or(ButteraugliError::DimensionOverflow { width, height })?;
        if width < MIN_SIZE_FOR_MULTIRESOLUTION || height < MIN_SIZE_FOR_MULTIRESOLUTION {
            return Err(ButteraugliError::InvalidDimensions { width, height });
        }
        let rgb = crate::diff::imgref_rgbf32_to_f32_vec(img);
        check_finite_f32(&rgb, "linear rgb")?;
        let mut reference =
            Self::new_linear_trusted_stop(&rgb, width, height, params, None, &enough::Unstoppable)?;
        // Move the owned buffer into the strip source instead of cloning it.
        reference.source = Some(ReferenceSource::Linear(rgb));
        Ok(reference)
    }

    /// Compare a distorted sRGB image (as `ImgRef<RGB8>`) against the reference.
    ///
    /// # Errors
    /// Returns an error if dimensions don't match the reference.
    #[cfg(feature = "imgref")]
    pub fn compare_srgb(
        &self,
        img: imgref::ImgRef<rgb::RGB8>,
    ) -> Result<ButteraugliResult, ButteraugliError> {
        self.compare_srgb_with_stop(img, &enough::Unstoppable)
    }

    /// Cancellable variant of [`Self::compare_srgb`].
    ///
    /// `stop` is checked before input conversion, between pipeline stages, and
    /// at 64-row intervals inside kernel passes; a cancelled token returns
    /// [`ButteraugliError::Cancelled`]. [`enough::Unstoppable`] makes this
    /// behave identically to [`Self::compare_srgb`] at zero cost.
    ///
    /// # Errors
    /// As [`Self::compare_srgb`], plus [`ButteraugliError::Cancelled`] if
    /// `stop` signals cancellation.
    #[cfg(feature = "imgref")]
    pub fn compare_srgb_with_stop(
        &self,
        img: imgref::ImgRef<rgb::RGB8>,
        stop: &dyn Stop,
    ) -> Result<ButteraugliResult, ButteraugliError> {
        if img.width() != self.width || img.height() != self.height {
            return Err(ButteraugliError::DimensionMismatch {
                w1: self.width,
                h1: self.height,
                w2: img.width(),
                h2: img.height(),
            });
        }
        stop.check().map_err(ButteraugliError::Cancelled)?;
        let linear = crate::exact::srgb_imgref(img, self.params.numerics());
        self.compare_linear_with_stop(&linear, stop)
    }

    /// Compare a distorted linear RGB image (as `ImgRef<RGB<f32>>`) against the reference.
    ///
    /// # Errors
    /// Returns an error if dimensions don't match the reference.
    #[cfg(feature = "imgref")]
    pub fn compare_linear_imgref(
        &self,
        img: imgref::ImgRef<rgb::RGB<f32>>,
    ) -> Result<ButteraugliResult, ButteraugliError> {
        self.compare_linear_imgref_with_stop(img, &enough::Unstoppable)
    }

    /// Cancellable variant of [`Self::compare_linear_imgref`].
    ///
    /// `stop` is checked before input conversion, between pipeline stages, and
    /// at 64-row intervals inside kernel passes; a cancelled token returns
    /// [`ButteraugliError::Cancelled`]. [`enough::Unstoppable`] makes this
    /// behave identically to [`Self::compare_linear_imgref`] at zero cost.
    ///
    /// # Errors
    /// As [`Self::compare_linear_imgref`], plus [`ButteraugliError::Cancelled`]
    /// if `stop` signals cancellation.
    #[cfg(feature = "imgref")]
    pub fn compare_linear_imgref_with_stop(
        &self,
        img: imgref::ImgRef<rgb::RGB<f32>>,
        stop: &dyn Stop,
    ) -> Result<ButteraugliResult, ButteraugliError> {
        if img.width() != self.width || img.height() != self.height {
            return Err(ButteraugliError::DimensionMismatch {
                w1: self.width,
                h1: self.height,
                w2: img.width(),
                h2: img.height(),
            });
        }
        stop.check().map_err(ButteraugliError::Cancelled)?;
        let rgb = crate::diff::imgref_rgbf32_to_f32_vec(img);
        self.compare_linear_with_stop(&rgb, stop)
    }

    /// Internal comparison implementation for sRGB input.
    ///
    /// Converts sRGB to linear and delegates to the linear path.
    fn compare_impl(
        &self,
        rgb: &[u8],
        stop: &dyn Stop,
    ) -> Result<ButteraugliResult, ButteraugliError> {
        let linear = crate::exact::srgb_bytes(rgb, self.params.numerics());
        self.compare_linear_impl(&linear, stop)
    }

    /// Internal comparison implementation for linear RGB input.
    ///
    /// Computes full-resolution diffmap using precomputed reference, then adds
    /// a single half-resolution sub-level via AddSupersampled2x. This matches
    /// C++ `ButteraugliComparator::Diffmap` which only uses one sub-level.
    ///
    /// The cooperative-cancellation check lives here, at the outermost
    /// per-scale boundary — *before* the full-res + half-res scale dispatch
    /// (`maybe_join`) below — so a `cancel()` between warm-ref compares is
    /// honoured without ever entering the per-pixel kernels in
    /// `opsin`/`psycho`/`mask`/`malta`/`blur`. Those inner loops carry no check.
    /// Crate-internal mode-aware comparison (`want_diffmap = false` skips the
    /// full-resolution diffmap allocation and reduces directly row-by-row).
    fn compare_linear_impl(
        &self,
        rgb: &[f32],
        stop: &dyn Stop,
    ) -> Result<ButteraugliResult, ButteraugliError> {
        self.compare_linear_impl_mode(rgb, self.params.compute_diffmap(), stop)
    }

    fn compare_linear_impl_mode(
        &self,
        rgb: &[f32],
        want_diffmap: bool,
        stop: &dyn Stop,
    ) -> Result<ButteraugliResult, ButteraugliError> {
        // Cooperative cancellation: outermost per-scale boundary — checked
        // before the scale dispatch below, never inside the kernels.
        stop.check().map_err(ButteraugliError::Cancelled)?;

        if self.params.numerics() == crate::Numerics::LibjxlExact {
            return crate::exact::compare_reference_mode(
                &self.full.psycho,
                &self.full.mask,
                self.half.as_ref().map(|s| (&s.psycho, &s.mask)),
                crate::exact::Input::Interleaved(rgb),
                &self.params,
                &self.pool,
                want_diffmap,
                stop,
            );
        }

        let intensity_target = self.params.intensity_target();
        let width = self.width;
        let height = self.height;
        let params = &self.params;
        let full_psycho = &self.full.psycho;
        let full_mask = &self.full.mask;
        let half_ref = self.half.as_ref();
        let pool = &self.pool;

        let stop = stop.may_stop().then_some(stop);

        if !want_diffmap {
            let (rfull, rsub) = maybe_join(
                || -> Result<(PsychoImage, Image3F), enough::StopReason> {
                    let xyb2 = linear_rgb_to_xyb_butteraugli_stop(
                        rgb,
                        width,
                        height,
                        intensity_target,
                        pool,
                        &stop,
                    )?;
                    let ps2 = separate_frequencies_owned(xyb2, pool, &stop)?;
                    let mut block_diff_ac = match compute_psycho_diff_malta(
                        full_psycho,
                        &ps2,
                        params.hf_asymmetry(),
                        params.xmul(),
                        pool,
                        &stop,
                    ) {
                        Ok(v) => v,
                        Err(e) => {
                            ps2.recycle(pool);
                            return Err(e);
                        }
                    };
                    if let Err(e) = crate::mask::apply_mask_correction_precomputed_stop(
                        full_mask,
                        &ps2.hf,
                        &ps2.uhf,
                        Some(block_diff_ac.plane_mut(1)),
                        pool,
                        &stop,
                    ) {
                        ps2.recycle(pool);
                        block_diff_ac.recycle(pool);
                        return Err(e);
                    }
                    Ok((ps2, block_diff_ac))
                },
                || -> Result<Option<ImageF>, enough::StopReason> {
                    match half_ref {
                        Some(half) => {
                            let (sub_rgb, sw, sh) =
                                subsample_linear_rgb_2x_stop(rgb, width, height, pool, &stop)?;
                            let sub_xyb_res = linear_rgb_to_xyb_butteraugli_stop(
                                &sub_rgb,
                                sw,
                                sh,
                                intensity_target,
                                pool,
                                &stop,
                            );
                            pool.put(sub_rgb);
                            let sub_xyb = sub_xyb_res?;
                            let sub_ps = separate_frequencies_owned(sub_xyb, pool, &stop)?;
                            let dm_res = compute_diffmap_with_precomputed(
                                &half.psycho,
                                &sub_ps,
                                &half.mask,
                                params,
                                pool,
                                &stop,
                            );
                            sub_ps.recycle(pool);
                            Ok(Some(dm_res?))
                        }
                        None => Ok(None),
                    }
                },
            );
            let (ps2, block_diff_ac) = match rfull {
                Ok(v) => v,
                Err(e) => {
                    if let Ok(Some(sub)) = rsub {
                        sub.recycle(pool);
                    }
                    return Err(ButteraugliError::Cancelled(e));
                }
            };
            let sub_diffmap = match rsub {
                Ok(v) => v,
                Err(e) => {
                    ps2.recycle(pool);
                    block_diff_ac.recycle(pool);
                    return Err(ButteraugliError::Cancelled(e));
                }
            };
            let reduced = crate::diff::combine_channels_and_reduce_score_only(
                &full_mask.mask,
                &full_psycho.lf,
                &ps2.lf,
                &block_diff_ac,
                sub_diffmap.as_ref(),
                params.xmul(),
                stop,
            );
            ps2.recycle(pool);
            block_diff_ac.recycle(pool);
            if let Some(sub) = sub_diffmap {
                sub.recycle(pool);
            }
            let (score, pnorm_3) = reduced.map_err(ButteraugliError::Cancelled)?;
            return Ok(ButteraugliResult::score_only(score, pnorm_3));
        }

        // Run full-res and half-res in parallel (shared pool via Mutex)
        let (rdiffmap, rsub) = maybe_join(
            || -> Result<ImageF, enough::StopReason> {
                let xyb2 = linear_rgb_to_xyb_butteraugli_stop(
                    rgb,
                    width,
                    height,
                    intensity_target,
                    pool,
                    &stop,
                )?;
                let ps2 = separate_frequencies_owned(xyb2, pool, &stop)?;
                let dm_res = compute_diffmap_with_precomputed(
                    full_psycho,
                    &ps2,
                    full_mask,
                    params,
                    pool,
                    &stop,
                );
                ps2.recycle(pool);
                dm_res
            },
            || -> Result<Option<ImageF>, enough::StopReason> {
                match half_ref {
                    Some(half) => {
                        let (sub_rgb, sw, sh) =
                            subsample_linear_rgb_2x_stop(rgb, width, height, pool, &stop)?;
                        let sub_xyb_res = linear_rgb_to_xyb_butteraugli_stop(
                            &sub_rgb,
                            sw,
                            sh,
                            intensity_target,
                            pool,
                            &stop,
                        );
                        pool.put(sub_rgb); // B7b: return subsample buffer to pool
                        let sub_xyb = sub_xyb_res?;
                        let sub_ps = separate_frequencies_owned(sub_xyb, pool, &stop)?;
                        let dm_res = compute_diffmap_with_precomputed(
                            &half.psycho,
                            &sub_ps,
                            &half.mask,
                            params,
                            pool,
                            &stop,
                        );
                        sub_ps.recycle(pool);
                        Ok(Some(dm_res?))
                    }
                    None => Ok(None),
                }
            },
        );
        let mut diffmap = match rdiffmap {
            Ok(v) => v,
            Err(e) => {
                if let Ok(Some(sub)) = rsub {
                    sub.recycle(pool);
                }
                return Err(ButteraugliError::Cancelled(e));
            }
        };
        let sub_diffmap = match rsub {
            Ok(v) => v,
            Err(e) => {
                diffmap.recycle(pool);
                return Err(ButteraugliError::Cancelled(e));
            }
        };

        if let Some(sub) = sub_diffmap {
            add_supersampled_2x(&sub, 0.5, &mut diffmap);
            sub.recycle(pool); // B7a: sub_diffmap buffer back to pool
        }

        let (score, pnorm_3) = compute_score_from_diffmap(&diffmap);

        Ok(ButteraugliResult::from_image(score, pnorm_3, Some(diffmap)))
    }

    /// Lend a native diffmap before its scratch is recycled. No map export or
    /// input packing occurs. Planes use independent strides and may omit final
    /// padding. Values are linear sRGB/BT.709 D65; 1.0 has the reference's
    /// configured intensity in cd/m². The consumer cannot retain the map borrow.
    ///
    /// # Errors
    /// Refuses geometry/nonfinite active samples, cancellation or a native
    /// computation failure. Cancellation is checked before invoking the consumer.
    #[cfg(feature = "imgref")]
    pub fn compare_linear_planes_with<T>(
        &self,
        planes: [imgref::ImgRef<'_, f32>; 3],
        stop: &dyn Stop,
        consume: impl FnOnce(f64, f64, imgref::ImgRef<'_, f32>) -> T,
    ) -> Result<T, ButteraugliError> {
        self.compare_linear_planes_with_pulse(planes, &how_far::StopOnly::borrowed(stop), consume)
    }

    /// Lend a pooled full-frame diffmap with exact active-scale channel-row progress.
    ///
    /// # Errors
    /// Same input, cancellation and numerical errors as [`Self::compare_linear_planes_with`].
    #[cfg(feature = "imgref")]
    pub fn compare_linear_planes_with_pulse<T>(
        &self,
        planes: [imgref::ImgRef<'_, f32>; 3],
        pulse: &dyn how_far::Pulse,
        consume: impl FnOnce(f64, f64, imgref::ImgRef<'_, f32>) -> T,
    ) -> Result<T, ButteraugliError> {
        self.compare_linear_planes_with_mode(
            planes.map(PlaneView::from_imgref),
            true,
            pulse,
            |s, p, m| consume(s, p, m.expect("requested map").into_imgref()),
        )
    }

    #[cfg_attr(not(any(feature = "imgref", feature = "zenpsy")), allow(dead_code))]
    pub(crate) fn compare_linear_planes_with_mode<T>(
        &self,
        planes: [PlaneView<'_, f32>; 3],
        want_diffmap: bool,
        pulse: &dyn how_far::Pulse,
        consume: impl FnOnce(f64, f64, Option<PlaneView<'_, f32>>) -> T,
    ) -> Result<T, ButteraugliError> {
        pulse.check().map_err(ButteraugliError::Cancelled)?;
        validate_linear_planes(planes, self.width, self.height)?;
        if want_diffmap {
            return self.compare_linear_planes_impl_with_pulse(
                planes,
                pulse,
                |score, p3, map| {
                    if !score.is_finite() || !p3.is_finite() {
                        return Err(ButteraugliError::NonFiniteResult);
                    }
                    pulse.check().map_err(ButteraugliError::Cancelled)?;
                    Ok(consume(score, p3, Some(map)))
                },
            )?;
        }

        if self.params.numerics() == crate::Numerics::LibjxlExact {
            let result = crate::exact::compare_reference_with_pulse(
                &self.full.psycho,
                &self.full.mask,
                self.half.as_ref().map(|s| (&s.psycho, &s.mask)),
                crate::exact::Input::Planes(planes),
                &self.params,
                &self.pool,
                false,
                pulse,
                |score, pnorm_3, _| ButteraugliResult::score_only(score, pnorm_3),
            )?;
            if !result.score.is_finite() || !result.pnorm_3.is_finite() {
                return Err(ButteraugliError::NonFiniteResult);
            }
            pulse.check().map_err(ButteraugliError::Cancelled)?;
            return Ok(consume(result.score, result.pnorm_3, None));
        }

        let intensity_target = self.params.intensity_target();
        let params = &self.params;
        let full_psycho = &self.full.psycho;
        let full_mask = &self.full.mask;
        let half_ref = self.half.as_ref();
        let pool = &self.pool;
        let stop_opt = pulse.may_stop().then_some(pulse as &dyn Stop);

        let (rfull, rsub) = crate::progress::join_scales(
            pulse,
            self.height,
            half_ref.is_some(),
            |scale| -> Result<(PsychoImage, Image3F), enough::StopReason> {
                let stop_opt = scale.may_stop().then_some(scale as &dyn Stop);
                let xyb2 = crate::opsin::linear_planes_to_xyb_butteraugli_with_pulse(
                    planes,
                    intensity_target,
                    pool,
                    scale,
                )?;
                let ps2 = separate_frequencies_owned(xyb2, pool, &stop_opt)?;
                let mut block_diff_ac = match compute_psycho_diff_malta(
                    full_psycho,
                    &ps2,
                    params.hf_asymmetry(),
                    params.xmul(),
                    pool,
                    &stop_opt,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        ps2.recycle(pool);
                        return Err(e);
                    }
                };
                if let Err(e) = crate::mask::apply_mask_correction_precomputed_stop(
                    full_mask,
                    &ps2.hf,
                    &ps2.uhf,
                    Some(block_diff_ac.plane_mut(1)),
                    pool,
                    &stop_opt,
                ) {
                    ps2.recycle(pool);
                    block_diff_ac.recycle(pool);
                    return Err(e);
                }
                Ok((ps2, block_diff_ac))
            },
            |scale| -> Result<Option<ImageF>, enough::StopReason> {
                let stop_opt = scale.may_stop().then_some(scale as &dyn Stop);
                match half_ref {
                    Some(half) => {
                        stop_opt.check()?;
                        let (sub_r, sub_g, sub_b, sw, sh) =
                            subsample_planar_rgb_views_2x(planes, pool);
                        let sub_xyb_res = crate::opsin::linear_planes_to_xyb_butteraugli_with_pulse(
                            [&sub_r[..], &sub_g[..], &sub_b[..]].map(|p| PlaneView::new(p, sw, sh)),
                            intensity_target,
                            pool,
                            scale,
                        );
                        pool.put(sub_r);
                        pool.put(sub_g);
                        pool.put(sub_b);
                        let sub_xyb = sub_xyb_res?;
                        let sub_ps = separate_frequencies_owned(sub_xyb, pool, &stop_opt)?;
                        let dm_res = compute_diffmap_with_precomputed(
                            &half.psycho,
                            &sub_ps,
                            &half.mask,
                            params,
                            pool,
                            &stop_opt,
                        );
                        sub_ps.recycle(pool);
                        Ok(Some(dm_res?))
                    }
                    None => Ok(None),
                }
            },
        );
        let (ps2, block_diff_ac) = match rfull {
            Ok(v) => v,
            Err(e) => {
                if let Ok(Some(sub)) = rsub {
                    sub.recycle(pool);
                }
                return Err(ButteraugliError::Cancelled(e));
            }
        };
        let sub_diffmap = match rsub {
            Ok(v) => v,
            Err(e) => {
                ps2.recycle(pool);
                block_diff_ac.recycle(pool);
                return Err(ButteraugliError::Cancelled(e));
            }
        };
        let reduced = crate::diff::combine_channels_and_reduce_score_only(
            &full_mask.mask,
            &full_psycho.lf,
            &ps2.lf,
            &block_diff_ac,
            sub_diffmap.as_ref(),
            params.xmul(),
            stop_opt,
        );
        ps2.recycle(pool);
        block_diff_ac.recycle(pool);
        if let Some(sub) = sub_diffmap {
            sub.recycle(pool);
        }
        let (score, pnorm_3) = reduced.map_err(ButteraugliError::Cancelled)?;
        if !score.is_finite() || !pnorm_3.is_finite() {
            return Err(ButteraugliError::NonFiniteResult);
        }
        pulse.check().map_err(ButteraugliError::Cancelled)?;
        Ok(consume(score, pnorm_3, None))
    }

    /// Internal comparison implementation for planar linear RGB input,
    /// writing the diffmap into a caller-owned `Vec<f32>` (B7a, 2026-05-23).
    ///
    /// Mirrors `compare_linear_planar_impl` but recycles the final diffmap
    /// buffer via the persistent `BufferPool` and copies the result into the
    /// caller's Vec. The caller's Vec is resized to `width * height`.
    /// Crate-internal: the compare body with **no** buffer-size or finiteness
    /// validation. Callers must have already established that each plane holds
    /// at least `stride * self.height` finite samples.
    /// [`crate::linear_planes::Scorer`] does exactly that at `LinearPlanes`
    /// construction, so routing through here avoids re-scanning every sample
    /// on every score call (+3.6% at 1024x1024, measured 2026-08-28).
    pub(crate) fn compare_linear_planar_impl_into(
        &self,
        r: &[f32],
        g: &[f32],
        b: &[f32],
        stride: usize,
        diffmap_out: &mut Vec<f32>,
        stop: &dyn Stop,
    ) -> Result<(f64, f64), ButteraugliError> {
        self.compare_linear_planes_impl_with(
            [r, g, b].map(|p| PlaneView::new_stride(p, self.width, self.height, stride)),
            stop,
            |score, pnorm_3, map| {
                let needed = self.width * self.height;
                diffmap_out.resize(needed, 0.0);
                if map.stride() == self.width {
                    diffmap_out.copy_from_slice(&map.buf()[..needed]);
                } else {
                    for (dst, src) in diffmap_out.chunks_exact_mut(self.width).zip(map.rows()) {
                        dst.copy_from_slice(src);
                    }
                }
                (score, pnorm_3)
            },
        )
    }

    fn compare_linear_planes_impl_with<T>(
        &self,
        planes: [PlaneView<'_, f32>; 3],
        stop: &dyn Stop,
        consume: impl FnOnce(f64, f64, PlaneView<'_, f32>) -> T,
    ) -> Result<T, ButteraugliError> {
        self.compare_linear_planes_impl_with_pulse(
            planes,
            &how_far::StopOnly::borrowed(stop),
            consume,
        )
    }

    fn compare_linear_planes_impl_with_pulse<T>(
        &self,
        planes: [PlaneView<'_, f32>; 3],
        pulse: &dyn how_far::Pulse,
        consume: impl FnOnce(f64, f64, PlaneView<'_, f32>) -> T,
    ) -> Result<T, ButteraugliError> {
        // Cooperative cancellation: outermost per-scale boundary — checked
        // before the scale dispatch below, never inside the kernels.
        pulse.check().map_err(ButteraugliError::Cancelled)?;

        if self.params.numerics() == crate::Numerics::LibjxlExact {
            return crate::exact::compare_reference_with_pulse(
                &self.full.psycho,
                &self.full.mask,
                self.half.as_ref().map(|s| (&s.psycho, &s.mask)),
                crate::exact::Input::Planes(planes),
                &self.params,
                &self.pool,
                true,
                pulse,
                |s, p, m| consume(s, p, m.expect("requested map")),
            );
        }

        let intensity_target = self.params.intensity_target();
        let width = self.width;
        let height = self.height;
        let params = &self.params;
        let full_psycho = &self.full.psycho;
        let full_mask = &self.full.mask;
        let half_ref = self.half.as_ref();
        let pool = &self.pool;

        let (rdiffmap, rsub) = crate::progress::join_scales(
            pulse,
            height,
            half_ref.is_some(),
            |scale| -> Result<ImageF, enough::StopReason> {
                let stop = scale.may_stop().then_some(scale as &dyn Stop);
                let xyb2 = crate::opsin::linear_planes_to_xyb_butteraugli_with_pulse(
                    planes,
                    intensity_target,
                    pool,
                    scale,
                )?;
                let ps2 = separate_frequencies_owned(xyb2, pool, &stop)?;
                let dm = compute_diffmap_with_precomputed(
                    full_psycho,
                    &ps2,
                    full_mask,
                    params,
                    pool,
                    &stop,
                );
                ps2.recycle(pool);
                dm
            },
            |scale| -> Result<Option<ImageF>, enough::StopReason> {
                let stop = scale.may_stop().then_some(scale as &dyn Stop);
                match half_ref {
                    Some(half) => {
                        let (sub_r, sub_g, sub_b, sw, sh) =
                            subsample_planar_rgb_views_2x(planes, pool);
                        let sub_xyb = crate::opsin::linear_planes_to_xyb_butteraugli_with_pulse(
                            [&sub_r[..], &sub_g[..], &sub_b[..]].map(|p| PlaneView::new(p, sw, sh)),
                            intensity_target,
                            pool,
                            scale,
                        );
                        pool.put(sub_r);
                        pool.put(sub_g);
                        pool.put(sub_b);
                        let sub_ps = separate_frequencies_owned(sub_xyb?, pool, &stop)?;
                        let dm = compute_diffmap_with_precomputed(
                            &half.psycho,
                            &sub_ps,
                            &half.mask,
                            params,
                            pool,
                            &stop,
                        );
                        sub_ps.recycle(pool);
                        dm.map(Some)
                    }
                    None => Ok(None),
                }
            },
        );
        let mut diffmap = match rdiffmap {
            Ok(dm) => dm,
            Err(e) => {
                if let Ok(Some(sub)) = rsub {
                    sub.recycle(pool);
                }
                return Err(ButteraugliError::Cancelled(e));
            }
        };
        let sub_diffmap = match rsub {
            Ok(dm) => dm,
            Err(e) => {
                diffmap.recycle(pool);
                return Err(ButteraugliError::Cancelled(e));
            }
        };

        if let Some(sub) = sub_diffmap {
            add_supersampled_2x(&sub, 0.5, &mut diffmap);
            sub.recycle(pool);
        }

        let (score, pnorm_3) = compute_score_from_diffmap(&diffmap);

        let diffmap = crate::image::PooledImageF::wrap(diffmap, pool);
        let view = PlaneView::new_stride(diffmap.data(), width, height, diffmap.stride());
        Ok(consume(score, pnorm_3, view))
    }

    /// Internal comparison implementation for planar linear RGB input.
    /// Crate-internal: see [`Self::compare_linear_planar_impl_into`] for the
    /// precondition the caller must have already established.
    pub(crate) fn compare_linear_planar_impl(
        &self,
        r: &[f32],
        g: &[f32],
        b: &[f32],
        stride: usize,
        stop: &dyn Stop,
    ) -> Result<ButteraugliResult, ButteraugliError> {
        // Cooperative cancellation: outermost per-scale boundary — checked
        // before the scale dispatch below, never inside the kernels.
        stop.check().map_err(ButteraugliError::Cancelled)?;

        if self.params.numerics() == crate::Numerics::LibjxlExact {
            let result = crate::exact::compare_reference_mode(
                &self.full.psycho,
                &self.full.mask,
                self.half.as_ref().map(|s| (&s.psycho, &s.mask)),
                crate::exact::Input::Planar([r, g, b], stride),
                &self.params,
                &self.pool,
                self.params.compute_diffmap(),
                stop,
            )?;
            return Ok(result);
        }

        let intensity_target = self.params.intensity_target();
        let width = self.width;
        let height = self.height;
        let params = &self.params;
        let full_psycho = &self.full.psycho;
        let full_mask = &self.full.mask;
        let half_ref = self.half.as_ref();
        let pool = &self.pool;

        let stop = stop.may_stop().then_some(stop);

        if !self.params.compute_diffmap() {
            // Score-only: same pipeline as the diffmap path, but the channel
            // combination reduces row-by-row without materializing the
            // full-resolution diffmap. Bit-identical scores — see
            // combine_channels_and_reduce_score_only.
            let (rfull, rsub) = maybe_join(
                || -> Result<(PsychoImage, Image3F), enough::StopReason> {
                    let xyb2 = linear_planar_to_xyb_butteraugli_stop(
                        r,
                        g,
                        b,
                        width,
                        height,
                        stride,
                        intensity_target,
                        pool,
                        &stop,
                    )?;
                    let ps2 = separate_frequencies_owned(xyb2, pool, &stop)?;
                    let mut block_diff_ac = match compute_psycho_diff_malta(
                        full_psycho,
                        &ps2,
                        params.hf_asymmetry(),
                        params.xmul(),
                        pool,
                        &stop,
                    ) {
                        Ok(v) => v,
                        Err(e) => {
                            ps2.recycle(pool);
                            return Err(e);
                        }
                    };
                    if let Err(e) = crate::mask::apply_mask_correction_precomputed_stop(
                        full_mask,
                        &ps2.hf,
                        &ps2.uhf,
                        Some(block_diff_ac.plane_mut(1)),
                        pool,
                        &stop,
                    ) {
                        ps2.recycle(pool);
                        block_diff_ac.recycle(pool);
                        return Err(e);
                    }
                    Ok((ps2, block_diff_ac))
                },
                || -> Result<Option<ImageF>, enough::StopReason> {
                    match half_ref {
                        Some(half) => {
                            let (sub_r, sub_g, sub_b, sw, sh) =
                                subsample_planar_rgb_2x(r, g, b, width, height, stride, pool);
                            let sub_xyb_res = linear_planar_to_xyb_butteraugli_stop(
                                &sub_r,
                                &sub_g,
                                &sub_b,
                                sw,
                                sh,
                                sw,
                                intensity_target,
                                pool,
                                &stop,
                            );
                            pool.put(sub_r);
                            pool.put(sub_g);
                            pool.put(sub_b);
                            let sub_xyb = sub_xyb_res?;
                            let sub_ps = separate_frequencies_owned(sub_xyb, pool, &stop)?;
                            let dm_res = compute_diffmap_with_precomputed(
                                &half.psycho,
                                &sub_ps,
                                &half.mask,
                                params,
                                pool,
                                &stop,
                            );
                            sub_ps.recycle(pool);
                            Ok(Some(dm_res?))
                        }
                        None => Ok(None),
                    }
                },
            );
            let (ps2, block_diff_ac) = match rfull {
                Ok(v) => v,
                Err(e) => {
                    if let Ok(Some(sub)) = rsub {
                        sub.recycle(pool);
                    }
                    return Err(ButteraugliError::Cancelled(e));
                }
            };
            let sub_diffmap = match rsub {
                Ok(v) => v,
                Err(e) => {
                    ps2.recycle(pool);
                    block_diff_ac.recycle(pool);
                    return Err(ButteraugliError::Cancelled(e));
                }
            };
            let reduced = crate::diff::combine_channels_and_reduce_score_only(
                &full_mask.mask,
                &full_psycho.lf,
                &ps2.lf,
                &block_diff_ac,
                sub_diffmap.as_ref(),
                params.xmul(),
                stop,
            );
            ps2.recycle(pool);
            block_diff_ac.recycle(pool);
            if let Some(sub) = sub_diffmap {
                sub.recycle(pool);
            }
            let (score, pnorm_3) = reduced.map_err(ButteraugliError::Cancelled)?;
            return Ok(ButteraugliResult::score_only(score, pnorm_3));
        }

        // Run full-res and half-res in parallel (shared pool via Mutex)
        let (rdiffmap, rsub) = maybe_join(
            || -> Result<ImageF, enough::StopReason> {
                let xyb2 = linear_planar_to_xyb_butteraugli_stop(
                    r,
                    g,
                    b,
                    width,
                    height,
                    stride,
                    intensity_target,
                    pool,
                    &stop,
                )?;
                let ps2 = separate_frequencies_owned(xyb2, pool, &stop)?;
                let dm = compute_diffmap_with_precomputed(
                    full_psycho,
                    &ps2,
                    full_mask,
                    params,
                    pool,
                    &stop,
                );
                ps2.recycle(pool);
                dm
            },
            || -> Result<Option<ImageF>, enough::StopReason> {
                match half_ref {
                    Some(half) => {
                        let (sub_r, sub_g, sub_b, sw, sh) =
                            subsample_planar_rgb_2x(r, g, b, width, height, stride, pool);
                        let sub_xyb = linear_planar_to_xyb_butteraugli_stop(
                            &sub_r,
                            &sub_g,
                            &sub_b,
                            sw,
                            sh,
                            sw,
                            intensity_target,
                            pool,
                            &stop,
                        );
                        // B7b: return subsample buffers to pool for reuse even on cancel
                        pool.put(sub_r);
                        pool.put(sub_g);
                        pool.put(sub_b);
                        let sub_xyb = sub_xyb?;
                        let sub_ps = separate_frequencies_owned(sub_xyb, pool, &stop)?;
                        let dm = compute_diffmap_with_precomputed(
                            &half.psycho,
                            &sub_ps,
                            &half.mask,
                            params,
                            pool,
                            &stop,
                        );
                        sub_ps.recycle(pool);
                        Ok(Some(dm?))
                    }
                    None => Ok(None),
                }
            },
        );

        let mut diffmap = match rdiffmap {
            Ok(dm) => dm,
            Err(err) => {
                if let Ok(Some(sub)) = rsub {
                    sub.recycle(pool);
                }
                return Err(ButteraugliError::Cancelled(err));
            }
        };
        let sub_diffmap = match rsub {
            Ok(sub) => sub,
            Err(err) => {
                diffmap.recycle(pool);
                return Err(ButteraugliError::Cancelled(err));
            }
        };

        if let Some(sub) = sub_diffmap {
            add_supersampled_2x(&sub, 0.5, &mut diffmap);
            sub.recycle(pool); // B7a: sub_diffmap buffer back to pool
        }

        let (score, pnorm_3) = compute_score_from_diffmap(&diffmap);

        Ok(ButteraugliResult::from_image(score, pnorm_3, Some(diffmap)))
    }
}

// ============================================================================
// Internal functions (factored out from diff.rs for reuse)
// ============================================================================

use crate::consts::{
    NORM1_HF, NORM1_HF_X, NORM1_MF, NORM1_MF_X, NORM1_UHF, NORM1_UHF_X, W_HF_MALTA, W_HF_MALTA_X,
    W_MF_MALTA, W_MF_MALTA_X, W_UHF_MALTA, W_UHF_MALTA_X, WMUL,
};
use crate::malta::malta_diff_map_stop;

/// Computes diffmap using precomputed reference PsychoImage and precomputed mask.
fn compute_diffmap_with_precomputed(
    ps1: &PsychoImage,
    ps2: &PsychoImage,
    precomputed_mask: &PrecomputedMask,
    params: &ButteraugliParams,
    pool: &BufferPool,
    stop: &dyn Stop,
) -> Result<ImageF, enough::StopReason> {
    let stop = stop.may_stop().then_some(stop);
    // Compute AC differences using Malta filter
    let mut block_diff_ac =
        compute_psycho_diff_malta(ps1, ps2, params.hf_asymmetry(), params.xmul(), pool, &stop)?;

    // Apply distorted-side mask correction (blur + mask-to-error accumulation)
    if let Err(e) = crate::mask::apply_mask_correction_precomputed_stop(
        precomputed_mask,
        &ps2.hf,
        &ps2.uhf,
        Some(block_diff_ac.plane_mut(1)),
        pool,
        &stop,
    ) {
        block_diff_ac.recycle(pool);
        return Err(e);
    }

    // Use precomputed mask directly (no copy needed — read-only reference).
    // B7a (2026-05-23): diffmap output now sourced from BufferPool so the
    // ~4 MB/call allocation at 1024² is recycled across buttloop iters.
    let diffmap = match combine_channels_to_diffmap_fused(
        &precomputed_mask.mask,
        &ps1.lf,
        &ps2.lf,
        &block_diff_ac,
        params.xmul(),
        pool,
        stop,
    ) {
        Ok(dm) => dm,
        Err(e) => {
            block_diff_ac.recycle(pool);
            return Err(e);
        }
    };

    // Recycle temporaries back to pool
    block_diff_ac.recycle(pool);

    Ok(diffmap)
}

/// Computes difference between two PsychoImages using Malta filter.
fn compute_psycho_diff_malta(
    ps0: &PsychoImage,
    ps1: &PsychoImage,
    hf_asymmetry: f32,
    _xmul: f32,
    pool: &BufferPool,
    stop: &dyn Stop,
) -> Result<Image3F, enough::StopReason> {
    let stop = stop.may_stop().then_some(stop);
    let width = ps0.width();
    let height = ps0.height();
    let sqrt_hf_asym = hf_asymmetry.sqrt();

    // Run Y-channel and X-channel Malta computations in parallel
    let (rplane_y, rplane_x) = maybe_join(
        || {
            // Y channel: UHF_Y + HF_Y + MF_Y Malta + L2 diffs
            let ry = maybe_join(
                || {
                    malta_diff_map_stop(
                        &ps0.uhf[1],
                        &ps1.uhf[1],
                        W_UHF_MALTA * hf_asymmetry as f64,
                        W_UHF_MALTA / hf_asymmetry as f64,
                        NORM1_UHF,
                        false,
                        pool,
                        &stop,
                    )
                },
                || {
                    maybe_join(
                        || {
                            malta_diff_map_stop(
                                &ps0.hf[1],
                                &ps1.hf[1],
                                W_HF_MALTA * sqrt_hf_asym as f64,
                                W_HF_MALTA / sqrt_hf_asym as f64,
                                NORM1_HF,
                                true,
                                pool,
                                &stop,
                            )
                        },
                        || {
                            malta_diff_map_stop(
                                ps0.mf.plane(1),
                                ps1.mf.plane(1),
                                W_MF_MALTA,
                                W_MF_MALTA,
                                NORM1_MF,
                                true,
                                pool,
                                &stop,
                            )
                        },
                    )
                },
            );

            let (ruhf_y, (rhf_y, rmf_y)) = ry;
            let (uhf_y, hf_y, mf_y) = match (ruhf_y, rhf_y, rmf_y) {
                (Ok(u), Ok(h), Ok(m)) => (u, h, m),
                (ru, rh, rm) => {
                    let mut err = None;
                    match ru {
                        Ok(b) => b.recycle(pool),
                        Err(e) => {
                            err.get_or_insert(e);
                        }
                    }
                    match rh {
                        Ok(b) => b.recycle(pool),
                        Err(e) => {
                            err.get_or_insert(e);
                        }
                    }
                    match rm {
                        Ok(b) => b.recycle(pool),
                        Err(e) => {
                            err.get_or_insert(e);
                        }
                    }
                    return Err(err.expect("at least one error"));
                }
            };

            // Use uhf_y directly as accumulator (no zero-init + add_to needed)
            let mut ac_y = uhf_y;
            // Fuse hf_y + mf_y into a single accumulation pass
            accumulate_two(&hf_y, &mf_y, &mut ac_y);
            hf_y.recycle(pool);
            mf_y.recycle(pool);

            l2_diff_asymmetric(
                &ps0.hf[1],
                &ps1.hf[1],
                WMUL[1] as f32 * hf_asymmetry,
                WMUL[1] as f32 / hf_asymmetry,
                &mut ac_y,
            );
            l2_diff(ps0.mf.plane(1), ps1.mf.plane(1), WMUL[4] as f32, &mut ac_y);

            Ok(ac_y)
        },
        || {
            // X channel: UHF_X + HF_X + MF_X Malta + L2 diffs
            let rx = maybe_join(
                || {
                    malta_diff_map_stop(
                        &ps0.uhf[0],
                        &ps1.uhf[0],
                        W_UHF_MALTA_X * hf_asymmetry as f64,
                        W_UHF_MALTA_X / hf_asymmetry as f64,
                        NORM1_UHF_X,
                        false,
                        pool,
                        &stop,
                    )
                },
                || {
                    maybe_join(
                        || {
                            malta_diff_map_stop(
                                &ps0.hf[0],
                                &ps1.hf[0],
                                W_HF_MALTA_X * sqrt_hf_asym as f64,
                                W_HF_MALTA_X / sqrt_hf_asym as f64,
                                NORM1_HF_X,
                                true,
                                pool,
                                &stop,
                            )
                        },
                        || {
                            malta_diff_map_stop(
                                ps0.mf.plane(0),
                                ps1.mf.plane(0),
                                W_MF_MALTA_X,
                                W_MF_MALTA_X,
                                NORM1_MF_X,
                                true,
                                pool,
                                &stop,
                            )
                        },
                    )
                },
            );

            let (ruhf_x, (rhf_x, rmf_x)) = rx;
            let (uhf_x, hf_x, mf_x) = match (ruhf_x, rhf_x, rmf_x) {
                (Ok(u), Ok(h), Ok(m)) => (u, h, m),
                (ru, rh, rm) => {
                    let mut err = None;
                    match ru {
                        Ok(b) => b.recycle(pool),
                        Err(e) => {
                            err.get_or_insert(e);
                        }
                    }
                    match rh {
                        Ok(b) => b.recycle(pool),
                        Err(e) => {
                            err.get_or_insert(e);
                        }
                    }
                    match rm {
                        Ok(b) => b.recycle(pool),
                        Err(e) => {
                            err.get_or_insert(e);
                        }
                    }
                    return Err(err.expect("at least one error"));
                }
            };

            // Use uhf_x directly as accumulator
            let mut ac_x = uhf_x;
            // Fuse hf_x + mf_x into a single accumulation pass
            accumulate_two(&hf_x, &mf_x, &mut ac_x);
            hf_x.recycle(pool);
            mf_x.recycle(pool);

            l2_diff_asymmetric(
                &ps0.hf[0],
                &ps1.hf[0],
                WMUL[0] as f32 * hf_asymmetry,
                WMUL[0] as f32 / hf_asymmetry,
                &mut ac_x,
            );
            l2_diff(ps0.mf.plane(0), ps1.mf.plane(0), WMUL[3] as f32, &mut ac_x);

            Ok(ac_x)
        },
    );
    let (plane_y, plane_x) = match (rplane_y, rplane_x) {
        (Ok(py), Ok(px)) => (py, px),
        (ry, rx) => {
            let mut err = None;
            match ry {
                Ok(b) => b.recycle(pool),
                Err(e) => {
                    err.get_or_insert(e);
                }
            }
            match rx {
                Ok(b) => b.recycle(pool),
                Err(e) => {
                    err.get_or_insert(e);
                }
            }
            return Err(err.expect("at least one error"));
        }
    };
    if let Err(e) = stop.check() {
        plane_y.recycle(pool);
        plane_x.recycle(pool);
        return Err(e);
    }

    // B channel L2Diff — write-only variant (no zero-init needed)
    let mut plane_b = ImageF::from_pool_dirty(width, height, pool);
    l2_diff_write(
        ps0.mf.plane(2),
        ps1.mf.plane(2),
        WMUL[5] as f32,
        &mut plane_b,
    );

    Ok(Image3F::from_planes(plane_x, plane_y, plane_b))
}

/// Combines AC channels with inline DC diff computation from LF planes.
///
/// Fuses compute_lf_diff + combine_channels_to_diffmap into a single pass,
/// eliminating 3 intermediate DC diff plane allocations and 6MB memory traffic.
#[archmage::autoversion]
#[allow(clippy::too_many_arguments)]
fn combine_channels_to_diffmap_fused(
    _token: archmage::SimdToken,
    mask: &ImageF,
    lf1: &Image3F,
    lf2: &Image3F,
    block_diff_ac: &Image3F,
    xmul: f32,
    pool: &BufferPool,
    stop: Option<&dyn Stop>,
) -> Result<ImageF, enough::StopReason> {
    use crate::consts::{
        MASK_DC_Y_MUL, MASK_DC_Y_OFFSET, MASK_DC_Y_SCALER, MASK_Y_MUL, MASK_Y_OFFSET, MASK_Y_SCALER,
    };

    let width = mask.width();
    let height = mask.height();
    // B7a: pool-backed allocation, recycled on subsequent compare calls.
    // Every pixel is written before being read so dirty is safe.
    let mut diffmap = ImageF::from_pool_dirty(width, height, pool);
    let dc_w0 = WMUL[6] as f32;
    let dc_w1 = WMUL[7] as f32;
    let dc_w2 = WMUL[8] as f32;

    // Precompute f32 mask constants for SIMD-friendly inner loop
    let global_scale = crate::consts::GLOBAL_SCALE;
    let my_mul = MASK_Y_MUL as f32;
    let my_scaler = MASK_Y_SCALER as f32;
    let my_offset = MASK_Y_OFFSET as f32;
    let mdc_mul = MASK_DC_Y_MUL as f32;
    let mdc_scaler = MASK_DC_Y_SCALER as f32;
    let mdc_offset = MASK_DC_Y_OFFSET as f32;

    for y in 0..height {
        if y.is_multiple_of(64)
            && let Err(e) = stop.check()
        {
            diffmap.recycle(pool);
            return Err(e);
        }
        let mask_row = mask.row(y);
        let lf1_0 = lf1.plane(0).row(y);
        let lf1_1 = lf1.plane(1).row(y);
        let lf1_2 = lf1.plane(2).row(y);
        let lf2_0 = lf2.plane(0).row(y);
        let lf2_1 = lf2.plane(1).row(y);
        let lf2_2 = lf2.plane(2).row(y);
        let ac0 = block_diff_ac.plane(0).row(y);
        let ac1 = block_diff_ac.plane(1).row(y);
        let ac2 = block_diff_ac.plane(2).row(y);
        let out = diffmap.row_mut(y);

        for x in 0..width {
            let val = mask_row[x];

            // mask_y in f32: (global_scale * (1 + mul / (scaler * val + offset)))²
            let c_y = my_mul / my_scaler.mul_add(val, my_offset);
            let r_y = global_scale.mul_add(c_y, global_scale);
            let maskval = r_y * r_y;

            // mask_dc_y in f32
            let c_dc = mdc_mul / mdc_scaler.mul_add(val, mdc_offset);
            let r_dc = global_scale.mul_add(c_dc, global_scale);
            let dc_maskval = r_dc * r_dc;

            // DC diff computed inline: d*d*w for each channel
            let d0 = lf1_0[x] - lf2_0[x];
            let d1 = lf1_1[x] - lf2_1[x];
            let d2 = lf1_2[x] - lf2_2[x];
            let dc_masked = (d0 * d0 * dc_w0 * xmul).mul_add(
                dc_maskval,
                (d1 * d1 * dc_w1).mul_add(dc_maskval, d2 * d2 * dc_w2 * dc_maskval),
            );

            let ac_masked =
                (ac0[x] * xmul).mul_add(maskval, ac1[x].mul_add(maskval, ac2[x] * maskval));

            out[x] = (dc_masked + ac_masked).sqrt();
        }
    }

    Ok(diffmap)
}

/// Accumulates two source images into a destination: dst[x] += a[x] + b[x].
#[archmage::autoversion]
fn accumulate_two(_token: archmage::SimdToken, a: &ImageF, b: &ImageF, dst: &mut ImageF) {
    let height = a.height();
    for y in 0..height {
        let ra = a.row(y);
        let rb = b.row(y);
        let rd = dst.row_mut(y);
        for ((d, &va), &vb) in rd.iter_mut().zip(ra.iter()).zip(rb.iter()) {
            *d += va + vb;
        }
    }
}

/// L2 difference (symmetric) - autoversioned for autovectorization.
#[archmage::autoversion]
fn l2_diff(_token: archmage::SimdToken, i0: &ImageF, i1: &ImageF, w: f32, diffmap: &mut ImageF) {
    let height = i0.height();

    for y in 0..height {
        let row0 = i0.row(y);
        let row1 = i1.row(y);
        let row_diff = diffmap.row_mut(y);

        for ((d, &v0), &v1) in row_diff.iter_mut().zip(row0.iter()).zip(row1.iter()) {
            let diff = v0 - v1;
            *d = (diff * diff).mul_add(w, *d);
        }
    }
}

/// L2 difference (symmetric, write-only) - autoversioned for autovectorization.
///
/// Like `l2_diff` but overwrites diffmap instead of accumulating.
/// Use when diffmap is uninitialized or dirty.
#[archmage::autoversion]
fn l2_diff_write(
    _token: archmage::SimdToken,
    i0: &ImageF,
    i1: &ImageF,
    w: f32,
    diffmap: &mut ImageF,
) {
    let height = i0.height();

    for y in 0..height {
        let row0 = i0.row(y);
        let row1 = i1.row(y);
        let row_diff = diffmap.row_mut(y);

        for ((d, &v0), &v1) in row_diff.iter_mut().zip(row0.iter()).zip(row1.iter()) {
            let diff = v0 - v1;
            *d = diff * diff * w;
        }
    }
}

/// L2 difference asymmetric - autoversioned for autovectorization.
#[archmage::autoversion]
fn l2_diff_asymmetric(
    _token: archmage::SimdToken,
    i0: &ImageF,
    i1: &ImageF,
    w_0gt1: f32,
    w_0lt1: f32,
    diffmap: &mut ImageF,
) {
    if w_0gt1 == 0.0 && w_0lt1 == 0.0 {
        return;
    }

    let height = i0.height();
    let vw_0gt1 = w_0gt1 * 0.8;
    let vw_0lt1 = w_0lt1 * 0.8;

    for y in 0..height {
        let row0 = i0.row(y);
        let row1 = i1.row(y);
        let row_diff = diffmap.row_mut(y);

        for ((d, &val0), &val1) in row_diff.iter_mut().zip(row0.iter()).zip(row1.iter()) {
            let diff = val0 - val1;
            let total = (diff * diff).mul_add(vw_0gt1, *d);

            // Branch-free asymmetric penalty:
            // Flip val1 to match val0's sign direction, then clamp.
            let fabs0 = val0.abs();
            let too_small = 0.4 * fabs0;
            let sign = 1.0f32.copysign(val0);
            let sv1 = val1 * sign;
            // v = max(too_small - sv1, 0) + max(sv1 - fabs0, 0)
            let v = (too_small - sv1).max(0.0) + (sv1 - fabs0).max(0.0);

            *d = (v * v).mul_add(vw_0lt1, total);
        }
    }
}

/// Computes max-norm score AND libjxl 3-norm aggregation from a diffmap in
/// a single pass. See `diff.rs::compute_score_from_diffmap` for the full
/// rationale; both implementations are kept in sync.
#[archmage::autoversion]
fn compute_score_from_diffmap(_token: archmage::SimdToken, diffmap: &ImageF) -> (f64, f64) {
    let width = diffmap.width();
    let height = diffmap.height();

    if width * height == 0 {
        return (0.0, 0.0);
    }

    let mut max_lanes = [0.0f32; 8];
    let mut sum_p3 = [0.0f64; 8];
    let mut sum_p6 = [0.0f64; 8];
    let mut sum_p12 = [0.0f64; 8];

    for y in 0..height {
        let row = diffmap.row(y);
        for chunk in row.chunks_exact(8) {
            for i in 0..8 {
                let v = chunk[i];
                if v > max_lanes[i] {
                    max_lanes[i] = v;
                }
                let d = v as f64;
                let d3 = d * d * d;
                sum_p3[i] += d3;
                let d6 = d3 * d3;
                sum_p6[i] += d6;
                sum_p12[i] += d6 * d6;
            }
        }
        for &v in row.chunks_exact(8).remainder() {
            if v > max_lanes[0] {
                max_lanes[0] = v;
            }
            let d = v as f64;
            let d3 = d * d * d;
            sum_p3[0] += d3;
            let d6 = d3 * d3;
            sum_p6[0] += d6;
            sum_p12[0] += d6 * d6;
        }
    }

    let mut max_val = max_lanes[0];
    for &m in &max_lanes[1..] {
        if m > max_val {
            max_val = m;
        }
    }

    let total_p3: f64 = sum_p3.iter().sum();
    let total_p6: f64 = sum_p6.iter().sum();
    let total_p12: f64 = sum_p12.iter().sum();
    let one_per_pixels = 1.0_f64 / ((width * height) as f64);
    let v0 = (one_per_pixels * total_p3).powf(1.0 / 3.0);
    let v1 = (one_per_pixels * total_p6).powf(1.0 / 6.0);
    let v2 = (one_per_pixels * total_p12).powf(1.0 / 12.0);
    let pnorm_3 = (v0 + v1 + v2) / 3.0;
    let score = if pnorm_3.is_nan() {
        f64::NAN
    } else {
        max_val as f64
    };

    (score, pnorm_3)
}

/// Adds supersampled diffmap contribution (2× upsampling with blending).
///
/// Processes pairs of destination pixels that share the same source pixel,
/// enabling sequential access on both src and dst for better vectorization.
#[archmage::autoversion]
fn add_supersampled_2x(_token: archmage::SimdToken, src: &ImageF, weight: f32, dest: &mut ImageF) {
    let dest_width = dest.width();
    let dest_height = dest.height();
    const K_HEURISTIC_MIXING_VALUE: f32 = 0.3;
    let blend = 1.0 - K_HEURISTIC_MIXING_VALUE * weight;
    let src_w = src.width();
    let src_h = src.height();

    for y in 0..dest_height {
        let src_y = (y / 2).min(src_h - 1);
        let src_row = src.row(src_y);
        let dst_row = dest.row_mut(y);

        // Process pairs of dest pixels that share the same source pixel.
        // For standard half→full upsample, this covers all or all-but-one pixels.
        let n_pairs = (dest_width / 2).min(src_w);
        for (pair, &sv) in dst_row[..n_pairs * 2]
            .chunks_exact_mut(2)
            .zip(src_row[..n_pairs].iter())
        {
            let ws = weight * sv;
            pair[0] = pair[0].mul_add(blend, ws);
            pair[1] = pair[1].mul_add(blend, ws);
        }

        // Handle odd trailing pixel (when dest_width is odd)
        if dest_width > n_pairs * 2 {
            let sv = src_row[(dest_width / 2).min(src_w - 1)];
            dst_row[dest_width - 1] = dst_row[dest_width - 1].mul_add(blend, weight * sv);
        }
    }
}

/// Subsamples linear RGB buffer by 2x.
///
/// B7b (2026-05-23): output buffer is sourced from the caller's `BufferPool`
/// — the ~3 MB allocation per call at 1024² is recycled across buttloop
/// iters. The interior loop + right/bottom edge handlers together write
/// every cell of the output (even for odd dimensions), so no zero-fill is
/// required even though `pool.take` returns potentially-stale data.
fn subsample_linear_rgb_2x_stop(
    rgb: &[f32],
    width: usize,
    height: usize,
    pool: &BufferPool,
    stop: &dyn Stop,
) -> Result<(Vec<f32>, usize, usize), enough::StopReason> {
    stop.check()?;
    let out_width = width.div_ceil(2);
    let out_height = height.div_ceil(2);
    let out_size = out_width * out_height * 3;
    let mut output = pool.take(out_size);

    // Fast interior: all 2x2 blocks fully within bounds
    let interior_w = width / 2;
    let interior_h = height / 2;
    let inv4 = 0.25f32;

    for oy in 0..interior_h {
        if oy.is_multiple_of(64)
            && let Err(e) = stop.check()
        {
            pool.put(output);
            return Err(e);
        }
        let row0 = oy * 2 * width * 3;
        let row1 = (oy * 2 + 1) * width * 3;
        for ox in 0..interior_w {
            let ix = ox * 2;
            let i00 = row0 + ix * 3;
            let i10 = row0 + (ix + 1) * 3;
            let i01 = row1 + ix * 3;
            let i11 = row1 + (ix + 1) * 3;
            let out_idx = (oy * out_width + ox) * 3;
            output[out_idx] = (rgb[i00] + rgb[i10] + rgb[i01] + rgb[i11]) * inv4;
            output[out_idx + 1] =
                (rgb[i00 + 1] + rgb[i10 + 1] + rgb[i01 + 1] + rgb[i11 + 1]) * inv4;
            output[out_idx + 2] =
                (rgb[i00 + 2] + rgb[i10 + 2] + rgb[i01 + 2] + rgb[i11 + 2]) * inv4;
        }
    }

    // Right edge column (if width is odd)
    if out_width > interior_w {
        let ox = interior_w;
        let ix = ox * 2;
        for oy in 0..interior_h {
            if oy.is_multiple_of(64)
                && let Err(e) = stop.check()
            {
                pool.put(output);
                return Err(e);
            }
            let row0 = oy * 2 * width * 3 + ix * 3;
            let row1 = (oy * 2 + 1) * width * 3 + ix * 3;
            let out_idx = (oy * out_width + ox) * 3;
            output[out_idx] = (rgb[row0] + rgb[row1]) * 0.5;
            output[out_idx + 1] = (rgb[row0 + 1] + rgb[row1 + 1]) * 0.5;
            output[out_idx + 2] = (rgb[row0 + 2] + rgb[row1 + 2]) * 0.5;
        }
    }

    // Bottom edge row (if height is odd)
    if out_height > interior_h {
        if let Err(e) = stop.check() {
            pool.put(output);
            return Err(e);
        }
        let oy = interior_h;
        let row0 = oy * 2 * width * 3;
        for ox in 0..interior_w {
            let ix = ox * 2;
            let i00 = row0 + ix * 3;
            let i10 = row0 + (ix + 1) * 3;
            let out_idx = (oy * out_width + ox) * 3;
            output[out_idx] = (rgb[i00] + rgb[i10]) * 0.5;
            output[out_idx + 1] = (rgb[i00 + 1] + rgb[i10 + 1]) * 0.5;
            output[out_idx + 2] = (rgb[i00 + 2] + rgb[i10 + 2]) * 0.5;
        }
        // Bottom-right corner (if both odd)
        if out_width > interior_w {
            let ox = interior_w;
            let ix = ox * 2;
            let i00 = row0 + ix * 3;
            let out_idx = (oy * out_width + ox) * 3;
            output[out_idx] = rgb[i00];
            output[out_idx + 1] = rgb[i00 + 1];
            output[out_idx + 2] = rgb[i00 + 2];
        }
    }

    if let Err(e) = stop.check() {
        pool.put(output);
        return Err(e);
    }
    Ok((output, out_width, out_height))
}

/// Subsamples a single planar channel by 2x (interior only).
///
/// Uses zip+chunks_exact for bounds-check-free sequential access.
#[archmage::autoversion]
fn subsample_channel_2x_interior(
    _token: archmage::SimdToken,
    src: &[f32],
    out: &mut [f32],
    stride: usize,
    interior_w: usize,
    interior_h: usize,
    out_width: usize,
) {
    let inv4 = 0.25f32;
    for oy in 0..interior_h {
        let row0_start = oy * 2 * stride;
        let row1_start = (oy * 2 + 1) * stride;
        let src_row0 = &src[row0_start..row0_start + interior_w * 2];
        let src_row1 = &src[row1_start..row1_start + interior_w * 2];
        let dst_row = &mut out[oy * out_width..oy * out_width + interior_w];

        for ((d, pair0), pair1) in dst_row
            .iter_mut()
            .zip(src_row0.chunks_exact(2))
            .zip(src_row1.chunks_exact(2))
        {
            *d = (pair0[0] + pair0[1] + pair1[0] + pair1[1]) * inv4;
        }
    }
}

/// Subsamples planar linear RGB by 2x for multi-resolution processing.
///
/// B7b (2026-05-23): output buffers are sourced from the caller's
/// `BufferPool` so the 3× ~1 MB allocations per call at 1024² are recycled
/// across buttloop iters. Caller is responsible for `pool.put`-ing the
/// returned Vecs after consumption. The interior loop + right/bottom edge
/// handlers together write every cell, so no zero-fill is needed even for
/// odd dimensions where `pool.take` may return stale data.
fn subsample_planar_rgb_2x(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    width: usize,
    height: usize,
    stride: usize,
    pool: &BufferPool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, usize, usize) {
    subsample_planar_rgb_views_2x(
        [r, g, b].map(|p| PlaneView::new_stride(p, width, height, stride)),
        pool,
    )
}
fn subsample_planar_rgb_views_2x(
    planes: [PlaneView<'_, f32>; 3],
    pool: &BufferPool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, usize, usize) {
    let (width, height) = (planes[0].width(), planes[0].height());
    let [r, g, b] = planes.map(|p| p.buf());
    let strides = planes.map(|p| p.stride());
    let out_width = width.div_ceil(2);
    let out_height = height.div_ceil(2);
    let out_size = out_width * out_height;
    let out_r = pool.take(out_size);
    let out_g = pool.take(out_size);
    let out_b = pool.take(out_size);
    let (mut out_r, mut out_g, mut out_b) = (out_r, out_g, out_b);

    let interior_w = width / 2;
    let interior_h = height / 2;

    // Fast interior: per-channel SIMD-friendly loop
    subsample_channel_2x_interior(r, &mut out_r, strides[0], interior_w, interior_h, out_width);
    subsample_channel_2x_interior(g, &mut out_g, strides[1], interior_w, interior_h, out_width);
    subsample_channel_2x_interior(b, &mut out_b, strides[2], interior_w, interior_h, out_width);

    // Right edge column (if width is odd)
    if out_width > interior_w {
        let ox = interior_w;
        let ix = ox * 2;
        for oy in 0..interior_h {
            let out_idx = oy * out_width + ox;
            out_r[out_idx] =
                (r[oy * 2 * strides[0] + ix] + r[(oy * 2 + 1) * strides[0] + ix]) * 0.5;
            out_g[out_idx] =
                (g[oy * 2 * strides[1] + ix] + g[(oy * 2 + 1) * strides[1] + ix]) * 0.5;
            out_b[out_idx] =
                (b[oy * 2 * strides[2] + ix] + b[(oy * 2 + 1) * strides[2] + ix]) * 0.5;
        }
    }

    // Bottom edge row (if height is odd)
    if out_height > interior_h {
        let oy = interior_h;
        for ox in 0..interior_w {
            let ix = ox * 2;
            let out_idx = oy * out_width + ox;
            out_r[out_idx] = (r[oy * 2 * strides[0] + ix] + r[oy * 2 * strides[0] + ix + 1]) * 0.5;
            out_g[out_idx] = (g[oy * 2 * strides[1] + ix] + g[oy * 2 * strides[1] + ix + 1]) * 0.5;
            out_b[out_idx] = (b[oy * 2 * strides[2] + ix] + b[oy * 2 * strides[2] + ix + 1]) * 0.5;
        }
        // Bottom-right corner (if both odd)
        if out_width > interior_w {
            let ox = interior_w;
            let ix = ox * 2;
            let out_idx = oy * out_width + ox;
            out_r[out_idx] = r[oy * 2 * strides[0] + ix];
            out_g[out_idx] = g[oy * 2 * strides[1] + ix];
            out_b[out_idx] = b[oy * 2 * strides[2] + ix];
        }
    }

    (out_r, out_g, out_b, out_width, out_height)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_pool_reuse_does_not_change_scores_between_distortions() {
        let (w, h) = (65, 49);
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 7 % 251) as u8).collect();
        // Match estimated_planar_peak_bytes: Malta adds PAD=4 per edge,
        // and blur scratch can transpose the padded plane.
        let plane_bytes = ImageF::new(w + 8, h + 8)
            .byte_size()
            .max(ImageF::new(h + 8, w + 8).byte_size());
        let check = || {
            let params = ButteraugliParams::default().with_compute_diffmap(true);
            let warm = ButteraugliReference::new(&rgb, w, h, params.clone()).unwrap();
            for shift in [1_u8, 21, 3, 21, 1] {
                let dst: Vec<u8> = rgb.iter().map(|v| v.saturating_add(shift)).collect();
                let fresh = ButteraugliReference::new(&rgb, w, h, params.clone()).unwrap();
                let expected = fresh.compare(&dst).unwrap();
                let actual = warm.compare(&dst).unwrap();
                assert_eq!(actual.score, expected.score);
                assert_eq!(actual.pnorm_3, expected.pnorm_3);
                assert_eq!(
                    actual.diffmap_data().unwrap(),
                    expected.diffmap_data().unwrap()
                );
                assert!(warm.pool.retained_bytes() <= (24 * plane_bytes).min(256 * 1024 * 1024));
            }
        };
        #[cfg(feature = "rayon")]
        for threads in [1, 4] {
            let workers = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            workers.install(check);
        }
        #[cfg(not(feature = "rayon"))]
        check();
    }

    /// The a-priori `estimated_reference_bytes` must EXACTLY equal the
    /// persistent precompute an actual reference reports, across sizes that
    /// span the `need_half` gate (small single-res, multi-res, odd dims that
    /// exercise `div_ceil` + stride alignment) and across both
    /// constructors. This pins the estimate to the real allocation so the
    /// jxl-encoder budget guard reserves the right figure (issue
    /// imazen/jxl-encoder#93) — not a guessed constant.
    #[test]
    fn estimated_reference_bytes_matches_precompute() {
        // (width, height) chosen to hit: below subsample floor (single-res),
        // just above it, stride-aligned, and odd dims (div_ceil + padding).
        for &(w, h) in &[(8, 8), (14, 20), (15, 15), (37, 41), (64, 64), (100, 73)] {
            let params = ButteraugliParams::default();
            // sRGB constructor (retains a source; precompute is source-free).
            let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 7 % 251) as u8).collect();
            let reference = ButteraugliReference::new(&rgb, w, h, params.clone())
                .expect("reference should build");
            let est = ButteraugliReference::estimated_reference_bytes(w, h, &params);
            assert_eq!(
                est,
                reference.precompute_bytes(),
                "estimate must equal actual precompute at {w}x{h}",
            );
            // memory_bytes includes the retained sRGB source + pool, so it is
            // strictly >= the precompute-only estimate.
            assert!(
                reference.memory_bytes() >= est,
                "memory_bytes {} must be >= precompute estimate {est} at {w}x{h}",
                reference.memory_bytes(),
            );
            // half-level presence must agree with the estimate's gate.
            let need_half = w >= MIN_SIZE_FOR_SUBSAMPLE && h >= MIN_SIZE_FOR_SUBSAMPLE;
            assert_eq!(reference.half.is_some(), need_half, "half gate at {w}x{h}");
        }

        // single_resolution=true suppresses the half level in both the
        // estimate and the actual build.
        let params = ButteraugliParams::new().with_single_resolution(true);
        let rgb: Vec<u8> = vec![128; 64 * 64 * 3];
        let reference =
            ButteraugliReference::new(&rgb, 64, 64, params.clone()).expect("build single-res");
        assert!(reference.half.is_none());
        assert_eq!(
            ButteraugliReference::estimated_reference_bytes(64, 64, &params),
            reference.precompute_bytes(),
        );

        // Degenerate dims estimate to 0 without panicking.
        assert_eq!(
            ButteraugliReference::estimated_reference_bytes(0, 64, &params),
            0
        );
    }

    #[test]
    fn test_precompute_creation() {
        let width = 64;
        let height = 64;
        let rgb: Vec<u8> = vec![128; width * height * 3];

        let reference =
            ButteraugliReference::new(&rgb, width, height, ButteraugliParams::default())
                .expect("should create reference");

        assert_eq!(reference.width(), width);
        assert_eq!(reference.height(), height);
        assert!(
            reference.half.is_some(),
            "should have sub-level data for 64x64"
        );
    }

    #[test]
    fn test_precompute_small_image_no_half() {
        let width = 12;
        let height = 12;
        let rgb: Vec<u8> = vec![128; width * height * 3];

        let reference =
            ButteraugliReference::new(&rgb, width, height, ButteraugliParams::default())
                .expect("should create reference");

        assert!(
            reference.half.is_none(),
            "should not have sub-level for 12x12"
        );
    }

    #[test]
    fn test_precompute_too_small() {
        let width = 4;
        let height = 4;
        let rgb: Vec<u8> = vec![128; width * height * 3];

        let result = ButteraugliReference::new(&rgb, width, height, ButteraugliParams::default());
        assert!(matches!(
            result,
            Err(ButteraugliError::InvalidDimensions { .. })
        ));
    }

    #[test]
    fn test_precompute_wrong_buffer_size() {
        let rgb: Vec<u8> = vec![128; 100]; // Wrong size

        let result = ButteraugliReference::new(&rgb, 64, 64, ButteraugliParams::default());
        assert!(matches!(
            result,
            Err(ButteraugliError::InvalidBufferSize { .. })
        ));
    }

    #[test]
    fn test_compare_dimension_mismatch() {
        let width = 64;
        let height = 64;
        let rgb: Vec<u8> = vec![128; width * height * 3];

        let reference =
            ButteraugliReference::new(&rgb, width, height, ButteraugliParams::default())
                .expect("should create reference");

        // Try to compare with wrong-sized image
        let wrong_rgb: Vec<u8> = vec![128; 32 * 32 * 3];
        let result = reference.compare(&wrong_rgb);
        assert!(matches!(
            result,
            Err(ButteraugliError::InvalidBufferSize { .. })
        ));
    }

    #[test]
    fn test_precompute_identical_images() {
        let width = 32;
        let height = 32;
        let rgb: Vec<u8> = (0..width * height * 3).map(|i| (i % 256) as u8).collect();

        let reference =
            ButteraugliReference::new(&rgb, width, height, ButteraugliParams::default())
                .expect("should create reference");

        let result = reference.compare(&rgb).expect("should compare");

        assert!(
            result.score < 0.001,
            "identical images should have score ~0, got {}",
            result.score
        );
    }

    #[test]
    fn test_precompute_different_images() {
        let width = 32;
        let height = 32;
        let rgb1: Vec<u8> = vec![100; width * height * 3];
        let rgb2: Vec<u8> = vec![150; width * height * 3];

        let reference =
            ButteraugliReference::new(&rgb1, width, height, ButteraugliParams::default())
                .expect("should create reference");

        let result = reference.compare(&rgb2).expect("should compare");

        assert!(
            result.score > 0.0,
            "different images should have non-zero score"
        );
    }

    // Checks bit-identical equality between the precompute path and the standalone
    // path. With iir-blur the two paths use slightly different op orders inside
    // the IIR recursion (different blur call sites trigger different inlining),
    // producing ~1e-5 FMA-rounding differences that exceed this 1e-10 tolerance.
    // The IIR feature is documented as approximate; gating to FIR-only.
    #[cfg(all(feature = "imgref", not(feature = "iir-blur")))]
    #[test]
    fn test_precompute_matches_full_compute() {
        // This is the critical parity test
        let width = 48;
        let height = 48;

        // Create a gradient image for more interesting comparison
        let rgb1: Vec<u8> = (0..width * height)
            .flat_map(|i| {
                let x = i % width;
                let y = i / width;
                [(x * 5) as u8, (y * 5) as u8, 128]
            })
            .collect();

        // Create a slightly distorted version
        let rgb2: Vec<u8> = rgb1.iter().map(|&v| v.saturating_add(5)).collect();

        // Compute using precomputed reference
        let reference = ButteraugliReference::new(
            &rgb1,
            width,
            height,
            ButteraugliParams::default().with_compute_diffmap(true),
        )
        .expect("should create reference");
        let precomputed_result = reference.compare(&rgb2).expect("should compare");

        // Compute using new API
        use crate::{Img, RGB8, butteraugli};
        let pixels1: Vec<RGB8> = rgb1
            .chunks_exact(3)
            .map(|c| RGB8::new(c[0], c[1], c[2]))
            .collect();
        let pixels2: Vec<RGB8> = rgb2
            .chunks_exact(3)
            .map(|c| RGB8::new(c[0], c[1], c[2]))
            .collect();
        let img1 = Img::new(pixels1, width, height);
        let img2 = Img::new(pixels2, width, height);

        let params = ButteraugliParams::default().with_compute_diffmap(true);
        let full_result =
            butteraugli(img1.as_ref(), img2.as_ref(), &params).expect("should compute");

        // Scores should match exactly
        assert!(
            (precomputed_result.score - full_result.score).abs() < 1e-10,
            "precomputed score {} should match full score {}",
            precomputed_result.score,
            full_result.score
        );

        // Diffmaps should also match
        let precomputed_diffmap = precomputed_result.diffmap.as_ref().unwrap();
        let full_diffmap = full_result.diffmap.as_ref().unwrap();

        assert_eq!(precomputed_diffmap.width(), full_diffmap.width());
        assert_eq!(precomputed_diffmap.height(), full_diffmap.height());

        for y in 0..height {
            for x in 0..width {
                let idx = y * width + x;
                let pre = precomputed_diffmap.buf()[idx];
                let full = full_diffmap.buf()[idx];
                assert!(
                    (pre - full).abs() < 1e-6,
                    "diffmap mismatch at ({x}, {y}): precomputed={pre}, full={full}"
                );
            }
        }
    }

    #[cfg(feature = "imgref")]
    #[test]
    fn test_precompute_linear_matches_full() {
        let width = 32;
        let height = 32;

        // Create linear RGB data
        let rgb1: Vec<f32> = (0..width * height)
            .flat_map(|i| {
                let x = (i % width) as f32 / width as f32;
                let y = (i / width) as f32 / height as f32;
                [x, y, 0.5]
            })
            .collect();

        let rgb2: Vec<f32> = rgb1.iter().map(|&v| (v * 0.95).min(1.0)).collect();

        // Compute using precomputed reference
        let reference =
            ButteraugliReference::new_linear(&rgb1, width, height, ButteraugliParams::default())
                .expect("should create reference");
        let precomputed_result = reference.compare_linear(&rgb2).expect("should compare");

        // Compute using new API
        use crate::{Img, RGB, butteraugli_linear};
        let pixels1: Vec<RGB<f32>> = rgb1
            .chunks_exact(3)
            .map(|c| RGB::new(c[0], c[1], c[2]))
            .collect();
        let pixels2: Vec<RGB<f32>> = rgb2
            .chunks_exact(3)
            .map(|c| RGB::new(c[0], c[1], c[2]))
            .collect();
        let img1 = Img::new(pixels1, width, height);
        let img2 = Img::new(pixels2, width, height);

        let full_result =
            butteraugli_linear(img1.as_ref(), img2.as_ref(), &ButteraugliParams::default())
                .expect("should compute");

        assert!(
            (precomputed_result.score - full_result.score).abs() < 1e-10,
            "precomputed score {} should match full score {}",
            precomputed_result.score,
            full_result.score
        );
    }

    #[cfg(feature = "imgref")]
    #[test]
    fn test_precompute_with_multiresolution() {
        // Test with image large enough for multiresolution
        let width = 64;
        let height = 64;

        let rgb1: Vec<u8> = (0..width * height)
            .flat_map(|i| {
                let x = i % width;
                [(x * 4) as u8, 128, 128]
            })
            .collect();

        let rgb2: Vec<u8> = rgb1.iter().map(|&v| v.saturating_add(10)).collect();

        let reference =
            ButteraugliReference::new(&rgb1, width, height, ButteraugliParams::default())
                .expect("should create reference");

        assert!(
            reference.half.is_some(),
            "should have half-resolution sub-level"
        );

        let precomputed_result = reference.compare(&rgb2).expect("should compare");

        // Compute using new API
        use crate::{Img, RGB8, butteraugli};
        let pixels1: Vec<RGB8> = rgb1
            .chunks_exact(3)
            .map(|c| RGB8::new(c[0], c[1], c[2]))
            .collect();
        let pixels2: Vec<RGB8> = rgb2
            .chunks_exact(3)
            .map(|c| RGB8::new(c[0], c[1], c[2]))
            .collect();
        let img1 = Img::new(pixels1, width, height);
        let img2 = Img::new(pixels2, width, height);

        let full_result = butteraugli(img1.as_ref(), img2.as_ref(), &ButteraugliParams::default())
            .expect("should compute");

        assert!(
            (precomputed_result.score - full_result.score).abs() < 1e-10,
            "precomputed score {} should match full score {} (with multiresolution)",
            precomputed_result.score,
            full_result.score
        );
    }

    // W44-phase3-B8 (2026-05-23): regression test for the iir-blur
    // gaussian_blur_iir stride bug discovered in B7a+b. Two consecutive
    // compare_linear_planar calls on the same reference must produce
    // byte-identical scores under BOTH the FIR and IIR blur backends.
    //
    // Pre-fix repro on `cargo test --features iir-blur`: 3 calls yielded
    // wildly different scores (e.g. 40137 → 1264 → 119212) because
    // `gaussian_blur_iir` used `chunks_exact(width)` to walk the input
    // buffer instead of stride-aware row addressing. With `from_pool_dirty`
    // returning buffers with stale padding bytes between width and stride,
    // the misaligned IIR result depended on whatever previous call had
    // left in the padding columns. See blur_iir.rs for the fix.
    #[test]
    fn test_compare_linear_planar_iir_determinism_repro() {
        let width = 48;
        let height = 48;
        let r1: Vec<f32> = (0..width * height)
            .map(|i| ((i % 32) as f32) / 32.0)
            .collect();
        let g1: Vec<f32> = (0..width * height)
            .map(|i| ((i % 16) as f32) / 16.0)
            .collect();
        let b1: Vec<f32> = (0..width * height)
            .map(|i| ((i % 8) as f32) / 8.0)
            .collect();
        let r2: Vec<f32> = r1.iter().map(|&v| (v * 0.97).min(1.0)).collect();
        let g2: Vec<f32> = g1.iter().map(|&v| (v * 0.97).min(1.0)).collect();
        let b2: Vec<f32> = b1.iter().map(|&v| (v * 0.97).min(1.0)).collect();

        let reference = ButteraugliReference::new_linear_planar(
            &r1,
            &g1,
            &b1,
            width,
            height,
            width,
            ButteraugliParams::default().with_compute_diffmap(true),
        )
        .expect("new reference");

        let mut scores = Vec::new();
        for _ in 0..3 {
            let res = reference
                .compare_linear_planar(&r2, &g2, &b2, width)
                .expect("compare_linear_planar");
            scores.push(res.score);
        }
        eprintln!("scores across 3 calls: {scores:?}");
        for w in scores.windows(2) {
            let delta = (w[0] - w[1]).abs();
            assert!(
                delta < 1e-6,
                "consecutive scores must be deterministic: {} vs {} (delta {})",
                w[0],
                w[1],
                delta
            );
        }
    }

    #[test]
    fn test_compare_linear_planar_into_matches_owned() {
        let width = 48;
        let height = 48;

        let r1: Vec<f32> = (0..width * height)
            .map(|i| ((i % 32) as f32) / 32.0)
            .collect();
        let g1: Vec<f32> = (0..width * height)
            .map(|i| ((i % 16) as f32) / 16.0)
            .collect();
        let b1: Vec<f32> = (0..width * height)
            .map(|i| ((i % 8) as f32) / 8.0)
            .collect();
        let r2: Vec<f32> = r1.iter().map(|&v| (v * 0.97).min(1.0)).collect();
        let g2: Vec<f32> = g1.iter().map(|&v| (v * 0.97).min(1.0)).collect();
        let b2: Vec<f32> = b1.iter().map(|&v| (v * 0.97).min(1.0)).collect();

        let reference = ButteraugliReference::new_linear_planar(
            &r1,
            &g1,
            &b1,
            width,
            height,
            width,
            ButteraugliParams::default().with_compute_diffmap(true),
        )
        .expect("should create reference");

        // Owned variant
        let owned = reference
            .compare_linear_planar(&r2, &g2, &b2, width)
            .expect("compare_linear_planar");
        let owned_diffmap = owned.diffmap_data().expect("diffmap present");

        // Into variant — first call with empty Vec
        let mut diffmap_out: Vec<f32> = Vec::new();
        let (score_into, pnorm_into) = reference
            .compare_linear_planar_into(&r2, &g2, &b2, width, &mut diffmap_out)
            .expect("compare_linear_planar_into");

        assert_eq!(diffmap_out.len(), width * height);
        assert!(
            (owned.score - score_into).abs() < 1e-12,
            "score mismatch owned={} into={}",
            owned.score,
            score_into
        );
        assert!(
            (owned.pnorm_3 - pnorm_into).abs() < 1e-12,
            "pnorm3 mismatch owned={} into={}",
            owned.pnorm_3,
            pnorm_into
        );
        for (i, (&a, &b)) in owned_diffmap.iter().zip(diffmap_out.iter()).enumerate() {
            assert!((a - b).abs() < 1e-7, "diffmap[{i}]: owned={a}, into={b}");
        }

        // Second call should reuse the existing Vec capacity (no allocation
        // observed externally, but check that the contents update correctly).
        let cap_before = diffmap_out.capacity();
        let (score_into_2, _) = reference
            .compare_linear_planar_into(&r2, &g2, &b2, width, &mut diffmap_out)
            .expect("compare_linear_planar_into second call");
        let cap_after = diffmap_out.capacity();
        assert_eq!(
            cap_before, cap_after,
            "capacity should not grow across reuse"
        );
        assert!(
            (score_into - score_into_2).abs() < 1e-12,
            "deterministic across reuse"
        );
    }

    #[test]
    fn test_compare_linear_planar_into_resizes_undersized() {
        let width = 16;
        let height = 16;
        let r = vec![0.5f32; width * height];
        let g = vec![0.5f32; width * height];
        let b = vec![0.5f32; width * height];

        let reference = ButteraugliReference::new_linear_planar(
            &r,
            &g,
            &b,
            width,
            height,
            width,
            ButteraugliParams::default().with_compute_diffmap(true),
        )
        .expect("create");

        let mut diffmap_out: Vec<f32> = vec![999.0; 7];
        let _ = reference
            .compare_linear_planar_into(&r, &g, &b, width, &mut diffmap_out)
            .expect("into");
        assert_eq!(diffmap_out.len(), width * height);
    }

    #[test]
    fn test_compare_linear_planar_into_rejects_short_buffers() {
        let width = 16;
        let height = 16;
        let r = vec![0.5f32; width * height];
        let g = vec![0.5f32; width * height];
        let b = vec![0.5f32; width * height];
        let reference = ButteraugliReference::new_linear_planar(
            &r,
            &g,
            &b,
            width,
            height,
            width,
            ButteraugliParams::default(),
        )
        .expect("create");

        let mut diffmap_out: Vec<f32> = Vec::new();
        let short = vec![0.5f32; 4];
        let result = reference.compare_linear_planar_into(&short, &g, &b, width, &mut diffmap_out);
        assert!(matches!(
            result,
            Err(ButteraugliError::InvalidBufferSize { .. })
        ));
    }

    #[test]
    fn cancellation_recycles_pooled_scratch_in_fast_warm_path() {
        use core::sync::atomic::{AtomicUsize, Ordering};

        struct TripStop {
            checks: AtomicUsize,
            trip_at: usize,
        }
        impl enough::Stop for TripStop {
            fn check(&self) -> Result<(), enough::StopReason> {
                let n = self.checks.fetch_add(1, Ordering::Relaxed);
                if n == self.trip_at {
                    Err(enough::StopReason::TimedOut)
                } else {
                    Ok(())
                }
            }
        }

        let (width, height) = (32, 192);
        let a: Vec<f32> = (0..width * height * 3)
            .map(|i| ((i * 37 + 13) % 256) as f32 / 255.0)
            .collect();
        let b: Vec<f32> = a
            .iter()
            .enumerate()
            .map(|(i, &v)| (v + ((i % 7) as f32 * 0.02)).min(1.0))
            .collect();
        let params = ButteraugliParams::default();
        let pool = BufferPool::with_capacity(64);
        let mut rgb_a = Image3F::from_pool_dirty(width, height, &pool);
        let mut rgb_b = Image3F::from_pool_dirty(width, height, &pool);
        for y in 0..height {
            for x in 0..width {
                for c in 0..3 {
                    rgb_a.plane_mut(c).row_mut(y)[x] = a[(y * width + x) * 3 + c];
                    rgb_b.plane_mut(c).row_mut(y)[x] = b[(y * width + x) * 3 + c];
                }
            }
        }
        let ps1 = crate::psycho::separate_frequencies_owned(
            crate::opsin::opsin_dynamics_image_stop(
                &rgb_a,
                params.intensity_target(),
                &pool,
                &enough::Unstoppable,
            )
            .unwrap(),
            &pool,
            &enough::Unstoppable,
        )
        .unwrap();
        let mask1 = crate::mask::precompute_reference_mask(&ps1.hf, &ps1.uhf, &pool);
        let ps2 = crate::psycho::separate_frequencies_owned(
            crate::opsin::opsin_dynamics_image_stop(
                &rgb_b,
                params.intensity_target(),
                &pool,
                &enough::Unstoppable,
            )
            .unwrap(),
            &pool,
            &enough::Unstoppable,
        )
        .unwrap();
        rgb_a.recycle(&pool);
        rgb_b.recycle(&pool);

        // Warm pool with one clean call and capture steady-state cached count + baseline bits.
        let count_stop = TripStop {
            checks: AtomicUsize::new(0),
            trip_at: usize::MAX,
        };
        let baseline_dm =
            compute_diffmap_with_precomputed(&ps1, &ps2, &mask1, &params, &pool, &count_stop)
                .unwrap();
        let baseline_score = crate::diff::compute_score_from_diffmap(&baseline_dm);
        baseline_dm.recycle(&pool);
        let total_checks = count_stop.checks.load(Ordering::Relaxed);
        assert!(
            total_checks >= 5,
            "expected multi-phase checks in compute_diffmap_with_precomputed, saw {total_checks}"
        );
        let steady_count = pool.cached_count();
        assert!(steady_count > 0, "pool should retain warmed scratch");

        // Cancel specifically in every phase: Malta, apply_mask_correction_precomputed_stop,
        // and combine_channels_to_diffmap_fused row loop (y=0,64,128).
        for trip in 0..total_checks {
            let stopper = TripStop {
                checks: AtomicUsize::new(0),
                trip_at: trip,
            };
            let err =
                compute_diffmap_with_precomputed(&ps1, &ps2, &mask1, &params, &pool, &stopper)
                    .expect_err("expected cancellation");
            assert_eq!(err, enough::StopReason::TimedOut, "trip={trip}");
            assert!(
                pool.cached_count() >= steady_count,
                "pool dropped scratch at trip={trip}/{total_checks}: {} < {}",
                pool.cached_count(),
                steady_count
            );
        }

        // Subsequent clean run produces bit-exact score using recycled pool buffers.
        let after_dm = compute_diffmap_with_precomputed(
            &ps1,
            &ps2,
            &mask1,
            &params,
            &pool,
            &enough::Unstoppable,
        )
        .unwrap();
        let after_score = crate::diff::compute_score_from_diffmap(&after_dm);
        after_dm.recycle(&pool);
        assert_eq!(after_score.0.to_bits(), baseline_score.0.to_bits());
        assert_eq!(after_score.1.to_bits(), baseline_score.1.to_bits());
    }
    #[test]
    fn test_linear_planar_rejects_stride_less_than_width() {
        let buf = vec![0.5f32; 16 * 16];
        let err = ButteraugliReference::new_linear_planar(
            &buf,
            &buf,
            &buf,
            16,
            16,
            8,
            ButteraugliParams::default(),
        )
        .err()
        .expect("stride < width must error");
        assert!(
            matches!(
                err,
                ButteraugliError::InvalidParameter { name: "stride", .. }
            ),
            "unexpected error: {err:?}"
        );

        let valid = ButteraugliReference::new_linear_planar(
            &buf,
            &buf,
            &buf,
            16,
            16,
            16,
            ButteraugliParams::default(),
        )
        .unwrap();
        assert!(matches!(
            valid.compare_linear_planar(&buf, &buf, &buf, 8),
            Err(ButteraugliError::InvalidParameter { name: "stride", .. })
        ));
        assert!(matches!(
            valid.compare_linear_planar_with_stop(&buf, &buf, &buf, 8, &enough::Unstoppable),
            Err(ButteraugliError::InvalidParameter { name: "stride", .. })
        ));
        let mut dm = Vec::new();
        assert!(matches!(
            valid.compare_linear_planar_into(&buf, &buf, &buf, 8, &mut dm),
            Err(ButteraugliError::InvalidParameter { name: "stride", .. })
        ));
    }

    #[cfg(feature = "jxl-xyb")]
    #[test]
    fn test_compare_jxl_xyb_dimension_mismatch_error_variant() {
        let buf16 = vec![0.0f32; 16 * 16];
        let buf24 = vec![0.0f32; 24 * 24];
        let xyb16 = crate::jxl_xyb::JxlXyb::with_stride(
            [&buf16[..], &buf16[..], &buf16[..]],
            16,
            16,
            16,
            80.0,
        )
        .unwrap();
        let xyb24 = crate::jxl_xyb::JxlXyb::with_stride(
            [&buf24[..], &buf24[..], &buf24[..]],
            24,
            24,
            24,
            80.0,
        )
        .unwrap();
        let bref = ButteraugliReference::new_jxl_xyb(&xyb16, ButteraugliParams::default()).unwrap();
        let err = bref.compare_jxl_xyb(&xyb24).unwrap_err();
        assert!(
            matches!(
                err,
                ButteraugliError::DimensionMismatch {
                    w1: 16,
                    h1: 16,
                    w2: 24,
                    h2: 24,
                    ..
                }
            ),
            "expected DimensionMismatch, got {err:?}"
        );
    }

    #[test]
    fn test_estimated_reference_bytes_does_not_overflow_on_huge_dims() {
        let bytes = ButteraugliReference::estimated_reference_bytes(
            usize::MAX,
            2,
            &ButteraugliParams::default(),
        );
        assert_eq!(bytes, usize::MAX);
    }
}

#[cfg(all(test, feature = "imgref"))]
mod region_tests {
    use super::*;
    use imgref::{Img, ImgRef};
    fn candidate(w: usize, h: usize) -> [Vec<f32>; 3] {
        core::array::from_fn(|c| {
            (0..w * h)
                .map(|i| ((i * 13 + c * 17) % 251) as f32 / 255.0)
                .collect()
        })
    }
    fn owned_slice(scale: &ScaleData, x: usize, y: usize, w: usize, h: usize) -> ScaleData {
        let crop = |p: &ImageF| {
            ImageF::from_vec(
                (y..y + h)
                    .flat_map(|yy| p.row(yy)[x..x + w].iter().copied())
                    .collect(),
                w,
                h,
            )
        };
        let triple = |p: &Image3F| {
            Image3F::from_planes(crop(p.plane(0)), crop(p.plane(1)), crop(p.plane(2)))
        };
        // Independent row copying of the actual reference cache, not region().
        ScaleData::new(
            PsychoImage {
                uhf: [crop(&scale.psycho.uhf[0]), crop(&scale.psycho.uhf[1])],
                hf: [crop(&scale.psycho.hf[0]), crop(&scale.psycho.hf[1])],
                mf: triple(&scale.psycho.mf),
                lf: triple(&scale.psycho.lf),
            },
            PrecomputedMask {
                mask: crop(&scale.mask.mask),
                blurred: crop(&scale.mask.blurred),
            },
        )
    }
    fn capture(s: f64, p: f64, m: ImgRef<'_, f32>) -> (u64, u64, Vec<u32>) {
        (
            s.to_bits(),
            p.to_bits(),
            m.rows().flatten().map(|v| v.to_bits()).collect(),
        )
    }
    #[test]
    fn regions_match_independent_cache_slices_after_source_mutation_and_drop() {
        for numerics in [crate::Numerics::Fast, crate::Numerics::LibjxlExact] {
            for single in [false, true] {
                let mut source = candidate(67, 59);
                let parent = ButteraugliReference::new_linear_planes(
                    core::array::from_fn(|c| Img::new(&source[c][..], 67, 59)),
                    ButteraugliParams::default()
                        .with_numerics(numerics)
                        .with_single_resolution(single),
                )
                .unwrap();
                for p in &mut source {
                    p.fill(f32::NAN);
                }
                drop(source);
                assert!(parent.source.is_none());
                let parent_bytes = parent.precompute_bytes();
                let retained = parent.pool.retained_bytes();
                for (x, y, w, h) in [(0, 0, 67, 59), (2, 4, 33, 25), (58, 50, 9, 9), (0, 0, 8, 8)] {
                    let p = candidate(w, h);
                    let views = core::array::from_fn(|c| Img::new(&p[c][..], w, h));
                    let direct = ButteraugliReference {
                        full: owned_slice(&parent.full, x, y, w, h),
                        half: parent
                            .half
                            .as_ref()
                            .map(|s| owned_slice(s, x / 2, y / 2, w.div_ceil(2), h.div_ceil(2))),
                        width: w,
                        height: h,
                        params: parent.params.clone(),
                        pool: BufferPool::new(),
                        source: None,
                    };
                    let expected = direct
                        .compare_linear_planes_with(views, &enough::Unstoppable, capture)
                        .unwrap();
                    let crop = parent.full.region(x, y, w, h);
                    assert_eq!(
                        crop.psycho.lf.plane(0).data().as_ptr(),
                        parent.full.psycho.lf.plane(0).row(y)[x..].as_ptr()
                    );
                    let mut scratch = ButteraugliScratch::default();
                    for _ in 0..2 {
                        let actual = parent
                            .compare_region_linear_planes_with(
                                (x, y, w, h),
                                views,
                                &mut scratch,
                                &enough::Unstoppable,
                                capture,
                            )
                            .unwrap();
                        assert_eq!(actual, expected, "{numerics:?} {single} {:?}", (x, y, w, h));
                        parent
                            .compare_region_linear_planes_with_mode(
                                (x, y, w, h),
                                views,
                                &mut scratch,
                                false,
                                &enough::Unstoppable,
                                |s, p, m| {
                                    assert!(m.is_none());
                                    assert_eq!(
                                        (s.to_bits(), p.to_bits()),
                                        (expected.0, expected.1)
                                    );
                                },
                            )
                            .unwrap();
                    }
                }
                assert_eq!(parent.precompute_bytes(), parent_bytes);
                assert_eq!(parent.pool.retained_bytes(), retained);
            }
        }
    }
    #[test]
    fn lending_recycles_the_actual_map_in_both_numerics_even_on_consumer_panic() {
        let p = candidate(33, 25);
        let views = core::array::from_fn(|c| Img::new(&p[c][..], 33, 25));
        for numerics in [crate::Numerics::Fast, crate::Numerics::LibjxlExact] {
            let parent = ButteraugliReference::new_linear_planes(
                views,
                ButteraugliParams::default()
                    .with_numerics(numerics)
                    .with_scratch_cache_bytes(64 * 1024 * 1024),
            )
            .unwrap();
            let ptr = parent
                .compare_linear_planes_with(views, &enough::Unstoppable, |_, _, m| m.buf().as_ptr())
                .unwrap();
            assert!(parent.pool.contains_buffer(ptr));
            let mut ptr = core::ptr::null();
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                parent.compare_linear_planes_with(views, &enough::Unstoppable, |_, _, m| {
                    ptr = m.buf().as_ptr();
                    panic!("consumer");
                })
            }));
            assert!(result.is_err());
            assert!(parent.pool.contains_buffer(ptr));
            parent
                .compare_linear_planes_with(views, &enough::Unstoppable, |s, _, _| {
                    assert_eq!(s, 0.0);
                })
                .unwrap();
        }
    }

    #[test]
    fn region_scratch_budgets_follow_parent_reuse_and_consumer_panics() {
        let source = candidate(64, 64);
        let source_views = core::array::from_fn(|c| Img::new(&source[c][..], 64, 64));
        let cand = candidate(17, 19);
        let views = core::array::from_fn(|c| Img::new(&cand[c][..], 17, 19));
        let rect = (2, 4, 17, 19);
        let automatic = crate::image::automatic_scratch_cache_bytes(64, 64).unwrap();
        let generous = 4 * automatic;
        for numerics in [crate::Numerics::Fast, crate::Numerics::LibjxlExact] {
            let mut scratch = ButteraugliScratch::default();
            let mut expected = None;
            for budget in [
                Some(generous),
                Some(0),
                Some(generous),
                Some(1),
                Some(generous),
                Some(1024),
                Some(generous),
                None,
            ] {
                let mut params = ButteraugliParams::default().with_numerics(numerics);
                if let Some(bytes) = budget {
                    params = params.with_scratch_cache_bytes(bytes);
                }
                let parent = ButteraugliReference::new_linear_planes(source_views, params).unwrap();
                let limit = budget.unwrap_or(automatic);
                if budget == Some(0) || budget == Some(1) || budget.is_none() {
                    assert!(
                        scratch.pool.retained_bytes() > 0,
                        "preceding parent must warm the shared scratch"
                    );
                }
                if budget.is_none() {
                    // Simulate retained storage above the automatic cap without
                    // constructing a large image; the preceding generous policy
                    // admits this buffer and the automatic parent must trim it.
                    scratch
                        .pool
                        .put(vec![0.0; automatic / size_of::<f32>() + 1]);
                    assert!(scratch.pool.retained_bytes() > automatic);
                }
                let actual = parent
                    .compare_region_linear_planes_with(
                        rect,
                        views,
                        &mut scratch,
                        &enough::Unstoppable,
                        capture,
                    )
                    .unwrap();
                if let Some(expected) = &expected {
                    assert_eq!(&actual, expected);
                } else {
                    expected = Some(actual);
                }
                assert!(scratch.pool.retained_bytes() <= limit);
                for want_map in [false, true] {
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        parent.compare_region_linear_planes_with_mode(
                            rect,
                            views,
                            &mut scratch,
                            want_map,
                            &enough::Unstoppable,
                            |_, _, map| {
                                assert_eq!(map.is_some(), want_map);
                                panic!("region consumer");
                            },
                        )
                    }));
                    assert!(result.is_err());
                    assert!(scratch.pool.retained_bytes() <= limit);
                    parent
                        .compare_region_linear_planes_with_mode(
                            rect,
                            views,
                            &mut scratch,
                            want_map,
                            &enough::Unstoppable,
                            |s, p, map| {
                                let expected = expected.as_ref().unwrap();
                                assert_eq!((s.to_bits(), p.to_bits()), (expected.0, expected.1));
                                if let Some(map) = map {
                                    assert_eq!(capture(s, p, map), *expected);
                                } else {
                                    assert!(!want_map);
                                }
                            },
                        )
                        .unwrap();
                    assert!(scratch.pool.retained_bytes() <= limit);
                }
                if limit < size_of::<f32>() {
                    assert_eq!(scratch.pool.retained_bytes(), 0);
                }
                if budget.is_none() {
                    // The effective automatic budget comes from the parent
                    // geometry, not the smaller region geometry.
                    scratch.pool.put(vec![0.0; automatic / size_of::<f32>()]);
                    assert_eq!(scratch.pool.retained_bytes(), automatic);
                }
            }
        }
    }

    #[test]
    fn concurrent_regions_have_separate_scratch_and_exact_determinism() {
        let source = candidate(64, 64);
        let parent = ButteraugliReference::new_linear_planes(
            core::array::from_fn(|c| Img::new(&source[c][..], 64, 64)),
            ButteraugliParams::default(),
        )
        .unwrap();
        let p = candidate(31, 25);
        let run = || {
            let views = core::array::from_fn(|c| Img::new(&p[c][..], 31, 25));
            parent
                .compare_region_linear_planes_with(
                    (2, 4, 31, 25),
                    views,
                    &mut ButteraugliScratch::default(),
                    &enough::Unstoppable,
                    capture,
                )
                .unwrap()
        };
        let expected = run();
        std::thread::scope(|scope| {
            let threads: Vec<_> = (0..4).map(|_| scope.spawn(run)).collect();
            for t in threads {
                assert_eq!(t.join().unwrap(), expected);
            }
        });
    }
    #[test]
    fn region_validation_and_cancellation_do_not_invoke_consumer() {
        let p = candidate(64, 64);
        let parent = ButteraugliReference::new_linear_planes(
            core::array::from_fn(|c| Img::new(&p[c][..], 64, 64)),
            ButteraugliParams::default(),
        )
        .unwrap();
        for r in [
            (1, 0, 8, 8),
            (0, 1, 8, 8),
            (0, 0, 7, 8),
            (64, 0, 8, 8),
            (usize::MAX, 0, 8, 8),
            (0, 0, 0, 0),
        ] {
            assert!(parent.validate_region(r).is_err());
        }
        let mut scratch = ButteraugliScratch::default();
        assert!(
            parent
                .compare_region_linear_planes_with(
                    (0, 0, 64, 64),
                    core::array::from_fn(|c| Img::new(&p[c][..], 64, 64)),
                    &mut scratch,
                    &almost_enough::Stopper::cancelled(),
                    |_, _, _| panic!("cancelled")
                )
                .is_err()
        );
        let p = candidate(8, 8);
        let views = core::array::from_fn(|c| Img::new(&p[c][..], 8, 8));
        assert!(
            parent
                .compare_region_linear_planes_with(
                    (0, 0, 16, 16),
                    views,
                    &mut scratch,
                    &enough::Unstoppable,
                    |_, _, _| panic!("bad geometry")
                )
                .is_err()
        );
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            parent.compare_region_linear_planes_with(
                (0, 0, 8, 8),
                views,
                &mut scratch,
                &enough::Unstoppable,
                |_, _, _| panic!("consumer"),
            )
        }));
        assert!(result.is_err());
        parent
            .compare_region_linear_planes_with(
                (0, 0, 8, 8),
                views,
                &mut scratch,
                &enough::Unstoppable,
                capture,
            )
            .unwrap();
    }

    #[test]
    fn test_compare_linear_planes_dimension_mismatch_error_variant() {
        let buf16 = vec![0.25f32; 16 * 16];
        let buf24 = vec![0.25f32; 24 * 24];
        let bref = ButteraugliReference::new_linear_planes(
            [
                imgref::Img::new(&buf16[..], 16, 16),
                imgref::Img::new(&buf16[..], 16, 16),
                imgref::Img::new(&buf16[..], 16, 16),
            ],
            ButteraugliParams::default(),
        )
        .unwrap();
        let err = bref
            .compare_linear_planes_with(
                [
                    imgref::Img::new(&buf24[..], 24, 24),
                    imgref::Img::new(&buf24[..], 24, 24),
                    imgref::Img::new(&buf24[..], 24, 24),
                ],
                &enough::Unstoppable,
                |_, _, _| (),
            )
            .unwrap_err();
        assert!(
            matches!(
                err,
                ButteraugliError::DimensionMismatch {
                    w1: 16,
                    h1: 16,
                    w2: 24,
                    h2: 24,
                    ..
                }
            ),
            "expected DimensionMismatch, got {err:?}"
        );
    }

    #[test]
    fn test_from_srgb_matches_new_retained_memory_and_scores() {
        let (w, h) = (32usize, 24usize);
        let pixels: Vec<rgb::RGB8> = (0..w * h)
            .map(|i| rgb::RGB8::new((i * 7) as u8, (i * 13) as u8, (i * 29) as u8))
            .collect();
        let bytes: Vec<u8> = pixels.iter().flat_map(|p| [p.r, p.g, p.b]).collect();
        let params = ButteraugliParams::default().with_scratch_cache_bytes(0);
        let by_new = ButteraugliReference::new(&bytes, w, h, params.clone()).unwrap();
        let by_from =
            ButteraugliReference::from_srgb(imgref::Img::new(&pixels[..], w, h), params).unwrap();
        assert_eq!(by_from.precompute_bytes(), by_new.precompute_bytes());
        assert_eq!(by_from.memory_bytes(), by_new.memory_bytes());
        assert_eq!(
            by_from.memory_bytes() - by_from.precompute_bytes(),
            w * h * 3
        );

        let dist: Vec<u8> = bytes.iter().map(|&b| b.wrapping_add(5)).collect();
        let a = by_new.compare(&dist).unwrap();
        let b = by_from.compare(&dist).unwrap();
        assert_eq!(a.score.to_bits(), b.score.to_bits());
        assert_eq!(a.pnorm_3.to_bits(), b.pnorm_3.to_bits());
    }

    #[test]
    fn test_from_linear_packs_strided_source_for_strip_comparison() {
        let (width, height, stride) = (32, 24, 37);
        let mut strided = vec![rgb::RGB::new(f32::NAN, 0.0, 0.0); stride * height];
        let mut packed = Vec::new();
        for (y, row) in strided.chunks_exact_mut(stride).enumerate() {
            for (x, pixel) in row[..width].iter_mut().enumerate() {
                let value = (x + 2 * y) as f32 / 128.0;
                *pixel = rgb::RGB::new(value, value * 0.5, value * 0.25);
                packed.extend_from_slice(&[pixel.r, pixel.g, pixel.b]);
            }
        }
        let params = ButteraugliParams::default()
            .with_compute_diffmap(true)
            .with_scratch_cache_bytes(0);
        let expected =
            ButteraugliReference::new_linear(&packed, width, height, params.clone()).unwrap();
        let actual = ButteraugliReference::from_linear(
            imgref::ImgRef::new_stride(&strided[..], width, height, stride),
            params,
        )
        .unwrap();
        assert_eq!(actual.memory_bytes(), expected.memory_bytes());
        let distorted: Vec<_> = packed.iter().map(|value| value * 0.9).collect();
        let expected = expected.compare_linear_strip(&distorted, 8).unwrap();
        let actual = actual.compare_linear_strip(&distorted, 8).unwrap();
        assert_eq!(actual.score.to_bits(), expected.score.to_bits());
        assert_eq!(actual.pnorm_3.to_bits(), expected.pnorm_3.to_bits());
        assert_eq!(
            actual.diffmap.unwrap().buf(),
            expected.diffmap.unwrap().buf()
        );
    }
}
