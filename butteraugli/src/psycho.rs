//! Multi-scale psychovisual decomposition for butteraugli.
//!
//! The PsychoImage struct holds frequency-decomposed versions of an image:
//! - UHF (Ultra High Frequency): Very fine details
//! - HF (High Frequency): Fine edges and textures
//! - MF (Medium Frequency): Larger-scale textures
//! - LF (Low Frequency): Smooth gradients and base colors
//!
//! This decomposition allows butteraugli to weight different spatial
//! frequencies according to human visual sensitivity.

use crate::consts::{
    ADD_HF_RANGE, ADD_MF_RANGE, BMUL_LF_TO_VALS, MAXCLAMP_HF, MAXCLAMP_UHF, MUL_Y_HF, MUL_Y_UHF,
    REMOVE_HF_RANGE, REMOVE_MF_RANGE, REMOVE_UHF_RANGE, SIGMA_HF, SIGMA_LF, SIGMA_UHF, SUPPRESS_S,
    SUPPRESS_XY, XMUL_LF_TO_VALS, Y_TO_B_MUL_LF_TO_VALS, YMUL_LF_TO_VALS,
};
use crate::diff::maybe_join;
use crate::image::{BufferPool, Image3F, ImageF};
use enough::Stop;

/// Multi-scale psychovisual decomposition of an image.
///
/// Each frequency band captures different spatial features:
/// - `uhf`: Ultra high frequency (X, Y channels only)
/// - `hf`: High frequency (X, Y channels only)
/// - `mf`: Medium frequency (X, Y, B channels)
/// - `lf`: Low frequency (X, Y, B channels)
#[derive(Debug, Clone)]
pub struct PsychoImage {
    /// Ultra high frequency components (X, Y channels)
    pub uhf: [ImageF; 2],
    /// High frequency components (X, Y channels)
    pub hf: [ImageF; 2],
    /// Medium frequency components (X, Y, B channels)
    pub mf: Image3F,
    /// Low frequency components (X, Y, B channels)
    pub lf: Image3F,
}

impl PsychoImage {
    /// Creates a new PsychoImage with empty/zero images.
    #[cfg(test)]
    #[must_use]
    pub fn new(width: usize, height: usize) -> Self {
        // All planes are fully overwritten by separate_frequencies.
        Self {
            uhf: [ImageF::new(width, height), ImageF::new(width, height)],
            hf: [ImageF::new(width, height), ImageF::new(width, height)],
            mf: Image3F::new(width, height),
            lf: Image3F::new(width, height),
        }
    }

    /// Heap bytes backing the frequency-decomposed planes (uhf×2 + hf×2 +
    /// mf×3 + lf×3 = 10 `ImageF` planes at this scale). See
    /// [`crate::ButteraugliReference::memory_bytes`].
    #[must_use]
    pub(crate) fn byte_size(&self) -> usize {
        self.uhf[0].byte_size()
            + self.uhf[1].byte_size()
            + self.hf[0].byte_size()
            + self.hf[1].byte_size()
            + self.mf.byte_size()
            + self.lf.byte_size()
    }

    /// Recycles all internal buffers back to the pool.
    pub(crate) fn recycle(self, pool: &BufferPool) {
        let [uhf0, uhf1] = self.uhf;
        uhf0.recycle(pool);
        uhf1.recycle(pool);
        let [hf0, hf1] = self.hf;
        hf0.recycle(pool);
        hf1.recycle(pool);
        self.mf.recycle(pool);
        self.lf.recycle(pool);
    }

    /// Width of the images.
    #[must_use]
    pub fn width(&self) -> usize {
        self.lf.width()
    }

    /// Height of the images.
    #[must_use]
    pub fn height(&self) -> usize {
        self.lf.height()
    }
}

/// Removes values in a small range around zero.
///
/// Makes the area around zero less important by clamping small values to zero.
#[cfg(test)]
#[inline]
fn remove_range_around_zero(x: f32, range: f32) -> f32 {
    if x > range {
        x - range
    } else if x < -range {
        x + range
    } else {
        0.0
    }
}

/// Amplifies values in a small range around zero.
///
/// Makes the area around zero more important by doubling small values.
#[cfg(test)]
#[inline]
fn amplify_range_around_zero(x: f32, range: f32) -> f32 {
    if x > range {
        x + range
    } else if x < -range {
        x - range
    } else {
        x * 2.0
    }
}

/// Maximum clamp function from C++ butteraugli.
///
/// Compresses extreme values to prevent outliers from dominating.
#[cfg(test)]
#[inline]
fn maximum_clamp(v: f32, max_val: f32) -> f32 {
    const MUL: f32 = 0.724_216_146;
    if v >= max_val {
        (v - max_val) * MUL + max_val
    } else if v <= -max_val {
        (v + max_val) * MUL + (-max_val)
    } else {
        v
    }
}

/// Converts low-frequency XYB to "vals" space for comparison.
///
/// Vals space can be converted to L2-norm space through visual masking.
#[archmage::autoversion]
pub(crate) fn xyb_low_freq_to_vals(_token: archmage::SimdToken, lf: &mut Image3F) {
    let height = lf.height();
    let (p0, p1, p2) = lf.planes_mut();
    let y_to_b = Y_TO_B_MUL_LF_TO_VALS as f32;
    let bmul = BMUL_LF_TO_VALS as f32;
    let xmul = XMUL_LF_TO_VALS as f32;
    let ymul = YMUL_LF_TO_VALS as f32;

    for y in 0..height {
        let row_x = p0.row_mut(y);
        let row_y = p1.row_mut(y);
        let row_b = p2.row_mut(y);

        for i in 0..row_x.len() {
            let vy = row_y[i];
            let vb = row_b[i];
            row_b[i] = y_to_b.mul_add(vy, vb) * bmul;
            row_x[i] *= xmul;
            row_y[i] = vy * ymul;
        }
    }
}

/// Suppresses X channel based on Y channel values.
///
/// High Y (luminance) values reduce sensitivity to X (chroma) differences.
#[archmage::autoversion]
pub(crate) fn suppress_x_by_y(_token: archmage::SimdToken, in_y: &ImageF, inout_x: &mut ImageF) {
    let height = in_y.height();
    let s = SUPPRESS_S as f32;
    let one_minus_s = 1.0 - s;
    let yw = SUPPRESS_XY as f32;

    for y in 0..height {
        let row_y = in_y.row(y);
        let row_x = inout_x.row_mut(y);

        for (vx, &vy) in row_x.iter_mut().zip(row_y.iter()) {
            let scaler = (yw / vy.mul_add(vy, yw)).mul_add(one_minus_s, s);
            *vx *= scaler;
        }
    }
}

/// Applies remove_range_around_zero: dst[x] = copysign(max(|src[x]| - range, 0), src[x]).
///
/// Branch-free formulation for SIMD vectorization.
#[archmage::autoversion]
pub(crate) fn apply_remove_range(
    _token: archmage::SimdToken,
    src: &ImageF,
    range: f32,
    dst: &mut ImageF,
) {
    for y in 0..src.height() {
        let row_in = src.row(y);
        let row_out = dst.row_mut(y);
        for (out, &v) in row_out.iter_mut().zip(row_in.iter()) {
            // Branch-free: copysign(max(|v| - range, 0.0), v)
            let abs_v = v.abs();
            let reduced = abs_v - range;
            let clamped = if reduced > 0.0 { reduced } else { 0.0 };
            *out = clamped.copysign(v);
        }
    }
}

/// Applies amplify_range_around_zero: dst[x] = src[x] + copysign(min(|src[x]|, range), src[x]).
///
/// Branch-free formulation for SIMD vectorization.
#[archmage::autoversion]
pub(crate) fn apply_amplify_range(
    _token: archmage::SimdToken,
    src: &ImageF,
    range: f32,
    dst: &mut ImageF,
) {
    for y in 0..src.height() {
        let row_in = src.row(y);
        let row_out = dst.row_mut(y);
        for (out, &v) in row_out.iter_mut().zip(row_in.iter()) {
            // Branch-free: v + copysign(min(|v|, range), v)
            let abs_v = v.abs();
            let boost = if abs_v < range { abs_v } else { range };
            *out = v + boost.copysign(v);
        }
    }
}

/// Subtracts two images: dst[x] = a[x] - b[x].
#[archmage::autoversion]
pub(crate) fn subtract_images(
    _token: archmage::SimdToken,
    a: &ImageF,
    b: &ImageF,
    dst: &mut ImageF,
) {
    for y in 0..a.height() {
        let ra = a.row(y);
        let rb = b.row(y);
        let rd = dst.row_mut(y);
        for ((d, &va), &vb) in rd.iter_mut().zip(ra.iter()).zip(rb.iter()) {
            *d = va - vb;
        }
    }
}

/// Fused X-channel UHF/HF extraction: single-pass, branch-free.
///
/// hf_x is input (original) and output (processed HF).
/// uhf_x is output only.
/// blurred is the Gaussian-blurred version of original hf_x.
///
/// Computes:
///   uhf_x = remove_range(orig - blurred, UHF_RANGE)
///   hf_x  = remove_range(blurred, HF_RANGE)
#[archmage::autoversion]
fn process_uhf_hf_x(
    _token: archmage::SimdToken,
    hf_x: &mut ImageF,
    blurred: &ImageF,
    uhf_x: &mut ImageF,
) {
    let uhf_range = REMOVE_UHF_RANGE as f32;
    let hf_range = REMOVE_HF_RANGE as f32;
    for y in 0..hf_x.height() {
        let rh = hf_x.row_mut(y);
        let rb = blurred.row(y);
        let ru = uhf_x.row_mut(y);
        for ((h, &b), u) in rh.iter_mut().zip(rb.iter()).zip(ru.iter_mut()) {
            let orig = *h;
            // UHF = remove_range(orig - blurred, UHF_RANGE)
            let diff = orig - b;
            let abs_diff = diff.abs();
            let reduced = abs_diff - uhf_range;
            let clamped = if reduced > 0.0 { reduced } else { 0.0 };
            *u = clamped.copysign(diff);
            // HF = remove_range(blurred, HF_RANGE)
            let abs_b = b.abs();
            let reduced_b = abs_b - hf_range;
            let clamped_b = if reduced_b > 0.0 { reduced_b } else { 0.0 };
            *h = clamped_b.copysign(b);
        }
    }
}

/// Fused Y-channel UHF/HF extraction: single-pass, branch-free.
///
/// hf_y is input (original) and output (processed HF).
/// uhf_y is output only.
/// blurred is the Gaussian-blurred version of original hf_y.
///
/// Computes:
///   hf_clamped = maximum_clamp(blurred, MAXCLAMP_HF)
///   uhf_y = maximum_clamp(orig - hf_clamped, MAXCLAMP_UHF) * MUL_Y_UHF
///   hf_y  = amplify_range(hf_clamped * MUL_Y_HF, ADD_HF_RANGE)
#[archmage::autoversion]
fn process_uhf_hf_y(
    _token: archmage::SimdToken,
    hf_y: &mut ImageF,
    blurred: &ImageF,
    uhf_y: &mut ImageF,
) {
    const MUL: f32 = 0.724_216_146;
    let maxclamp_hf = MAXCLAMP_HF as f32;
    let maxclamp_uhf = MAXCLAMP_UHF as f32;
    let mul_y_uhf = MUL_Y_UHF as f32;
    let mul_y_hf = MUL_Y_HF as f32;
    let add_hf_range = ADD_HF_RANGE as f32;
    for y in 0..hf_y.height() {
        let rh = hf_y.row_mut(y);
        let rb = blurred.row(y);
        let ru = uhf_y.row_mut(y);
        for ((h, &b), u) in rh.iter_mut().zip(rb.iter()).zip(ru.iter_mut()) {
            let orig = *h;
            // Branch-free maximum_clamp: clamp + (v - clamp) * MUL
            let clamped_b = b.min(maxclamp_hf).max(-maxclamp_hf);
            let hf_clamped = (b - clamped_b).mul_add(MUL, clamped_b);
            // UHF: maximum_clamp(orig - hf_clamped, MAXCLAMP_UHF) * scale
            let uhf_val = orig - hf_clamped;
            let clamped_u = uhf_val.min(maxclamp_uhf).max(-maxclamp_uhf);
            let uhf_clamped = (uhf_val - clamped_u).mul_add(MUL, clamped_u);
            *u = uhf_clamped * mul_y_uhf;
            // HF: amplify_range(hf_clamped * MUL_Y_HF, ADD_HF_RANGE)
            let scaled = hf_clamped * mul_y_hf;
            let abs_s = scaled.abs();
            let boost = if abs_s < add_hf_range {
                abs_s
            } else {
                add_hf_range
            };
            *h = scaled + boost.copysign(scaled);
        }
    }
}

/// Minimum pixel count to parallelize blur planes within frequency separation.
/// Below this threshold, the overhead of spawning tasks exceeds the benefit.
const MIN_PIXELS_FOR_BLUR_PARALLEL: usize = 768 * 768;

/// Separates LF (low frequency) and MF (medium frequency) components,
/// allocating MF only as each LF blur finishes instead of pre-allocating
/// dummy LF planes that would immediately be swapped out and discarded.
fn separate_lf_and_mf_alloc<const EXACT: bool>(
    xyb: &Image3F,
    pool: &BufferPool,
    stop: &dyn Stop,
) -> Result<(Image3F, Image3F), enough::StopReason> {
    let stop = stop.may_stop().then_some(stop);
    let sigma = SIGMA_LF as f32;
    let width = xyb.width();
    let height = xyb.height();

    let (mut lf, mf) = if width * height >= MIN_PIXELS_FOR_BLUR_PARALLEL {
        let blur_plane = |xyb_plane: &ImageF| -> Result<(ImageF, ImageF), enough::StopReason> {
            let blurred = crate::exact::blur_numerics::<EXACT>(xyb_plane, sigma, pool, &stop)?;
            let mut mf_out = ImageF::from_pool_dirty(width, height, pool);
            subtract_images(xyb_plane, &blurred, &mut mf_out);
            Ok((blurred, mf_out))
        };

        let (r0, (r1, r2)) = maybe_join(
            || blur_plane(xyb.plane(0)),
            || maybe_join(|| blur_plane(xyb.plane(1)), || blur_plane(xyb.plane(2))),
        );
        match (r0, r1, r2) {
            (Ok((lf0, mf0)), Ok((lf1, mf1)), Ok((lf2, mf2))) => (
                Image3F::from_planes(lf0, lf1, lf2),
                Image3F::from_planes(mf0, mf1, mf2),
            ),
            (r0, r1, r2) => {
                let mut err = None;
                for r in [r0, r1, r2] {
                    match r {
                        Ok((a, b)) => {
                            a.recycle(pool);
                            b.recycle(pool);
                        }
                        Err(e) => {
                            if err.is_none() {
                                err = Some(e);
                            }
                        }
                    }
                }
                return Err(err.expect("at least one plane failed"));
            }
        }
    } else {
        let mut lfs: [Option<ImageF>; 3] = [None, None, None];
        let mut mfs: [Option<ImageF>; 3] = [None, None, None];
        for i in 0..3 {
            let blurred =
                match crate::exact::blur_numerics::<EXACT>(xyb.plane(i), sigma, pool, &stop) {
                    Ok(b) => b,
                    Err(e) => {
                        for p in lfs.into_iter().flatten() {
                            p.recycle(pool);
                        }
                        for p in mfs.into_iter().flatten() {
                            p.recycle(pool);
                        }
                        return Err(e);
                    }
                };
            let mut mf_out = ImageF::from_pool_dirty(width, height, pool);
            subtract_images(xyb.plane(i), &blurred, &mut mf_out);
            lfs[i] = Some(blurred);
            mfs[i] = Some(mf_out);
        }
        let [lf0, lf1, lf2] = lfs.map(Option::unwrap);
        let [mf0, mf1, mf2] = mfs.map(Option::unwrap);
        (
            Image3F::from_planes(lf0, lf1, lf2),
            Image3F::from_planes(mf0, mf1, mf2),
        )
    };

    // Convert LF to vals space
    xyb_low_freq_to_vals(&mut lf);
    Ok((lf, mf))
}

/// Processes one MF→HF channel: blur, subtract, apply range function.
///
/// Fused approach: blur once, then compute HF = original - blurred and
/// MF = range(blurred) in two passes, eliminating 2 full-image copies.
fn separate_mf_hf_channel_numerics<const EXACT: bool>(
    mf_plane: &mut ImageF,
    hf_plane: &mut ImageF,
    sigma: f32,
    range: f32,
    use_amplify: bool,
    pool: &BufferPool,
    stop: &dyn Stop,
) -> Result<(), enough::StopReason> {
    let stop = stop.may_stop().then_some(stop);
    // Blur the original MF plane
    let blurred = crate::image::PooledImageF::wrap(
        crate::exact::blur_numerics::<EXACT>(mf_plane, sigma, pool, &stop)?,
        pool,
    );

    // HF = orig - blurred (autoversioned SIMD subtraction)
    subtract_images(mf_plane, &blurred, hf_plane);
    stop.check()?;

    // MF = range_adjusted(blurred)
    if use_amplify {
        apply_amplify_range(&blurred, range, mf_plane);
    } else {
        apply_remove_range(&blurred, range, mf_plane);
    }

    Ok(())
}

/// Separates MF (medium frequency) and HF (high frequency) components.
fn separate_mf_and_hf_numerics<const EXACT: bool>(
    mf: &mut Image3F,
    hf: &mut [ImageF; 2],
    pool: &BufferPool,
    stop: &dyn Stop,
) -> Result<(), enough::StopReason> {
    let stop = stop.may_stop().then_some(stop);
    let width = mf.width();
    let height = mf.height();
    let sigma = SIGMA_HF as f32;

    if width * height >= MIN_PIXELS_FOR_BLUR_PARALLEL {
        // Split MF planes and HF arrays for parallel mutable access
        let (mf0, mf1, mf2) = mf.planes_mut();
        let (hf_x_slice, hf_y_slice) = hf.split_at_mut(1);
        let hf_x = &mut hf_x_slice[0];
        let hf_y = &mut hf_y_slice[0];

        let (r0, (r1, r2)) = maybe_join(
            || {
                separate_mf_hf_channel_numerics::<EXACT>(
                    mf0,
                    hf_x,
                    sigma,
                    REMOVE_MF_RANGE as f32,
                    false,
                    pool,
                    &stop,
                )
            },
            || {
                maybe_join(
                    || {
                        separate_mf_hf_channel_numerics::<EXACT>(
                            mf1,
                            hf_y,
                            sigma,
                            ADD_MF_RANGE as f32,
                            true,
                            pool,
                            &stop,
                        )
                    },
                    || -> Result<(), enough::StopReason> {
                        let mut blurred_b =
                            crate::exact::blur_numerics::<EXACT>(mf2, sigma, pool, &stop)?;
                        core::mem::swap(mf2, &mut blurred_b);
                        blurred_b.recycle(pool);
                        Ok(())
                    },
                )
            },
        );
        r0?;
        r1?;
        r2?;

        suppress_x_by_y(hf_y, hf_x);
    } else {
        // Sequential path for small images
        for i in 0..2 {
            let range = if i == 0 {
                REMOVE_MF_RANGE
            } else {
                ADD_MF_RANGE
            };
            let use_amplify = i == 1;
            separate_mf_hf_channel_numerics::<EXACT>(
                mf.plane_mut(i),
                &mut hf[i],
                sigma,
                range as f32,
                use_amplify,
                pool,
                &stop,
            )?;
        }
        let mut blurred_b = crate::exact::blur_numerics::<EXACT>(mf.plane(2), sigma, pool, &stop)?;
        core::mem::swap(mf.plane_mut(2), &mut blurred_b);
        blurred_b.recycle(pool);
        let (hf_x, hf_y) = hf.split_at_mut(1);
        suppress_x_by_y(&hf_y[0], &mut hf_x[0]);
    }
    Ok(())
}

/// Separates HF (high frequency) and UHF (ultra high frequency) components.
pub(crate) fn separate_hf_and_uhf_numerics<const EXACT: bool>(
    hf: &mut [ImageF; 2],
    uhf: &mut [ImageF; 2],
    pool: &BufferPool,
    stop: &dyn Stop,
) -> Result<(), enough::StopReason> {
    let stop = stop.may_stop().then_some(stop);
    let sigma = SIGMA_UHF as f32;

    if hf[0].width() * hf[0].height() >= MIN_PIXELS_FOR_BLUR_PARALLEL {
        // Split arrays for parallel mutable access
        let (hf_x_slice, hf_y_slice) = hf.split_at_mut(1);
        let (uhf_x_slice, uhf_y_slice) = uhf.split_at_mut(1);

        let (rx, ry) = maybe_join(
            || -> Result<(), enough::StopReason> {
                let hf_x = &mut hf_x_slice[0];
                let uhf_x = &mut uhf_x_slice[0];
                let blurred = crate::exact::blur_numerics::<EXACT>(hf_x, sigma, pool, &stop)?;
                process_uhf_hf_x(hf_x, &blurred, uhf_x);
                blurred.recycle(pool);
                Ok(())
            },
            || -> Result<(), enough::StopReason> {
                let hf_y = &mut hf_y_slice[0];
                let uhf_y = &mut uhf_y_slice[0];
                let blurred = crate::exact::blur_numerics::<EXACT>(hf_y, sigma, pool, &stop)?;
                process_uhf_hf_y(hf_y, &blurred, uhf_y);
                blurred.recycle(pool);
                Ok(())
            },
        );
        rx?;
        ry?;
    } else {
        // Sequential path for small images
        for i in 0..2 {
            let blurred = crate::exact::blur_numerics::<EXACT>(&hf[i], sigma, pool, &stop)?;
            if i == 0 {
                process_uhf_hf_x(&mut hf[i], &blurred, &mut uhf[i]);
            } else {
                process_uhf_hf_y(&mut hf[i], &blurred, &mut uhf[i]);
            }
            blurred.recycle(pool);
        }
    }
    Ok(())
}

/// Performs the full frequency decomposition on an XYB image.
///
/// Borrowed variant for tests. The production pipeline owns its XYB image and
/// uses `separate_frequencies_owned` so those input buffers can be recycled
/// immediately after LF/MF extraction.
#[cfg(test)]
pub fn separate_frequencies(xyb: &Image3F, pool: &BufferPool) -> PsychoImage {
    let width = xyb.width();
    let height = xyb.height();

    // Separate into LF and MF
    let (lf, mut mf) = separate_lf_and_mf_alloc::<false>(xyb, pool, &enough::Unstoppable)
        .unwrap_or_else(|_| unreachable!());

    // Separate MF into MF and HF
    let mut hf = [
        ImageF::from_pool_dirty(width, height, pool),
        ImageF::from_pool_dirty(width, height, pool),
    ];
    separate_mf_and_hf_numerics::<false>(&mut mf, &mut hf, pool, &enough::Unstoppable)
        .unwrap_or_else(|_| unreachable!());

    // Separate HF into HF and UHF
    let mut uhf = [
        ImageF::from_pool_dirty(width, height, pool),
        ImageF::from_pool_dirty(width, height, pool),
    ];
    separate_hf_and_uhf_numerics::<false>(&mut hf, &mut uhf, pool, &enough::Unstoppable)
        .unwrap_or_else(|_| unreachable!());

    PsychoImage { uhf, hf, mf, lf }
}

/// Frequency decomposition when the caller owns the XYB planes.
///
/// Only LF/MF extraction reads XYB. Return those three buffers to the pool
/// immediately afterward so HF/UHF planes and blurs can reuse them instead of
/// keeping another three full-size planes live until the entire decomposition
/// ends.
pub(crate) fn separate_frequencies_owned_numerics<const EXACT: bool>(
    xyb: Image3F,
    pool: &BufferPool,
    stop: &dyn Stop,
) -> Result<PsychoImage, enough::StopReason> {
    let stop = stop.may_stop().then_some(stop);
    let width = xyb.width();
    let height = xyb.height();
    let (lf, mut mf) = match separate_lf_and_mf_alloc::<EXACT>(&xyb, pool, &stop) {
        Ok(v) => v,
        Err(e) => {
            xyb.recycle(pool);
            return Err(e);
        }
    };
    xyb.recycle(pool);
    let mut hf = [
        ImageF::from_pool_dirty(width, height, pool),
        ImageF::from_pool_dirty(width, height, pool),
    ];
    if let Err(e) = separate_mf_and_hf_numerics::<EXACT>(&mut mf, &mut hf, pool, &stop) {
        lf.recycle(pool);
        mf.recycle(pool);
        for p in hf {
            p.recycle(pool);
        }
        return Err(e);
    }
    let mut uhf = [
        ImageF::from_pool_dirty(width, height, pool),
        ImageF::from_pool_dirty(width, height, pool),
    ];
    if let Err(e) = separate_hf_and_uhf_numerics::<EXACT>(&mut hf, &mut uhf, pool, &stop) {
        lf.recycle(pool);
        mf.recycle(pool);
        for p in hf {
            p.recycle(pool);
        }
        for p in uhf {
            p.recycle(pool);
        }
        return Err(e);
    }
    Ok(PsychoImage { uhf, hf, mf, lf })
}

/// Default arithmetic frequency decomposition.
pub(crate) fn separate_frequencies_owned(
    xyb: Image3F,
    pool: &BufferPool,
    stop: &dyn Stop,
) -> Result<PsychoImage, enough::StopReason> {
    separate_frequencies_owned_numerics::<false>(xyb, pool, stop)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_remove_range_around_zero() {
        assert!((remove_range_around_zero(0.5, 0.1) - 0.4).abs() < 0.001);
        assert!((remove_range_around_zero(-0.5, 0.1) - (-0.4)).abs() < 0.001);
        assert!((remove_range_around_zero(0.05, 0.1) - 0.0).abs() < 0.001);
    }

    #[test]
    fn test_amplify_range_around_zero() {
        assert!((amplify_range_around_zero(0.5, 0.1) - 0.6).abs() < 0.001);
        assert!((amplify_range_around_zero(-0.5, 0.1) - (-0.6)).abs() < 0.001);
        assert!((amplify_range_around_zero(0.05, 0.1) - 0.1).abs() < 0.001);
    }

    #[test]
    fn test_maximum_clamp() {
        assert!((maximum_clamp(5.0, 10.0) - 5.0).abs() < 0.001);
        assert!(maximum_clamp(15.0, 10.0) < 15.0);
        assert!(maximum_clamp(15.0, 10.0) > 10.0);
    }

    #[test]
    fn test_psycho_image_creation() {
        let ps = PsychoImage::new(100, 50);
        assert_eq!(ps.width(), 100);
        assert_eq!(ps.height(), 50);
    }

    #[test]
    fn test_frequency_separation() {
        // Create a simple XYB image
        let pool = BufferPool::new();
        let mut xyb = Image3F::new(32, 32);
        for y in 0..32 {
            for x in 0..32 {
                // Add some variation
                let val = (x + y) as f32 / 64.0;
                xyb.plane_mut(0).set(x, y, val * 0.1);
                xyb.plane_mut(1).set(x, y, val);
                xyb.plane_mut(2).set(x, y, val * 0.5);
            }
        }

        let ps = separate_frequencies(&xyb, &pool);

        // Just verify it runs and produces valid data
        assert_eq!(ps.width(), 32);
        assert_eq!(ps.height(), 32);
    }

    #[test]
    fn owned_frequency_separation_matches_borrowed_at_odd_width() {
        // The larger case also exercises the parallel blur branches.
        for (width, height) in [(33, 37), (769, 769)] {
            let mut xyb = Image3F::new(width, height);
            for c in 0..3 {
                for y in 0..height {
                    for x in 0..width {
                        xyb.plane_mut(c).set(
                            x,
                            y,
                            ((x * 7 + y * 13 + c * 17) % 251) as f32 / 251.0,
                        );
                    }
                }
            }
            let borrowed = separate_frequencies(&xyb, &BufferPool::new());
            let owned = separate_frequencies_owned(xyb, &BufferPool::new(), &enough::Unstoppable)
                .expect("Unstoppable never stops");
            let borrowed_planes = [
                &borrowed.uhf[0],
                &borrowed.uhf[1],
                &borrowed.hf[0],
                &borrowed.hf[1],
                borrowed.mf.plane(0),
                borrowed.mf.plane(1),
                borrowed.mf.plane(2),
                borrowed.lf.plane(0),
                borrowed.lf.plane(1),
                borrowed.lf.plane(2),
            ];
            let owned_planes = [
                &owned.uhf[0],
                &owned.uhf[1],
                &owned.hf[0],
                &owned.hf[1],
                owned.mf.plane(0),
                owned.mf.plane(1),
                owned.mf.plane(2),
                owned.lf.plane(0),
                owned.lf.plane(1),
                owned.lf.plane(2),
            ];
            for (borrowed, owned) in borrowed_planes.into_iter().zip(owned_planes) {
                for y in 0..height {
                    assert_eq!(borrowed.row(y), owned.row(y));
                }
            }
        }
    }

    struct CountdownStop(core::sync::atomic::AtomicUsize);

    impl enough::Stop for CountdownStop {
        fn check(&self) -> Result<(), enough::StopReason> {
            let prev = self.0.fetch_sub(1, core::sync::atomic::Ordering::Relaxed);
            if prev == 0 {
                self.0.store(0, core::sync::atomic::Ordering::Relaxed);
                Err(enough::StopReason::Cancelled)
            } else {
                Ok(())
            }
        }

        fn may_stop(&self) -> bool {
            true
        }
    }

    #[test]
    fn owned_frequency_separation_recycles_buffers_on_cancellation() {
        // Cover sequential LF/MF, HF, and UHF cancellation cleanup paths.
        let mut saw_err_small = false;
        for fail_after in [0usize, 1, 2, 4, 8, 16, 24] {
            let pool = BufferPool::new();
            let xyb = Image3F::new(32, 32);
            let stop = CountdownStop(core::sync::atomic::AtomicUsize::new(fail_after));
            match separate_frequencies_owned(xyb, &pool, &stop) {
                Ok(ps) => ps.recycle(&pool),
                Err(_) => saw_err_small = true,
            }
            assert!(pool.cached_count() > 0);
        }
        assert!(saw_err_small);

        // Cover parallel LF/MF cancellation cleanup path (>= 768x768), including
        // partial-success mixes across the 3 parallel plane tasks under both FIR
        // and IIR blur stop-check cadences.
        let mut saw_err_large = false;
        for fail_after in [0usize, 1, 2, 3, 5] {
            let pool = BufferPool::new();
            let xyb = Image3F::new(768, 768);
            let stop = CountdownStop(core::sync::atomic::AtomicUsize::new(fail_after));
            match separate_frequencies_owned(xyb, &pool, &stop) {
                Ok(ps) => ps.recycle(&pool),
                Err(_) => saw_err_large = true,
            }
            assert!(pool.cached_count() > 0);
        }
        assert!(saw_err_large);
    }
}
