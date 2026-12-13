//! Butteraugli OpsinDynamicsImage implementation.
//!
//! This module implements the correct butteraugli color space conversion,
//! which is DIFFERENT from jpegli's XYB color space.
//!
//! Key differences from jpegli XYB:
//! 1. Different OpsinAbsorbance matrix coefficients
//! 2. Uses Gamma function (FastLog2f based), not cube root
//! 3. Includes dynamic sensitivity based on blurred image

use crate::blur::{blur_mirrored_5x5_stop, compute_separable5_weights};
use crate::image::{BufferPool, Image3F, PlaneView};
use enough::Stop;
#[cfg(feature = "imgref")]
use imgref::ImgRef;
#[cfg(feature = "imgref")]
use rgb::{RGB, RGB8};

// ============================================================================
// OpsinAbsorbance coefficients (C++ butteraugli.cc lines 1428-1439)
// ============================================================================

const MIXI0: f64 = 0.299_565_503_400_583_19;
const MIXI1: f64 = 0.633_730_878_338_259_36;
const MIXI2: f64 = 0.077_705_617_820_981_968;
const MIXI3: f64 = 1.755_748_364_328_735_3; // bias for channel 0

const MIXI4: f64 = 0.221_586_911_045_747_74;
const MIXI5: f64 = 0.693_913_880_441_161_42;
const MIXI6: f64 = 0.098_731_358_842_2;
const MIXI7: f64 = 1.755_748_364_328_735_3; // bias for channel 1

const MIXI8: f64 = 0.02;
const MIXI9: f64 = 0.02;
const MIXI10: f64 = 0.204_801_290_410_261_29;
const MIXI11: f64 = 12.226_454_707_163_354; // bias for channel 2

/// Minimum value for opsin channels (bias values)
const MIN_01: f32 = 1.755_748_364_328_735_3;
const MIN_2: f32 = 12.226_454_707_163_354;

// ============================================================================
// Gamma function (C++ butteraugli.cc lines 1404-1420)
// ============================================================================

/// Inverse of log2(e) for Gamma function
const K_INV_LOG2E: f32 = 1.0 / std::f32::consts::LOG2_E;

/// Fast approximation of log2 for Gamma function.
///
/// This is a direct port of libjxl's FastLog2f from fast_math-inl.h.
/// Uses a (2,2) rational polynomial approximation of log1p(x) / log(2)
/// with range reduction to [-1/3, 1/3].
/// L1 error ~3.9E-6.
#[inline]
pub fn fast_log2f(x: f32) -> f32 {
    // (2,2) rational polynomial coefficients from C++
    const P0: f32 = -1.8503833400518310E-06;
    const P1: f32 = 1.4287160470083755;
    const P2: f32 = 7.4245873327820566E-01;

    const Q0: f32 = 9.9032814277590719E-01;
    const Q1: f32 = 1.0096718572241148;
    const Q2: f32 = 1.7409343003366853E-01;

    let x_bits = x.to_bits() as i32;

    // Range reduction to [-1/3, 1/3] - subtract 2/3 (0x3f2aaaab in float)
    let exp_bits = x_bits.wrapping_sub(0x3f2aaaab_u32 as i32);
    // Shifted exponent = log2; also used to clear mantissa
    let exp_shifted = exp_bits >> 23;
    // Reconstruct mantissa in [2/3, 4/3] range
    let mantissa_bits = (x_bits - (exp_shifted << 23)) as u32;
    let mantissa = f32::from_bits(mantissa_bits);
    let exp_val = exp_shifted as f32;

    // Evaluate rational polynomial on (mantissa - 1.0), which is in [-1/3, 1/3]
    let m = mantissa - 1.0;

    // Horner's scheme for numerator: p[2]*x^2 + p[1]*x + p[0]
    let yp = P2 * m + P1;
    let yp = yp * m + P0;

    // Horner's scheme for denominator: q[2]*x^2 + q[1]*x + q[0]
    let yq = Q2 * m + Q1;
    let yq = yq * m + Q0;

    yp / yq + exp_val
}

/// Butteraugli Gamma function.
///
/// This is NOT a simple gamma curve - it's designed to model
/// the human visual system's dynamic range adaptation.
///
/// C++ implementation:
/// ```cpp
/// const auto kRetMul = Set(df, 19.245013259874995f * kInvLog2e);
/// const auto kRetAdd = Set(df, -23.16046239805755);
/// const auto biased = Add(v, Set(df, 9.9710635769299145));
/// const auto log = FastLog2f(df, biased);
/// return MulAdd(kRetMul, log, kRetAdd);
/// ```
#[inline]
pub fn gamma(v: f32) -> f32 {
    const K_RET_MUL: f32 = 19.245_013_259_874_995 * K_INV_LOG2E;
    const K_RET_ADD: f32 = -23.160_462_398_057_55;
    const K_BIAS: f32 = 9.971_063_576_929_914_5;

    // Clamp negative values to avoid NaN
    let v = v.max(0.0);
    let biased = v + K_BIAS;
    let log = fast_log2f(biased);
    K_RET_MUL * log + K_RET_ADD
}

// ============================================================================
// OpsinAbsorbance (C++ butteraugli.cc lines 1422-1463)
// ============================================================================

/// Applies the OpsinAbsorbance matrix to RGB values.
///
/// # Arguments
/// * `r`, `g`, `b` - Linear RGB values (scaled by intensity_target)
/// * `clamp` - If true, clamp outputs to minimum bias values
///
/// # Returns
/// Three opsin absorbance values (pre-mixed channels)
#[inline]
pub fn opsin_absorbance(r: f32, g: f32, b: f32, clamp: bool) -> (f32, f32, f32) {
    let out0 = (MIXI0 as f32) * r + (MIXI1 as f32) * g + (MIXI2 as f32) * b + (MIXI3 as f32);
    let out1 = (MIXI4 as f32) * r + (MIXI5 as f32) * g + (MIXI6 as f32) * b + (MIXI7 as f32);
    let out2 = (MIXI8 as f32) * r + (MIXI9 as f32) * g + (MIXI10 as f32) * b + (MIXI11 as f32);

    if clamp {
        (out0.max(MIN_01), out1.max(MIN_01), out2.max(MIN_2))
    } else {
        (out0, out1, out2)
    }
}

/// Converts linear RGB to butteraugli XYB using OpsinDynamicsImage.
///
/// This is the CORRECT butteraugli color conversion, which includes:
/// 1. Blur the input RGB with sigma=1.2
/// 2. Compute sensitivity = Gamma(pre_mixed) / pre_mixed
/// 3. Apply sensitivity to original RGB
/// 4. Convert to XYB: X = mixed0 - mixed1, Y = mixed0 + mixed1, B = mixed2
///
/// # Arguments
/// * `rgb` - Linear RGB image (3 planes)
/// * `intensity_target` - Nits corresponding to 1.0 input value (default 80.0)
///
/// # Returns
/// XYB image (3 planes)
#[archmage::autoversion]
pub fn opsin_dynamics_image(
    _token: archmage::SimdToken,
    rgb: &Image3F,
    intensity_target: f32,
    pool: &BufferPool,
) -> Image3F {
    match opsin_dynamics_image_stop(rgb, intensity_target, pool, &enough::Unstoppable) {
        Ok(xyb) => xyb,
        Err(_) => unreachable!("Unstoppable never stops"),
    }
}

/// [`opsin_dynamics_image`] with cooperative cancellation — `stop` is
/// checked between the separable blurs and between row blocks of the
/// per-pixel transform. Never checked inside the pixel loop.
///
/// # Errors
///
/// Returns [`enough::StopReason`] if `stop` signals cancellation.
#[archmage::autoversion]
pub(crate) fn opsin_dynamics_image_stop(
    _token: archmage::SimdToken,
    rgb: &Image3F,
    intensity_target: f32,
    pool: &BufferPool,
    stop: &dyn Stop,
) -> Result<Image3F, enough::StopReason> {
    let stop = stop.may_stop().then_some(stop);
    let width = rgb.plane(0).width();
    let height = rgb.plane(0).height();

    // Step 1: Blur RGB with sigma=1.2
    // C++ uses Separable5 (mirrored boundaries) for kernel size 5
    let sigma = 1.2;
    let weights = compute_separable5_weights(sigma);
    let blurred_r = blur_mirrored_5x5_stop(rgb.plane(0), &weights, pool, &stop)?;
    let blurred_g = match blur_mirrored_5x5_stop(rgb.plane(1), &weights, pool, &stop) {
        Ok(b) => b,
        Err(e) => {
            blurred_r.recycle(pool);
            return Err(e);
        }
    };
    let blurred_b = match blur_mirrored_5x5_stop(rgb.plane(2), &weights, pool, &stop) {
        Ok(b) => b,
        Err(e) => {
            blurred_r.recycle(pool);
            blurred_g.recycle(pool);
            return Err(e);
        }
    };

    // Create output XYB image (fully overwritten in the loop below)
    let mut xyb = Image3F::from_pool_dirty(width, height, pool);
    let min_val = 1e-4_f32;

    // Pre-cast matrix coefficients to f32
    let mixi0 = MIXI0 as f32;
    let mixi1 = MIXI1 as f32;
    let mixi2 = MIXI2 as f32;
    let mixi3 = MIXI3 as f32;
    let mixi4 = MIXI4 as f32;
    let mixi5 = MIXI5 as f32;
    let mixi6 = MIXI6 as f32;
    let mixi7 = MIXI7 as f32;
    let mixi8 = MIXI8 as f32;
    let mixi9 = MIXI9 as f32;
    let mixi10 = MIXI10 as f32;
    let mixi11 = MIXI11 as f32;

    // Get mutable references to all three planes using split borrow
    let (plane_x, plane_y, plane_b) = xyb.planes_mut();

    let mut loop_err = None;
    for y in 0..height {
        if y.is_multiple_of(64)
            && let Err(e) = stop.check()
        {
            loop_err = Some(e);
            break;
        }
        // Get row slices for cache-friendly access
        let row_r = rgb.plane(0).row(y);
        let row_g = rgb.plane(1).row(y);
        let row_b = rgb.plane(2).row(y);
        let row_blur_r = blurred_r.row(y);
        let row_blur_g = blurred_g.row(y);
        let row_blur_b = blurred_b.row(y);

        // Get output row slices (safe split borrow via planes_mut)
        let out_x = plane_x.row_mut(y);
        let out_y = plane_y.row_mut(y);
        let out_b = plane_b.row_mut(y);

        for x in 0..width {
            // Get RGB values scaled by intensity target
            let r = row_r[x] * intensity_target;
            let g = row_g[x] * intensity_target;
            let b = row_b[x] * intensity_target;

            let blurred_r_val = row_blur_r[x] * intensity_target;
            let blurred_g_val = row_blur_g[x] * intensity_target;
            let blurred_b_val = row_blur_b[x] * intensity_target;

            // Step 2: Calculate sensitivity based on blurred image
            // Inline opsin_absorbance for performance
            let pre0 =
                (mixi0 * blurred_r_val + mixi1 * blurred_g_val + mixi2 * blurred_b_val + mixi3)
                    .max(MIN_01)
                    .max(min_val);
            let pre1 =
                (mixi4 * blurred_r_val + mixi5 * blurred_g_val + mixi6 * blurred_b_val + mixi7)
                    .max(MIN_01)
                    .max(min_val);
            let pre2 =
                (mixi8 * blurred_r_val + mixi9 * blurred_g_val + mixi10 * blurred_b_val + mixi11)
                    .max(MIN_2)
                    .max(min_val);

            let sensitivity0 = (gamma(pre0) / pre0).max(min_val);
            let sensitivity1 = (gamma(pre1) / pre1).max(min_val);
            let sensitivity2 = (gamma(pre2) / pre2).max(min_val);

            // Step 3: Apply sensitivity to original RGB
            let cur0 = ((mixi0 * r + mixi1 * g + mixi2 * b + mixi3) * sensitivity0).max(MIN_01);
            let cur1 = ((mixi4 * r + mixi5 * g + mixi6 * b + mixi7) * sensitivity1).max(MIN_01);
            let cur2 = ((mixi8 * r + mixi9 * g + mixi10 * b + mixi11) * sensitivity2).max(MIN_2);

            // Step 4: Convert to XYB (direct write using split borrows)
            out_x[x] = cur0 - cur1;
            out_y[x] = cur0 + cur1;
            out_b[x] = cur2;
        }
    }

    blurred_r.recycle(pool);
    blurred_g.recycle(pool);
    blurred_b.recycle(pool);
    if let Some(e) = loop_err {
        xyb.recycle(pool);
        return Err(e);
    }
    Ok(xyb)
}

/// Converts sRGB u8 image to butteraugli XYB.
///
/// # Arguments
/// * `rgb` - sRGB image data (3 bytes per pixel, row-major)
/// * `width` - Image width
/// * `height` - Image height
/// * `intensity_target` - Nits for 1.0 value (default 80.0)
///
/// # Returns
/// XYB image (3 planes)
pub fn srgb_to_xyb_butteraugli(
    rgb: &[u8],
    width: usize,
    height: usize,
    intensity_target: f32,
    pool: &BufferPool,
) -> Image3F {
    assert_eq!(rgb.len(), width * height * 3);

    // Get LUT reference once
    let lut = &*SRGB_TO_LINEAR_LUT;

    // Convert sRGB u8 to linear RGB Image3F
    let mut linear = Image3F::from_pool_dirty(width, height, pool);

    // Process each plane separately to satisfy borrow checker
    for y in 0..height {
        let row_offset = y * width * 3;
        let out_r = linear.plane_mut(0).row_mut(y);
        for x in 0..width {
            out_r[x] = lut[rgb[row_offset + x * 3] as usize];
        }
    }
    for y in 0..height {
        let row_offset = y * width * 3;
        let out_g = linear.plane_mut(1).row_mut(y);
        for x in 0..width {
            out_g[x] = lut[rgb[row_offset + x * 3 + 1] as usize];
        }
    }
    for y in 0..height {
        let row_offset = y * width * 3;
        let out_b = linear.plane_mut(2).row_mut(y);
        for x in 0..width {
            out_b[x] = lut[rgb[row_offset + x * 3 + 2] as usize];
        }
    }

    // Apply OpsinDynamicsImage
    let xyb = opsin_dynamics_image(&linear, intensity_target, pool);
    linear.recycle(pool);
    xyb
}

/// sRGB transfer function (gamma decoding) - slow version
#[inline]
fn srgb_to_linear_slow(v: u8) -> f32 {
    let v = v as f32 / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// Pre-computed sRGB to linear lookup table (256 entries)
pub(crate) static SRGB_TO_LINEAR_LUT: std::sync::LazyLock<[f32; 256]> =
    std::sync::LazyLock::new(|| {
        let mut lut = [0.0f32; 256];
        for i in 0..256 {
            lut[i] = srgb_to_linear_slow(i as u8);
        }
        lut
    });

/// sRGB transfer function (gamma decoding) using lookup table
#[inline]
pub fn srgb_to_linear(v: u8) -> f32 {
    SRGB_TO_LINEAR_LUT[v as usize]
}

/// Converts linear RGB f32 interleaved data to butteraugli XYB.
///
/// This matches the C++ butteraugli API which expects linear RGB float input.
///
/// # Arguments
/// * `rgb` - Linear RGB image data (f32, 3 values per pixel, row-major, 0.0-1.0 range)
/// * `width` - Image width
/// * `height` - Image height
/// * `intensity_target` - Nits for 1.0 value (default 80.0)
///
/// # Returns
/// XYB image (3 planes)
pub fn linear_rgb_to_xyb_butteraugli(
    rgb: &[f32],
    width: usize,
    height: usize,
    intensity_target: f32,
    pool: &BufferPool,
) -> Image3F {
    match linear_rgb_to_xyb_butteraugli_stop(
        rgb,
        width,
        height,
        intensity_target,
        pool,
        &enough::Unstoppable,
    ) {
        Ok(xyb) => xyb,
        Err(_) => unreachable!("Unstoppable never stops"),
    }
}

/// [`linear_rgb_to_xyb_butteraugli`] with cooperative cancellation —
/// `stop` is checked between row blocks of the deinterleave and inside
/// [`opsin_dynamics_image_stop`].
///
/// # Errors
///
/// Returns [`enough::StopReason`] if `stop` signals cancellation.
pub(crate) fn linear_rgb_to_xyb_butteraugli_stop(
    rgb: &[f32],
    width: usize,
    height: usize,
    intensity_target: f32,
    pool: &BufferPool,
    stop: &dyn Stop,
) -> Result<Image3F, enough::StopReason> {
    let stop = stop.may_stop().then_some(stop);
    assert_eq!(rgb.len(), width * height * 3);

    // Convert interleaved linear RGB to planar Image3F
    let mut linear = crate::image::PooledImage3F::from_pool_dirty(width, height, pool);
    let (out_r, out_g, out_b) = linear.planes_mut();

    for y in 0..height {
        if y.is_multiple_of(64) {
            stop.check()?;
        }
        let row_offset = y * width * 3;
        let row_r = out_r.row_mut(y);
        let row_g = out_g.row_mut(y);
        let row_b = out_b.row_mut(y);
        for x in 0..width {
            let idx = row_offset + x * 3;
            row_r[x] = rgb[idx];
            row_g[x] = rgb[idx + 1];
            row_b[x] = rgb[idx + 2];
        }
    }

    // Apply OpsinDynamicsImage
    opsin_dynamics_image_stop(&linear, intensity_target, pool, &stop)
}

/// Converts planar linear RGB f32 data to butteraugli XYB.
///
/// Takes three separate channel slices (R, G, B) each of size width*height,
/// with the given stride (pixels per row, may be > width for alignment).
/// This avoids the interleave/de-interleave overhead of the interleaved API.
///
/// # Arguments
/// * `r`, `g`, `b` - Per-channel planar data (stride * height elements each)
/// * `width` - Image width in pixels
/// * `height` - Image height in pixels
/// * `stride` - Pixels per row (>= width)
/// * `intensity_target` - Nits for 1.0 value (default 80.0)
///
/// # Returns
/// XYB image (3 planes)
#[allow(clippy::too_many_arguments)]
pub fn linear_planar_to_xyb_butteraugli(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    width: usize,
    height: usize,
    stride: usize,
    intensity_target: f32,
    pool: &BufferPool,
) -> Image3F {
    match linear_planar_to_xyb_butteraugli_stop(
        r,
        g,
        b,
        width,
        height,
        stride,
        intensity_target,
        pool,
        &enough::Unstoppable,
    ) {
        Ok(xyb) => xyb,
        Err(_) => unreachable!("Unstoppable never stops"),
    }
}

/// [`linear_planar_to_xyb_butteraugli`] with cooperative cancellation —
/// `stop` is checked between row blocks of the planar copy and inside
/// [`opsin_dynamics_image_stop`].
///
/// # Errors
///
/// Returns [`enough::StopReason`] if `stop` signals cancellation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_planar_to_xyb_butteraugli_stop(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    width: usize,
    height: usize,
    stride: usize,
    intensity_target: f32,
    pool: &BufferPool,
    stop: &dyn Stop,
) -> Result<Image3F, enough::StopReason> {
    assert!(stride >= width);
    assert!(r.len() >= stride * height);
    assert!(g.len() >= stride * height);
    assert!(b.len() >= stride * height);
    linear_planes_to_xyb_butteraugli_stop(
        [r, g, b].map(|p| PlaneView::new_stride(p, width, height, stride)),
        intensity_target,
        pool,
        stop,
    )
}

pub(crate) fn linear_planes_to_xyb_butteraugli_stop(
    planes: [PlaneView<'_, f32>; 3],
    intensity_target: f32,
    pool: &BufferPool,
    stop: &dyn Stop,
) -> Result<Image3F, enough::StopReason> {
    linear_planes_to_xyb_butteraugli_with_pulse(
        planes,
        intensity_target,
        pool,
        &how_far::StopOnly::borrowed(stop),
    )
}

pub(crate) fn linear_planes_to_xyb_butteraugli_with_pulse(
    planes: [PlaneView<'_, f32>; 3],
    intensity_target: f32,
    pool: &BufferPool,
    pulse: &dyn how_far::Pulse,
) -> Result<Image3F, enough::StopReason> {
    let stop = pulse.may_stop().then_some(pulse as &dyn Stop);
    let mut pace = how_far::Paced::new(pulse, 24);
    let (width, height) = (planes[0].width(), planes[0].height());
    // Copy planar data directly into Image3F (respecting source stride)
    let mut linear = crate::image::PooledImage3F::from_pool_dirty(width, height, pool);
    let (out_r, out_g, out_b) = linear.planes_mut();

    for y in 0..height {
        if y.is_multiple_of(64) {
            stop.check()?;
        }
        let row_r = out_r.row_mut(y);
        let row_g = out_g.row_mut(y);
        let row_b = out_b.row_mut(y);
        row_r.copy_from_slice(
            &planes[0].buf()[y * planes[0].stride()..y * planes[0].stride() + width],
        );
        row_g.copy_from_slice(
            &planes[1].buf()[y * planes[1].stride()..y * planes[1].stride() + width],
        );
        row_b.copy_from_slice(
            &planes[2].buf()[y * planes[2].stride()..y * planes[2].stride() + width],
        );
        pace.step(3)?;
    }
    pace.finish()?;

    // Apply OpsinDynamicsImage
    opsin_dynamics_image_stop(&linear, intensity_target, pool, &stop)
}

/// Converts an sRGB image from ImgRef<RGB8> to butteraugli XYB.
///
/// This function handles stride-aware iteration over the image data.
///
/// # Arguments
/// * `img` - sRGB image reference (supports stride)
/// * `intensity_target` - Nits for 1.0 value (default 80.0)
///
/// # Returns
/// XYB image (3 planes)
// Used by cpp-parity tests (excluded from published crate)
#[cfg(feature = "imgref")]
#[allow(dead_code)]
pub(crate) fn imgref_srgb_to_xyb(
    img: ImgRef<RGB8>,
    intensity_target: f32,
    pool: &BufferPool,
    stop: &dyn Stop,
) -> Result<Image3F, enough::StopReason> {
    let stop = stop.may_stop().then_some(stop);
    let width = img.width();
    let height = img.height();
    let lut = &*SRGB_TO_LINEAR_LUT;

    // Convert sRGB u8 to linear RGB Image3F
    let mut linear = crate::image::PooledImage3F::from_pool_dirty(width, height, pool);
    let (out_r, out_g, out_b) = linear.planes_mut();

    for (y, row) in img.rows().enumerate() {
        if y.is_multiple_of(64) {
            stop.check()?;
        }
        let row_r = out_r.row_mut(y);
        let row_g = out_g.row_mut(y);
        let row_b = out_b.row_mut(y);
        for (x, px) in row.iter().enumerate() {
            row_r[x] = lut[px.r as usize];
            row_g[x] = lut[px.g as usize];
            row_b[x] = lut[px.b as usize];
        }
    }

    // Apply OpsinDynamicsImage
    opsin_dynamics_image_stop(&linear, intensity_target, pool, &stop)
}

/// Converts a linear RGB image from ImgRef<RGB<f32>> to butteraugli XYB.
///
/// This function handles stride-aware iteration over the image data.
///
/// # Arguments
/// * `img` - Linear RGB image reference (supports stride)
/// * `intensity_target` - Nits for 1.0 value (default 80.0)
///
/// # Returns
/// XYB image (3 planes)
// Used by cpp-parity tests (excluded from published crate)
#[cfg(feature = "imgref")]
#[allow(dead_code)]
pub(crate) fn imgref_linear_to_xyb(
    img: ImgRef<RGB<f32>>,
    intensity_target: f32,
    pool: &BufferPool,
) -> Image3F {
    let width = img.width();
    let height = img.height();

    // Convert interleaved linear RGB to planar Image3F
    let mut linear = Image3F::from_pool_dirty(width, height, pool);
    let (out_r, out_g, out_b) = linear.planes_mut();

    for (y, row) in img.rows().enumerate() {
        let row_r = out_r.row_mut(y);
        let row_g = out_g.row_mut(y);
        let row_b = out_b.row_mut(y);
        for (x, px) in row.iter().enumerate() {
            row_r[x] = px.r;
            row_g[x] = px.g;
            row_b[x] = px.b;
        }
    }

    // Apply OpsinDynamicsImage
    let xyb = opsin_dynamics_image(&linear, intensity_target, pool);
    linear.recycle(pool);
    xyb
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gamma_positive() {
        // Gamma should produce reasonable values for positive inputs
        let result = gamma(1.0);
        assert!(result.is_finite());
        assert!(result > -30.0 && result < 30.0);
    }

    #[test]
    fn test_gamma_zero() {
        // Gamma at 0 should be finite (due to bias)
        let result = gamma(0.0);
        assert!(result.is_finite());
    }

    #[test]
    fn test_opsin_absorbance_bias() {
        // With zero RGB, outputs should equal biases
        let (out0, out1, out2) = opsin_absorbance(0.0, 0.0, 0.0, false);
        assert!((out0 - MIXI3 as f32).abs() < 1e-6);
        assert!((out1 - MIXI7 as f32).abs() < 1e-6);
        assert!((out2 - MIXI11 as f32).abs() < 1e-6);
    }

    #[test]
    fn test_opsin_absorbance_clamped() {
        // Clamped version should never go below minimums
        let (out0, out1, out2) = opsin_absorbance(-100.0, -100.0, -100.0, true);
        assert!(out0 >= MIN_01);
        assert!(out1 >= MIN_01);
        assert!(out2 >= MIN_2);
    }

    #[test]
    fn test_fast_log2f() {
        // Test fast_log2f approximation accuracy
        for i in 1..100 {
            let x = i as f32 * 0.1;
            let fast = fast_log2f(x);
            let exact = x.log2();
            assert!(
                (fast - exact).abs() < 0.1,
                "fast_log2f({x}) = {fast}, expected {exact}"
            );
        }
    }
}
