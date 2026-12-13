//! Fast analytic bridge from standard ISO/IEC 18181-1 XYB to Butteraugli.
//!
//! XYB is not Butteraugli's adapted opsin space. This module is a **fast
//! analytic bridge** for standard ISO/IEC 18181-1 XYB using the default opsin
//! matrix and bias only (constants from libjxl `opsin_params.h`, no CMS): it
//! composes the standard inverse opsin matrix with Butteraugli's absorbance
//! matrix to reconstruct raw absorbances directly:
//! `raw_ba = I_B * (255 / I_J) * A * cube + A_unit`.
//! It blurs those raw planes and downsamples them linearly for the second scale.
//!
//! **Parity note:** This bridge is **not bit-identical** to converting
//! `XYB -> linear RGB -> butteraugli` (within `2e-4` on score and `pnorm_3`,
//! and `2e-3` on diffmap pixels per its unit test).
//!
//! **Refusals:** Custom JXL opsin matrices, quantized/scaled encoder XYB, and
//! [`Numerics::LibjxlExact`] are refused. Inputs must already have inverse XYB
//! scaling applied.
use crate::image::{BufferPool, Image3F, PlaneView};
use crate::psycho::PsychoImage;
use crate::{ButteraugliError, ButteraugliParams, Numerics};

/// Strided standardized XYB planes, with source intensity in cd/m².
#[derive(Clone, Copy)]
pub struct JxlXyb<'a> {
    planes: [PlaneView<'a, f32>; 3],
    source_intensity_target: f32,
}
impl<'a> JxlXyb<'a> {
    /// Validate geometry and active finite samples; padding is ignored.
    /// `stride` is in f32 samples. 1.0 linear RGB was encoded at the supplied
    /// source intensity target, independently of Butteraugli's viewing target.
    ///
    /// # Errors
    /// Refuses dimensions below 8×8, short buffers, invalid stride, nonfinite
    /// samples or a nonpositive/nonfinite source intensity target.
    pub fn with_stride(
        planes: [&'a [f32]; 3],
        width: usize,
        height: usize,
        stride: usize,
        source_intensity_target: f32,
    ) -> Result<Self, ButteraugliError> {
        if width < 8 || height < 8 || stride < width {
            return Err(ButteraugliError::InvalidDimensions { width, height });
        }
        let needed = (height - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(width))
            .ok_or(ButteraugliError::DimensionOverflow { width, height })?;
        for p in planes {
            if p.len() < needed {
                return Err(ButteraugliError::InvalidBufferSize {
                    expected: needed,
                    actual: p.len(),
                });
            }
        }
        if !source_intensity_target.is_finite() || source_intensity_target <= 0.0 {
            return Err(ButteraugliError::InvalidParameter {
                name: "source_intensity_target",
                value: source_intensity_target as f64,
                reason: "must be finite and positive",
            });
        }
        let planes = planes.map(|p| PlaneView::new_stride(p, width, height, stride));
        for p in planes {
            for row in p.rows() {
                crate::check_finite_f32(row, "JXL XYB")?;
            }
        }
        Ok(Self {
            planes,
            source_intensity_target,
        })
    }
    /// Active dimensions, excluding stride padding.
    pub fn size(&self) -> (usize, usize) {
        (self.planes[0].width(), self.planes[0].height())
    }
}
// Standard default inverse opsin matrix. Constants correspond to libjxl
// lib/jxl/opsin_params.h; no dependency on a JXL encoder or decoder is needed.
const INV: [[f64; 3]; 3] = [
    [11.031566901960783, -9.866943921568629, -0.16462298039215686],
    [-3.254147380392157, 4.418770360784314, -0.16462298039215686],
    [-3.6588512862745097, 2.7129230470588235, 1.9459282392156863],
];
const BA: [[f64; 3]; 3] = [
    [
        0.29956550340058319,
        0.63373087833825936,
        0.077705617820981968,
    ],
    [0.22158691104574774, 0.69391388044116142, 0.0987313588422],
    [0.02, 0.02, 0.20480129041026129],
];
const BIAS: [f64; 3] = [1.7557483643287353, 1.7557483643287353, 12.226454707163354];
const JBIAS: f64 = 0.0037930732552754493;
const ROOT: f64 = 0.15595420054924863;
fn raw(
    input: &JxlXyb<'_>,
    params: &ButteraugliParams,
    pool: &BufferPool,
) -> Result<Image3F, ButteraugliError> {
    params.validate()?;
    if params.numerics() != Numerics::Fast {
        return Err(ButteraugliError::InvalidParameter {
            name: "numerics",
            value: 1.0,
            reason: "JXL XYB bridge currently supports Fast numerics",
        });
    }
    let (w, h) = input.size();
    let scale =
        f64::from(params.intensity_target()) * (255.0 / f64::from(input.source_intensity_target));
    let a: [[f64; 3]; 3] = core::array::from_fn(|i| {
        core::array::from_fn(|j| (0..3).map(|k| BA[i][k] * INV[k][j]).sum::<f64>())
    });
    let mut raw = Image3F::from_pool_dirty(w, h, pool);
    for y in 0..h {
        for x in 0..w {
            let [xx, yy, bb] = input.planes.map(|p| f64::from(p.buf()[y * p.stride() + x]));
            let cube = [yy + xx + ROOT, yy - xx + ROOT, bb + ROOT].map(|v| v * v * v);
            for c in 0..3 {
                let a_unit = BIAS[c] - scale * JBIAS * a[c].iter().sum::<f64>();
                let v = (scale * (a[c][0] * cube[0] + a[c][1] * cube[1] + a[c][2] * cube[2])
                    + a_unit) as f32;
                if !v.is_finite() {
                    raw.recycle(pool);
                    return Err(ButteraugliError::NonFiniteResult);
                }
                raw.plane_mut(c).row_mut(y)[x] = v;
            }
        }
    }
    Ok(raw)
}
fn dynamics(raw: &Image3F, pool: &BufferPool) -> Result<Image3F, ButteraugliError> {
    let (w, h) = (raw.plane(0).width(), raw.plane(0).height());
    let weights = crate::blur::compute_separable5_weights(1.2);
    let mut out = Image3F::from_pool_dirty(w, h, pool);
    for (c, &minimum) in BIAS.iter().enumerate() {
        let blurred =
            crate::blur::blur_mirrored_5x5_stop(raw.plane(c), &weights, pool, &enough::Unstoppable)
                .expect("unstoppable");
        for y in 0..h {
            for x in 0..w {
                // Check operands BEFORE max, since f32::max suppresses NaN.
                let (v, b) = (raw.plane(c).row(y)[x], blurred.row(y)[x]);
                if !v.is_finite() || !b.is_finite() {
                    blurred.recycle(pool);
                    out.recycle(pool);
                    return Err(ButteraugliError::NonFiniteResult);
                }
                let pre = b.max(minimum as f32).max(1e-4);
                let sensitivity = (crate::opsin::gamma(pre) / pre).max(1e-4);
                let adapted = v * sensitivity;
                if !adapted.is_finite() {
                    blurred.recycle(pool);
                    out.recycle(pool);
                    return Err(ButteraugliError::NonFiniteResult);
                }
                out.plane_mut(c).row_mut(y)[x] = adapted.max(minimum as f32);
            }
        }
        blurred.recycle(pool);
    }
    for y in 0..h {
        for x in 0..w {
            let (l, m) = (out.plane(0).row(y)[x], out.plane(1).row(y)[x]);
            if !(l + m).is_finite() {
                out.recycle(pool);
                return Err(ButteraugliError::NonFiniteResult);
            }
            out.plane_mut(0).row_mut(y)[x] = l - m;
            out.plane_mut(1).row_mut(y)[x] = l + m;
        }
    }
    Ok(out)
}
pub(crate) fn prepare(
    input: &JxlXyb<'_>,
    params: &ButteraugliParams,
    pool: &BufferPool,
) -> Result<(PsychoImage, Option<PsychoImage>), ButteraugliError> {
    let raw = raw(input, params, pool)?;
    let (w, h) = input.size();
    let half = if !params.single_resolution()
        && w >= crate::diff::MIN_SIZE_FOR_SUBSAMPLE
        && h >= crate::diff::MIN_SIZE_FOR_SUBSAMPLE
    {
        let (sw, sh) = (w.div_ceil(2), h.div_ceil(2));
        let mut sub = Image3F::from_pool_dirty(sw, sh, pool);
        for c in 0..3 {
            for y in 0..sh {
                for x in 0..sw {
                    let (x0, y0) = (2 * x, 2 * y);
                    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
                    sub.plane_mut(c).row_mut(y)[x] = (raw.plane(c).get(x0, y0)
                        + raw.plane(c).get(x1, y0)
                        + raw.plane(c).get(x0, y1)
                        + raw.plane(c).get(x1, y1))
                        * 0.25;
                }
            }
        }
        let xyb = dynamics(&sub, pool)?;
        sub.recycle(pool);
        Some(
            crate::psycho::separate_frequencies_owned(xyb, pool, &enough::Unstoppable)
                .expect("unstoppable"),
        )
    } else {
        None
    };
    let full = dynamics(&raw, pool)?;
    raw.recycle(pool);
    Ok((
        crate::psycho::separate_frequencies_owned(full, pool, &enough::Unstoppable)
            .expect("unstoppable"),
        half,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ButteraugliReference;
    fn sample(w: usize, h: usize, ij: f32, delta: f32) -> [Vec<f32>; 3] {
        let m = [
            [0.30, 0.622, 0.078],
            [0.23, 0.692, 0.078],
            [0.24342268924547819, 0.20476744424496821, 0.5518098665095536],
        ];
        let mut planes: [Vec<f32>; 3] = core::array::from_fn(|_| Vec::new());
        for y in 0..h {
            for x in 0..w {
                let rgb: [f64; 3] = core::array::from_fn(|c| {
                    ((x * 13 + y * 7 + c * 41) % 251) as f64 / 255.0
                        + if (x + y) % 5 == 0 {
                            f64::from(delta)
                        } else {
                            0.0
                        }
                });
                let lms: [f64; 3] = core::array::from_fn(|c| {
                    ((0..3).map(|k| m[c][k] * rgb[k]).sum::<f64>() * f64::from(ij) / 255.0 + JBIAS)
                        .cbrt()
                        - ROOT
                });
                planes[0].push(((lms[0] - lms[1]) * 0.5) as f32);
                planes[1].push(((lms[0] + lms[1]) * 0.5) as f32);
                planes[2].push(lms[2] as f32);
            }
        }
        planes
    }
    fn inverse(p: &[Vec<f32>; 3], ij: f32) -> [Vec<f32>; 3] {
        let mut out: [Vec<f32>; 3] = core::array::from_fn(|_| Vec::new());
        for i in 0..p[0].len() {
            let (x, y, b) = (f64::from(p[0][i]), f64::from(p[1][i]), f64::from(p[2][i]));
            let lms = [y + x + ROOT, y - x + ROOT, b + ROOT].map(|v| v * v * v - JBIAS);
            for c in 0..3 {
                out[c].push(
                    ((0..3).map(|k| INV[c][k] * lms[k]).sum::<f64>() * 255.0 / f64::from(ij))
                        as f32,
                );
            }
        }
        out
    }
    #[test]
    fn sdr_and_hdr_bridge_matches_xyb_to_linear_to_butteraugli() {
        for (ij, ib) in [(255.0, 80.0), (1000.0, 80.0), (1000.0, 1000.0)] {
            for (w, h) in [(8, 8), (33, 25), (64, 48)] {
                for single in [false, true] {
                    let params = ButteraugliParams::default()
                        .with_intensity_target(ib)
                        .with_single_resolution(single)
                        .with_compute_diffmap(true);
                    let a = sample(w, h, ij, 0.0);
                    let b = sample(w, h, ij, 0.015);
                    let aview =
                        JxlXyb::with_stride(a.each_ref().map(Vec::as_slice), w, h, w, ij).unwrap();
                    let bview =
                        JxlXyb::with_stride(b.each_ref().map(Vec::as_slice), w, h, w, ij).unwrap();
                    let direct = ButteraugliReference::new_jxl_xyb(&aview, params.clone()).unwrap();
                    let actual = direct.compare_jxl_xyb(&bview).unwrap();
                    let ar = inverse(&a, ij);
                    let br = inverse(&b, ij);
                    let reference = ButteraugliReference::new_linear_planar(
                        &ar[0], &ar[1], &ar[2], w, h, w, params,
                    )
                    .unwrap();
                    let expected = reference
                        .compare_linear_planar(&br[0], &br[1], &br[2], w)
                        .unwrap();
                    let delta = (actual.score - expected.score).abs();
                    assert!(
                        delta < 2e-4,
                        "IJ={ij} IB={ib} {w}x{h} single={single}: {} vs {} delta {delta}",
                        actual.score,
                        expected.score
                    );
                    assert!((actual.pnorm_3 - expected.pnorm_3).abs() < 2e-4);
                    for (&a, &b) in actual
                        .diffmap_data()
                        .unwrap()
                        .iter()
                        .zip(expected.diffmap_data().unwrap().iter())
                    {
                        assert!(
                            (a - b).abs() < 2e-3,
                            "IJ={ij} IB={ib} {w}x{h} single={single}: map {a} vs {b}"
                        );
                    }
                    assert_eq!(direct.compare_jxl_xyb(&aview).unwrap().score, 0.0);
                }
            }
        }
    }
    #[test]
    fn invalid_operands_and_overflows_are_refused_before_clamping() {
        let mut p = vec![0.0; 64];
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            p[0] = bad;
            assert!(JxlXyb::with_stride([&p; 3], 8, 8, 8, 255.0).is_err());
        }
        p.fill(f32::MAX);
        let input = JxlXyb::with_stride([&p; 3], 8, 8, 8, 255.0).unwrap();
        assert!(ButteraugliReference::new_jxl_xyb(&input, ButteraugliParams::default()).is_err());
        p.fill(0.0);
        for ij in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(JxlXyb::with_stride([&p; 3], 8, 8, 8, ij).is_err());
        }
        assert!(JxlXyb::with_stride([&p; 3], 8, 8, 7, 255.0).is_err());
        assert!(JxlXyb::with_stride([&p[..63]; 3], 8, 8, 8, 255.0).is_err());
        assert!(JxlXyb::with_stride([&p; 3], 8, 8, usize::MAX, 255.0).is_err());
    }
}
