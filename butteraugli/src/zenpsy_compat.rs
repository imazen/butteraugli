//! Optional zenpsy-api ingress. BT.709, Display P3, and BT.2020 sRGB
//! (`RGB8`/`RGB16`/`RGBF32`) and linear (`RGBF32` packed or planar) frames are
//! accepted; helpers refuse pending orientation, alpha, ICC, HDR, and narrow
//! range. Diagnostic maps are borrowed from native scratch, and owned only on
//! request.
use crate::image::PlaneView;
use crate::{ButteraugliError, ButteraugliParams, ButteraugliReference, ButteraugliScratch};
use zenpsy_api::zenpixels::{
    AlphaMode, ColorSpace, Orientation, PixelRect, PlaneFormat, PlaneRole, Primaries, SampleLayout,
    SampleType, SignalRange, Transfer,
};
use zenpsy_api::{
    Direction, ErrorKind, EvalOpts, Evaluation, EvaluationRef, FrameLayoutSpec, FrameSpec,
    FrameView, InputFormatPreference, MapNormalization, MapRequest, MapView, MemoryAmount,
    MemoryFootprint, Metric, MetricError, MetricId, MetricResult, OperationKind, PrepareReference,
    PrepareRegion, ReferenceMemory, ResourcePlan, ResourceQuery, Score, ScoreScale, ScoreSpec,
    SpatialPooling, WarmReference, helpers, whereat,
};

const MAX_SPEC: ScoreSpec = ScoreSpec::new("butteraugli_max", Direction::Lower)
    .with_perfect(0.0)
    .with_scale(ScoreScale::PerceptualDistance)
    .with_spatial_pooling(SpatialPooling::Max);
const P3_SPEC: ScoreSpec = ScoreSpec::new("butteraugli_pnorm3", Direction::Lower)
    .with_perfect(0.0)
    .with_scale(ScoreScale::PerceptualDistance)
    .with_spatial_pooling(SpatialPooling::Lp(3));
const MAP_SPEC: ScoreSpec = ScoreSpec::new(ButteraugliMetric::MAP_KEY, Direction::Lower)
    .with_perfect(0.0)
    .with_scale(ScoreScale::PerceptualDistance)
    .with_map_normalization(MapNormalization::Density)
    .with_spatial_pooling(SpatialPooling::Max);
static SCORES: [ScoreSpec; 2] = [MAX_SPEC, P3_SPEC];
static MAPS: [ScoreSpec; 1] = [MAP_SPEC];

/// Configured optional adapter; all preparation results own their reference cache.
///
/// Accepts BT.709, Display P3, and BT.2020 sRGB (`RGB8`, `RGB16`, `RGBF32`)
/// and linear (`RGBF32` packed or planar) frames (≥ 8×8) and refuses
/// ICC-tagged, alpha, narrow-range, unknown-primary, or HDR frames instead of
/// silently misinterpreting them.
///
/// To score arbitrary `zenpixels` frames (for example Display P3 ICC-tagged
/// `RGBA16`), refuse unknown/untagged colour spaces explicitly and convert to
/// linear BT.709 `RGBF32` via `zenpixels-convert` with a CMS backend first:
///
/// ```rust
/// use std::sync::Arc;
/// use butteraugli::ButteraugliMetric;
/// use butteraugli::zenpsy_api::{EvalOpts, Evaluation, FrameView, Metric};
/// use zenpixels_convert::icc_profiles;
/// use zenpixels_convert::{
///     AlphaMode, AlphaPolicy, Color, ColorServices, ColorSpace, ConvertExt, ConvertPolicy, Lcms,
///     PixelBuf, PixelFormat, PixelView, Primaries, RenderingIntent, SampleLayout, Transfer,
///     formats,
/// };
///
/// fn to_linear_bt709(
///     view: &PixelView<'_>,
///     cms_policy: &ConvertPolicy,
///     matte_policy: &ConvertPolicy,
/// ) -> Result<PixelBuf, Box<dyn std::error::Error>> {
///     match view.format().color() {
///         ColorSpace::Untagged { .. } => return Err("refusing untagged frame".into()),
///         ColorSpace::Rgb { primaries: Primaries::Unknown, .. }
///         | ColorSpace::Rgb { transfer: Transfer::Unknown, .. }
///         | ColorSpace::RgbCustom { transfer: Transfer::Unknown, .. }
///         | ColorSpace::Gray { transfer: Transfer::Unknown, .. } => {
///             return Err("refusing unknown color primaries or transfer".into());
///         }
///         ColorSpace::Cmyk { icc: None, .. } => return Err("refusing untagged CMYK".into()),
///         _ => {}
///     }
///     if view.format().color().alpha() != AlphaMode::None {
///         let linear_rgba = view.convert_to(&formats::RGBAF32_LINEAR, cms_policy)?;
///         Ok(linear_rgba.convert_to(&formats::RGBF32_LINEAR, matte_policy)?)
///     } else {
///         Ok(view.convert_to(&formats::RGBF32_LINEAR, cms_policy)?)
///     }
/// }
///
/// let services = ColorServices::with_cms_binding(Lcms::binding());
/// let cms_policy = ConvertPolicy::working_linear()
///     .with_color_services(&services)
///     .with_icc_substitution(false);
/// let matte_policy =
///     ConvertPolicy::working_linear().with_alpha(AlphaPolicy::CompositeOnto(Color::BLACK));
///
/// let p3_icc = ColorSpace::from_icc(
///     Arc::from(icc_profiles::DISPLAY_P3_V4),
///     AlphaMode::Straight,
///     RenderingIntent::RelativeColorimetric,
/// )?;
/// let fmt = PixelFormat::new(SampleLayout::RGBA16, p3_icc)?;
/// let src = PixelBuf::from_typed(vec![32768u16; 16 * 16 * 4], 16, 16, fmt)?;
/// let linear = to_linear_bt709(&src.as_view(), &cms_policy, &matte_policy)?;
/// let frame = FrameView::Packed(linear.as_view());
/// let out = ButteraugliMetric::new().evaluate(&frame, &frame, EvalOpts::new())?;
/// assert!(out.scores().next().unwrap().value < 1e-6);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug, Default)]
pub struct ButteraugliMetric {
    params: ButteraugliParams,
}
impl ButteraugliMetric {
    /// Key of the per-pixel diffmap, lent only when `EvalOpts::with_map`
    /// requests it.
    pub const MAP_KEY: &'static str = "butteraugli.diffmap";
    /// Default native parameters; same as [`Default::default`].
    pub fn new() -> Self {
        Self::default()
    }
    /// Use native parameters. Map generation is controlled by each EvalOpts.
    pub fn with_params(params: ButteraugliParams) -> Self {
        Self { params }
    }
    /// Native parameters used for every preparation and comparison.
    pub fn params(&self) -> &ButteraugliParams {
        &self.params
    }
}
/// Owned prepared parent. Source pixels and operation controls are not retained.
pub struct PreparedButteraugli {
    reference: ButteraugliReference,
}
/// Lightweight region evaluator borrowing its prepared parent; only candidate
/// scratch is retained. There are zero bytes of persistent cropped reference data.
pub struct ButteraugliRegion<'a> {
    parent: &'a ButteraugliReference,
    rect: (usize, usize, usize, usize),
    scratch: ButteraugliScratch,
}

#[track_caller]
fn error(kind: ErrorKind) -> whereat::At<MetricError> {
    whereat::at(MetricError::new(kind).with_metric("butteraugli"))
}
#[track_caller]
fn native_error(e: ButteraugliError, opts: EvalOpts<'_>) -> whereat::At<MetricError> {
    if let ButteraugliError::Cancelled(reason) = e {
        return whereat::at(MetricError::stopped(reason).with_metric("butteraugli"));
    }
    if let Err(e) = opts.checkpoint() {
        return helpers::context(e, "butteraugli");
    }
    let kind = match e {
        ButteraugliError::DimensionMismatch { .. } => ErrorKind::DimensionMismatch,
        ButteraugliError::ImageTooSmall { .. } | ButteraugliError::InvalidDimensions { .. } => {
            ErrorKind::TooSmall
        }
        ButteraugliError::DimensionOverflow { .. } => ErrorKind::Resource,
        ButteraugliError::InvalidParameter { .. } => ErrorKind::InvalidConfig,
        ButteraugliError::NonFiniteResult => ErrorKind::Internal,
        _ => ErrorKind::InvalidInput,
    };
    whereat::at(MetricError::from_detail(kind, e).with_metric("butteraugli"))
}
fn controls(opts: EvalOpts<'_>) -> MetricResult<()> {
    opts.checkpoint()
        .map_err(|e| helpers::context(e, "butteraugli"))?;
    if opts.skip_scores() && !opts.diagnostics() {
        return Err(error(ErrorKind::InvalidConfig));
    }
    helpers::validate_map_request(opts, [ButteraugliMetric::MAP_KEY])
        .map_err(|e| helpers::context(e, "butteraugli"))
}
/// Honors `EvalOpts::max_threads` as an advisory ceiling: native fork-join
/// runs on the calling thread unless the current pool is already within it.
fn bounded<R>(opts: EvalOpts<'_>, f: impl FnOnce() -> R) -> R {
    crate::diff::with_thread_ceiling(opts.max_threads(), f)
}
enum Input<'a> {
    Borrowed([PlaneView<'a, f32>; 3]),
    Owned([Vec<f32>; 3], usize, usize),
}
impl Input<'_> {
    fn planes(&self) -> [PlaneView<'_, f32>; 3] {
        match self {
            Self::Borrowed(p) => *p,
            Self::Owned(p, w, h) => core::array::from_fn(|c| PlaneView::new(&p[c][..], *w, *h)),
        }
    }
}
// Derived from exact D65 CIE 1931 chromaticity transforms matching zenpixels-convert.
const P3_TO_BT709: [[f64; 3]; 3] = [
    [1.224940176068737, -0.224940176166963, -0.000000000131069],
    [-0.042056954617276, 1.042056954602211, 0.000000000033106],
    [-0.019637554600249, -0.078636045506788, 1.098273600091706],
];
const BT2020_TO_BT709: [[f64; 3]; 3] = [
    [1.660491002434932, -0.587641138711490, -0.072849863304542],
    [-0.124550474652607, 1.132899897066950, -0.008349422590151],
    [-0.018150763348097, -0.100578898063518, 1.118729661407410],
];

#[inline]
fn srgb_f32_to_linear(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.04045 {
        v * (1.0 / 12.92)
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn gamut_to_bt709(rgb: [f32; 3], primaries: Primaries) -> [f32; 3] {
    let m = match primaries {
        Primaries::Bt709 => return rgb,
        Primaries::DisplayP3 => &P3_TO_BT709,
        Primaries::Bt2020 => &BT2020_TO_BT709,
        _ => unreachable!("validated primaries"),
    };
    let (r, g, b) = (f64::from(rgb[0]), f64::from(rgb[1]), f64::from(rgb[2]));
    [
        (m[0][0] * r + m[0][1] * g + m[0][2] * b) as f32,
        (m[1][0] * r + m[1][1] * g + m[1][2] * b) as f32,
        (m[2][0] * r + m[2][1] * g + m[2][2] * b) as f32,
    ]
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClassifiedKind {
    Rgb8Srgb(Primaries),
    Rgb16Srgb(Primaries),
    RgbF32Srgb(Primaries),
    RgbF32Linear(Primaries),
    PlanarF32Linear(Primaries),
}

fn classify_color(color: &ColorSpace, is_planar: bool) -> MetricResult<(Primaries, Transfer)> {
    let ColorSpace::Rgb {
        primaries,
        transfer,
        range,
        alpha,
        diffuse_white,
        ..
    } = *color
    else {
        return Err(error(ErrorKind::UnsupportedInput));
    };
    if range != SignalRange::Full
        || alpha != AlphaMode::None
        || diffuse_white.is_some()
        || !matches!(
            primaries,
            Primaries::Bt709 | Primaries::DisplayP3 | Primaries::Bt2020
        )
    {
        return Err(error(ErrorKind::UnsupportedInput));
    }
    let transfer_ok = if is_planar {
        transfer == Transfer::Linear
    } else {
        matches!(transfer, Transfer::Srgb | Transfer::Linear)
    };
    if !transfer_ok {
        return Err(error(ErrorKind::UnsupportedInput));
    }
    Ok((primaries, transfer))
}

fn classify_spec(spec: &FrameSpec, min_size: (u32, u32)) -> MetricResult<ClassifiedKind> {
    let (w, h) = spec.size();
    if w == 0 || h == 0 {
        return Err(error(ErrorKind::InvalidInput));
    }
    if w < min_size.0 || h < min_size.1 {
        return Err(error(ErrorKind::TooSmall));
    }
    if spec.orientation() != Orientation::Identity || spec.has_hdr() {
        return Err(error(ErrorKind::UnsupportedInput));
    }
    match spec.layout() {
        FrameLayoutSpec::Packed(fmt) => {
            let (prim, tf) = classify_color(fmt.color(), false)?;
            match (fmt.layout(), tf) {
                (SampleLayout::RGB8, Transfer::Srgb) => Ok(ClassifiedKind::Rgb8Srgb(prim)),
                (SampleLayout::RGB16, Transfer::Srgb) => Ok(ClassifiedKind::Rgb16Srgb(prim)),
                (SampleLayout::RGBF32, Transfer::Srgb) => Ok(ClassifiedKind::RgbF32Srgb(prim)),
                (SampleLayout::RGBF32, Transfer::Linear) => Ok(ClassifiedKind::RgbF32Linear(prim)),
                _ => Err(error(ErrorKind::UnsupportedInput)),
            }
        }
        FrameLayoutSpec::Planar(p) => {
            let roles = [PlaneRole::R, PlaneRole::G, PlaneRole::B];
            if p.planes().len() != 3
                || p.matrix_coefficients().is_some()
                || p.signal_range().is_some_and(|r| r != SignalRange::Full)
                || p.alpha_mode().is_some_and(|a| a != AlphaMode::None)
                || p.planes()
                    .iter()
                    .enumerate()
                    .any(|(i, pl)| *pl != PlaneFormat::new(roles[i], SampleType::F32))
            {
                return Err(error(ErrorKind::UnsupportedInput));
            }
            let c = p
                .color()
                .ok_or_else(|| error(ErrorKind::UnsupportedInput))?;
            let (prim, _) = classify_color(c, true)?;
            Ok(ClassifiedKind::PlanarF32Linear(prim))
        }
        _ => Err(error(ErrorKind::UnsupportedInput)),
    }
}

fn input<'a>(
    frame: &'a FrameView<'_>,
    opts: EvalOpts<'_>,
    params: &ButteraugliParams,
) -> MetricResult<Input<'a>> {
    controls(opts)?;
    let (w_u32, h_u32) = frame.size();
    if w_u32 == 0 || h_u32 == 0 {
        return Err(error(ErrorKind::InvalidInput));
    }
    if w_u32 < 8 || h_u32 < 8 {
        return Err(error(ErrorKind::TooSmall));
    }
    if opts
        .max_pixels()
        .is_some_and(|cap| u64::from(w_u32) * u64::from(h_u32) > cap)
    {
        return Err(error(ErrorKind::Resource));
    }
    let has_hdr = match frame {
        FrameView::Packed(p) => !p.hdr().is_empty(),
        FrameView::Planar(p) => !p.hdr().is_empty(),
        _ => return Err(error(ErrorKind::UnsupportedInput)),
    };
    if has_hdr {
        return Err(error(ErrorKind::UnsupportedInput));
    }
    let kind = match frame {
        FrameView::Packed(p) => {
            if p.orientation() != Orientation::Identity {
                return Err(error(ErrorKind::UnsupportedInput));
            }
            let (prim, tf) = classify_color(p.format().color(), false)?;
            match (p.format().layout(), tf) {
                (SampleLayout::RGB8, Transfer::Srgb) => ClassifiedKind::Rgb8Srgb(prim),
                (SampleLayout::RGB16, Transfer::Srgb) => ClassifiedKind::Rgb16Srgb(prim),
                (SampleLayout::RGBF32, Transfer::Srgb) => ClassifiedKind::RgbF32Srgb(prim),
                (SampleLayout::RGBF32, Transfer::Linear) => ClassifiedKind::RgbF32Linear(prim),
                _ => return Err(error(ErrorKind::UnsupportedInput)),
            }
        }
        FrameView::Planar(p) => {
            let roles = [PlaneRole::R, PlaneRole::G, PlaneRole::B];
            if p.orientation() != Orientation::Identity
                || p.planes().len() != 3
                || p.matrix_coefficients().is_some()
                || p.effective_range().is_some_and(|r| r != SignalRange::Full)
                || p.effective_alpha().is_some_and(|a| a != AlphaMode::None)
                || p.planes().iter().enumerate().any(|(i, pl)| {
                    pl.width() != w_u32
                        || pl.height() != h_u32
                        || pl.format() != PlaneFormat::new(roles[i], SampleType::F32)
                })
            {
                return Err(error(ErrorKind::UnsupportedInput));
            }
            let c = p
                .color()
                .ok_or_else(|| error(ErrorKind::UnsupportedInput))?;
            let (prim, _) = classify_color(c, true)?;
            ClassifiedKind::PlanarF32Linear(prim)
        }
        _ => return Err(error(ErrorKind::UnsupportedInput)),
    };

    // Keep exact existing path for standard BT.709 sRGB RGB8 and linear RGBF32.
    if matches!(
        kind,
        ClassifiedKind::Rgb8Srgb(Primaries::Bt709)
            | ClassifiedKind::RgbF32Linear(Primaries::Bt709)
            | ClassifiedKind::PlanarF32Linear(Primaries::Bt709)
    ) {
        let validated = helpers::validate_rgb(frame, opts, (8, 8))
            .map_err(|e| helpers::context(e, "butteraugli"))?;
        if let helpers::RgbInput::LinearPlanar(p) = validated {
            // Borrow single-slab, f32-aligned planes zero-copy. Banded or
            // unaligned planes fall through to the packing path below.
            let plane = |i: usize| -> MetricResult<Option<PlaneView<'_, f32>>> {
                let p = &p.planes()[i];
                let Some((data, stride)) = p
                    .as_strided_samples::<f32>()
                    .map_err(|e| MetricError::from_located(ErrorKind::UnsupportedInput, e))?
                else {
                    return Ok(None);
                };
                let view =
                    PlaneView::new_stride(data, p.width() as usize, p.height() as usize, stride);
                if view.rows().flatten().any(|v| !v.is_finite()) {
                    return Err(error(ErrorKind::InvalidInput));
                }
                Ok(Some(view))
            };
            if let (Some(r), Some(g), Some(b)) = (plane(0)?, plane(1)?, plane(2)?) {
                return Ok(Input::Borrowed([r, g, b]));
            }
        }
        let extracted = helpers::extract_rgb(frame, opts, (8, 8))
            .map_err(|e| helpers::context(e, "butteraugli"))?;
        let (w, h) = (extracted.w, extracted.h);
        let mut planes = [
            helpers::reserved(w * h)?,
            helpers::reserved(w * h)?,
            helpers::reserved(w * h)?,
        ];
        match extracted.data {
            helpers::RgbData::Srgb(data) => {
                let lut = crate::exact::srgb_lut(params.numerics());
                for rgb in data.chunks_exact(3) {
                    for c in 0..3 {
                        planes[c].push(lut[rgb[c] as usize]);
                    }
                }
            }
            helpers::RgbData::Linear(data) => {
                for rgb in data.chunks_exact(3) {
                    for c in 0..3 {
                        planes[c].push(rgb[c]);
                    }
                }
            }
            _ => return Err(error(ErrorKind::UnsupportedInput)),
        }
        return Ok(Input::Owned(planes, w, h));
    }

    let (w, h) = (w_u32 as usize, h_u32 as usize);
    let n = w.checked_mul(h).ok_or_else(|| error(ErrorKind::Resource))?;
    let mut planes = [
        helpers::reserved(n)?,
        helpers::reserved(n)?,
        helpers::reserved(n)?,
    ];
    match (frame, kind) {
        (FrameView::Packed(packed), ClassifiedKind::Rgb8Srgb(prim)) => {
            let lut = crate::exact::srgb_lut(params.numerics());
            for y in 0..h_u32 {
                if y.trailing_zeros() >= 6 {
                    opts.checkpoint()
                        .map_err(|e| helpers::context(e, "butteraugli"))?;
                }
                for b in packed.row(y).as_chunks::<3>().0.iter().take(w) {
                    let lin = [lut[b[0] as usize], lut[b[1] as usize], lut[b[2] as usize]];
                    let out = gamut_to_bt709(lin, prim);
                    for c in 0..3 {
                        planes[c].push(out[c]);
                    }
                }
            }
        }
        (FrameView::Packed(packed), ClassifiedKind::Rgb16Srgb(prim)) => {
            const INV: f32 = 1.0 / 65535.0;
            for y in 0..h_u32 {
                if y.trailing_zeros() >= 6 {
                    opts.checkpoint()
                        .map_err(|e| helpers::context(e, "butteraugli"))?;
                }
                for b in packed.row(y).as_chunks::<6>().0.iter().take(w) {
                    let lin = [
                        srgb_f32_to_linear(f32::from(u16::from_ne_bytes([b[0], b[1]])) * INV),
                        srgb_f32_to_linear(f32::from(u16::from_ne_bytes([b[2], b[3]])) * INV),
                        srgb_f32_to_linear(f32::from(u16::from_ne_bytes([b[4], b[5]])) * INV),
                    ];
                    let out = gamut_to_bt709(lin, prim);
                    for c in 0..3 {
                        planes[c].push(out[c]);
                    }
                }
            }
        }
        (FrameView::Packed(packed), ClassifiedKind::RgbF32Srgb(prim)) => {
            for y in 0..h_u32 {
                if y.trailing_zeros() >= 6 {
                    opts.checkpoint()
                        .map_err(|e| helpers::context(e, "butteraugli"))?;
                }
                for px in packed.row(y).as_chunks::<12>().0.iter().take(w) {
                    let red = f32::from_ne_bytes(px[0..4].try_into().unwrap());
                    let grn = f32::from_ne_bytes(px[4..8].try_into().unwrap());
                    let blu = f32::from_ne_bytes(px[8..12].try_into().unwrap());
                    if !(red.is_finite() && grn.is_finite() && blu.is_finite()) {
                        return Err(error(ErrorKind::InvalidInput));
                    }
                    let lin = [
                        srgb_f32_to_linear(red),
                        srgb_f32_to_linear(grn),
                        srgb_f32_to_linear(blu),
                    ];
                    let out = gamut_to_bt709(lin, prim);
                    for c in 0..3 {
                        planes[c].push(out[c]);
                    }
                }
            }
        }
        (FrameView::Packed(packed), ClassifiedKind::RgbF32Linear(prim)) => {
            for y in 0..h_u32 {
                if y.trailing_zeros() >= 6 {
                    opts.checkpoint()
                        .map_err(|e| helpers::context(e, "butteraugli"))?;
                }
                for px in packed.row(y).as_chunks::<12>().0.iter().take(w) {
                    let red = f32::from_ne_bytes(px[0..4].try_into().unwrap());
                    let grn = f32::from_ne_bytes(px[4..8].try_into().unwrap());
                    let blu = f32::from_ne_bytes(px[8..12].try_into().unwrap());
                    if !(red.is_finite() && grn.is_finite() && blu.is_finite()) {
                        return Err(error(ErrorKind::InvalidInput));
                    }
                    let out = gamut_to_bt709([red, grn, blu], prim);
                    if !(out[0].is_finite() && out[1].is_finite() && out[2].is_finite()) {
                        return Err(error(ErrorKind::InvalidInput));
                    }
                    for c in 0..3 {
                        planes[c].push(out[c]);
                    }
                }
            }
        }
        (FrameView::Planar(planar), ClassifiedKind::PlanarF32Linear(prim)) => {
            let ps = planar.planes();
            for y in 0..h_u32 {
                if y.trailing_zeros() >= 6 {
                    opts.checkpoint()
                        .map_err(|e| helpers::context(e, "butteraugli"))?;
                }
                let r_row = ps[0].row(y).as_chunks::<4>().0;
                let g_row = ps[1].row(y).as_chunks::<4>().0;
                let b_row = ps[2].row(y).as_chunks::<4>().0;
                for x in 0..w {
                    let red = f32::from_ne_bytes(r_row[x]);
                    let grn = f32::from_ne_bytes(g_row[x]);
                    let blu = f32::from_ne_bytes(b_row[x]);
                    if !(red.is_finite() && grn.is_finite() && blu.is_finite()) {
                        return Err(error(ErrorKind::InvalidInput));
                    }
                    let out = gamut_to_bt709([red, grn, blu], prim);
                    if !(out[0].is_finite() && out[1].is_finite() && out[2].is_finite()) {
                        return Err(error(ErrorKind::InvalidInput));
                    }
                    for c in 0..3 {
                        planes[c].push(out[c]);
                    }
                }
            }
        }
        _ => unreachable!("classified frame"),
    }
    Ok(Input::Owned(planes, w, h))
}
struct Borrowed<'a> {
    scores: Option<(f64, f64)>,
    map: Option<MapView<'a>>,
}
impl Evaluation for Borrowed<'_> {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        self.scores
            .into_iter()
            .flat_map(|(s, p)| [Score::new(&SCORES[0], s), Score::new(&SCORES[1], p)])
    }
    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        self.map.into_iter()
    }
}
fn lend(
    scores: Option<(f64, f64)>,
    map: Option<PlaneView<'_, f32>>,
    consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
) -> MetricResult<()> {
    let map = map
        .map(|m| -> MetricResult<MapView<'_>> {
            let (w, h) = (m.width() as u32, m.height() as u32);
            MapView::from_f32_strided(&MAPS[0], m.buf(), w, h, m.stride())
                .map_err(|e| helpers::context(e, "butteraugli"))
        })
        .transpose()?;
    consumer(&EvaluationRef::new(&Borrowed { scores, map }))
}
fn own(
    skip_scores: bool,
    run: impl FnOnce(&mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>) -> MetricResult<()>,
) -> MetricResult<helpers::Assessment> {
    let mut output = None;
    run(&mut |e| {
        let mut values = if skip_scores {
            Vec::new()
        } else {
            helpers::reserved(2)?
        };
        e.visit_scores(|s| values.push(s.value));
        let mut maps = if e.map(ButteraugliMetric::MAP_KEY).is_some() {
            helpers::reserved(1)?
        } else {
            Vec::new()
        };
        if let Some(m) = e.map(ButteraugliMetric::MAP_KEY) {
            let plane = m.values;
            let (w, h) = (plane.width() as usize, plane.height() as usize);
            let mut data = helpers::reserved(w * h)?;
            for y in 0..h {
                data.extend_from_slice(
                    plane
                        .row_as::<f32>(y as u32)
                        .map_err(|e| MetricError::from_located(ErrorKind::Internal, e))?,
                );
            }
            maps.push(helpers::MapData::new(
                MAPS[0].clone(),
                data,
                (w, h),
                w,
                m.grid,
            )?);
        }
        output = Some(if values.is_empty() {
            helpers::Assessment::from_maps(maps)?
        } else {
            helpers::Assessment::new(&SCORES, values, maps)?
        });
        Ok(())
    })?;
    output.ok_or_else(|| error(ErrorKind::Internal))
}

fn wall_ns_per_px(params: &ButteraugliParams) -> (u32, u32) {
    let exact = params.numerics() == crate::Numerics::LibjxlExact;
    match (params.single_resolution(), exact) {
        (false, false) => (31, 43),
        (false, true) => (60, 82),
        (true, false) => (22, 31),
        (true, true) => (47, 64),
    }
}

fn wall_ms(px: u64, ns_per_px: u32) -> u64 {
    let ms = (px as u128)
        .saturating_mul(ns_per_px as u128)
        .div_ceil(1_000_000)
        .max(1);
    ms.min(u64::MAX as u128) as u64
}

fn check_map_request(query: &ResourceQuery<'_>) -> MetricResult<bool> {
    match query.map_request() {
        MapRequest::None => Ok(false),
        MapRequest::Named("") => Err(error(ErrorKind::InvalidConfig)),
        MapRequest::NamedSet(ks) if ks.is_empty() || ks.iter().any(|k| k.is_empty()) => {
            Err(error(ErrorKind::InvalidConfig))
        }
        MapRequest::Native => Ok(true),
        MapRequest::Named(k) if k == ButteraugliMetric::MAP_KEY => Ok(true),
        MapRequest::NamedSet(ks) if ks.iter().all(|&k| k == ButteraugliMetric::MAP_KEY) => Ok(true),
        _ => Err(error(ErrorKind::NoMap)),
    }
}

fn check_dims(w: u32, h: u32, query: &ResourceQuery<'_>) -> MetricResult<u64> {
    if w == 0 || h == 0 {
        return Err(error(ErrorKind::InvalidInput));
    }
    if w < 8 || h < 8 {
        return Err(error(ErrorKind::TooSmall));
    }
    let px = u64::from(w)
        .checked_mul(u64::from(h))
        .ok_or_else(|| error(ErrorKind::Resource))?;
    if query.max_pixels().is_some_and(|cap| px > cap) {
        return Err(error(ErrorKind::Resource));
    }
    Ok(px)
}

fn context_init_footprint(max_threads: Option<core::num::NonZeroUsize>) -> MemoryFootprint {
    let (est, bnd, exact) = crate::plan::context_init_bytes(max_threads);
    let amt = if exact {
        MemoryAmount::exact(est)
    } else {
        MemoryAmount::bounded(est, bnd)
    };
    MemoryFootprint::host_only(amt)
}

fn add_unpack(
    pipeline: MemoryAmount,
    spec: &zenpsy_api::FrameSpec,
    warm_pool_cap: Option<u64>,
) -> MetricResult<MemoryAmount> {
    let (live, extract_peak) =
        crate::plan::unpack_bytes(spec).ok_or_else(|| error(ErrorKind::Resource))?;
    if live == 0 {
        return Ok(pipeline);
    }
    let extract_tmp = extract_peak.saturating_sub(live);
    let live_amt = MemoryAmount::exact(live);
    let peak_amt = MemoryAmount::exact(extract_peak);
    let base = pipeline.saturating_add(live_amt).max_envelope(peak_amt);
    let Some(pool_cap) = warm_pool_cap else {
        return Ok(base);
    };
    if pool_cap == 0 || extract_tmp == 0 {
        return Ok(base);
    }
    // On repeated warm evaluations (`warm2`), `extract_rgb` runs before the
    // pipeline draws buffers from the already-populated scratch pool, so up to
    // `min(pipeline, pool_cap) + live + extract_tmp` bytes are live at once.
    let (Some(p_est), Some(p_bnd)) = (pipeline.estimate_bytes(), pipeline.upper_bound_bytes())
    else {
        return Ok(base);
    };
    let w1_est = p_est.saturating_add(live).max(extract_peak);
    let w2_est = p_est
        .min(pool_cap)
        .saturating_add(live)
        .saturating_add(extract_tmp);
    let est = if w2_est > w1_est {
        w1_est.saturating_add((w2_est - w1_est) / 2)
    } else {
        w1_est
    };
    let w1_bnd = p_bnd.saturating_add(live).max(extract_peak);
    let w2_bnd = p_bnd
        .min(pool_cap)
        .saturating_add(live)
        .saturating_add(extract_tmp);
    let bnd = w1_bnd.max(w2_bnd).max(est);
    Ok(MemoryAmount::bounded(est, bnd))
}

fn plan_closed_form(
    op: OperationKind,
    query: &ResourceQuery<'_>,
    params: &ButteraugliParams,
    bound_size: Option<(u32, u32)>,
    region_parent: Option<(u32, u32, bool)>,
) -> MetricResult<ResourcePlan> {
    let want_map = check_map_request(query)?;
    let (est_t, bnd_t) = crate::plan::resolve_threads(query.max_threads());
    let lanes = query.concurrency().get().min(u32::MAX as usize) as u32;
    let (prep_ns, eval_ns) = wall_ns_per_px(params);

    match op {
        OperationKind::PrepareRegion { region } => {
            let (pw, ph) = bound_size.unwrap_or_else(|| query.reference().size());
            let _ = check_dims(region.width, region.height, query)?;
            if region.x.checked_add(region.width).is_none_or(|e| e > pw)
                || region.y.checked_add(region.height).is_none_or(|e| e > ph)
            {
                return Err(error(ErrorKind::DimensionMismatch));
            }
            // Regions borrow parent planes zero-copy and allocate 0 heap bytes
            // during `warm_region`.
            Ok(ResourcePlan::modeled(op))
        }
        OperationKind::PrepareReference => {
            let r = query.reference();
            classify_spec(r, (8, 8))?;
            let px = check_dims(r.width(), r.height(), query)?;
            let geom =
                crate::plan::FrameGeom::whole(u64::from(r.width()), u64::from(r.height()), params)
                    .ok_or_else(|| error(ErrorKind::Resource))?;
            let ret = geom
                .retained_bytes()
                .ok_or_else(|| error(ErrorKind::Resource))?;
            let (pp_est, pp_bnd, pp_exact) = geom
                .prepare_peak_planar(est_t, bnd_t)
                .ok_or_else(|| error(ErrorKind::Resource))?;
            let pp_amt = if pp_exact {
                MemoryAmount::exact(pp_est)
            } else {
                MemoryAmount::bounded(pp_est, pp_bnd)
            };
            let prep = add_unpack(pp_amt, r, None)?.max_envelope(MemoryAmount::exact(ret));
            Ok(ResourcePlan::modeled(op)
                .with_context_init(context_init_footprint(query.max_threads()))
                .with_prepare_peak(MemoryFootprint::host_only(prep))
                .with_retained(MemoryFootprint::host_only(MemoryAmount::exact(ret)))
                .with_max_scaling_threads(bnd_t)
                .with_wall_ms(wall_ms(px, prep_ns)))
        }
        OperationKind::WarmEvaluate | OperationKind::WarmRegionEvaluate { .. } => {
            let c = query.effective_candidate();
            classify_spec(c, (8, 8))?;
            let px = check_dims(c.width(), c.height(), query)?;
            if bound_size.is_some_and(|bs| bs != c.size()) {
                return Err(error(ErrorKind::DimensionMismatch));
            }
            let is_region = matches!(op, OperationKind::WarmRegionEvaluate { .. });
            let geom = match region_parent {
                Some((ow, oh, parent_has_half)) => crate::plan::FrameGeom::region(
                    u64::from(c.width()),
                    u64::from(c.height()),
                    parent_has_half,
                    u64::from(ow),
                    u64::from(oh),
                    params,
                ),
                None => crate::plan::FrameGeom::whole(
                    u64::from(c.width()),
                    u64::from(c.height()),
                    params,
                ),
            }
            .ok_or_else(|| error(ErrorKind::Resource))?;
            let (s_est, s_bnd) = geom
                .warm_eval_scratch_planar(est_t, bnd_t, want_map, is_region)
                .ok_or_else(|| error(ErrorKind::Resource))?;
            let scratch = add_unpack(
                MemoryAmount::bounded(s_est, s_bnd),
                c,
                Some(geom.pool_cap()),
            )?;
            let out = crate::plan::owned_output_bytes(px, want_map, query.delivery())
                .ok_or_else(|| error(ErrorKind::Resource))?;
            Ok(ResourcePlan::modeled(op)
                .with_eval_scratch(MemoryFootprint::host_only(scratch))
                .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out)))
                .with_concurrency(lanes)
                .with_max_scaling_threads(bnd_t)
                .with_wall_ms(wall_ms(px, eval_ns)))
        }
        OperationKind::Evaluate => {
            let (r, c) = (query.reference(), query.effective_candidate());
            classify_spec(r, (8, 8))?;
            classify_spec(c, (8, 8))?;
            let px = check_dims(r.width(), r.height(), query)?;
            if r.size() != c.size() {
                return Err(error(ErrorKind::DimensionMismatch));
            }
            let geom =
                crate::plan::FrameGeom::whole(u64::from(r.width()), u64::from(r.height()), params)
                    .ok_or_else(|| error(ErrorKind::Resource))?;
            let ret = geom
                .retained_bytes()
                .ok_or_else(|| error(ErrorKind::Resource))?;
            let (pp_est, pp_bnd, pp_exact) = geom
                .prepare_peak_planar(est_t, bnd_t)
                .ok_or_else(|| error(ErrorKind::Resource))?;
            let pp_amt = if pp_exact {
                MemoryAmount::exact(pp_est)
            } else {
                MemoryAmount::bounded(pp_est, pp_bnd)
            };
            let prep = add_unpack(pp_amt, r, None)?.max_envelope(MemoryAmount::exact(ret));
            let (s_est, s_bnd) = geom
                .warm_eval_scratch_planar(est_t, bnd_t, want_map, false)
                .ok_or_else(|| error(ErrorKind::Resource))?;
            let warm_s = add_unpack(MemoryAmount::bounded(s_est, s_bnd), c, None)?;
            let cold_s = prep.max_envelope(MemoryAmount::exact(ret).saturating_add(warm_s));
            let out = crate::plan::owned_output_bytes(px, want_map, query.delivery())
                .ok_or_else(|| error(ErrorKind::Resource))?;
            Ok(ResourcePlan::modeled(op)
                .with_context_init(context_init_footprint(query.max_threads()))
                .with_eval_scratch(MemoryFootprint::host_only(cold_s))
                .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out)))
                .with_concurrency(lanes)
                .with_max_scaling_threads(bnd_t)
                .with_wall_ms(wall_ms(px, prep_ns.saturating_add(eval_ns))))
        }
        _ => Err(error(ErrorKind::UnsupportedRequest)),
    }
}

impl Metric for ButteraugliMetric {
    type Output = helpers::Assessment;
    fn id(&self) -> MetricId {
        MetricId::new("butteraugli", zenpsy_api::implementation!(1))
            .with_config("numerics", format!("{:?}", self.params.numerics()))
            .with_config(
                "intensity_target",
                format!("{}", self.params.intensity_target()),
            )
            .with_config("hf_asymmetry", format!("{}", self.params.hf_asymmetry()))
            .with_config("xmul", format!("{}", self.params.xmul()))
            .with_config("single_resolution", self.params.single_resolution())
            .with_config(
                "iir_blur",
                cfg!(feature = "iir-blur")
                    && self.params.numerics() != crate::Numerics::LibjxlExact,
            )
    }
    fn score_specs(&self) -> &[ScoreSpec] {
        &SCORES
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        &MAPS
    }
    fn primary_map_key(&self) -> Option<&str> {
        Some(Self::MAP_KEY)
    }
    fn min_size(&self) -> Option<(u32, u32)> {
        Some((8, 8))
    }
    fn preferred_input_format(&self) -> InputFormatPreference {
        InputFormatPreference::LinearRgbF32Planar
    }
    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        plan_closed_form(OperationKind::Evaluate, query, &self.params, None, None)
    }
    fn evaluate(
        &mut self,
        r: &FrameView<'_>,
        c: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let mut stages = crate::progress::Sequential::new(
            o.pulse(),
            &[
                how_far::PhaseSpec::new("prepare", 1, how_far::Total::Unknown),
                how_far::PhaseSpec::new("score", 1, how_far::Total::Unknown),
            ],
        );
        let result = (|| {
            let mut prepared = stages.run_classified(zenpsy_api::is_stopped, |leaf| {
                self.warm_reference(r, o.with_pulse(leaf))
            })?;
            stages.run_classified(zenpsy_api::is_stopped, |leaf| {
                prepared.evaluate(c, o.with_pulse(leaf))
            })
        })();
        how_far::Complete::complete_classified(stages, result, zenpsy_api::is_stopped)
    }
}
impl PrepareReference for ButteraugliMetric {
    type Prepared = PreparedButteraugli;
    fn reference_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        if w < 8 || h < 8 {
            return None;
        }
        // Validate native geometry and report the exact persistent heap bytes
        // matching `plan_prepare().retained()`.
        let geom = crate::plan::FrameGeom::whole(u64::from(w), u64::from(h), &self.params)?;
        let retained = geom.retained_bytes()?;
        Some(ReferenceMemory::new(retained, None))
    }
    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        plan_closed_form(
            OperationKind::PrepareReference,
            query,
            &self.params,
            None,
            None,
        )
    }
    fn warm_reference(&self, r: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Prepared> {
        let input = input(r, o, &self.params)?;
        let mut reference = bounded(o, || {
            ButteraugliReference::new_linear_planes_with_pulse_inner(
                input.planes(),
                self.params.clone(),
                o.pulse(),
            )
        })
        .map_err(|e| native_error(e, o))?;
        reference.shrink_to_fit();
        Ok(PreparedButteraugli { reference })
    }
}
impl PreparedButteraugli {
    fn eval_with(
        &self,
        c: &FrameView<'_>,
        o: EvalOpts<'_>,
        f: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        controls(o)?;
        if c.size()
            != (
                self.reference.width() as u32,
                self.reference.height() as u32,
            )
        {
            return Err(error(ErrorKind::DimensionMismatch));
        }
        let input = input(c, o, self.reference.params())?;
        let reference = &self.reference;
        let want_map = o.map_request().wants_key(ButteraugliMetric::MAP_KEY);
        let skip_scores = o.skip_scores() && want_map;
        bounded(o, || {
            reference.compare_linear_planes_with_mode(
                input.planes(),
                want_map,
                skip_scores,
                o.pulse(),
                |scores, m| lend(scores, m, f),
            )
        })
        .map_err(|e| native_error(e, o))?
    }
}

impl WarmReference for PreparedButteraugli {
    type Output = helpers::Assessment;
    fn score_specs(&self) -> &[ScoreSpec] {
        &SCORES
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        &MAPS
    }
    fn is_deterministic(&self) -> bool {
        true
    }
    fn release_scratch(&mut self) {
        self.reference.shrink_to_fit();
    }
    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (w, h) = (
            self.reference.width() as u32,
            self.reference.height() as u32,
        );
        plan_closed_form(
            OperationKind::WarmEvaluate,
            query,
            self.reference.params(),
            Some((w, h)),
            None,
        )
    }
    fn evaluate(&mut self, c: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        own(o.skip_scores() && o.diagnostics(), |f| {
            self.eval_with(c, o, f)
        })
    }
    fn evaluate_shared(&self, c: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        own(o.skip_scores() && o.diagnostics(), |f| {
            self.eval_with(c, o, f)
        })
    }
    fn with_evaluation(
        &mut self,
        c: &FrameView<'_>,
        o: EvalOpts<'_>,
        f: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        self.eval_with(c, o, f)
    }
}
// Note: `PrepareRegion::region_alignment_pixels()` stays `None` because
// `ButteraugliReference::validate_region` aligns only the region origin `(x, y)`
// to 2 pixels when a half-scale cache is present while permitting odd interior
// region dimensions (e.g. `17×19`); `zenpsy-api`'s checked alignment gate would
// also require aligned `(x + width, y + height)` endpoints.
impl PrepareRegion for PreparedButteraugli {
    type Region<'a> = ButteraugliRegion<'a>;
    fn region_memory(&self, _w: u32, _h: u32) -> Option<ReferenceMemory> {
        Some(ReferenceMemory::new(0, None))
    }
    fn plan_region(&self, r: PixelRect, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (pw, ph) = (
            self.reference.width() as u32,
            self.reference.height() as u32,
        );
        let plan = plan_closed_form(
            OperationKind::PrepareRegion { region: r },
            query,
            self.reference.params(),
            Some((pw, ph)),
            None,
        )?;
        let rect = (
            r.x as usize,
            r.y as usize,
            r.width as usize,
            r.height as usize,
        );
        self.reference.validate_region(rect).map_err(|e| {
            whereat::at(
                MetricError::from_detail(ErrorKind::InvalidInput, e).with_metric("butteraugli"),
            )
        })?;
        Ok(plan)
    }
    fn warm_region<'a>(&'a self, r: PixelRect, o: EvalOpts<'_>) -> MetricResult<Self::Region<'a>> {
        controls(o)?;
        if o.max_pixels()
            .is_some_and(|n| u64::from(r.width) * u64::from(r.height) > n)
        {
            return Err(error(ErrorKind::Resource));
        }
        if r.width < 8 || r.height < 8 {
            return Err(error(ErrorKind::TooSmall));
        }
        let rect = (
            r.x as usize,
            r.y as usize,
            r.width as usize,
            r.height as usize,
        );
        self.reference.validate_region(rect).map_err(|e| {
            whereat::at(
                MetricError::from_detail(ErrorKind::InvalidInput, e).with_metric("butteraugli"),
            )
        })?;
        Ok(ButteraugliRegion {
            parent: &self.reference,
            rect,
            scratch: ButteraugliScratch::default(),
        })
    }
}
fn eval_region_with(
    parent: &ButteraugliReference,
    rect: (usize, usize, usize, usize),
    scratch: &mut ButteraugliScratch,
    c: &FrameView<'_>,
    o: EvalOpts<'_>,
    f: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
) -> MetricResult<()> {
    controls(o)?;
    if c.size() != (rect.2 as u32, rect.3 as u32) {
        return Err(error(ErrorKind::DimensionMismatch));
    }
    let input = input(c, o, parent.params())?;
    let want_map = o.map_request().wants_key(ButteraugliMetric::MAP_KEY);
    let skip_scores = o.skip_scores() && want_map;
    bounded(o, || {
        parent.compare_region_with_mode(
            rect,
            input.planes(),
            scratch,
            want_map,
            skip_scores,
            o.pulse(),
            |scores, m| lend(scores, m, f),
        )
    })
    .map_err(|e| native_error(e, o))?
}

impl WarmReference for ButteraugliRegion<'_> {
    type Output = helpers::Assessment;
    fn score_specs(&self) -> &[ScoreSpec] {
        &SCORES
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        &MAPS
    }
    fn is_deterministic(&self) -> bool {
        true
    }
    fn release_scratch(&mut self) {
        self.scratch.clear();
    }
    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (rx, ry, w, h) = self.rect;
        let region = PixelRect::new(rx as u32, ry as u32, w as u32, h as u32);
        let parent_ctx = (
            self.parent.width() as u32,
            self.parent.height() as u32,
            self.parent.has_half(),
        );
        plan_closed_form(
            OperationKind::WarmRegionEvaluate { region },
            query,
            self.parent.params(),
            Some((w as u32, h as u32)),
            Some(parent_ctx),
        )
    }
    fn evaluate(&mut self, c: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        own(o.skip_scores() && o.diagnostics(), |f| {
            self.with_evaluation(c, o, f)
        })
    }
    fn evaluate_shared(&self, c: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        let mut scratch = ButteraugliScratch::default();
        own(o.skip_scores() && o.diagnostics(), |f| {
            eval_region_with(self.parent, self.rect, &mut scratch, c, o, f)
        })
    }
    fn with_evaluation(
        &mut self,
        c: &FrameView<'_>,
        o: EvalOpts<'_>,
        f: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        eval_region_with(self.parent, self.rect, &mut self.scratch, c, o, f)
    }
}

#[cfg(test)]
mod region_budget_tests {
    use super::*;
    use crate::Numerics;
    use zenpsy_api::zenpixels::{PixelView, formats};

    #[test]
    fn adapter_region_budgets_survive_parent_reuse_and_consumer_panics() {
        let source: Vec<u8> = (0..64 * 64 * 3)
            .map(|i| ((i * 13 + 31) % 251) as u8)
            .collect();
        let candidate: Vec<u8> = (0..17 * 19 * 3)
            .map(|i| ((i * 17 + 29) % 251) as u8)
            .collect();
        let reference = FrameView::Packed(
            PixelView::new(&source, 64, 64, 64 * 3, &formats::RGB8_SRGB).unwrap(),
        );
        let candidate = FrameView::Packed(
            PixelView::new(&candidate, 17, 19, 17 * 3, &formats::RGB8_SRGB).unwrap(),
        );
        for numerics in [Numerics::Fast, Numerics::LibjxlExact] {
            let mut reused = ButteraugliScratch::default();
            let mut expected = None;
            for budget in [1024 * 1024, 0, 1024 * 1024, 1, 1024 * 1024, 1024] {
                let factory = ButteraugliMetric::with_params(
                    ButteraugliParams::default()
                        .with_numerics(numerics)
                        .with_scratch_cache_bytes(budget),
                );
                let parent = factory.warm_reference(&reference, EvalOpts::new()).unwrap();
                let mut region = parent
                    .warm_region(PixelRect::new(2, 4, 17, 19), EvalOpts::new())
                    .unwrap();
                if budget <= 1 {
                    assert!(reused.retained_bytes() > 0);
                }
                core::mem::swap(&mut region.scratch, &mut reused);
                for opts in [EvalOpts::new(), EvalOpts::new().with_native_map()] {
                    let actual: Vec<_> = region
                        .evaluate(&candidate, opts)
                        .unwrap()
                        .scores()
                        .map(|s| s.value.to_bits())
                        .collect();
                    if let Some(expected) = &expected {
                        assert_eq!(&actual, expected);
                    } else {
                        expected = Some(actual);
                    }
                    assert!(region.scratch.retained_bytes() <= budget);
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        region.with_evaluation(&candidate, opts, &mut |e| {
                            assert_eq!(e.primary_map().is_some(), opts.diagnostics());
                            panic!("adapter region consumer");
                        })
                    }));
                    assert!(result.is_err());
                    assert!(region.scratch.retained_bytes() <= budget);
                    let actual: Vec<_> = region
                        .evaluate(&candidate, opts)
                        .unwrap()
                        .scores()
                        .map(|s| s.value.to_bits())
                        .collect();
                    assert_eq!(&actual, expected.as_ref().unwrap());
                    assert!(region.scratch.retained_bytes() <= budget);
                    if budget < size_of::<f32>() {
                        assert_eq!(region.scratch.retained_bytes(), 0);
                    }
                }
                core::mem::swap(&mut region.scratch, &mut reused);
            }
        }
    }

    /// Every max_threads ceiling must give the same score and map bits as
    /// unrestricted rayon scheduling, across cold, warm and region paths.
    #[cfg(feature = "rayon")]
    #[test]
    fn max_threads_serial_and_parallel_are_bit_identical() {
        use core::num::NonZeroUsize;
        let pixels = |w: usize, h: usize, d: usize| -> Vec<u8> {
            (0..w * h * 3)
                .map(|i| ((i * 13 + 31 + d * (i % 7)) % 251) as u8)
                .collect()
        };
        let (r, c, rc) = (pixels(67, 53, 0), pixels(67, 53, 3), pixels(33, 29, 5));
        fn view(d: &[u8], w: u32, h: u32) -> FrameView<'_> {
            FrameView::Packed(PixelView::new(d, w, h, w as usize * 3, &formats::RGB8_SRGB).unwrap())
        }
        let (rf, cf, rcf) = (view(&r, 67, 53), view(&c, 67, 53), view(&rc, 33, 29));
        fn bits(m: &ButteraugliMetric, o: EvalOpts<'_>, f: [&FrameView<'_>; 3]) -> Vec<u64> {
            let mut out = Vec::new();
            let mut cold = m.clone();
            let owned = cold.evaluate(f[0], f[1], o).unwrap();
            out.extend(owned.scores().map(|s| s.value.to_bits()));
            let mut push = |e: &EvaluationRef<'_>| {
                e.visit_scores(|s| out.push(s.value.to_bits()));
                let map = e.map(ButteraugliMetric::MAP_KEY).unwrap();
                for y in 0..map.values.height() {
                    let row = map.values.row_as::<f32>(y).unwrap();
                    out.extend(row.iter().map(|v| u64::from(v.to_bits())));
                }
                Ok(())
            };
            let mut warm = m.warm_reference(f[0], o).unwrap();
            warm.with_evaluation(f[1], o, &mut push).unwrap();
            let mut region = warm.warm_region(PixelRect::new(6, 12, 33, 29), o).unwrap();
            region.with_evaluation(f[2], o, &mut push).unwrap();
            out
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        for numerics in [Numerics::Fast, Numerics::LibjxlExact] {
            let m = ButteraugliMetric::with_params(
                ButteraugliParams::default().with_numerics(numerics),
            );
            let base = EvalOpts::new().with_map(ButteraugliMetric::MAP_KEY);
            let frames = [&rf, &cf, &rcf];
            let expected = pool.install(|| bits(&m, base, frames));
            assert!(expected.len() > 67 * 53 + 33 * 29);
            for n in [1, 2, 3, 4, 64] {
                let o = base.with_max_threads(NonZeroUsize::new(n).unwrap());
                assert_eq!(
                    pool.install(|| bits(&m, o, frames)),
                    expected,
                    "{numerics:?} n={n}"
                );
                assert_eq!(bits(&m, o, frames), expected, "{numerics:?} global n={n}");
            }
            assert_eq!(bits(&m, base, frames), expected, "{numerics:?} global");
        }
    }
}
