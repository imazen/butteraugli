//! Optional zenpsy-api ingress. BT.709 sRGB RGB8 and linear RGBF32 packed or
//! planar frames are accepted; helpers refuse pending orientation and metadata.
//! Diagnostic maps are borrowed from native scratch, and owned only on request.
use crate::image::PlaneView;
use crate::{ButteraugliError, ButteraugliParams, ButteraugliReference, ButteraugliScratch};
use zenpsy_api::zenpixels::{ColorSpace, Orientation, PixelRect, SampleLayout};
use zenpsy_api::{
    BoundScope, Direction, ErrorKind, EvalOpts, Evaluation, EvaluationRef, FrameLayoutSpec,
    FrameSpec, FrameView, MapRequest, MapView, MemoryAmount, MemoryFootprint, Metric, MetricError,
    MetricId, MetricResult, OperationKind, OutputDelivery, PrepareReference, PrepareRegion,
    ReferenceMemory, ResourcePlan, ResourceQuery, Score, ScoreSpec, StorageKind,
    ThreadingInformation, WarmReference, helpers, whereat,
};

static MAX: ScoreSpec = ScoreSpec::new("butteraugli_max", Direction::Lower).with_perfect(0.0);
static P3: ScoreSpec = ScoreSpec::new("butteraugli_pnorm3", Direction::Lower).with_perfect(0.0);
static MAP: ScoreSpec =
    ScoreSpec::new(ButteraugliMetric::MAP_KEY, Direction::Lower).with_perfect(0.0);

/// Configured optional adapter; all preparation results own their reference cache.
///
/// Accepts BT.709 sRGB `RGB8` and linear BT.709 `RGBF32` frames (packed or
/// planar, ≥ 8×8) and refuses ICC-tagged, wide-gamut, alpha, or HDR frames
/// instead of silently misinterpreting them.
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
fn input<'a>(
    frame: &'a FrameView<'_>,
    opts: EvalOpts<'_>,
    params: &ButteraugliParams,
) -> MetricResult<Input<'a>> {
    controls(opts)?;
    let has_hdr = match frame {
        FrameView::Packed(p) => !p.hdr().is_empty(),
        FrameView::Planar(p) => !p.hdr().is_empty(),
        _ => return Err(error(ErrorKind::UnsupportedInput)),
    };
    if has_hdr {
        return Err(error(ErrorKind::UnsupportedInput));
    }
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
            let view = PlaneView::new_stride(data, p.width() as usize, p.height() as usize, stride);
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
    Ok(Input::Owned(planes, w, h))
}
struct Borrowed<'a> {
    score: f64,
    p3: f64,
    map: Option<MapView<'a>>,
}
impl Evaluation for Borrowed<'_> {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        [Score::new(&MAX, self.score), Score::new(&P3, self.p3)].into_iter()
    }
    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        self.map.into_iter()
    }
}
fn lend(
    s: f64,
    p: f64,
    map: Option<PlaneView<'_, f32>>,
    consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
) -> MetricResult<()> {
    let map = map
        .map(|m| -> MetricResult<MapView<'_>> {
            let (w, h) = (m.width() as u32, m.height() as u32);
            MapView::from_f32_strided(&MAP, m.buf(), w, h, m.stride())
                .map_err(|e| helpers::context(e, "butteraugli"))
        })
        .transpose()?;
    consumer(&EvaluationRef::new(&Borrowed {
        score: s,
        p3: p,
        map,
    }))
}
fn own(
    run: impl FnOnce(&mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>) -> MetricResult<()>,
) -> MetricResult<helpers::Assessment> {
    let mut output = None;
    run(&mut |e| {
        let mut values = Vec::new();
        e.visit_scores(|s| values.push(s.value));
        let mut maps = Vec::new();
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
            maps.push(helpers::MapData::new(MAP.clone(), data, (w, h), w, m.grid)?);
        }
        output = Some(helpers::Assessment::new(
            &[MAX.clone(), P3.clone()],
            values,
            maps,
        )?);
        Ok(())
    })?;
    output.ok_or_else(|| error(ErrorKind::Internal))
}
const BOUND_SLACK_BYTES: u64 = 64 * 1024;

fn validate_plan_spec(spec: &FrameSpec) -> MetricResult<(usize, usize, u64)> {
    let (w, h) = spec.size();
    if w == 0 || h == 0 {
        return Err(error(ErrorKind::InvalidInput));
    }
    if spec.orientation() != Orientation::Identity || spec.hdr().is_some() {
        return Err(error(ErrorKind::UnsupportedInput));
    }
    if w < 8 || h < 8 {
        return Err(error(ErrorKind::TooSmall));
    }
    let pixels = spec.pixels().ok_or_else(|| error(ErrorKind::Resource))?;
    let supported = match spec.layout() {
        FrameLayoutSpec::Packed(fmt) => {
            (fmt.layout() == SampleLayout::RGB8 && *fmt.color() == ColorSpace::SRGB)
                || (fmt.layout() == SampleLayout::RGBF32 && *fmt.color() == ColorSpace::LINEAR_SRGB)
        }
        FrameLayoutSpec::Planar(_) => spec.is_linear_srgb_f32_planar(),
        _ => false,
    };
    if !supported {
        return Err(error(ErrorKind::UnsupportedInput));
    }
    let wu = usize::try_from(w).map_err(|_| error(ErrorKind::Resource))?;
    let hu = usize::try_from(h).map_err(|_| error(ErrorKind::Resource))?;
    Ok((wu, hu, pixels))
}

fn validate_plan_maps(query: &ResourceQuery<'_>) -> MetricResult<bool> {
    match query.map_request() {
        MapRequest::None => Ok(false),
        MapRequest::Native | MapRequest::Named(ButteraugliMetric::MAP_KEY) => Ok(true),
        MapRequest::Named("") => Err(error(ErrorKind::InvalidConfig)),
        MapRequest::Named(_) => Err(error(ErrorKind::NoMap)),
        _ => Err(error(ErrorKind::UnsupportedRequest)),
    }
}

fn unpack_bytes(spec: &FrameSpec, pixels: u64) -> u64 {
    if spec.is_linear_srgb_f32_planar() && spec.storage() != StorageKind::Banded {
        return 0;
    }
    // extract_rgb allocates packed RGB + planar [Vec<f32>; 3].
    let extracted = match spec.layout() {
        FrameLayoutSpec::Packed(fmt) if fmt.layout() == SampleLayout::RGB8 => {
            pixels.saturating_mul(3)
        }
        _ => pixels.saturating_mul(12),
    };
    extracted.saturating_add(pixels.saturating_mul(12))
}

fn threading_for_query(query: &ResourceQuery<'_>) -> ThreadingInformation {
    if cfg!(feature = "rayon") {
        let knee = query
            .max_threads()
            .map_or(6usize, |cap| cap.get().min(6))
            .max(1) as u32;
        if knee <= 1 {
            ThreadingInformation::SERIAL
        } else {
            ThreadingInformation::parallel(knee)
        }
    } else {
        ThreadingInformation::SERIAL
    }
}

fn compute_plan_parts(
    w: usize,
    h: usize,
    params: &ButteraugliParams,
    want_map: bool,
) -> MetricResult<(u64, u64, u64)> {
    // Validate native padded geometry via estimated_planar_peak_bytes.
    let planar_peak = ButteraugliReference::estimated_planar_peak_bytes(w, h, params)
        .ok_or_else(|| error(ErrorKind::Resource))? as u64;
    let payload = ButteraugliReference::estimated_reference_bytes(w, h, params) as u64;
    let scales = 1 + usize::from(
        !params.single_resolution()
            && w >= crate::diff::MIN_SIZE_FOR_SUBSAMPLE
            && h >= crate::diff::MIN_SIZE_FOR_SUBSAMPLE,
    );
    let overhead = (scales * 12 * (size_of::<Vec<f32>>() + 2 * size_of::<usize>())
        + crate::image::MAX_CONFIGURED_POOL_BUFFERS * size_of::<Vec<f32>>()
        + size_of::<PreparedButteraugli>()) as u64;
    let retained = payload
        .checked_add(overhead)
        .ok_or_else(|| error(ErrorKind::Resource))?;
    let map_plane = if want_map {
        crate::image::padded_plane_bytes(w, h).ok_or_else(|| error(ErrorKind::Resource))? as u64
    } else {
        0
    };
    let eval_scratch = planar_peak
        .saturating_sub(payload)
        .saturating_add(map_plane);
    Ok((retained, planar_peak.max(retained), eval_scratch))
}

fn bounded_with_slack(estimate: u64, bound_base: u64) -> MemoryAmount {
    let bound = bound_base
        .max(estimate)
        .saturating_add(bound_base / 16)
        .saturating_add(BOUND_SLACK_BYTES);
    MemoryAmount::bounded(estimate, bound)
}

fn owned_output_bytes(pixels: u64, want_map: bool, delivery: OutputDelivery) -> u64 {
    if want_map && delivery == OutputDelivery::Owned {
        pixels.saturating_mul(4)
    } else {
        0
    }
}

fn query_concurrency(query: &ResourceQuery<'_>) -> u32 {
    query.concurrency().get().min(u32::MAX as usize) as u32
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
    fn primary_map_key(&self) -> Option<&str> {
        Some(Self::MAP_KEY)
    }
    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (w, h, pixels) = validate_plan_spec(query.reference())?;
        let cand = query.effective_candidate();
        let (cw, ch, _) = validate_plan_spec(cand)?;
        if (cw, ch) != (w, h) {
            return Err(error(ErrorKind::DimensionMismatch));
        }
        if query.max_pixels().is_some_and(|cap| pixels > cap) {
            return Err(error(ErrorKind::Resource));
        }
        let want_map = validate_plan_maps(query)?;
        let (retained, planar_peak, eval_scratch_base) =
            compute_plan_parts(w, h, &self.params, want_map)?;
        let ref_unpack = unpack_bytes(query.reference(), pixels);
        let cand_unpack = unpack_bytes(cand, pixels);
        let out_bytes = owned_output_bytes(pixels, want_map, query.delivery());
        // Conservative upper bound uses audited planar_peak + unpack + optional map plane.
        let peak_bound = planar_peak
            .saturating_add(ref_unpack.max(cand_unpack))
            .saturating_add(if want_map {
                pixels.saturating_mul(4)
            } else {
                0
            });
        // Typical estimate reflects pooled sequential buffer reuse (~50% of audited worst-case).
        let typical_scratch = retained
            .saturating_add(eval_scratch_base / 2)
            .saturating_add(ref_unpack.max(cand_unpack));
        let wall = pixels.div_ceil(18_000).max(1);
        Ok(ResourcePlan::cpu(OperationKind::Evaluate)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_eval_scratch(MemoryFootprint::host_only(bounded_with_slack(
                typical_scratch,
                peak_bound,
            )))
            .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out_bytes)))
            .with_wall_ms(wall)
            .with_cpu_ms(wall)
            .with_threading(threading_for_query(query))
            .with_concurrency(query_concurrency(query)))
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
        let (w, h) = (w as usize, h as usize);
        if w < 8 || h < 8 {
            return None;
        }
        // Check the native padded geometry before using its payload estimate.
        ButteraugliReference::estimated_planar_peak_bytes(w, h, &self.params)?;
        let payload = ButteraugliReference::estimated_reference_bytes(w, h, &self.params);
        let scales = 1 + usize::from(
            !self.params.single_resolution()
                && w >= crate::diff::MIN_SIZE_FOR_SUBSAMPLE
                && h >= crate::diff::MIN_SIZE_FOR_SUBSAMPLE,
        );
        // Arc<Vec<f32>> stores the Vec header and two reference counters in
        // addition to payload. Include the configured pool descriptor reserve
        // and wrapper; allocator bookkeeping remains allocator-dependent.
        let overhead = scales * 12 * (size_of::<Vec<f32>>() + 2 * size_of::<usize>())
            + crate::image::MAX_CONFIGURED_POOL_BUFFERS * size_of::<Vec<f32>>()
            + size_of::<PreparedButteraugli>();
        Some(ReferenceMemory::new(
            payload.checked_add(overhead)? as u64,
            None,
        ))
    }
    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (w, h, pixels) = validate_plan_spec(query.reference())?;
        if query.max_pixels().is_some_and(|cap| pixels > cap) {
            return Err(error(ErrorKind::Resource));
        }
        let _ = validate_plan_maps(query)?;
        let (retained, planar_peak, _) = compute_plan_parts(w, h, &self.params, false)?;
        let ref_unpack = unpack_bytes(query.reference(), pixels);
        let prep_bound = planar_peak.saturating_add(ref_unpack);
        let prep_est = retained
            .saturating_add(planar_peak.saturating_sub(retained) / 16)
            .saturating_add(ref_unpack);
        let wall = pixels.div_ceil(40_000).max(1);
        Ok(ResourcePlan::cpu(OperationKind::PrepareReference)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_prepare_peak(MemoryFootprint::host_only(bounded_with_slack(
                prep_est, prep_bound,
            )))
            .with_retained(MemoryFootprint::host_only(bounded_with_slack(
                retained, retained,
            )))
            .with_wall_ms(wall)
            .with_cpu_ms(wall)
            .with_threading(threading_for_query(query)))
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
impl WarmReference for PreparedButteraugli {
    type Output = helpers::Assessment;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn release_scratch(&mut self) {
        self.reference.shrink_to_fit();
    }
    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let cand = query.effective_candidate();
        let (cw, ch, pixels) = validate_plan_spec(cand)?;
        let (w, h) = (self.reference.width(), self.reference.height());
        if (cw, ch) != (w, h) {
            return Err(error(ErrorKind::DimensionMismatch));
        }
        if query.max_pixels().is_some_and(|cap| pixels > cap) {
            return Err(error(ErrorKind::Resource));
        }
        let want_map = validate_plan_maps(query)?;
        let (_, _, eval_scratch_base) =
            compute_plan_parts(w, h, self.reference.params(), want_map)?;
        let cand_unpack = unpack_bytes(cand, pixels);
        let scratch_bound = eval_scratch_base.saturating_add(cand_unpack);
        let scratch_est = (eval_scratch_base / 2).saturating_add(cand_unpack);
        let out_bytes = owned_output_bytes(pixels, want_map, query.delivery());
        let wall = pixels.div_ceil(30_000).max(1);
        Ok(ResourcePlan::cpu(OperationKind::WarmEvaluate)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_eval_scratch(MemoryFootprint::host_only(bounded_with_slack(
                scratch_est,
                scratch_bound,
            )))
            .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out_bytes)))
            .with_wall_ms(wall)
            .with_cpu_ms(wall)
            .with_threading(threading_for_query(query))
            .with_concurrency(query_concurrency(query)))
    }
    fn evaluate(&mut self, c: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        own(|f| self.with_evaluation(c, o, f))
    }
    fn with_evaluation(
        &mut self,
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
        bounded(o, || {
            reference.compare_linear_planes_with_mode(
                input.planes(),
                o.diagnostics(),
                o.pulse(),
                |s, p, m| lend(s, p, m, f),
            )
        })
        .map_err(|e| native_error(e, o))?
    }
}
impl PrepareRegion for PreparedButteraugli {
    type Region<'a> = ButteraugliRegion<'a>;
    fn region_memory(&self, _w: u32, _h: u32) -> Option<ReferenceMemory> {
        Some(ReferenceMemory::new(0, None))
    }
    fn plan_region(&self, r: PixelRect, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let _ = validate_plan_maps(query)?;
        if query
            .max_pixels()
            .is_some_and(|n| u64::from(r.width) * u64::from(r.height) > n)
        {
            return Err(error(ErrorKind::Resource));
        }
        if r.width < 8 || r.height < 8 {
            return Err(error(ErrorKind::TooSmall));
        }
        let (pw, ph) = (
            self.reference.width() as u32,
            self.reference.height() as u32,
        );
        if r.x.checked_add(r.width).is_none_or(|end| end > pw)
            || r.y.checked_add(r.height).is_none_or(|end| end > ph)
        {
            return Err(error(ErrorKind::DimensionMismatch));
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
        // Borrows parent precomputed planes zero-copy: zero prepare peak and zero retained state.
        Ok(
            ResourcePlan::cpu(OperationKind::PrepareRegion { region: r })
                .with_bound_scope(BoundScope::MetricOwned)
                .with_prepare_peak(MemoryFootprint::zero())
                .with_retained(MemoryFootprint::zero())
                .with_threading(ThreadingInformation::SERIAL),
        )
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
impl WarmReference for ButteraugliRegion<'_> {
    type Output = helpers::Assessment;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn release_scratch(&mut self) {
        self.scratch.clear();
    }
    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let cand = query.effective_candidate();
        let (cw, ch, pixels) = validate_plan_spec(cand)?;
        let (rx, ry, w, h) = self.rect;
        if (cw, ch) != (w, h) {
            return Err(error(ErrorKind::DimensionMismatch));
        }
        if query.max_pixels().is_some_and(|cap| pixels > cap) {
            return Err(error(ErrorKind::Resource));
        }
        let want_map = validate_plan_maps(query)?;
        let (_, _, eval_scratch_base) = compute_plan_parts(w, h, self.parent.params(), want_map)?;
        let cand_unpack = unpack_bytes(cand, pixels);
        let scratch_bound = eval_scratch_base.saturating_add(cand_unpack);
        let scratch_est = (eval_scratch_base / 2).saturating_add(cand_unpack);
        let out_bytes = owned_output_bytes(pixels, want_map, query.delivery());
        let region = PixelRect::new(rx as u32, ry as u32, w as u32, h as u32);
        let wall = pixels.div_ceil(30_000).max(1);
        Ok(
            ResourcePlan::cpu(OperationKind::WarmRegionEvaluate { region })
                .with_bound_scope(BoundScope::MetricOwned)
                .with_eval_scratch(MemoryFootprint::host_only(bounded_with_slack(
                    scratch_est,
                    scratch_bound,
                )))
                .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out_bytes)))
                .with_wall_ms(wall)
                .with_cpu_ms(wall)
                .with_threading(threading_for_query(query))
                .with_concurrency(query_concurrency(query)),
        )
    }
    fn evaluate(&mut self, c: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        own(|f| self.with_evaluation(c, o, f))
    }
    fn with_evaluation(
        &mut self,
        c: &FrameView<'_>,
        o: EvalOpts<'_>,
        f: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        controls(o)?;
        if c.size() != (self.rect.2 as u32, self.rect.3 as u32) {
            return Err(error(ErrorKind::DimensionMismatch));
        }
        let input = input(c, o, self.parent.params())?;
        let (parent, rect, scratch) = (self.parent, self.rect, &mut self.scratch);
        bounded(o, || {
            parent.compare_region_with_mode(
                rect,
                input.planes(),
                scratch,
                o.diagnostics(),
                o.pulse(),
                |s, p, m| lend(s, p, m, f),
            )
        })
        .map_err(|e| native_error(e, o))?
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
