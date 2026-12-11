//! Optional zenpsy-api ingress. BT.709 sRGB RGB8 and linear RGBF32 packed or
//! planar frames are accepted; helpers refuse pending orientation and metadata.
//! Diagnostic maps are borrowed from native scratch, and owned only on request.
use crate::{ButteraugliError, ButteraugliParams, ButteraugliReference, ButteraugliScratch};
use imgref::{Img, ImgRef};
use zenpsy_api::zenpixels::PixelRect;
use zenpsy_api::{
    Direction, ErrorKind, EvalOpts, Evaluation, EvaluationRef, FrameView, MapView, Metric,
    MetricError, MetricId, MetricResult, PrepareReference, PrepareRegion, ReferenceMemory, Score,
    ScoreSpec, WarmReference, helpers, whereat,
};

static MAX: ScoreSpec = ScoreSpec::new("butteraugli_max", Direction::Lower).with_perfect(0.0);
static P3: ScoreSpec = ScoreSpec::new("butteraugli_pnorm3", Direction::Lower).with_perfect(0.0);
static MAP: ScoreSpec = ScoreSpec::new("diffmap", Direction::Lower).with_perfect(0.0);

/// Configured optional adapter; all preparation results own their reference cache.
#[derive(Clone, Debug, Default)]
pub struct ButteraugliMetric {
    params: ButteraugliParams,
}
impl ButteraugliMetric {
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
    helpers::validate_map_request(opts, ["diffmap"])
        .map_err(|e| helpers::context(e, "butteraugli"))?;
    if opts.max_threads().is_some() {
        return Err(error(ErrorKind::UnsupportedRequest));
    }
    Ok(())
}
enum Input<'a> {
    Borrowed([ImgRef<'a, f32>; 3]),
    Owned([Vec<f32>; 3], usize, usize),
}
impl Input<'_> {
    fn planes(&self) -> [ImgRef<'_, f32>; 3] {
        match self {
            Self::Borrowed(p) => *p,
            Self::Owned(p, w, h) => core::array::from_fn(|c| Img::new(&p[c][..], *w, *h)),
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
        let plane = |i: usize| -> MetricResult<Option<ImgRef<'_, f32>>> {
            let p = &p.planes()[i];
            let Some((data, stride)) = p
                .as_strided_samples::<f32>()
                .map_err(|e| MetricError::from_located(ErrorKind::UnsupportedInput, e))?
            else {
                return Ok(None);
            };
            let view = Img::new_stride(data, p.width() as usize, p.height() as usize, stride);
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
    map: Option<ImgRef<'_, f32>>,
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
        if let Some(m) = e.map("diffmap") {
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
            .with_config("iir_blur", cfg!(feature = "iir-blur"))
    }
    fn primary_map_key(&self) -> Option<&str> {
        Some("diffmap")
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
    fn warm_reference(&self, r: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Prepared> {
        let input = input(r, o, &self.params)?;
        let mut reference = ButteraugliReference::new_linear_planes_with_pulse(
            input.planes(),
            self.params.clone(),
            o.pulse(),
        )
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
        self.reference
            .compare_linear_planes_with_mode(
                input.planes(),
                o.diagnostics(),
                o.pulse(),
                |s, p, m| lend(s, p, m, f),
            )
            .map_err(|e| native_error(e, o))?
    }
}
impl PrepareRegion for PreparedButteraugli {
    type Region<'a> = ButteraugliRegion<'a>;
    fn region_memory(&self, _w: u32, _h: u32) -> Option<ReferenceMemory> {
        Some(ReferenceMemory::new(0, None))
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
        self.parent
            .compare_region_with_mode(
                self.rect,
                input.planes(),
                &mut self.scratch,
                o.diagnostics(),
                o.pulse(),
                |s, p, m| lend(s, p, m, f),
            )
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
}
