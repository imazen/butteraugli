#![cfg(feature = "zenpsy")]
#[cfg(feature = "imgref")]
use butteraugli::Img;
use butteraugli::{ButteraugliMetric, ButteraugliParams, ButteraugliReference, Numerics};
use zenpsy_api::{
    zenpixels::{PixelRect, PixelView, formats},
    *,
};
fn pixels(w: usize, h: usize, delta: u8) -> Vec<u8> {
    (0..w * h * 3)
        .map(|i| ((i * 13 + 31) % 233) as u8 + delta)
        .collect()
}
fn frame(data: &[u8], w: u32, h: u32) -> FrameView<'_> {
    FrameView::Packed(PixelView::new(data, w, h, w as usize * 3, &formats::RGB8_SRGB).unwrap())
}
fn values(e: &impl Evaluation) -> Vec<u64> {
    e.scores().map(|s| s.value.to_bits()).collect()
}
#[test]
fn cold_warm_lending_maps_score_only_and_native_parity() {
    for numerics in [Numerics::Fast, Numerics::LibjxlExact] {
        let params = ButteraugliParams::default()
            .with_numerics(numerics)
            .with_compute_diffmap(true);
        let (r, c) = (pixels(33, 25, 0), pixels(33, 25, 3));
        let (rf, cf) = (frame(&r, 33, 25), frame(&c, 33, 25));
        let mut metric = ButteraugliMetric::with_params(params.clone());
        let native = ButteraugliReference::new(&r, 33, 25, params)
            .unwrap()
            .compare(&c)
            .unwrap();
        let expected = vec![native.score.to_bits(), native.pnorm_3.to_bits()];
        let cold = metric.evaluate(&rf, &cf, EvalOpts::new()).unwrap();
        assert_eq!(values(&cold), expected);
        assert_eq!(cold.maps().count(), 0);
        assert_eq!(ButteraugliMetric::MAP_KEY, "butteraugli.diffmap");
        assert_eq!(metric.primary_map_key(), Some(ButteraugliMetric::MAP_KEY));
        let mut warm = metric.warm_reference(&rf, EvalOpts::new()).unwrap();
        assert!(warm.is_deterministic());
        let unprefixed = warm.evaluate(&cf, EvalOpts::new().with_map("diffmap"));
        assert_eq!(
            unprefixed.err().map(|e| e.error().kind()),
            Some(ErrorKind::NoMap)
        );
        for opts in [
            EvalOpts::new(),
            EvalOpts::new().with_native_map(),
            EvalOpts::new().with_map(ButteraugliMetric::MAP_KEY),
        ] {
            assert_eq!(values(&warm.evaluate(&cf, opts).unwrap()), expected);
            let mut calls = 0;
            warm.with_evaluation(&cf, opts, &mut |e| {
                calls += 1;
                assert_eq!(e.primary_score().unwrap().value.to_bits(), expected[0]);
                assert_eq!(e.primary_map().is_some(), opts.diagnostics());
                if let Some(m) = e.primary_map() {
                    let native_dm = native.diffmap_data().unwrap();
                    for y in 0..25 {
                        let start = y as usize * 33;
                        assert_eq!(
                            m.values.row_as::<f32>(y).unwrap(),
                            &native_dm[start..start + 33]
                        );
                    }
                }
                Ok(())
            })
            .unwrap();
            assert_eq!(calls, 1);
        }
        warm.release_scratch();
        assert_eq!(
            values(&warm.evaluate(&cf, EvalOpts::new()).unwrap()),
            expected
        );
    }
}
#[test]
fn real_regions_outlive_source_and_match_native_parent_slicing() {
    let (r, c) = (pixels(64, 64, 0), pixels(31, 25, 3));
    let factory = ButteraugliMetric::default();
    let warm = factory
        .warm_reference(&frame(&r, 64, 64), EvalOpts::new())
        .unwrap();
    let mut native = ButteraugliReference::new(&r, 64, 64, ButteraugliParams::default()).unwrap();
    native.drop_strip_source();
    drop(r);
    assert_eq!(warm.region_memory(31, 25).unwrap().persistent_bytes, 0);
    let mut region = warm
        .warm_region(PixelRect::new(2, 4, 31, 25), EvalOpts::new())
        .unwrap();
    let out = region
        .evaluate(&frame(&c, 31, 25), EvalOpts::new().with_native_map())
        .unwrap();
    #[cfg(feature = "imgref")]
    {
        // Match native fast LUT exactly via source conversion exposed by new().
        let linear = ButteraugliReference::new(&c, 31, 25, ButteraugliParams::default())
            .unwrap()
            .source_linear_rgb_owned()
            .unwrap();
        let p: [Vec<f32>; 3] = core::array::from_fn(|channel| {
            linear
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| p[channel])
                .collect()
        });
        let expected = native
            .compare_region_linear_planes_with(
                (2, 4, 31, 25),
                core::array::from_fn(|i| Img::new(&p[i][..], 31, 25)),
                &mut butteraugli::ButteraugliScratch::default(),
                &enough::Unstoppable,
                |s, p, m| {
                    (
                        s.to_bits(),
                        p.to_bits(),
                        m.rows().flatten().copied().collect::<Vec<_>>(),
                    )
                },
            )
            .unwrap();
        assert_eq!(values(&out), vec![expected.0, expected.1]);
        let m = out.maps().next().unwrap();
        let map: Vec<_> = (0..25)
            .flat_map(|y| m.values.row_as::<f32>(y).unwrap().iter().copied())
            .collect();
        assert_eq!(map, expected.2);
    }
    #[cfg(not(feature = "imgref"))]
    {
        let _ = &native;
        assert_eq!(out.maps().count(), 1);
    }
    let none = region
        .evaluate(&frame(&c, 31, 25), EvalOpts::new())
        .unwrap();
    assert_eq!(values(&none), values(&out));
    assert_eq!(none.maps().count(), 0);
    assert!(
        warm.warm_region(PixelRect::new(1, 0, 8, 8), EvalOpts::new())
            .is_err()
    );
    assert!(
        warm.warm_region(PixelRect::new(60, 60, 8, 8), EvalOpts::new())
            .is_err()
    );
}
#[test]
fn planar_independent_strides_nan_padding_and_active_nan_validation() {
    use zenpsy_api::zenpixels::{
        ColorSpace, PlanarView, PlaneFormat, PlaneRole, PlaneView, SampleStride, SampleType,
    };
    let (w, h) = (33usize, 25usize);
    let strides = [36, 38, 40];
    let mut storage: [Vec<f32>; 3] = core::array::from_fn(|c| {
        let mut data = vec![f32::NAN; (h - 1) * strides[c] + w];
        for y in 0..h {
            for x in 0..w {
                data[y * strides[c] + x] = ((x * 7 + y * 13 + c * 31) % 251) as f32 / 255.0;
            }
        }
        data
    });
    fn make(s: &[Vec<f32>; 3], w: usize, h: usize, strides: [usize; 3]) -> [PlaneView<'_>; 3] {
        // Owned plane descriptors, borrowed samples are constructed below to
        // avoid returning views that refer to a local descriptor array.
        core::array::from_fn::<_, 3, _>(|c| {
            PlaneView::from_samples_strided(
                &s[c],
                w as u32,
                h as u32,
                SampleStride(strides[c]),
                PlaneFormat::new(
                    [PlaneRole::R, PlaneRole::G, PlaneRole::B][c],
                    SampleType::F32,
                ),
            )
            .unwrap()
        })
    }
    let descriptors = make(&storage, w, h, strides);
    let f = FrameView::Planar(
        PlanarView::new(w as u32, h as u32, &descriptors)
            .unwrap()
            .with_color(ColorSpace::LINEAR_SRGB),
    );
    let factory = ButteraugliMetric::default();
    let mut warm = factory.warm_reference(&f, EvalOpts::new()).unwrap();
    assert_eq!(
        warm.evaluate(&f, EvalOpts::new())
            .unwrap()
            .scores()
            .next()
            .unwrap()
            .value,
        0.0
    );
    drop(f);
    storage[0][0] = f32::NAN;
    let descriptors = make(&storage, w, h, strides);
    let bad = FrameView::Planar(
        PlanarView::new(w as u32, h as u32, &descriptors)
            .unwrap()
            .with_color(ColorSpace::LINEAR_SRGB),
    );
    assert_eq!(
        warm.evaluate(&bad, EvalOpts::new())
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn one_shot_cancellation_is_latched_and_does_not_poison_warm_or_region_scratch() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use zenpsy_api::how_far::{Stop, StopOnly, StopReason};
    struct Once {
        checks: AtomicUsize,
        trip: usize,
    }
    impl Stop for Once {
        fn check(&self) -> Result<(), StopReason> {
            if self.checks.fetch_add(1, Ordering::Relaxed) == self.trip {
                Err(StopReason::TimedOut)
            } else {
                Ok(())
            }
        }
    }
    let r = pixels(32, 32, 0);
    let c = pixels(32, 32, 3);
    let (rf, cf) = (frame(&r, 32, 32), frame(&c, 32, 32));
    let mut warm = ButteraugliMetric::default()
        .warm_reference(&rf, EvalOpts::new())
        .unwrap();
    let baseline = values(&warm.evaluate(&cf, EvalOpts::new()).unwrap());
    // Include ingress and native worker-phase boundaries. A transient error
    // must retain TimedOut and never reach a lending consumer.
    for trip in [0, 4, 12, 24] {
        let pulse = StopOnly::new(Once {
            checks: AtomicUsize::new(0),
            trip,
        });
        let result = warm.with_evaluation(&cf, EvalOpts::new().with_pulse(&pulse), &mut |_| {
            panic!("cancelled consumer")
        });
        assert_eq!(
            stop_reason(&result.unwrap_err()),
            Some(StopReason::TimedOut)
        );
        assert_eq!(
            values(&warm.evaluate(&cf, EvalOpts::new()).unwrap()),
            baseline
        );
    }
    let mut region = warm
        .warm_region(PixelRect::new(0, 0, 32, 32), EvalOpts::new())
        .unwrap();
    let pulse = StopOnly::new(Once {
        checks: AtomicUsize::new(0),
        trip: 12,
    });
    assert!(
        region
            .evaluate(&cf, EvalOpts::new().with_pulse(&pulse))
            .is_err()
    );
    assert_eq!(
        values(&region.evaluate(&cf, EvalOpts::new()).unwrap()),
        baseline
    );
}

fn profile(size: (u32, u32)) -> zenpsy_testkit::MetricProfile {
    let mut p = zenpsy_testkit::MetricProfile::new()
        .with_sample_size(size)
        .with_primary_map(Some("butteraugli.diffmap"))
        .with_scalar_keys(&["butteraugli_max", "butteraugli_pnorm3"])
        .with_max_threads(Some(true));
    if size.0 >= 32 && size.1 >= 32 {
        p = p
            .with_regions(vec![
                PixelRect::new(0, 0, size.0, size.1),
                PixelRect::new(2, 4, 17, 19),
                PixelRect::new(24, 24, 8, 8),
            ])
            .with_invalid_regions(vec![PixelRect::new(1, 0, 8, 8), PixelRect::new(0, 1, 8, 8)]);
    }
    p
}

#[test]
fn shared_metric_prepared_and_region_contracts() {
    for numerics in [Numerics::Fast, Numerics::LibjxlExact] {
        let mut metric =
            ButteraugliMetric::with_params(ButteraugliParams::default().with_numerics(numerics));
        assert_eq!(
            metric.preferred_input_format(),
            InputFormatPreference::LinearRgbF32Planar
        );
        let p = profile((32, 32));
        zenpsy_testkit::assert_conformance(zenpsy_testkit::check_metric(&mut metric, &p));
        zenpsy_testkit::assert_conformance(zenpsy_testkit::check_max_threads_one(&mut metric, &p));
        zenpsy_testkit::assert_conformance(zenpsy_testkit::check_map_semantics(&mut metric, &p));
        zenpsy_testkit::assert_conformance(zenpsy_testkit::check_prepared(&mut metric, &p));
        zenpsy_testkit::assert_conformance(zenpsy_testkit::check_regions(&metric, &p));
        zenpsy_testkit::assert_conformance(zenpsy_testkit::check_prepare_region(&metric, &p));
        zenpsy_testkit::assert_conformance(zenpsy_testkit::check_resource_plan(&metric, &p));
        zenpsy_testkit::assert_conformance(zenpsy_testkit::check_prepared_resource_plan(
            &metric, &p,
        ));
        zenpsy_testkit::assert_conformance(zenpsy_testkit::check_region_resource_plan(&metric, &p));
        zenpsy_testkit::assert_conformance(zenpsy_testkit::check_erased_resource_plan(
            &zenpsy_api::Erased::new(metric),
            &p,
        ));
    }
}

#[test]
fn butteraugli_resource_plan_honors_single_res_numerics_layout_and_maps() {
    use zenpsy_api::OutputDelivery;
    use zenpsy_api::zenpixels::{ColorSpace, PlaneFormat, PlaneRole, SampleType};

    let planar = FrameSpec::planar(
        256,
        192,
        &[
            PlaneFormat::new(PlaneRole::R, SampleType::F32),
            PlaneFormat::new(PlaneRole::G, SampleType::F32),
            PlaneFormat::new(PlaneRole::B, SampleType::F32),
        ],
    )
    .with_color(ColorSpace::LINEAR_SRGB);
    let packed = FrameSpec::packed(256, 192, formats::RGB8_SRGB.clone());

    let multi = ButteraugliMetric::default();
    let single =
        ButteraugliMetric::with_params(ButteraugliParams::default().with_single_resolution(true));
    let exact = ButteraugliMetric::with_params(
        ButteraugliParams::default().with_numerics(Numerics::LibjxlExact),
    );

    let p_multi = plan_prepare(&multi, &ResourceQuery::new(planar.clone())).unwrap();
    let p_single = plan_prepare(&single, &ResourceQuery::new(planar.clone())).unwrap();
    let p_exact = plan_prepare(&exact, &ResourceQuery::new(planar.clone())).unwrap();
    let p_packed = plan_prepare(&multi, &ResourceQuery::new(packed)).unwrap();

    // single_resolution drops the half-res pyramid level.
    assert!(
        p_single.retained().host().estimate_bytes().unwrap()
            < p_multi.retained().host().estimate_bytes().unwrap()
    );
    // LibjxlExact charges extra half-res / FIR scratch in prepare_peak.
    assert!(
        p_exact.prepare_peak().host().upper_bound_bytes().unwrap()
            > p_multi.prepare_peak().host().upper_bound_bytes().unwrap()
    );
    // Packed RGB8 adds unpack scratch on top of zero-copy linear planar.
    assert!(
        p_packed.prepare_peak().host().estimate_bytes().unwrap()
            > p_multi.prepare_peak().host().estimate_bytes().unwrap()
    );

    // Exact retained bytes match `reference_memory` and include `estimated_reference_bytes`.
    let ret_multi = p_multi.retained().host();
    assert!(matches!(ret_multi, MemoryAmount::Exact(_)));
    assert_eq!(
        ret_multi.estimate_bytes(),
        multi.reference_memory(256, 192).map(|m| m.persistent_bytes)
    );
    assert!(
        ret_multi.estimate_bytes().unwrap()
            > ButteraugliReference::estimated_reference_bytes(256, 192, multi.params()) as u64
    );

    // Owned vs lending map output accounting (exact Assessment heap bytes).
    let score_owned = plan_score(&multi, &ResourceQuery::new(planar.clone())).unwrap();
    let map_owned = plan_score(
        &multi,
        &ResourceQuery::new(planar.clone()).with_map(ButteraugliMetric::MAP_KEY),
    )
    .unwrap();
    let map_lend = plan_score(
        &multi,
        &ResourceQuery::new(planar.clone())
            .with_map(ButteraugliMetric::MAP_KEY)
            .with_delivery(OutputDelivery::Lending),
    )
    .unwrap();
    let score_overhead = (2 * size_of::<(ScoreSpec, f64)>()) as u64;
    let map_overhead = score_overhead + size_of::<helpers::MapData>() as u64;
    assert_eq!(
        score_owned.output().host(),
        MemoryAmount::exact(score_overhead)
    );
    assert_eq!(
        map_owned.output().host(),
        MemoryAmount::exact(256 * 192 * 4 + map_overhead)
    );
    assert_eq!(map_lend.output().host(), MemoryAmount::exact(0));

    // Banded planar cannot be borrowed zero-copy and adds unpack scratch.
    let banded = planar.clone().with_storage(StorageKind::Banded);
    let p_banded = plan_prepare(&multi, &ResourceQuery::new(banded)).unwrap();
    assert!(
        p_banded.prepare_peak().host().estimate_bytes().unwrap()
            > p_multi.prepare_peak().host().estimate_bytes().unwrap()
    );

    // Explicit scratch_cache_bytes tightens (0) or expands (512 MiB at 4K where
    // the 256 MiB auto cap binds) eval_scratch relative to automatic sizing.
    let tight =
        ButteraugliMetric::with_params(ButteraugliParams::default().with_scratch_cache_bytes(0));
    let large = ButteraugliMetric::with_params(
        ButteraugliParams::default().with_scratch_cache_bytes(512 * 1024 * 1024),
    );
    let q_512 = ResourceQuery::new(FrameSpec::packed(512, 384, formats::RGB8_SRGB.clone()));
    let s_tight = plan_score(&tight, &q_512).unwrap();
    let s_auto = plan_score(&multi, &q_512).unwrap();
    assert!(
        s_tight.eval_scratch().host().estimate_bytes().unwrap()
            < s_auto.eval_scratch().host().estimate_bytes().unwrap()
    );
    let q_8k = ResourceQuery::new(FrameSpec::packed(7680, 4320, formats::RGB8_SRGB.clone()));
    let s_8k_auto = plan_score(&multi, &q_8k).unwrap();
    let s_8k_large = plan_score(&large, &q_8k).unwrap();
    assert!(
        s_8k_large
            .eval_scratch()
            .host()
            .upper_bound_bytes()
            .unwrap()
            > s_8k_auto.eval_scratch().host().upper_bound_bytes().unwrap()
    );

    // Planner agrees with ButteraugliReference::estimated_planar_peak_bytes
    // (one source of truth): combined planar prepare+eval bound <= admission peak.
    let q_1080 = ResourceQuery::new(planar.with_size(1920, 1080));
    let prep_1080 = plan_prepare(&multi, &q_1080).unwrap();
    let cold_1080 = plan_score(&multi, &q_1080).unwrap();
    let admission_1080 =
        ButteraugliReference::estimated_planar_peak_bytes(1920, 1080, multi.params()).unwrap()
            as u64;
    assert!(prep_1080.prepare_peak().host().upper_bound_bytes().unwrap() <= admission_1080);
    assert!(cold_1080.eval_scratch().host().upper_bound_bytes().unwrap() <= admission_1080);

    // Regions inherit parent half-resolution scale even when region dims < 15,
    // and report exact 0 prepare_peak / retained.
    let r64 = pixels(64, 64, 0);
    let parent_multi = prepare_reference(&multi, &frame(&r64, 64, 64), EvalOpts::new()).unwrap();
    let parent_single = prepare_reference(&single, &frame(&r64, 64, 64), EvalOpts::new()).unwrap();
    let rect8 = PixelRect::new(0, 0, 8, 8);
    let rplan = parent_multi
        .plan_region(rect8, &ResourceQuery::new(parent_multi.bound_frame_spec()))
        .unwrap();
    assert_eq!(rplan.prepare_peak().host(), MemoryAmount::exact(0));
    assert_eq!(rplan.retained().host(), MemoryAmount::exact(0));
    let reg_multi = parent_multi.prepare_region(rect8, EvalOpts::new()).unwrap();
    let reg_single = parent_single
        .prepare_region(rect8, EvalOpts::new())
        .unwrap();
    let rq8 = ResourceQuery::new(reg_multi.bound_frame_spec());
    let re_multi = reg_multi.plan_score(&rq8).unwrap();
    let re_single = reg_single.plan_score(&rq8).unwrap();
    assert!(
        re_multi.eval_scratch().host().estimate_bytes().unwrap()
            > re_single.eval_scratch().host().estimate_bytes().unwrap()
    );
}

#[test]
fn shared_pulse_contracts_require_real_progress_and_preserve_both_stop_reasons() {
    use zenpsy_testkit::{assert_conformance, pulse};
    for numerics in [Numerics::Fast, Numerics::LibjxlExact] {
        for size in [(8, 8), (17, 19)] {
            let p = profile(size);
            let fresh = || {
                ButteraugliMetric::with_params(ButteraugliParams::default().with_numerics(numerics))
            };
            let limits = pulse::Limits::new(512, 8192).with_require_progress(true);
            assert_conformance(pulse::check_metric_pulse(fresh, &p, limits));
            assert_conformance(pulse::check_prepare_and_score_pulse(fresh, &p, limits));
            assert_conformance(pulse::check_region_pulse(fresh, &p, limits));
        }
    }
}

#[test]
fn discover_and_verify_native_operation_checkpoints() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use zenpsy_testkit::{
        assert_conformance,
        pulse::{self, Case},
    };
    let r = pixels(17, 19, 0);
    let c = pixels(17, 19, 3);
    let (rf, cf) = (frame(&r, 17, 19), frame(&c, 17, 19));
    for numerics in [Numerics::Fast, Numerics::LibjxlExact] {
        for operation in ["prep", "score", "region"] {
            let observed = AtomicUsize::new(0);
            assert_conformance(pulse::check_checkpoints(
                pulse::Limits::new(512, 8192).with_require_progress(true),
                |pulse| {
                    let metric = ButteraugliMetric::with_params(
                        ButteraugliParams::default().with_numerics(numerics),
                    );
                    let opts = EvalOpts::new().with_pulse(pulse);
                    match operation {
                        "prep" => prepare_reference(&metric, &rf, opts).map(|_| ()),
                        "score" => {
                            let mut prepared = prepare_reference(&metric, &rf, EvalOpts::new())?;
                            prepared.score(&cf, opts.with_native_map()).map(|_| ())
                        }
                        _ => {
                            let parent = prepare_reference(&metric, &rf, EvalOpts::new())?;
                            let mut region = parent
                                .prepare_region(PixelRect::new(0, 0, 17, 19), EvalOpts::new())?;
                            region.score(&cf, opts.with_native_map()).map(|_| ())
                        }
                    }
                },
                zenpsy_api::stop_reason,
                |case, trace| {
                    if case == Case::Uninterrupted {
                        let mut pending: Vec<_> = trace.progress.iter().collect();
                        let mut rows = Vec::new();
                        while let Some(node) = pending.pop() {
                            if node.children.is_empty() && node.completed > 0 {
                                assert_eq!(node.total, how_far::Total::Exact(node.completed));
                                rows.push(node.completed);
                            }
                            pending.extend(node.children.iter());
                        }
                        rows.sort_unstable();
                        assert_eq!(rows, vec![30, 57]);
                    }
                    if let Case::StopAt { checkpoint, .. } = case {
                        observed.fetch_max(checkpoint + 1, Ordering::Relaxed);
                    }
                    Ok(())
                },
            ));
            eprintln!(
                "{numerics:?} {operation}: {} cancellation checkpoints swept with both stop reasons",
                observed.load(Ordering::Relaxed)
            );
        }
    }
}

#[test]
fn disabled_reporting_never_plans_and_preserves_borrowed_stops() {
    use how_far::{
        Child, Execution, NoPulse, PhaseSpec, PlanError, Pulse, Report, Stop, StopOnly, StopReason,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    // Guard the native hooks, not the zenpsy checked facade's own operation
    // plan. Any phase planning inside Butteraugli is a regression here.
    struct NoPlanning<'a>(&'a dyn Pulse);
    impl Stop for NoPlanning<'_> {
        fn check(&self) -> Result<(), StopReason> {
            self.0.check()
        }
        fn may_stop(&self) -> bool {
            self.0.may_stop()
        }
    }
    impl Report for NoPlanning<'_> {
        fn advance(&self, completed: u64) {
            self.0.advance(completed);
        }
        fn may_report(&self) -> bool {
            self.0.may_report()
        }
    }
    impl Pulse for NoPlanning<'_> {
        fn split(&self, _: Execution, _: &[PhaseSpec<'_>]) -> Result<Vec<Child<'_>>, PlanError> {
            panic!("disabled reporting must not plan phases");
        }
    }
    struct StopAt {
        checks: AtomicUsize,
        trip: usize,
        reason: StopReason,
    }
    impl Stop for StopAt {
        fn check(&self) -> Result<(), StopReason> {
            if self.checks.fetch_add(1, Ordering::Relaxed) == self.trip {
                Err(self.reason)
            } else {
                Ok(())
            }
        }
    }

    let reference = pixels(17, 19, 0);
    let candidate = pixels(17, 19, 3);
    let (reference, candidate) = (frame(&reference, 17, 19), frame(&candidate, 17, 19));
    for numerics in [Numerics::Fast, Numerics::LibjxlExact] {
        let mut metric =
            ButteraugliMetric::with_params(ButteraugliParams::default().with_numerics(numerics));
        let baseline = values(
            &metric
                .evaluate(&reference, &candidate, EvalOpts::new())
                .unwrap(),
        );
        let mut prepared = metric.warm_reference(&reference, EvalOpts::new()).unwrap();
        let parent = metric.warm_reference(&reference, EvalOpts::new()).unwrap();
        let mut region = parent
            .warm_region(PixelRect::new(0, 0, 17, 19), EvalOpts::new())
            .unwrap();
        for opts in [EvalOpts::new(), EvalOpts::new().with_native_map()] {
            let counting = StopAt {
                checks: AtomicUsize::new(0),
                trip: usize::MAX,
                reason: StopReason::Cancelled,
            };
            let stop_only = StopOnly::borrowed(&counting);
            for pulse in [&NoPulse as &dyn Pulse, &stop_only] {
                assert!(!pulse.may_report());
                let guarded = NoPlanning(pulse);
                let opts = opts.with_pulse(&guarded);
                // Cold scoring exercises both Exact sequential core paths as
                // well as the adapter's sequential prepare/score phases.
                assert_eq!(
                    values(&metric.evaluate(&reference, &candidate, opts).unwrap()),
                    baseline
                );
                let mut fresh = metric.warm_reference(&reference, opts).unwrap();
                assert_eq!(values(&fresh.evaluate(&candidate, opts).unwrap()), baseline);
                assert_eq!(
                    values(&prepared.evaluate(&candidate, opts).unwrap()),
                    baseline
                );
                assert_eq!(
                    values(&region.evaluate(&candidate, opts).unwrap()),
                    baseline
                );
            }
            assert!(counting.checks.load(Ordering::Relaxed) > 0);
            for reason in [StopReason::Cancelled, StopReason::TimedOut] {
                for operation in ["prepare", "cold", "score", "region"] {
                    // Trip inside native work, after admission has succeeded.
                    // Returning a replacement NoPulse would swallow this stop.
                    let stopping = StopAt {
                        checks: AtomicUsize::new(0),
                        trip: 12,
                        reason,
                    };
                    let stop_only = StopOnly::borrowed(&stopping);
                    let guarded = NoPlanning(&stop_only);
                    let opts = opts.with_pulse(&guarded);
                    let result = match operation {
                        "prepare" => metric.warm_reference(&reference, opts).map(|_| ()),
                        "cold" => metric.evaluate(&reference, &candidate, opts).map(|_| ()),
                        "score" => prepared.evaluate(&candidate, opts).map(|_| ()),
                        _ => region.evaluate(&candidate, opts).map(|_| ()),
                    };
                    assert_eq!(
                        stop_reason(&result.unwrap_err()),
                        Some(reason),
                        "{numerics:?} {operation}"
                    );
                    assert!(stopping.checks.load(Ordering::Relaxed) > 12);
                }
            }
        }
    }
}

/// zenpixels 0.6 planes may be banded (not one slab). Those cannot be borrowed
/// zero-copy and take the adapter's packing path; scores and every map bit must
/// still equal the borrowed single-slab path for the same samples.
#[test]
fn banded_planar_input_matches_borrowed_planar_bit_exactly() {
    use zenpsy_api::zenpixels::{
        BandSizing, ColorSpace, PlanarBuf, PlanarView, PlaneFormat, PlaneRole, PlaneView,
        SampleStride, SampleType,
    };
    let (w, h) = (37u32, 29u32);
    let formats =
        [PlaneRole::R, PlaneRole::G, PlaneRole::B].map(|r| PlaneFormat::new(r, SampleType::F32));
    let sample = |x: u32, y: u32, c: usize, delta: f32| {
        ((x * 7 + y * 13 + c as u32 * 31) % 251) as f32 / 255.0 + delta
    };
    let strides = [w as usize + 3, w as usize + 5, w as usize + 9];
    let slab = |delta: f32| -> [Vec<f32>; 3] {
        core::array::from_fn(|c| {
            let mut data = vec![f32::NAN; (h as usize - 1) * strides[c] + w as usize];
            for y in 0..h {
                for x in 0..w {
                    data[y as usize * strides[c] + x as usize] = sample(x, y, c, delta);
                }
            }
            data
        })
    };
    let banded = |delta: f32| -> PlanarBuf {
        let mut buf = PlanarBuf::new_banded(w, h, &formats, BandSizing::RowsPerBand(4)).unwrap();
        {
            let mut view = buf.as_view_mut();
            for (c, plane) in view.planes_mut().iter_mut().enumerate() {
                for y in 0..h {
                    let row = plane.row_as_mut::<f32>(y).unwrap();
                    for x in 0..w {
                        row[x as usize] = sample(x, y, c, delta);
                    }
                }
            }
        }
        buf.with_color(ColorSpace::LINEAR_SRGB)
    };
    let (ra, ca) = (slab(0.0), slab(0.01));
    fn views<'a>(
        s: &'a [Vec<f32>; 3],
        w: u32,
        h: u32,
        strides: [usize; 3],
        formats: [PlaneFormat; 3],
    ) -> [PlaneView<'a>; 3] {
        core::array::from_fn(|c| {
            PlaneView::from_samples_strided(&s[c], w, h, SampleStride(strides[c]), formats[c])
                .unwrap()
        })
    }
    let (rv, cv) = (
        views(&ra, w, h, strides, formats),
        views(&ca, w, h, strides, formats),
    );
    fn slab_frame<'a>(v: &'a [PlaneView<'a>; 3], w: u32, h: u32) -> FrameView<'a> {
        FrameView::Planar(
            PlanarView::new(w, h, v)
                .unwrap()
                .with_color(ColorSpace::LINEAR_SRGB),
        )
    }
    let (rb, cb) = (banded(0.0), banded(0.01));
    let (rbv, cbv) = (rb.as_view(), cb.as_view());
    assert!(rbv.planes()[0].is_banded() && cbv.planes()[0].is_banded());
    let outputs = |r: &FrameView<'_>, c: &FrameView<'_>, numerics| {
        let metric =
            ButteraugliMetric::with_params(ButteraugliParams::default().with_numerics(numerics));
        let mut warm = metric.warm_reference(r, EvalOpts::new()).unwrap();
        let out = warm.evaluate(c, EvalOpts::new().with_native_map()).unwrap();
        let m = out.maps().next().unwrap();
        let map: Vec<u32> = (0..h)
            .flat_map(|y| m.values.row_as::<f32>(y).unwrap().to_vec())
            .map(f32::to_bits)
            .collect();
        (values(&out), map)
    };
    for numerics in [Numerics::Fast, Numerics::LibjxlExact] {
        let expected = outputs(&slab_frame(&rv, w, h), &slab_frame(&cv, w, h), numerics);
        assert!(f64::from_bits(expected.0[0]) > 0.0);
        let mixed_ref = outputs(
            &FrameView::Planar(rbv.clone()),
            &slab_frame(&cv, w, h),
            numerics,
        );
        let mixed_cand = outputs(
            &slab_frame(&rv, w, h),
            &FrameView::Planar(cbv.clone()),
            numerics,
        );
        let both = outputs(
            &FrameView::Planar(rbv.clone()),
            &FrameView::Planar(cbv.clone()),
            numerics,
        );
        assert_eq!(mixed_ref, expected, "{numerics:?} banded reference");
        assert_eq!(mixed_cand, expected, "{numerics:?} banded candidate");
        assert_eq!(both, expected, "{numerics:?} banded both");
    }
}

#[test]
fn exact_metric_id_never_reports_iir_blur_true() {
    let exact = ButteraugliMetric::with_params(
        ButteraugliParams::default().with_numerics(Numerics::LibjxlExact),
    );
    let id = exact.id();
    let iir_entry = id
        .config()
        .iter()
        .find(|(k, _)| k.as_ref() == "iir_blur")
        .map(|(_, v)| v.as_ref());
    assert_eq!(iir_entry, Some("false"));
}

#[test]
fn declared_score_and_map_specs_match_zenpsy_0_1_1_metadata() {
    let metric = ButteraugliMetric::default();
    assert_eq!(metric.min_size(), Some((8, 8)));

    let scores = metric.score_specs();
    assert_eq!(scores.len(), 2);
    assert_eq!(scores[0].key(), "butteraugli_max");
    assert_eq!(scores[0].direction(), Direction::Lower);
    assert_eq!(scores[0].perfect(), Some(0.0));
    assert_eq!(scores[0].scale(), ScoreScale::PerceptualDistance);
    assert_eq!(scores[0].spatial_pooling(), SpatialPooling::Max);
    assert_eq!(scores[1].key(), "butteraugli_pnorm3");
    assert_eq!(scores[1].direction(), Direction::Lower);
    assert_eq!(scores[1].perfect(), Some(0.0));
    assert_eq!(scores[1].scale(), ScoreScale::PerceptualDistance);
    assert_eq!(scores[1].spatial_pooling(), SpatialPooling::Lp(3));

    let maps = metric.map_specs();
    assert_eq!(maps.len(), 1);
    assert_eq!(maps[0].key(), ButteraugliMetric::MAP_KEY);
    assert_eq!(maps[0].direction(), Direction::Lower);
    assert_eq!(maps[0].perfect(), Some(0.0));
    assert_eq!(maps[0].scale(), ScoreScale::PerceptualDistance);
    assert_eq!(maps[0].map_normalization(), MapNormalization::Density);
    assert_eq!(maps[0].spatial_pooling(), SpatialPooling::Max);

    let r = pixels(32, 32, 0);
    let rf = frame(&r, 32, 32);
    let warm = metric.warm_reference(&rf, EvalOpts::new()).unwrap();
    assert_eq!(warm.score_specs(), scores);
    assert_eq!(warm.map_specs(), maps);

    let region = warm
        .warm_region(PixelRect::new(0, 0, 16, 16), EvalOpts::new())
        .unwrap();
    assert_eq!(region.score_specs(), scores);
    assert_eq!(region.map_specs(), maps);
}

#[test]
fn named_set_and_skip_scores_preserve_bit_exact_diffmap() {
    fn map_bits(e: &impl Evaluation) -> Vec<u32> {
        let m = e.map(ButteraugliMetric::MAP_KEY).unwrap();
        (0..m.values.height())
            .flat_map(|y| m.values.row_as::<f32>(y).unwrap().iter().copied())
            .map(f32::to_bits)
            .collect()
    }
    let (r, c, rc) = (pixels(33, 25, 0), pixels(33, 25, 3), pixels(17, 15, 5));
    let (rf, cf, rcf) = (frame(&r, 33, 25), frame(&c, 33, 25), frame(&rc, 17, 15));
    let keys = [ButteraugliMetric::MAP_KEY];
    let spec = FrameSpec::packed(33, 25, formats::RGB8_SRGB.clone());

    for numerics in [Numerics::Fast, Numerics::LibjxlExact] {
        let mut metric =
            ButteraugliMetric::with_params(ButteraugliParams::default().with_numerics(numerics));
        let base = metric
            .evaluate(
                &rf,
                &cf,
                EvalOpts::new().with_map(ButteraugliMetric::MAP_KEY),
            )
            .unwrap();
        let expected = map_bits(&base);
        let named_set = metric
            .evaluate(&rf, &cf, EvalOpts::new().with_maps(&keys))
            .unwrap();
        assert_eq!(values(&named_set), values(&base));
        assert_eq!(map_bits(&named_set), expected);

        let mut warm = metric.warm_reference(&rf, EvalOpts::new()).unwrap();
        for opts in [
            EvalOpts::new().with_map_only(ButteraugliMetric::MAP_KEY),
            EvalOpts::new().with_maps_only(&keys),
            EvalOpts::new().with_native_map_only(),
        ] {
            let cold_mo = metric.evaluate(&rf, &cf, opts).unwrap();
            assert_eq!(cold_mo.scores().count(), 0);
            assert_eq!(map_bits(&cold_mo), expected);
            let warm_mo = warm.evaluate(&cf, opts).unwrap();
            assert_eq!(warm_mo.scores().count(), 0);
            assert_eq!(map_bits(&warm_mo), expected);
            warm.with_evaluation(&cf, opts, &mut |e| {
                let mut n = 0;
                e.visit_scores(|_| n += 1);
                assert_eq!(n, 0);
                let m = e.map(ButteraugliMetric::MAP_KEY).unwrap();
                let got: Vec<u32> = (0..m.values.height())
                    .flat_map(|y| m.values.row_as::<f32>(y).unwrap().iter().copied())
                    .map(f32::to_bits)
                    .collect();
                assert_eq!(got, expected);
                Ok(())
            })
            .unwrap();
        }
        // Checked facade & region map-only parity.
        let via_api =
            zenpsy_api::score(&mut metric, &rf, &cf, EvalOpts::new().with_maps_only(&keys))
                .unwrap();
        assert_eq!(via_api.scores().count(), 0);
        assert_eq!(map_bits(&via_api), expected);

        let mut region = warm
            .warm_region(PixelRect::new(2, 4, 17, 15), EvalOpts::new())
            .unwrap();
        let reg_base = region
            .evaluate(&rcf, EvalOpts::new().with_native_map())
            .unwrap();
        let reg_mo = region
            .evaluate(&rcf, EvalOpts::new().with_maps_only(&keys))
            .unwrap();
        assert_eq!(reg_mo.scores().count(), 0);
        assert_eq!(map_bits(&reg_mo), map_bits(&reg_base));

        // Resource planner accepts NamedSet and rejects invalid sets / unknown keys.
        let p_named = plan_score(
            &metric,
            &ResourceQuery::new(spec.clone()).with_map(ButteraugliMetric::MAP_KEY),
        )
        .unwrap();
        let p_set =
            plan_score(&metric, &ResourceQuery::new(spec.clone()).with_maps(&keys)).unwrap();
        assert_eq!(p_set.output(), p_named.output());
        assert_eq!(
            plan_score(&metric, &ResourceQuery::new(spec.clone()).with_maps(&[]))
                .unwrap_err()
                .error()
                .kind(),
            ErrorKind::InvalidConfig
        );
        assert_eq!(
            plan_score(
                &metric,
                &ResourceQuery::new(spec.clone()).with_maps(&[ButteraugliMetric::MAP_KEY, "nope"])
            )
            .unwrap_err()
            .error()
            .kind(),
            ErrorKind::NoMap
        );
        assert_eq!(
            warm.evaluate(&cf, EvalOpts::new().with_skip_scores(true))
                .err()
                .unwrap()
                .error()
                .kind(),
            ErrorKind::InvalidConfig
        );
    }
}

#[test]
fn wide_gamut_and_rgb16_parity_with_zenpixels_convert_and_rejections() {
    use std::sync::Arc;
    use zenpixels_convert::{ConvertExt, ConvertPolicy, formats as cf, icc_profiles};
    use zenpsy_api::zenpixels::{
        AlphaMode, ColorSpace, HlgMode, Orientation, PixelBuf, PixelFormat, PixelView, PlanarView,
        PlaneFormat, PlaneRole, PlaneView, Primaries, RenderingIntent, SampleLayout, SampleStride,
        SampleType, SignalRange, Transfer,
    };

    let (w, h) = (32u32, 24u32);
    let n = (w * h) as usize;
    let u8_r: Vec<[u8; 3]> = (0..n)
        .map(|i| {
            [
                ((i * 19 + 7) % 256) as u8,
                ((i * 37 + 13) % 256) as u8,
                ((i * 53 + 29) % 256) as u8,
            ]
        })
        .collect();
    let u8_c: Vec<[u8; 3]> = u8_r
        .iter()
        .map(|p| [p[0].saturating_add(7), p[1].saturating_sub(5), p[2]])
        .collect();
    let u16_r: Vec<[u16; 3]> = u8_r.iter().map(|p| p.map(|v| u16::from(v) * 257)).collect();
    let u16_c: Vec<[u16; 3]> = u8_c.iter().map(|p| p.map(|v| u16::from(v) * 257)).collect();
    let sf32_r: Vec<[f32; 3]> = u16_r
        .iter()
        .map(|p| p.map(|v| f32::from(v) / 65535.0))
        .collect();
    let sf32_c: Vec<[f32; 3]> = u16_c
        .iter()
        .map(|p| p.map(|v| f32::from(v) / 65535.0))
        .collect();
    let lin_r: Vec<[f32; 3]> = sf32_r
        .iter()
        .map(|p| {
            p.map(|v| {
                if v <= 0.04045 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }
            })
        })
        .collect();
    let lin_c: Vec<[f32; 3]> = sf32_c
        .iter()
        .map(|p| {
            p.map(|v| {
                if v <= 0.04045 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }
            })
        })
        .collect();

    let color = |prim, tf| ColorSpace::rgb(prim, tf, SignalRange::Full, AlphaMode::None, None);
    fn pv_with<'a>(
        w: u32,
        h: u32,
        bytes: &'a [u8],
        bpp: usize,
        fmt: &'a PixelFormat,
    ) -> FrameView<'a> {
        FrameView::Packed(PixelView::new(bytes, w, h, w as usize * bpp, fmt).unwrap())
    }
    let policy = ConvertPolicy::working_linear();
    let mut metric = ButteraugliMetric::new();
    let score_pair = |m: &mut ButteraugliMetric, r: &FrameView<'_>, c: &FrameView<'_>| {
        m.evaluate(r, c, EvalOpts::new())
            .unwrap()
            .scores()
            .next()
            .unwrap()
            .value
    };

    fn u8_bytes(v: &[[u8; 3]]) -> Vec<u8> {
        v.as_flattened().to_vec()
    }
    fn u16_bytes(v: &[[u16; 3]]) -> Vec<u8> {
        v.iter()
            .flat_map(|px| px.iter().flat_map(|x| x.to_ne_bytes()))
            .collect()
    }
    fn f32_bytes(v: &[[f32; 3]]) -> Vec<u8> {
        v.iter()
            .flat_map(|px| px.iter().flat_map(|x| x.to_ne_bytes()))
            .collect()
    }
    let u8_r_b = u8_bytes(&u8_r);
    let u8_c_b = u8_bytes(&u8_c);
    let u16_r_b = u16_bytes(&u16_r);
    let u16_c_b = u16_bytes(&u16_c);
    let sf32_r_b = f32_bytes(&sf32_r);
    let sf32_c_b = f32_bytes(&sf32_c);

    for prim in [Primaries::Bt709, Primaries::DisplayP3, Primaries::Bt2020] {
        let lin_fmt =
            PixelFormat::new(SampleLayout::RGBF32, color(prim, Transfer::Linear)).unwrap();
        let lin_r_buf =
            PixelBuf::from_typed(lin_r.as_flattened().to_vec(), w, h, lin_fmt.clone()).unwrap();
        let lin_c_buf =
            PixelBuf::from_typed(lin_c.as_flattened().to_vec(), w, h, lin_fmt.clone()).unwrap();
        let conv_r = lin_r_buf
            .as_view()
            .convert_to(&cf::RGBF32_LINEAR, &policy)
            .unwrap();
        let conv_c = lin_c_buf
            .as_view()
            .convert_to(&cf::RGBF32_LINEAR, &policy)
            .unwrap();
        let oracle = score_pair(
            &mut metric,
            &FrameView::Packed(conv_r.as_view()),
            &FrameView::Packed(conv_c.as_view()),
        );

        // Native linear packed.
        let got_lin = score_pair(
            &mut metric,
            &FrameView::Packed(lin_r_buf.as_view()),
            &FrameView::Packed(lin_c_buf.as_view()),
        );
        assert!(
            (got_lin - oracle).abs() < 1e-4,
            "{prim:?} lin packed: {got_lin} != {oracle}"
        );

        // Native linear planar (strided).
        let stride = w as usize + 3;
        let make_planes = |src: &[[f32; 3]]| -> [Vec<f32>; 3] {
            core::array::from_fn(|c| {
                let mut out = vec![f32::NAN; (h as usize - 1) * stride + w as usize];
                for y in 0..h as usize {
                    for x in 0..w as usize {
                        out[y * stride + x] = src[y * w as usize + x][c];
                    }
                }
                out
            })
        };
        let pr = make_planes(&lin_r);
        let pc = make_planes(&lin_c);
        fn make_planar<'a>(
            planes: &'a [Vec<f32>; 3],
            w: u32,
            h: u32,
            stride: usize,
            cs: ColorSpace,
        ) -> FrameView<'a> {
            let views = core::array::from_fn::<_, 3, _>(|c| {
                PlaneView::from_samples_strided(
                    &planes[c],
                    w,
                    h,
                    SampleStride(stride),
                    PlaneFormat::new(
                        [PlaneRole::R, PlaneRole::G, PlaneRole::B][c],
                        SampleType::F32,
                    ),
                )
                .unwrap()
            });
            FrameView::Planar(PlanarView::new(w, h, &views).unwrap().with_color(cs))
        }
        let got_planar = score_pair(
            &mut metric,
            &make_planar(&pr, w, h, stride, color(prim, Transfer::Linear)),
            &make_planar(&pc, w, h, stride, color(prim, Transfer::Linear)),
        );
        assert!(
            (got_planar - oracle).abs() < 1e-4,
            "{prim:?} lin planar: {got_planar} != {oracle}"
        );

        // RGB8, RGB16, RGBF32 sRGB.
        for (name, r_bytes, c_bytes, bpp, layout) in [
            (
                "RGB8",
                u8_r_b.as_slice(),
                u8_c_b.as_slice(),
                3,
                SampleLayout::RGB8,
            ),
            (
                "RGB16",
                u16_r_b.as_slice(),
                u16_c_b.as_slice(),
                6,
                SampleLayout::RGB16,
            ),
            (
                "RGBF32",
                sf32_r_b.as_slice(),
                sf32_c_b.as_slice(),
                12,
                SampleLayout::RGBF32,
            ),
        ] {
            let fmt = PixelFormat::new(layout, color(prim, Transfer::Srgb)).unwrap();
            let got = score_pair(
                &mut metric,
                &pv_with(w, h, r_bytes, bpp, &fmt),
                &pv_with(w, h, c_bytes, bpp, &fmt),
            );
            assert!(
                (got - oracle).abs() < 1e-4,
                "{prim:?} {name} sRGB: {got} != {oracle}"
            );
            let spec = FrameSpec::packed(w, h, fmt);
            assert!(plan_score(&metric, &ResourceQuery::new(spec)).is_ok());
        }
    }

    // Fail-closed rejections: ICC, Unknown, alpha, PQ/HLG, narrow, rotated, non-finite f32.
    let err_kind = |m: &ButteraugliMetric, f: &FrameView<'_>| {
        m.warm_reference(f, EvalOpts::new())
            .err()
            .expect("expected refusal")
            .error()
            .kind()
    };
    let icc_fmt = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::from_icc(
            Arc::from(icc_profiles::DISPLAY_P3_V4),
            AlphaMode::None,
            RenderingIntent::RelativeColorimetric,
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        err_kind(&metric, &pv_with(w, h, &u8_r_b, 3, &icc_fmt)),
        ErrorKind::UnsupportedInput
    );
    for (layout, bytes, bpp, cs) in [
        (
            SampleLayout::RGB16,
            u16_r_b.as_slice(),
            6,
            color(Primaries::Unknown, Transfer::Srgb),
        ),
        (
            SampleLayout::RGB16,
            u16_r_b.as_slice(),
            6,
            color(Primaries::Bt2020, Transfer::Pq),
        ),
        (
            SampleLayout::RGB16,
            u16_r_b.as_slice(),
            6,
            color(Primaries::Bt2020, Transfer::Hlg(HlgMode::Scene)),
        ),
        (
            SampleLayout::RGB16,
            u16_r_b.as_slice(),
            6,
            ColorSpace::rgb(
                Primaries::DisplayP3,
                Transfer::Srgb,
                SignalRange::Narrow,
                AlphaMode::None,
                None,
            ),
        ),
    ] {
        let fmt = PixelFormat::new(layout, cs).unwrap();
        assert_eq!(
            err_kind(&metric, &pv_with(w, h, bytes, bpp, &fmt)),
            ErrorKind::UnsupportedInput
        );
    }
    let rgba8_fmt = PixelFormat::new(
        SampleLayout::RGBA8,
        ColorSpace::rgb(
            Primaries::DisplayP3,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::Opaque,
            None,
        ),
    )
    .unwrap();
    let rgba8_buf = vec![128u8; n * 4];
    assert_eq!(
        err_kind(&metric, &pv_with(w, h, &rgba8_buf, 4, &rgba8_fmt)),
        ErrorKind::UnsupportedInput
    );
    let p3_16_fmt = PixelFormat::new(
        SampleLayout::RGB16,
        color(Primaries::DisplayP3, Transfer::Srgb),
    )
    .unwrap();
    let FrameView::Packed(p3_pv) = pv_with(w, h, &u16_r_b, 6, &p3_16_fmt) else {
        unreachable!()
    };
    assert_eq!(
        err_kind(
            &metric,
            &FrameView::Packed(p3_pv.with_orientation(Orientation::Rotate90))
        ),
        ErrorKind::UnsupportedInput
    );
    let mut bad_f32 = sf32_r.clone();
    bad_f32[3][2] = f32::NAN;
    let bad_f32_b = f32_bytes(&bad_f32);
    let p3_sf32_fmt = PixelFormat::new(
        SampleLayout::RGBF32,
        color(Primaries::DisplayP3, Transfer::Srgb),
    )
    .unwrap();
    assert_eq!(
        err_kind(&metric, &pv_with(w, h, &bad_f32_b, 12, &p3_sf32_fmt)),
        ErrorKind::InvalidInput
    );

    // Finite samples that overflow f32 during wide-gamut -> BT.709 matrix
    // multiplication must fail closed as InvalidInput (both packed and planar).
    let mut overflow_lin = lin_r.clone();
    overflow_lin[2] = [3.0e38, 0.0, 0.0];
    let overflow_lin_b = f32_bytes(&overflow_lin);
    let bt2020_lin_fmt = PixelFormat::new(
        SampleLayout::RGBF32,
        color(Primaries::Bt2020, Transfer::Linear),
    )
    .unwrap();
    assert_eq!(
        err_kind(
            &metric,
            &pv_with(w, h, &overflow_lin_b, 12, &bt2020_lin_fmt)
        ),
        ErrorKind::InvalidInput
    );
    let ov_planes: [Vec<f32>; 3] =
        core::array::from_fn(|c| overflow_lin.iter().map(|px| px[c]).collect());
    let ov_views = core::array::from_fn::<_, 3, _>(|c| {
        PlaneView::from_samples(
            &ov_planes[c],
            w,
            h,
            PlaneFormat::new(
                [PlaneRole::R, PlaneRole::G, PlaneRole::B][c],
                SampleType::F32,
            ),
        )
        .unwrap()
    });
    let ov_planar = FrameView::Planar(
        PlanarView::new(w, h, &ov_views)
            .unwrap()
            .with_color(color(Primaries::Bt2020, Transfer::Linear)),
    );
    assert_eq!(err_kind(&metric, &ov_planar), ErrorKind::InvalidInput);
}

#[test]
fn evaluate_shared_is_send_sync_and_bit_identical_across_threads() {
    use core::num::NonZeroUsize;

    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<butteraugli::PreparedButteraugli>();
    assert_send_sync::<butteraugli::ButteraugliRegion<'_>>();

    let (w, h) = (64u32, 64u32);
    let r = pixels(w as usize, h as usize, 0);
    let c1 = pixels(w as usize, h as usize, 3);
    let c2 = pixels(w as usize, h as usize, 7);
    let (rf, c1f, c2f) = (frame(&r, w, h), frame(&c1, w, h), frame(&c2, w, h));

    let tile = PixelRect::new(2, 4, 17, 19);
    let rc1 = pixels(17, 19, 4);
    let rc2 = pixels(17, 19, 9);
    let (rc1f, rc2f) = (frame(&rc1, 17, 19), frame(&rc2, 17, 19));

    for numerics in [Numerics::Fast, Numerics::LibjxlExact] {
        let metric =
            ButteraugliMetric::with_params(ButteraugliParams::default().with_numerics(numerics));
        let mut prep = metric.warm_reference(&rf, EvalOpts::new()).unwrap();
        let map_opts = EvalOpts::new().with_map(ButteraugliMetric::MAP_KEY);
        let exp1 = prep.evaluate(&c1f, map_opts).unwrap();
        let exp2 = prep.evaluate(&c2f, map_opts).unwrap();
        // Release retained scratch first, then borrow region and evaluate concurrently via &self.
        prep.release_scratch();
        let mut reg = prep.warm_region(tile, EvalOpts::new()).unwrap();
        let rexp1 = reg.evaluate(&rc1f, map_opts).unwrap();
        let rexp2 = reg.evaluate(&rc2f, map_opts).unwrap();

        let map_bits = |e: &helpers::Assessment| -> Vec<u32> {
            let m = e.map(ButteraugliMetric::MAP_KEY).unwrap();
            (0..m.values.height())
                .flat_map(|y| m.values.row_as::<f32>(y).unwrap().iter().copied())
                .map(f32::to_bits)
                .collect()
        };

        reg.release_scratch();
        std::thread::scope(|scope| {
            let p_ref = &prep;
            let r_ref = &reg;
            let c1_ref = &c1f;
            let c2_ref = &c2f;
            let rc1_ref = &rc1f;
            let rc2_ref = &rc2f;
            let h1 = scope.spawn(move || {
                let a = p_ref
                    .evaluate_shared(c1_ref, map_opts.with_max_threads(NonZeroUsize::MIN))
                    .unwrap();
                let b = r_ref
                    .evaluate_shared(rc1_ref, map_opts.with_max_threads(NonZeroUsize::MIN))
                    .unwrap();
                (a, b)
            });
            let h2 = scope.spawn(move || {
                let a = p_ref.evaluate_shared(c2_ref, map_opts).unwrap();
                let b = r_ref.evaluate_shared(rc2_ref, map_opts).unwrap();
                (a, b)
            });
            let (g1, rg1) = h1.join().unwrap();
            let (g2, rg2) = h2.join().unwrap();
            assert_eq!(values(&g1), values(&exp1));
            assert_eq!(map_bits(&g1), map_bits(&exp1));
            assert_eq!(values(&g2), values(&exp2));
            assert_eq!(map_bits(&g2), map_bits(&exp2));
            assert_eq!(values(&rg1), values(&rexp1));
            assert_eq!(map_bits(&rg1), map_bits(&rexp1));
            assert_eq!(values(&rg2), values(&rexp2));
            assert_eq!(map_bits(&rg2), map_bits(&rexp2));
        });

        // Resource plan reports zero context_init when max_threads forces serial.
        let q1 = ResourceQuery::new(FrameSpec::from_frame(&rf)).with_max_threads(NonZeroUsize::MIN);
        let p1 = metric.plan_resources(&q1).unwrap();
        assert_eq!(p1.max_scaling_threads(), 1);
        assert_eq!(p1.context_init(), MemoryFootprint::ZERO);
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn max_threads_one_and_two_never_initialize_rayon_pool() {
    use core::num::NonZeroUsize;
    const CHILD_ENV: &str = "BUTTERAUGLI_MAX_THREADS_CHILD";
    if let Ok(cap_str) = std::env::var(CHILD_ENV) {
        let cap: usize = cap_str.parse().unwrap();
        let read_threads = || -> usize {
            std::fs::read_to_string("/proc/self/status")
                .unwrap()
                .lines()
                .find_map(|l| l.strip_prefix("Threads:"))
                .unwrap()
                .trim()
                .parse()
                .unwrap()
        };
        let (w, h) = (128u32, 128u32);
        let r = pixels(w as usize, h as usize, 0);
        let c = pixels(w as usize, h as usize, 5);
        let (rf, cf) = (frame(&r, w, h), frame(&c, w, h));
        let before = read_threads();
        let mut metric = ButteraugliMetric::new();
        let opts = EvalOpts::new().with_max_threads(NonZeroUsize::new(cap).unwrap());
        let out = metric.evaluate(&rf, &cf, opts).unwrap();
        assert!(out.primary_score().unwrap().value.is_finite());
        let after = read_threads();
        let spawned = after.saturating_sub(before);
        assert!(
            spawned <= cap,
            "ButteraugliMetric with max_threads({cap}) spawned {spawned} extra thread(s) (before={before}, after={after})"
        );
        let avail = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
        if cap == 1 || avail > cap {
            assert_eq!(
                after, before,
                "ButteraugliMetric with max_threads({cap}) initialized Rayon pool (before={before}, after={after}, avail={avail})"
            );
        }
        return;
    }
    let exe = std::env::current_exe().unwrap();
    for cap in [1usize, 2] {
        let output = std::process::Command::new(&exe)
            .args([
                "--exact",
                "max_threads_one_and_two_never_initialize_rayon_pool",
                "--test-threads=1",
            ])
            .env_remove("RAYON_NUM_THREADS")
            .env(CHILD_ENV, cap.to_string())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "child process (cap={cap}) failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
