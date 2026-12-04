#![cfg(feature = "zenpsy")]
use butteraugli::{ButteraugliMetric, ButteraugliParams, ButteraugliReference, Img, Numerics};
use zenpsy_api::{
    zenpixels::{Orientation, PixelRect, PixelView, formats},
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
        let mut warm = metric.warm_reference(&rf, EvalOpts::new()).unwrap();
        assert!(warm.is_deterministic());
        for opts in [
            EvalOpts::new(),
            EvalOpts::new().with_native_map(),
            EvalOpts::new().with_map("diffmap"),
        ] {
            assert_eq!(values(&warm.evaluate(&cf, opts).unwrap()), expected);
            let mut calls = 0;
            warm.with_evaluation(&cf, opts, &mut |e| {
                calls += 1;
                assert_eq!(e.primary_score().unwrap().value.to_bits(), expected[0]);
                assert_eq!(e.primary_map().is_some(), opts.diagnostics());
                if let Some(m) = e.primary_map() {
                    for y in 0..25 {
                        assert_eq!(
                            m.values.row_as::<f32>(y).unwrap(),
                            native
                                .diffmap
                                .as_ref()
                                .unwrap()
                                .rows()
                                .nth(y as usize)
                                .unwrap()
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
fn ingress_refusals_and_consumer_error_preserve_kind_and_trace() {
    let r = pixels(16, 16, 0);
    let f = frame(&r, 16, 16);
    let metric = ButteraugliMetric::default();
    let oriented = FrameView::Packed(
        PixelView::new(&r, 16, 16, 48, &formats::RGB8_SRGB)
            .unwrap()
            .with_orientation(Orientation::Rotate90),
    );
    assert_eq!(
        metric
            .warm_reference(&oriented, EvalOpts::new())
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::UnsupportedInput
    );
    assert_eq!(
        metric
            .warm_reference(&f, EvalOpts::new().with_map("other"))
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::NoMap
    );
    assert_eq!(
        metric
            .warm_reference(&f, EvalOpts::new().with_max_pixels(255))
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::Resource
    );
    let mut warm = metric.warm_reference(&f, EvalOpts::new()).unwrap();
    let mut calls = 0;
    let err = warm
        .with_evaluation(&f, EvalOpts::new().with_native_map(), &mut |_| {
            calls += 1;
            Err(whereat::at(
                MetricError::new(ErrorKind::Resource).with_message("consumer marker"),
            ))
        })
        .unwrap_err();
    assert_eq!(calls, 1);
    assert_eq!(err.error().kind(), ErrorKind::Resource);
    assert!(format!("{err:?}").contains("consumer marker"));
    assert!(warm.evaluate(&f, EvalOpts::new()).is_ok());
}
#[test]
fn preparation_is_owned_static_and_memory_matches_native_cache() {
    fn owned() -> impl WarmReference<Output = helpers::Assessment> + 'static {
        let r = pixels(16, 16, 0);
        ButteraugliMetric::default()
            .warm_reference(&frame(&r, 16, 16), EvalOpts::new())
            .unwrap()
    }
    let r = pixels(16, 16, 0);
    let mut warm = owned();
    warm.evaluate(&frame(&r, 16, 16), EvalOpts::new()).unwrap();
    let expected =
        ButteraugliReference::estimated_reference_bytes(16, 16, &ButteraugliParams::default());
    let memory = ButteraugliMetric::default()
        .reference_memory(16, 16)
        .unwrap();
    assert!(memory.persistent_bytes > expected as u64);
    assert!(
        ButteraugliMetric::default()
            .reference_memory(u32::MAX, u32::MAX)
            .is_none()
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
