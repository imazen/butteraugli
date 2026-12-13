//! Verifies that the entire slice+stride API (plus `linear-planes`, `jxl-xyb`,
//! and `zenpsy` when enabled) compiles and works without `imgref` or `rgb`.

use butteraugli::{
    ButteraugliParams, ButteraugliReference, ButteraugliStripConfig, Numerics, srgb_to_linear,
};

fn pattern_srgb(w: usize, h: usize, delta: u8) -> Vec<u8> {
    (0..w * h)
        .flat_map(|i| {
            let (x, y) = (i % w, i / w);
            [
                ((x * 11 + y * 5) % 240) as u8 + delta,
                ((x * 3 + y * 13) % 240) as u8,
                ((x * 7 + y * 9) % 240) as u8,
            ]
        })
        .collect()
}

fn srgb_to_linear_vec(rgb: &[u8]) -> Vec<f32> {
    rgb.iter().map(|&v| srgb_to_linear(v)).collect()
}

fn deinterleave_strided(rgb: &[f32], w: usize, h: usize, stride: usize) -> [Vec<f32>; 3] {
    let mut planes = [
        vec![0.0f32; stride * h],
        vec![0.0f32; stride * h],
        vec![0.0f32; stride * h],
    ];
    for y in 0..h {
        for x in 0..w {
            let src = (y * w + x) * 3;
            let dst = y * stride + x;
            planes[0][dst] = rgb[src];
            planes[1][dst] = rgb[src + 1];
            planes[2][dst] = rgb[src + 2];
        }
    }
    planes
}

#[test]
fn slice_and_stride_api_full_roundtrip_without_imgref() {
    let (w, h, stride) = (32, 32, 40);
    let a = pattern_srgb(w, h, 0);
    let b = pattern_srgb(w, h, 9);
    let a_lin = srgb_to_linear_vec(&a);
    let b_lin = srgb_to_linear_vec(&b);
    let a_pl = deinterleave_strided(&a_lin, w, h, stride);
    let b_pl = deinterleave_strided(&b_lin, w, h, stride);

    for numerics in [Numerics::Fast, Numerics::LibjxlExact] {
        let params = ButteraugliParams::new()
            .with_numerics(numerics)
            .with_compute_diffmap(true);

        let srgb_ref = ButteraugliReference::new(&a, w, h, params.clone()).unwrap();
        let res_srgb = srgb_ref.compare(&b).unwrap();
        let res_stop = srgb_ref
            .compare_with_stop(&b, &butteraugli::enough::Unstoppable)
            .unwrap();
        assert_eq!(res_srgb.score.to_bits(), res_stop.score.to_bits());
        assert_eq!(res_srgb.pnorm_3.to_bits(), res_stop.pnorm_3.to_bits());
        assert_eq!(res_srgb.max_norm().to_bits(), res_srgb.score.to_bits());
        assert_eq!(res_srgb.diffmap_dimensions(), Some((w, h)));
        assert_eq!(res_srgb.diffmap_data().unwrap().len(), w * h);
        assert!(res_srgb.pnorm(3.0).is_some());
        assert!(res_srgb.pnorm(4.0).unwrap().is_finite());

        let strip = srgb_ref
            .compare_strip_with_config(&b, 16, ButteraugliStripConfig::default())
            .unwrap();
        assert_eq!(strip.diffmap_dimensions(), Some((w, h)));
        if !cfg!(feature = "iir-blur") || numerics == Numerics::LibjxlExact {
            assert_eq!(res_srgb.score.to_bits(), strip.score.to_bits());
        }

        let lin_ref = ButteraugliReference::new_linear(&a_lin, w, h, params.clone()).unwrap();
        let res_lin = lin_ref.compare_linear(&b_lin).unwrap();
        let res_lin_strip = lin_ref.compare_linear_strip(&b_lin, 16).unwrap();
        assert_eq!(res_lin_strip.diffmap_dimensions(), Some((w, h)));

        let pl_ref = ButteraugliReference::new_linear_planar(
            &a_pl[0],
            &a_pl[1],
            &a_pl[2],
            w,
            h,
            stride,
            params.clone(),
        )
        .unwrap();
        let res_pl = pl_ref
            .compare_linear_planar(&b_pl[0], &b_pl[1], &b_pl[2], stride)
            .unwrap();
        assert_eq!(res_lin.score.to_bits(), res_pl.score.to_bits());
        assert_eq!(res_lin.pnorm_3.to_bits(), res_pl.pnorm_3.to_bits());
        assert_eq!(res_lin.diffmap_data(), res_pl.diffmap_data());

        let mut buf = Vec::new();
        let (max_into, p3_into) = pl_ref
            .compare_linear_planar_into(&b_pl[0], &b_pl[1], &b_pl[2], stride, &mut buf)
            .unwrap();
        assert_eq!(max_into.to_bits(), res_pl.score.to_bits());
        assert_eq!(p3_into.to_bits(), res_pl.pnorm_3.to_bits());
        assert_eq!(res_pl.into_diffmap_vec().unwrap(), buf);
    }
}

#[cfg(feature = "linear-planes")]
#[test]
fn linear_planes_diffmap_accessors_without_imgref() {
    use butteraugli::linear_planes::{LinearPlanes, Scorer};

    let (w, h) = (32, 32);
    let a = srgb_to_linear_vec(&pattern_srgb(w, h, 0));
    let b = srgb_to_linear_vec(&pattern_srgb(w, h, 11));
    let ap = deinterleave_strided(&a, w, h, w);
    let bp = deinterleave_strided(&b, w, h, w);

    let rp = LinearPlanes::new(&ap[0], &ap[1], &ap[2], w, h).unwrap();
    let dp = LinearPlanes::new(&bp[0], &bp[1], &bp[2], w, h).unwrap();
    let scorer = Scorer::builder().with_diffmap(true).build(&rp).unwrap();
    let scores = scorer.score(&dp).unwrap();
    assert!(scores.max_norm > 0.0);
    assert_eq!(scores.diffmap_dimensions(), Some((w, h)));
    let slice_copy = scores.diffmap_data().unwrap().to_vec();
    assert_eq!(slice_copy.len(), w * h);
    assert_eq!(scores.into_diffmap_vec().unwrap(), slice_copy);
}

#[cfg(feature = "jxl-xyb")]
#[test]
fn jxl_xyb_works_without_imgref() {
    use butteraugli::jxl_xyb::JxlXyb;

    let (w, h) = (16, 16);
    let p = vec![0.0f32; w * h];
    let q = vec![0.01f32; w * h];
    let a = JxlXyb::with_stride([&p, &p, &p], w, h, w, 255.0).unwrap();
    let b = JxlXyb::with_stride([&q, &p, &p], w, h, w, 255.0).unwrap();
    let params = ButteraugliParams::default().with_compute_diffmap(true);
    let reference = ButteraugliReference::new_jxl_xyb(&a, params).unwrap();
    let res = reference.compare_jxl_xyb(&b).unwrap();
    assert!(res.score > 0.0);
    assert_eq!(res.diffmap_dimensions(), Some((w, h)));
    assert_eq!(res.diffmap_data().unwrap().len(), w * h);
}

#[cfg(feature = "zenpsy")]
#[test]
fn zenpsy_adapter_works_without_imgref() {
    use butteraugli::ButteraugliMetric;
    use butteraugli::zenpsy_api::zenpixels::{PixelView, formats};
    use butteraugli::zenpsy_api::{EvalOpts, Evaluation, FrameView, Metric};

    let (w, h) = (32u32, 32u32);
    let a = pattern_srgb(w as usize, h as usize, 0);
    let b = pattern_srgb(w as usize, h as usize, 7);
    let rf =
        FrameView::Packed(PixelView::new(&a, w, h, w as usize * 3, &formats::RGB8_SRGB).unwrap());
    let cf =
        FrameView::Packed(PixelView::new(&b, w, h, w as usize * 3, &formats::RGB8_SRGB).unwrap());
    let mut metric = ButteraugliMetric::new();
    let out = metric
        .evaluate(&rf, &cf, EvalOpts::new().with_native_map())
        .unwrap();
    assert!(out.scores().next().unwrap().value > 0.0);
    assert_eq!(out.maps().count(), 1);
}
