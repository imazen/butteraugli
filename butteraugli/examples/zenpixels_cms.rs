//! Convert arbitrary `zenpixels` frames (for example Display P3 / ICC-tagged
//! `RGBA16`) to linear BT.709 `RGBF32` with `zenpixels-convert` (`cms-lcms`)
//! before scoring with the `zenpsy` [`ButteraugliMetric`] adapter.
//!
//! Run with default features + `zenpsy`, or without `imgref`/`rgb`:
//!
//! ```text
//! cargo run -p butteraugli --example zenpixels_cms --no-default-features --features zenpsy
//! ```

use std::sync::Arc;

use butteraugli::ButteraugliMetric;
use butteraugli::zenpsy_api::{EvalOpts, Evaluation, FrameView, Metric};
use zenpixels_convert::icc_profiles;
use zenpixels_convert::{
    AlphaMode, AlphaPolicy, Color, ColorServices, ColorSpace, ConvertExt, ConvertPolicy, Lcms,
    PixelBuf, PixelFormat, PixelView, Primaries, RenderingIntent, SampleLayout, Transfer, formats,
};

/// Refuse frames whose colour space is untagged or unknown instead of silently
/// guessing sRGB/BT.709.
fn require_known_color(color: &ColorSpace) -> Result<(), &'static str> {
    match color {
        ColorSpace::Untagged { .. } => Err("refusing untagged frame: declare a color space"),
        ColorSpace::Rgb {
            primaries,
            transfer,
            ..
        } if matches!(primaries, Primaries::Unknown) || matches!(transfer, Transfer::Unknown) => {
            Err("refusing RGB frame with unknown primaries or transfer")
        }
        ColorSpace::RgbCustom { transfer, .. } | ColorSpace::Gray { transfer, .. }
            if matches!(transfer, Transfer::Unknown) =>
        {
            Err("refusing frame with unknown transfer function")
        }
        ColorSpace::Cmyk { icc: None, .. } => Err("refusing CMYK frame without an ICC profile"),
        _ => Ok(()),
    }
}

/// Convert any colour-tagged `zenpixels` view to linear BT.709 `RGBF32` using
/// an explicit CMS backend (`Lcms`) and linear-light alpha compositing.
fn to_linear_bt709(
    view: &PixelView<'_>,
    cms_policy: &ConvertPolicy,
    matte_policy: &ConvertPolicy,
) -> Result<PixelBuf, Box<dyn std::error::Error>> {
    require_known_color(view.format().color())?;
    if view.format().color().alpha() != AlphaMode::None {
        // Step 1: CMS-convert colour channels to linear BT.709 keeping alpha.
        let linear_rgba = view.convert_to(&formats::RGBAF32_LINEAR, cms_policy)?;
        // Step 2: Composite alpha onto an explicit linear matte (Butteraugli is RGB-only).
        Ok(linear_rgba.convert_to(&formats::RGBF32_LINEAR, matte_policy)?)
    } else {
        Ok(view.convert_to(&formats::RGBF32_LINEAR, cms_policy)?)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (width, height) = (32u32, 32u32);

    // 1. Configure `zenpixels-convert` with the pure-Rust `Lcms` CMS backend.
    //    `with_icc_substitution(false)` ensures ICC profiles are always
    //    evaluated by CMS rather than substituted or silently ignored.
    let services = ColorServices::with_cms_binding(Lcms::binding());
    let cms_policy = ConvertPolicy::working_linear()
        .with_color_services(&services)
        .with_icc_substitution(false);
    let matte_policy =
        ConvertPolicy::working_linear().with_alpha(AlphaPolicy::CompositeOnto(Color::BLACK));

    // 2. Always refuse untagged / unknown colour spaces up front.
    let untagged_fmt = PixelFormat::new(
        SampleLayout::RGBA16,
        ColorSpace::untagged(4, AlphaMode::Straight),
    )?;
    let untagged = PixelBuf::from_typed(
        vec![32768u16; (width * height * 4) as usize],
        width,
        height,
        untagged_fmt,
    )?;
    assert!(
        to_linear_bt709(&untagged.as_view(), &cms_policy, &matte_policy).is_err(),
        "untagged frames must be refused"
    );

    // 3. Build two Display P3 ICC-tagged 16-bit RGBA frames (reference +
    //    slightly distorted).
    let p3_icc = ColorSpace::from_icc(
        Arc::from(icc_profiles::DISPLAY_P3_V4),
        AlphaMode::Straight,
        RenderingIntent::RelativeColorimetric,
    )?;
    let p3_rgba16 = PixelFormat::new(SampleLayout::RGBA16, p3_icc)?;

    let mut ref_samples = Vec::with_capacity((width * height * 4) as usize);
    let mut dist_samples = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            let r = (x * 2048).min(65535) as u16;
            let g = (y * 2048).min(65535) as u16;
            let b = (((x + y) * 1024) % 65536) as u16;
            let a = 65535u16;
            ref_samples.extend_from_slice(&[r, g, b, a]);
            dist_samples.extend_from_slice(&[r.saturating_add(1536), g, b, a]);
        }
    }

    let ref_buf = PixelBuf::from_typed(ref_samples, width, height, p3_rgba16.clone())?;
    let dist_buf = PixelBuf::from_typed(dist_samples, width, height, p3_rgba16)?;

    // 4. CMS-convert both frames to linear BT.709 RGBF32 and score via zenpsy.
    let ref_linear = to_linear_bt709(&ref_buf.as_view(), &cms_policy, &matte_policy)?;
    let dist_linear = to_linear_bt709(&dist_buf.as_view(), &cms_policy, &matte_policy)?;

    let ref_frame = FrameView::Packed(ref_linear.as_view());
    let dist_frame = FrameView::Packed(dist_linear.as_view());

    let mut metric = ButteraugliMetric::new();
    let same = metric.evaluate(&ref_frame, &ref_frame, EvalOpts::new())?;
    let diff = metric.evaluate(&ref_frame, &dist_frame, EvalOpts::new())?;

    let same_max = same.scores().next().unwrap().value;
    let diff_scores: Vec<_> = diff.scores().collect();
    assert!(
        same_max < 1e-6,
        "identical frames must score ~0: {same_max}"
    );
    assert!(
        diff_scores[0].value > 0.0,
        "distorted frame must produce a positive butteraugli score"
    );
    println!(
        "Display P3 ICC RGBA16 -> linear BT.709 RGBF32: max={:.4}, pnorm3={:.4}",
        diff_scores[0].value, diff_scores[1].value
    );

    // 5. Opaque RGB ICC frames (no alpha channel) convert directly in one step.
    let p3_icc_rgb = ColorSpace::from_icc(
        Arc::from(icc_profiles::DISPLAY_P3_V4),
        AlphaMode::None,
        RenderingIntent::RelativeColorimetric,
    )?;
    let p3_rgb16 = PixelFormat::new(SampleLayout::RGB16, p3_icc_rgb)?;
    let rgb_buf = PixelBuf::from_typed(
        vec![24000u16; (width * height * 3) as usize],
        width,
        height,
        p3_rgb16,
    )?;
    let rgb_linear = to_linear_bt709(&rgb_buf.as_view(), &cms_policy, &matte_policy)?;
    let rgb_frame = FrameView::Packed(rgb_linear.as_view());
    let rgb_same = metric.evaluate(&rgb_frame, &rgb_frame, EvalOpts::new())?;
    assert!(rgb_same.scores().next().unwrap().value < 1e-6);
    Ok(())
}
