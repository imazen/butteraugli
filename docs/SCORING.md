# Scoring Images

How butteraugli scores image pairs, what pixel formats and color spaces it
accepts, how to color-manage ICC/wide-gamut `zenpixels` frames, and how to read
scores, p-norms, diffmaps, and CLI output.

## What is butteraugli?

Butteraugli estimates the perceived difference between two images using a model
of human vision. Unlike pixel-wise metrics (PSNR, MSE), it accounts for:

- **Opsin dynamics**: photosensitive chemical responses in the retina
- **XYB color space**: a hybrid opponent / trichromatic representation
- **Visual masking**: how image features hide or reveal differences
- **Multi-scale analysis**: UHF, HF, MF, and LF frequency bands

### Quality thresholds

| Score | Interpretation |
|-------|----------------|
| `< 1.0` | Images appear identical to most viewers (`BUTTERAUGLI_GOOD`) |
| `1.0 – 2.0` | Subtle differences may be noticeable |
| `> 2.0` | Visible differences between images (`BUTTERAUGLI_BAD`) |

The score is the **max-norm** (worst-region, `p = ∞`) distance: `0.0` for
identical input, lower is better, unbounded above. Because it models absolute
luminance and a fixed pixels-per-degree, scores are **not** comparable across
different image resolutions.

## Input formats

| Entry point | Input type | Color space | Feature | Use case |
|-------------|------------|-------------|---------|----------|
| `butteraugli` | `ImgRef<RGB8>` | sRGB (gamma-encoded) | `imgref` *(default)* | Standard 8-bit images |
| `butteraugli_linear` | `ImgRef<RGB<f32>>` | Linear BT.709 RGB | `imgref` *(default)* | HDR, 16-bit, float pipelines |
| `ButteraugliReference::new` / `compare` | `&[u8]` | sRGB (gamma-encoded) | always | Flat RGB slices, `default-features = false` |
| `ButteraugliReference::new_linear` / `new_linear_planar` | `&[f32]` | Linear BT.709 RGB | always | Flat or strided planar f32, `default-features = false` |

The `ImgRef` one-shot APIs support stride (padding) and reflect (mirror)-pad
images smaller than 8×8 (down to 1×1) up to butteraugli's 8×8 floor, cropping
the diffmap back to the input size. `ButteraugliReference` and the strip APIs
require at least 8×8.

For planar linear-light `f32` (`linear-planes`) or standard ISO/IEC 18181-1 XYB
(`jxl-xyb`), see [Encoders and Repeated Scoring](ENCODERS.md).

## Scaling contract and HDR

Linear `1.0` maps to `intensity_target` nits (default `80.0` — the SDR
convention used by libjxl's `butteraugli_main`). Values above `1.0` are accepted
and map proportionally above `intensity_target`.

For HDR content, scale your linear data so `1.0` is the mastering/display peak
and set `.with_intensity_target(peak_nits)`. The sRGB `u8` path decodes with
the sRGB EOTF to linear before the same scaling. Post-matrix opsin absorbances
are clamped to libjxl's positive minimum biases (raw negative RGB inputs are not
individually clamped to `0.0`); NaN/Inf inputs are rejected with
`ButteraugliError::NonFiniteResult`.

## From a flat `Vec<u8>` of RGB bytes

If you want zero `imgref`/`rgb` dependencies (`default-features = false`), pass
flat `&[u8]` slices directly to `ButteraugliReference::new` and `compare`. With
the default `imgref` feature, convert packed RGB bytes into `RGB8` pixels and
wrap them with `Img::new`:

```rust
use butteraugli::{butteraugli, ButteraugliParams, Img, RGB8};

// `orig` and `dist` are `&[u8]`, row-major, exactly `width * height * 3` bytes.
fn score(
    orig: &[u8],
    dist: &[u8],
    width: usize,
    height: usize,
) -> Result<f64, butteraugli::ButteraugliError> {
    let to_pixels = |bytes: &[u8]| -> Vec<RGB8> {
        bytes
            .chunks_exact(3)
            .map(|px| RGB8::new(px[0], px[1], px[2]))
            .collect()
    };

    let img1 = Img::new(to_pixels(orig), width, height);
    let img2 = Img::new(to_pixels(dist), width, height);

    let result = butteraugli(img1.as_ref(), img2.as_ref(), &ButteraugliParams::default())?;
    Ok(result.score)
}
```

If your rows carry padding (a row stride larger than `width`), keep the flat
buffer and build a borrowed view with `ImgRef::new_stride(buf, width, height,
stride_in_pixels)` instead of copying into a packed `Vec` — the linear path has
a matching `ImgRef<RGB<f32>>` form. Both the sRGB and linear APIs walk stride
natively at no extra cost on the tightly-packed path.

### RGBA input

There is no RGBA entry point — butteraugli compares three color channels and
ignores alpha. If your buffer is 4 bytes per pixel, drop the alpha while
building pixels with `chunks_exact(4)`:

```rust
use butteraugli::RGB8;

let to_pixels = |bytes: &[u8]| -> Vec<RGB8> {
    bytes
        .chunks_exact(4) // RGBA in, RGB8 out
        .map(|px| RGB8::new(px[0], px[1], px[2]))
        .collect()
};
```

Using `chunks_exact(3)` on RGBA bytes does *not* fail — it silently misaligns
every pixel after the first and produces a meaningless score. Premultiplied
alpha is not unpremultiplied for you; convert to straight RGB or composite onto
an explicit matte first.

## Color-managed `zenpixels` frames (`zenpsy`)

> **ICC profiles:** `butteraugli` takes no runtime CMS dependency; raw byte and
> `imgref` entry points assume BT.709/sRGB (or linear BT.709). libjxl's
> `butteraugli_main` applies ICC profile and `gAMA`/`cHRM` transforms via its
> CMS before scoring. For ICC-tagged or wide-gamut inputs (Display P3, Adobe
> RGB, ProPhoto RGB, RGBA16, CMYK), convert to linear BT.709 `RGBF32` via
> `zenpixels-convert` (`cms-lcms`) first. Profiles are never silently ignored
> when using that path (and unknown or untagged colour spaces are refused up
> front).

With the `zenpsy` feature enabled, `ButteraugliMetric` accepts BT.709 sRGB
`RGB8` and linear BT.709 `RGBF32` frames and **refuses** ICC-tagged, wide-gamut,
alpha, or HDR inputs rather than silently misinterpreting them.

To score arbitrary `zenpixels` frames, explicitly **refuse untagged or unknown
colour spaces** and convert to linear BT.709 `RGBF32` via
[`zenpixels-convert`](https://crates.io/crates/zenpixels-convert) with the
pure-Rust `cms-lcms` backend first (compilable, CI-run example in
[`butteraugli/examples/zenpixels_cms.rs`](../butteraugli/examples/zenpixels_cms.rs)):

```toml
[dependencies]
butteraugli = { version = "0.10", default-features = false, features = ["rayon", "zenpsy"] }
zenpixels-convert = { version = "0.6", features = ["cms-lcms"] }
```

```rust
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
        ColorSpace::Rgb { primaries, transfer, .. }
            if matches!(primaries, Primaries::Unknown) || matches!(transfer, Transfer::Unknown) =>
        {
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

// Configure real CMS evaluation via pure-Rust `Lcms` (`with_icc_substitution(false)`
// ensures ICC profiles are never substituted or silently ignored).
let services = ColorServices::with_cms_binding(Lcms::binding());
let cms_policy = ConvertPolicy::working_linear()
    .with_color_services(&services)
    .with_icc_substitution(false);
let matte_policy =
    ConvertPolicy::working_linear().with_alpha(AlphaPolicy::CompositeOnto(Color::BLACK));

// Example: Display P3 ICC-tagged 16-bit RGBA frames.
let p3_icc = ColorSpace::from_icc(
    Arc::from(icc_profiles::DISPLAY_P3_V4),
    AlphaMode::Straight,
    RenderingIntent::RelativeColorimetric,
)?;
let fmt = PixelFormat::new(SampleLayout::RGBA16, p3_icc)?;
let ref_buf = PixelBuf::from_typed(ref_rgba16, width, height, fmt.clone())?;
let dist_buf = PixelBuf::from_typed(dist_rgba16, width, height, fmt)?;

let ref_linear = to_linear_bt709(&ref_buf.as_view(), &cms_policy, &matte_policy)?;
let dist_linear = to_linear_bt709(&dist_buf.as_view(), &cms_policy, &matte_policy)?;

let mut metric = ButteraugliMetric::new();
let out = metric.evaluate(
    &FrameView::Packed(ref_linear.as_view()),
    &FrameView::Packed(dist_linear.as_view()),
    EvalOpts::new(),
)?;
println!("butteraugli max: {:.4}", out.scores().next().unwrap().value);
```

## Difference maps and aggregations

`result.score` is the **max-norm** distance — the historical butteraugli score
behind the `< 1.0 = good`, `> 2.0 = bad` thresholds. `result.pnorm_3` is the
libjxl 3-norm aggregation reported by `butteraugli_main --pnorm` and used in the
Cloudinary CID22 paper — useful for codec rate-distortion sweeps where averaging
tail and bulk distortion is more informative than max alone. Both are produced
in a single fused reduction pass and available regardless of whether
`compute_diffmap` was enabled (no extra allocation).

```rust
let params = ButteraugliParams::default().with_compute_diffmap(true);
let result = butteraugli(img1.as_ref(), img2.as_ref(), &params)?;

println!("max-norm:  {:.4}", result.score);     // or result.max_norm()
println!("3-norm:    {:.4}", result.pnorm_3);
println!("p=4 norm:  {:?}", result.pnorm(4.0)); // requires compute_diffmap = true

if let Some(diffmap) = result.diffmap_data() {
    let max_diff = diffmap.iter().fold(0.0f32, |a, &b| a.max(b));
    println!("Maximum local difference: {:.4}", max_diff);
}
```

`result.diffmap_data()`, `result.diffmap_dimensions()`, and
`result.into_diffmap_vec()` work in all feature configurations (including
`default-features = false`). With the default-on `imgref` feature enabled,
`result.diffmap` also exposes `Option<ImgVec<f32>>` directly.

## Custom parameters

```rust
let params = ButteraugliParams::new()
    .with_hf_asymmetry(1.5)        // penalize artifacts > blur
    .with_intensity_target(250.0)  // HDR display (nits)
    .with_compute_diffmap(true);
```

- `with_intensity_target(f32)`: luminance in nits mapped to linear `1.0` (default `80.0`).
- `with_hf_asymmetry(f32)`: multiplier > `1.0` penalizes new HF artifacts more than blur (default `1.0`).
- `with_xmul(f32)`: multiplier on the X opponent channel (default `1.0`).
- `with_numerics(Numerics)`: `Numerics::Fast` (default) or `Numerics::LibjxlExact` (see [Accuracy and libjxl Parity](ACCURACY.md)).
- `with_single_resolution(bool)`: skip the half-resolution pyramid level (default `false` = multi-scale).
- `with_compute_diffmap(bool)`: retain per-pixel difference map (default `false` = score-only).
- `with_scratch_cache_bytes(usize)`: override idle scratch retention on `ButteraugliReference` (see [Performance and Memory](PERFORMANCE.md)).

## Errors and result types

Every fallible entry point returns `Result<ButteraugliResult, ButteraugliError>`.

`ButteraugliError` is `#[non_exhaustive]` and implements `Display`,
`std::error::Error`, and `how_far::AsStopReason`, so it slots into `?`,
`anyhow`, and `thiserror`. Its variants cover dimension mismatch, too-small
images/strips, buffer-size mismatch, dimension overflow, `NonFiniteResult` for
NaN/Inf pixels, `InvalidParameter` for out-of-range parameters or strip misuse,
and `Cancelled(enough::StopReason)` from cooperative cancellation tokens. Match
with a `_ => ...` arm.

`ButteraugliResult` (`#[non_exhaustive]`) carries:

| Field / method | Type | Meaning |
|----------------|------|---------|
| `score` | `f64` | Max-norm distance (`< 1.0` good, `> 2.0` bad). |
| `max_norm()` | `f64` | Same value as `score`, named for unambiguous call sites. |
| `pnorm_3` | `f64` | libjxl 3-norm aggregation (`butteraugli_main --pnorm`). Always populated. |
| `pnorm(p)` | `f64 -> Option<f64>` | libjxl p-norm of the diffmap. `p == 3.0` reuses `pnorm_3`; other `p` requires `compute_diffmap`. |
| `diffmap_data()` | `Option<&[f32]>` | Tightly packed row-major difference map (`width * height`); available in all feature configs. |
| `diffmap_dimensions()` | `Option<(usize, usize)>` | `(width, height)` of the difference map, if present; available in all feature configs. |
| `into_diffmap_vec()` | `Option<Vec<f32>>` | Owned tightly packed difference map buffer; available in all feature configs. |
| `diffmap` | `Option<ImgVec<f32>>` | Per-pixel difference map (`imgref` feature, default); `Some` only when `compute_diffmap` was set. |

## Command-line tool

The [`butteraugli-cli`](../butteraugli-cli) crate installs a `butteraugli`
binary:

```bash
cargo install butteraugli-cli

# Compare two images (REFERENCE first, then DISTORTED; same dimensions required)
butteraugli original.png compressed.jpg
# Butteraugli score: 1.2345

butteraugli -q original.png compressed.jpg                    # add a quality rating
butteraugli --json original.png compressed.jpg                # machine-readable output (includes pnorm_3)
butteraugli --pnorm original.png compressed.jpg               # also print the libjxl 3-norm
butteraugli --diffmap diff.png original.png compressed.jpg    # save a heatmap
butteraugli --quiet original.png compressed.jpg               # just the number
butteraugli --intensity-target 250 hdr_a.png hdr_b.png        # HDR (display nits)
butteraugli --hf-asymmetry 1.5 original.png compressed.jpg    # penalize ringing > blur
butteraugli --help
```
