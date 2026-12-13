# Accuracy and libjxl Parity

How this crate's scores compare against C++ libjxl `butteraugli_main`, when to
select `Numerics::LibjxlExact`, how ICC profiles and XYB inputs behave, and how
the API compares with C++ libjxl.

## Validation against C++ libjxl

Validated against libjxl's `butteraugli_main` on sRGB photographs (no ICC
profiles or `gAMA`/`cHRM` chunks) across multiple sizes and JPEG quality levels.
The `tests/reference_parity.rs` suite gates every commit against a corpus of
>100 reference cases; representative samples:

| Image | Size | Quality | C++ libjxl | Rust | Relative diff |
|-------|------|---------|-----------|------|--------------|
| baby | 576×576 | Q75 | 3.0873 | 3.0873 | 0.0000% |
| bulb | 576×576 | Q75 | 2.3174 | 2.3174 | 0.0003% |
| city | 576×576 | Q75 | 3.8511 | 3.8511 | 0.0000% |
| guitar | 576×576 | Q75 | 6.5399 | 6.5399 | 0.0000% |
| photo A | 1024×1024 | Q25 | 11.3686 | 11.3686 | 0.0000% |
| photo A | 1024×1024 | Q50 | 4.9663 | 4.9663 | 0.0000% |
| photo A | 1024×1024 | Q90 | 1.8161 | 1.8161 | 0.0007% |
| photo B | 1024×1024 | Q75 | 2.9628 | 2.9628 | 0.0003% |
| photo C | 1024×1024 | Q50 | 3.1502 | 3.1502 | 0.0000% |
| photo D | 1022×818 | Q50 | 5.4199 | 5.4199 | 0.0000% |

**All test pairs: `< 0.001%` relative difference vs libjxl `butteraugli_main`.**
Residual differences are FMA rounding noise from hardware fused multiply-add
instructions.

## Numerical mode (`Numerics::Fast` vs `Numerics::LibjxlExact`)

`Numerics::Fast` is the default. For strict numerical comparisons against
libjxl v0.12, select
`ButteraugliParams::new().with_numerics(Numerics::LibjxlExact)` (or
`linear_planes::ScorerBuilder::with_numerics`).

`Numerics::LibjxlExact` uses the pinned AVX2 oracle's operation order on every
SIMD tier and always uses FIR filtering, including when the `iir-blur` feature
is enabled. It costs more CPU time, and last bits can still differ from C++.
See [`benchmarks/libjxl-exact.md`](../benchmarks/libjxl-exact.md) for measured
parity and timing.

### Optional `iir-blur` feature

`iir-blur` switches the default `Numerics::Fast` Gaussian blur from FIR
convolution to an O(N) recursive Gaussian. It is faster on non-AVX-512 hardware
but is **not** score-parity with libjxl (and strip mode loses FIR finite-support
interior exactness), so it is off by default.

## ICC profiles and colour management

`butteraugli` takes no runtime CMS dependency; raw byte and `imgref` entry
points assume BT.709/sRGB (or linear BT.709). libjxl's `butteraugli_main`
applies ICC profile and `gAMA`/`cHRM` transforms via its CMS before scoring.

For ICC-tagged or wide-gamut inputs (Display P3, Adobe RGB, ProPhoto RGB,
RGBA16, CMYK), convert to linear BT.709 `RGBF32` via `zenpixels-convert`
(`cms-lcms`) first — see
[Color-managed `zenpixels` frames](SCORING.md#color-managed-zenpixels-frames-zenpsy).
Profiles are never silently ignored when using that path (and unknown or
untagged colour spaces are refused up front).

## API comparison with C++ libjxl

| Feature | C++ butteraugli | This crate |
|---------|-----------------|------------|
| Input format | Linear RGB float | sRGB u8 or linear RGB f32 (plus `zenpixels` via `zenpsy`) |
| Color space | Linear RGB only | sRGB (auto-converted) or linear BT.709 |
| ICC profiles | CMS transforms to linear sRGB | Convert via `zenpixels-convert` (CMS) first — profiles are never silently ignored on that path (core crate has no CMS dep) |
| Channel layout | Planar | Slice+stride planar/interleaved always; optional `imgref` (`default` feature) and `zenpsy` |
| Stride support | Manual | Built-in via `ButteraugliReference::*_planar` / `LinearPlanes::with_stride` (always) and `ImgRef::new_stride()` (`imgref` feature) |

## XYB note

Butteraugli's internal "XYB" is **not** the same color space as JPEG XL / jpegli
XYB. Key differences:

- **Matrix coefficients**: different opsin absorbance weights (e.g. row 2 is
  `[0.02, 0.02, 0.205]` vs jpegli's `[0.243, 0.205, 0.552]`).
- **Nonlinearity**: log-based Gamma function (`FastLog2f`), not cube root.
- **Dynamic adaptation**: blurs the input, computes per-pixel sensitivity
  ratios, and modulates the opsin-transformed signal — jpegli XYB has no
  equivalent step.
- **Biases**: large additive biases (`~1.76, ~1.76, ~12.23`) vs jpegli's small
  bias (`~0.0038`).

Provide RGB input unless using the opt-in `jxl-xyb` feature. `jxl-xyb` is a
**fast analytic bridge** from standard ISO/IEC 18181-1 XYB (default opsin matrix
and bias only, libjxl `opsin_params.h` constants, no CMS): it reconstructs raw
Butteraugli absorbances algebraically, then applies dynamic adaptation. It is
**not bit-identical** to `XYB -> linear RGB -> butteraugli` (within `2e-4` on
score and `pnorm_3`, and `2e-3` on diffmap pixels per its test), and it refuses
custom opsin matrices, quantized/scaled encoder XYB (undo encoder scaling
first), and `Numerics::LibjxlExact`.

## References

- [JPEG XL reference implementation (libjxl)](https://github.com/libjxl/libjxl) — canonical source for butteraugli
- [Original google/butteraugli repository](https://github.com/google/butteraugli) (archived)

This crate ports from libjxl's `lib/extras/butteraugli.cc`, where butteraugli
development continued after the original `google/butteraugli` repository was
archived. Scores are validated against libjxl's `butteraugli_main`, not the
archived standalone version. With deep thanks to Jyrki Alakuijala and the JPEG
XL / libjxl authors at Google, and to Cloudinary, whose CID22 work popularized
the 3-norm aggregation.
