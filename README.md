# <img src="https://raw.githubusercontent.com/imazen/butteraugli/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> butteraugli

<!-- crates.io:skip-start -->
[![CI](https://img.shields.io/github/actions/workflow/status/imazen/butteraugli/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/butteraugli/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/butteraugli?style=flat-square)](https://crates.io/crates/butteraugli)
[![docs.rs](https://img.shields.io/docsrs/butteraugli/latest?style=flat-square)](https://docs.rs/butteraugli/latest/butteraugli/)
[![deps.rs](https://deps.rs/crate/butteraugli/latest/status.svg?style=flat-square)](https://deps.rs/crate/butteraugli)
[![MSRV](https://img.shields.io/badge/MSRV-1.89-52525b?style=flat-square)](https://github.com/imazen/butteraugli/blob/main/Cargo.toml)
[![codecov](https://img.shields.io/codecov/c/github/imazen/butteraugli/main?style=flat-square)](https://codecov.io/gh/imazen/butteraugli)
[![crates.io dependents](https://img.shields.io/crates/dependents/butteraugli?style=flat-square)](https://crates.io/crates/butteraugli/reverse_dependencies)
[![crates.io downloads](https://img.shields.io/crates/d/butteraugli?style=flat-square)](https://crates.io/crates/butteraugli)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/butteraugli-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/butteraugli-light.svg">
    <img alt="Imazen-Supported butteraugli spec plate" src="https://www.imazen.io/badges/butteraugli.svg">
  </picture>
</a>

Butteraugli scores how different two images look to a human, as a Pure safe-Rust (`#![forbid(unsafe_code)]`) port of [libjxl](https://github.com/libjxl/libjxl)'s metric (no C dependencies; AVX-512, AVX2, NEON and WASM SIMD chosen at runtime). `0.0` means identical, below `1.0` is good, and above `2.0` is a visible difference; scores match libjxl's `butteraugli_main` to within FMA rounding.

## Quick start

Add `butteraugli = "0.10"` (default features: `rayon`, `avx512`, `imgref`). **One-shot compare** of two sRGB images:
```rust
use butteraugli::{butteraugli, ButteraugliParams, Img, RGB8};
let (w, h) = (8, 8);
let reference = Img::new(vec![RGB8::new(128, 128, 128); w * h], w, h);
let distorted = Img::new(vec![RGB8::new(128, 128, 128); w * h], w, h);
let res = butteraugli(reference.as_ref(), distorted.as_ref(), &ButteraugliParams::default())?;
println!("max={:.4} pnorm3={:.4}", res.score, res.pnorm_3);
```

**Reusable reference** for many candidates (packed `&[u8]` sRGB; also works with `default-features = false`):
```rust
use butteraugli::{ButteraugliParams, ButteraugliReference};
let (w, h) = (8, 8);
let ref_rgb = vec![128u8; w * h * 3];
let reference = ButteraugliReference::new(&ref_rgb, w, h, ButteraugliParams::default())?;
for candidate in [&ref_rgb] {
    let res = reference.compare(candidate)?;
    println!("max={:.4} pnorm3={:.4}", res.score, res.pnorm_3);
}
```

**With `zenpixels`** (enable feature `zenpsy`; works with or without `imgref`):
```rust
use butteraugli::zenpsy_api::zenpixels::{PixelView, formats};
use butteraugli::zenpsy_api::{EvalOpts, Evaluation, FrameView, score};
use butteraugli::ButteraugliMetric;
let rgb = vec![128u8; 8 * 8 * 3];
let frame = FrameView::from(PixelView::from_bytes(&rgb, 8, 8, &formats::RGB8_SRGB)?);
let eval = score(&mut ButteraugliMetric::new(), &frame, &frame, EvalOpts::new())?;
println!("max={:.4}", eval.primary_score().unwrap().value);
```
For the generic metric API (`prepare_reference`, `EvalOpts`, maps, cancellation, and `zenpixels-convert` CMS conversion), see the [`zenpsy-api` docs](https://docs.rs/zenpsy-api) and [guide](https://github.com/imazen/zenpixels/blob/main/zenpsy-api/README.md). **CLI:** `cargo install butteraugli-cli && butteraugli original.png compressed.jpg` ([`butteraugli-cli`](https://github.com/imazen/butteraugli/tree/main/butteraugli-cli)).

## Options reference

| Setting / item | Default | Purpose |
|---|---|---|
| `with_intensity_target` / `with_hf_asymmetry` / `with_xmul` | `80.0` / `1.0` / `1.0` | Linear `1.0` nits (raise for HDR); penalize HF ringing > blur (`> 1.0`); scale X weight |
| `with_numerics` / `with_single_resolution` / `with_compute_diffmap` | `Fast` / `false` / `false` | `LibjxlExact` matches libjxl v0.12 op order (FIR); skip half-scale; retain diffmap |
| `with_scratch_cache_bytes` / threading | `None` (≤256 MiB) / rayon | Idle scratch budget per reference (`0` off); `RAYON_NUM_THREADS` or `zenpsy` `max_threads` |
| `ButteraugliResult` | — | `score` (`max_norm()`), `pnorm_3`, `pnorm(p)`, `diffmap_data()` / `into_diffmap_vec()` (+ `diffmap` with `imgref`) |
| Feature `imgref` | **on** | Optional `imgref`/`rgb` wrappers & re-exports; drop via `default-features = false` |
| Feature `rayon` | **on** | Multi-threaded blur and Malta passes |
| Feature `avx512` | **on** | AVX-512 runtime dispatch when CPU supports it |
| Feature `linear-planes` | off | Typed strided planar linear-light `f32` `Scorer` (no interleave step) |
| Feature `jxl-xyb` | off | Fast analytic ISO/IEC 18181-1 XYB bridge (default opsin only, no CMS, within `2e-4` score) |
| Feature `zenpsy` | off | `zenpsy-api` 0.1.3 / `zenpixels` 0.6 metric adapter (`ButteraugliMetric`; CMS via `zenpixels-convert`) |
| Feature `iir-blur` | off | O(N) recursive Gaussian (faster off AVX-512; **not** libjxl score-parity) |

## More documentation

- **[Scoring images](https://github.com/imazen/butteraugli/blob/main/docs/SCORING.md)** — input formats (sRGB, linear, flat bytes, stride, RGBA), HDR scaling, diffmaps & p-norms, ICC colour management with `zenpixels-convert` (`cms-lcms`), errors, and CLI flags.
- **[Encoders & repeated scoring](https://github.com/imazen/butteraugli/blob/main/docs/ENCODERS.md)** — `ButteraugliReference`, `linear-planes`, `jxl-xyb`, strip mode, parent-cache regions, `zenpsy`, cancellation (`enough::Stop`), and progress (`how-far::Pulse`).
- **[Accuracy & parity](https://github.com/imazen/butteraugli/blob/main/docs/ACCURACY.md)** — C++ libjxl `butteraugli_main` validation, `Numerics::LibjxlExact`, C++ API/ICC comparison, and Butteraugli vs JPEG XL XYB.
- **[Performance & memory](https://github.com/imazen/butteraugli/blob/main/docs/PERFORMANCE.md)** — libjxl C++ benchmarks, runtime SIMD tiers, scratch-cache tuning, RAM estimates, and threading.
- **[Migration (0.9 → 0.10)](https://github.com/imazen/butteraugli/blob/main/docs/MIGRATION_0.10.md)** · **[Changelog](https://github.com/imazen/butteraugli/blob/main/CHANGELOG.md)** — breaking changes (including optional `imgref`) and release history.

## License & Support

**Imazen-Supported:** Tier 1 — Core Production · **API (Semver):** Settled

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Need our dual-licensed `zen*` codecs or imaging servers in closed-source or SaaS projects? One [All Products Pack](https://www.imazen.io/pricing) commercial-permissive license covers all of them (starting at $1 for qualifying startups/OSS).

[BSD-3-Clause](https://github.com/imazen/butteraugli/blob/main/LICENSE) (same as upstream [libjxl](https://github.com/libjxl/libjxl); Copyright the JPEG XL Project Authors). With thanks to Jyrki Alakuijala, the JPEG XL / libjxl authors, and Cloudinary (CID22 3-norm). Developed with Claude (Anthropic) and validated against C++ libjxl `butteraugli_main`.

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · **butteraugli** · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
