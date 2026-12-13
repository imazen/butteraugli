//! Contract tests for `ButteraugliParams::compute_diffmap` on the warm-reference
//! `ButteraugliReference::compare*` methods.
//!
//! Since 0.10.0 every `ButteraugliResult`-returning compare method honours the
//! documented contract: `compute_diffmap = false` returns `diffmap: None` and
//! skips the full-resolution diffmap allocation, with scores bit-identical to
//! the `compute_diffmap = true` call. The map-producing buffer-recycling and
//! lending variants (`compare_linear_planar_into`, `compare_linear_planes_with*`,
//! region lending) always produce a map by design and are out of scope here.
#![cfg(not(feature = "iir-blur"))]

use butteraugli::{ButteraugliParams, ButteraugliReference, Numerics};
#[cfg(feature = "imgref")]
use butteraugli::{Img, RGB8};

/// Deterministic structured input pair (LCG noise over a gradient — flat or
/// pure-noise inputs give degenerate diffs).
fn pair_bytes(w: usize, h: usize) -> (Vec<u8>, Vec<u8>) {
    let mut a = Vec::with_capacity(w * h * 3);
    let mut b = Vec::with_capacity(w * h * 3);
    let mut state = 0x9e3779b97f4a7c15_u64;
    for i in 0..w * h * 3 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let noise = (state >> 33) as u8;
        let grad = ((i / 3) % w) as u8;
        a.push(grad.wrapping_add(noise / 8));
        b.push(grad.wrapping_add(noise / 8).wrapping_add((i % 7) as u8));
    }
    (a, b)
}

fn linear_of(rgb: &[u8]) -> Vec<f32> {
    rgb.iter()
        .map(|&v| {
            let s = f32::from(v) / 255.0;
            if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        })
        .collect()
}

fn planar_of(linear: &[f32], w: usize, h: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (mut r, mut g, mut b) = (
        Vec::with_capacity(w * h),
        Vec::with_capacity(w * h),
        Vec::with_capacity(w * h),
    );
    for px in linear.as_chunks::<3>().0 {
        r.push(px[0]);
        g.push(px[1]);
        b.push(px[2]);
    }
    (r, g, b)
}

#[cfg(feature = "imgref")]
fn pixels_of(rgb: &[u8]) -> Vec<RGB8> {
    rgb.as_chunks::<3>()
        .0
        .iter()
        .map(|c| RGB8::new(c[0], c[1], c[2]))
        .collect()
}

fn params(numerics: Numerics, compute_diffmap: bool) -> ButteraugliParams {
    ButteraugliParams::new()
        .with_numerics(numerics)
        .with_compute_diffmap(compute_diffmap)
}

/// Every `ButteraugliResult`-returning compare method family, driven over both
/// `compute_diffmap` settings. Asserts the `None`/`Some` contract and
/// bit-identical scores between the two settings.
fn check_family(
    label: &str,
    compare: impl Fn(&ButteraugliReference) -> butteraugli::ButteraugliResult,
    reference: &ButteraugliReference,
    reference_off: &ButteraugliReference,
) {
    let on = compare(reference);
    let off = compare(reference_off);
    assert!(
        on.diffmap_data().is_some(),
        "{label}: compute_diffmap=true must yield Some(diffmap)"
    );
    assert!(
        off.diffmap_data().is_none(),
        "{label}: compute_diffmap=false must yield None"
    );
    assert_eq!(
        on.score.to_bits(),
        off.score.to_bits(),
        "{label}: score must be bit-identical across compute_diffmap settings"
    );
    assert_eq!(
        on.pnorm_3.to_bits(),
        off.pnorm_3.to_bits(),
        "{label}: pnorm_3 must be bit-identical across compute_diffmap settings"
    );
}

fn run_size(width: usize, height: usize) {
    for numerics in [Numerics::Fast, Numerics::LibjxlExact] {
        let (a, b) = pair_bytes(width, height);
        let linear_a = linear_of(&a);
        let linear_b = linear_of(&b);
        let (ar, ag, ab) = planar_of(&linear_a, width, height);
        let (br, bg, bb) = planar_of(&linear_b, width, height);

        // u8 sRGB reference for the interleaved families.
        let ref_on = ButteraugliReference::new(&a, width, height, params(numerics, true)).unwrap();
        let ref_off =
            ButteraugliReference::new(&a, width, height, params(numerics, false)).unwrap();

        check_family("compare", |r| r.compare(&b).unwrap(), &ref_on, &ref_off);
        check_family(
            "compare_with_stop",
            |r| {
                r.compare_with_stop(&b, &butteraugli::enough::Unstoppable)
                    .unwrap()
            },
            &ref_on,
            &ref_off,
        );
        #[cfg(feature = "imgref")]
        {
            let px_b = pixels_of(&b);
            check_family(
                "compare_srgb",
                |r| {
                    r.compare_srgb(Img::new(px_b.clone(), width, height).as_ref())
                        .unwrap()
                },
                &ref_on,
                &ref_off,
            );
        }

        // Linear interleaved reference.
        let lin_on =
            ButteraugliReference::new_linear(&linear_a, width, height, params(numerics, true))
                .unwrap();
        let lin_off =
            ButteraugliReference::new_linear(&linear_a, width, height, params(numerics, false))
                .unwrap();
        check_family(
            "compare_linear",
            |r| r.compare_linear(&linear_b).unwrap(),
            &lin_on,
            &lin_off,
        );
        #[cfg(feature = "imgref")]
        {
            let rgbf_b: Vec<butteraugli::RGB<f32>> = linear_b
                .as_chunks::<3>()
                .0
                .iter()
                .map(|c| butteraugli::RGB::new(c[0], c[1], c[2]))
                .collect();
            check_family(
                "compare_linear_imgref",
                |r| {
                    r.compare_linear_imgref(Img::new(rgbf_b.clone(), width, height).as_ref())
                        .unwrap()
                },
                &lin_on,
                &lin_off,
            );
        }

        // Planar reference: tight stride and a padded stride variant.
        for stride in [width, width + 3] {
            let pad = |plane: &[f32]| {
                let mut v = vec![0.0f32; stride * height];
                for y in 0..height {
                    v[y * stride..y * stride + width]
                        .copy_from_slice(&plane[y * width..y * width + width]);
                }
                v
            };
            let (ar2, ag2, ab2) = (pad(&ar), pad(&ag), pad(&ab));
            let (br2, bg2, bb2) = (pad(&br), pad(&bg), pad(&bb));
            let plan_on = ButteraugliReference::new_linear_planar(
                &ar2,
                &ag2,
                &ab2,
                width,
                height,
                stride,
                params(numerics, true),
            )
            .unwrap();
            let plan_off = ButteraugliReference::new_linear_planar(
                &ar2,
                &ag2,
                &ab2,
                width,
                height,
                stride,
                params(numerics, false),
            )
            .unwrap();
            check_family(
                "compare_linear_planar",
                |r| r.compare_linear_planar(&br2, &bg2, &bb2, stride).unwrap(),
                &plan_on,
                &plan_off,
            );
            check_family(
                "compare_linear_planar_with_stop",
                |r| {
                    r.compare_linear_planar_with_stop(
                        &br2,
                        &bg2,
                        &bb2,
                        stride,
                        &butteraugli::enough::Unstoppable,
                    )
                    .unwrap()
                },
                &plan_on,
                &plan_off,
            );
        }
    }
}

#[test]
fn diffmap_contract_multiresolution_even() {
    run_size(64, 48);
}

#[test]
fn diffmap_contract_multiresolution_odd() {
    run_size(33, 25);
}

#[test]
fn diffmap_contract_single_scale() {
    // Below MIN_SIZE_FOR_SUBSAMPLE (15) — no half-resolution arm.
    run_size(12, 9);
}
