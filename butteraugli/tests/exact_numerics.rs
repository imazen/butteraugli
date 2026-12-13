use butteraugli::{ButteraugliParams, ButteraugliReference, Numerics};
#[cfg(feature = "imgref")]
use butteraugli::{Img, RGB8, butteraugli};
static DISPATCH_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn pair_bytes(w: usize, h: usize) -> (Vec<u8>, Vec<u8>) {
    let mut a = Vec::with_capacity(w * h * 3);
    for i in 0..w * h {
        let (x, y) = (i % w, i / w);
        let c = |c: usize| ((x * 13 + y * 17 + c * 71 + (x * y) % 29) % 256) as u8;
        a.extend_from_slice(&[c(0), c(1), c(2)]);
    }
    let b = a.iter().map(|&v| v / 8 * 8).collect();
    (a, b)
}

#[cfg(feature = "imgref")]
fn pair(w: usize, h: usize) -> (Vec<RGB8>, Vec<RGB8>) {
    let (a, b) = pair_bytes(w, h);
    let to_rgb = |v: Vec<u8>| {
        v.as_chunks::<3>()
            .0
            .iter()
            .map(|c| RGB8::new(c[0], c[1], c[2]))
            .collect()
    };
    (to_rgb(a), to_rgb(b))
}
fn exact_params() -> ButteraugliParams {
    ButteraugliParams::new()
        .with_numerics(Numerics::LibjxlExact)
        .with_compute_diffmap(true)
}

fn map_bits(result: &butteraugli::ButteraugliResult) -> Vec<u32> {
    result
        .diffmap_data()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn map_hash(bits: &[u32]) -> u64 {
    bits.iter().fold(0xcbf29ce484222325_u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    })
}

fn oracle_cases() -> impl Iterator<Item = (usize, usize, f64, f64)> {
    include_str!("data/libjxl_v012_exact.tsv")
        .lines()
        .skip(1)
        .map(|line| {
            let mut c = line.split('\t');
            (
                c.next().unwrap().parse().unwrap(),
                c.next().unwrap().parse().unwrap(),
                c.next().unwrap().parse().unwrap(),
                c.next().unwrap().parse().unwrap(),
            )
        })
}

fn compare_pair(w: usize, h: usize, params: &ButteraugliParams) -> butteraugli::ButteraugliResult {
    #[cfg(feature = "imgref")]
    {
        let (a, b) = pair(w, h);
        butteraugli(
            Img::new(a, w, h).as_ref(),
            Img::new(b, w, h).as_ref(),
            params,
        )
        .unwrap()
    }
    #[cfg(not(feature = "imgref"))]
    {
        let (a, b) = pair_bytes(w, h);
        ButteraugliReference::new(&a, w, h, params.clone())
            .unwrap()
            .compare(&b)
            .unwrap()
    }
}

#[test]
fn exact_is_bit_identical_at_all_available_simd_tiers() {
    let _dispatch_lock = DISPATCH_LOCK.lock().unwrap();
    use archmage::testing::{CompileTimePolicy, for_each_token_permutation};
    #[cfg(feature = "imgref")]
    let sizes = [(7, 9), (16, 16), (65, 49)];
    #[cfg(not(feature = "imgref"))]
    let sizes = [(16, 16), (65, 49)];
    for (w, h) in sizes {
        let params = exact_params();
        let mut expected = None;
        let report = for_each_token_permutation(CompileTimePolicy::Fail, |perm| {
            let r = compare_pair(w, h, &params);
            let bits = (r.score.to_bits(), r.pnorm_3.to_bits(), map_bits(&r));
            // Frozen x86/scalar fingerprints also execute in cross-architecture CI.
            let (score, p3, map) = match (w, h) {
                (7, 9) => (0x3ff918c740000000, 0x3ff7f784e12257e9, 0x5d82edc20f83be27),
                (16, 16) => (0x3fff1e3aa0000000, 0x3ffe78618ead8a9b, 0x9c7dabcec8620c81),
                (65, 49) => (0x4000312080000000, 0x3ffe007c790e0907, 0xbd68558e8f5e1dce),
                _ => unreachable!(),
            };
            assert_eq!(bits.0, score, "score at {perm}");
            assert_eq!(bits.1, p3, "p3 at {perm}");
            assert_eq!(map_hash(&bits.2), map, "map at {perm}");
            if let Some(ref expected) = expected {
                assert_eq!(&bits, expected, "tier {perm}");
            } else {
                expected = Some(bits);
            }
        });
        eprintln!("{report}");
    }
}

#[cfg(feature = "imgref")]
#[test]
fn sub_8_scores_reduce_over_the_cropped_diffmap() {
    use butteraugli::{ButteraugliResult, RGB, butteraugli_linear, srgb_to_linear};

    let _dispatch_lock = DISPATCH_LOCK.lock().unwrap();
    let sizes = (1..8)
        .flat_map(|w| (1..8).map(move |h| (w, h)))
        .chain([(7, 9), (9, 7)]);
    for (w, h) in sizes {
        let (a, b) = pair(w, h);
        let to_linear = |pixels: &[RGB8]| -> Vec<_> {
            pixels
                .iter()
                .map(|p| {
                    RGB::new(
                        srgb_to_linear(p.r),
                        srgb_to_linear(p.g),
                        srgb_to_linear(p.b),
                    )
                })
                .collect()
        };
        let linear_a = to_linear(&a);
        let linear_b = to_linear(&b);
        let (a, b) = (Img::new(a.as_slice(), w, h), Img::new(b.as_slice(), w, h));
        let (linear_a, linear_b) = (
            Img::new(linear_a.as_slice(), w, h),
            Img::new(linear_b.as_slice(), w, h),
        );
        for numerics in [Numerics::Fast, Numerics::LibjxlExact] {
            let off = ButteraugliParams::new().with_numerics(numerics);
            let on = off.clone().with_compute_diffmap(true);
            let check = |space, result: ButteraugliResult, score_only: ButteraugliResult| {
                let map = result.diffmap.as_ref().unwrap();
                let case = (space, numerics, w, h);
                assert_eq!((map.width(), map.height()), (w, h), "{case:?}");
                assert_eq!(map.buf().len(), w * h, "{case:?}");
                let max = f64::from(map.buf().iter().copied().fold(0.0, f32::max));
                assert_eq!(result.score.to_bits(), max.to_bits(), "{case:?}");
                let p3 = [3, 6, 12]
                    .into_iter()
                    .map(|p| {
                        let sum: f64 = map.buf().iter().map(|&d| f64::from(d).powi(p)).sum();
                        (sum / (w * h) as f64).powf(1.0 / f64::from(p))
                    })
                    .sum::<f64>()
                    / 3.0;
                let scale = max.max(1.0);
                assert!(
                    (result.pnorm_3 - p3).abs() <= 32.0 * f64::EPSILON * scale,
                    "{case:?}"
                );
                assert_eq!(
                    result.pnorm(3.0).unwrap().to_bits(),
                    result.pnorm_3.to_bits(),
                    "{case:?}"
                );
                for p in [3.0 - 2e-6, 3.0 + 2e-6] {
                    assert!(
                        (result.pnorm(p).unwrap() - p3).abs() < 1e-5 * scale,
                        "{case:?} at p={p}"
                    );
                }
                assert!(score_only.diffmap.is_none(), "{case:?}");
                assert_eq!(
                    score_only.score.to_bits(),
                    result.score.to_bits(),
                    "{case:?}"
                );
                assert_eq!(
                    score_only.pnorm_3.to_bits(),
                    result.pnorm_3.to_bits(),
                    "{case:?}"
                );
            };

            check(
                "sRGB",
                butteraugli(a, b, &on).unwrap(),
                butteraugli(a, b, &off).unwrap(),
            );
            check(
                "linear RGB",
                butteraugli_linear(linear_a, linear_b, &on).unwrap(),
                butteraugli_linear(linear_a, linear_b, &off).unwrap(),
            );
        }
    }
}

#[test]
fn exact_matches_pinned_cpp_oracle() {
    let _dispatch_lock = DISPATCH_LOCK.lock().unwrap();
    let params = ButteraugliParams::new().with_numerics(Numerics::LibjxlExact);
    // Generated by tests/data/generate_libjxl_exact.py using
    // libjxl a7a9c787, 80 nits, metadata-free sRGB PNG inputs.
    for (w, h, score, p3) in oracle_cases() {
        let r = compare_pair(w, h, &params);
        assert!(
            (r.score - score).abs() <= 1e-6,
            "{w}x{h} max: {} vs {score}",
            r.score
        );
        assert!(
            (r.pnorm_3 - p3).abs() <= 1e-6,
            "{w}x{h} p3: {} vs {p3}",
            r.pnorm_3
        );
    }
}

#[cfg(feature = "imgref")]
#[test]
fn exact_reference_and_strided_rgb_match_one_shot() {
    let _dispatch_lock = DISPATCH_LOCK.lock().unwrap();
    use butteraugli::{ButteraugliReference, ImgRef};
    let (w, h) = (65, 49);
    let (a, b) = pair(w, h);
    let params = exact_params();
    let r = butteraugli(
        Img::new(a.as_slice(), w, h),
        Img::new(b.as_slice(), w, h),
        &params,
    )
    .unwrap();
    let mut ap = vec![RGB8::new(255, 0, 255); (w + 3) * h];
    let mut bp = ap.clone();
    for y in 0..h {
        ap[y * (w + 3)..y * (w + 3) + w].copy_from_slice(&a[y * w..(y + 1) * w]);
        bp[y * (w + 3)..y * (w + 3) + w].copy_from_slice(&b[y * w..(y + 1) * w]);
    }
    let strided = butteraugli(
        ImgRef::new_stride(&ap, w, h, w + 3),
        ImgRef::new_stride(&bp, w, h, w + 3),
        &params,
    )
    .unwrap();
    let bytes = |v: &Vec<RGB8>| v.iter().flat_map(|p| [p.r, p.g, p.b]).collect::<Vec<_>>();
    let reference = ButteraugliReference::new(&bytes(&a), w, h, params).unwrap();
    let reused = reference.compare(&bytes(&b)).unwrap();
    for other in [strided, reused] {
        assert_same(&r, &other);
    }
}

#[test]
fn exact_strided_linear_and_planar_reference_agree() {
    let _dispatch_lock = DISPATCH_LOCK.lock().unwrap();
    let (width, height, stride) = (33, 35, 38);
    let (a_bytes, b_bytes) = pair_bytes(width, height);
    let a_flat: Vec<f32> = a_bytes.iter().map(|&v| f32::from(v) / 255.0).collect();
    let b_flat: Vec<f32> = b_bytes.iter().map(|&v| f32::from(v) / 255.0).collect();
    let mut ap = [
        vec![0.0; stride * height],
        vec![0.0; stride * height],
        vec![0.0; stride * height],
    ];
    let mut bp = ap.clone();
    for y in 0..height {
        for x in 0..width {
            let i = (y * width + x) * 3;
            let j = y * stride + x;
            ap[0][j] = a_flat[i];
            ap[1][j] = a_flat[i + 1];
            ap[2][j] = a_flat[i + 2];
            bp[0][j] = b_flat[i];
            bp[1][j] = b_flat[i + 1];
            bp[2][j] = b_flat[i + 2];
        }
    }
    let params = exact_params();
    let lin_ref = ButteraugliReference::new_linear(&a_flat, width, height, params.clone()).unwrap();
    let r = lin_ref.compare_linear(&b_flat).unwrap();
    let reference = ButteraugliReference::new_linear_planar(
        &ap[0],
        &ap[1],
        &ap[2],
        width,
        height,
        stride,
        params.clone(),
    )
    .unwrap();
    let p = reference
        .compare_linear_planar(&bp[0], &bp[1], &bp[2], stride)
        .unwrap();
    assert_same(&r, &p);

    #[cfg(feature = "imgref")]
    {
        use butteraugli::{RGB, butteraugli_linear};
        let to_rgb = |v: &[f32]| -> Vec<RGB<f32>> {
            v.as_chunks::<3>()
                .0
                .iter()
                .map(|c| RGB::new(c[0], c[1], c[2]))
                .collect()
        };
        let free = butteraugli_linear(
            Img::new(to_rgb(&a_flat), width, height).as_ref(),
            Img::new(to_rgb(&b_flat), width, height).as_ref(),
            &params,
        )
        .unwrap();
        assert_same(&free, &p);
    }
}

#[cfg(feature = "linear-planes")]
#[test]
fn exact_planar_builder_forwards_numerics() {
    let _dispatch_lock = DISPATCH_LOCK.lock().unwrap();
    use butteraugli::linear_planes::ScorerBuilder;
    assert_eq!(
        ScorerBuilder::new()
            .with_numerics(Numerics::LibjxlExact)
            .to_params()
            .numerics(),
        Numerics::LibjxlExact
    );
}

#[test]
fn exact_strip_preserves_whole_image_pixels() {
    let _dispatch_lock = DISPATCH_LOCK.lock().unwrap();
    let (width, height) = (65, 257);
    let (a, b) = pair_bytes(width, height);
    let params = exact_params();
    let reference = ButteraugliReference::new(&a, width, height, params.clone()).unwrap();
    let whole = reference.compare(&b).unwrap();
    let strip = reference.compare_strip(&b, 64).unwrap();
    assert_eq!(whole.score.to_bits(), strip.score.to_bits());
    assert_eq!(map_bits(&whole), map_bits(&strip));
    assert!((whole.pnorm_3 - strip.pnorm_3).abs() < 1e-12);

    #[cfg(feature = "imgref")]
    {
        use butteraugli::butteraugli_strip;
        let (ai, bi) = pair(width, height);
        let ai = Img::new(ai, width, height);
        let bi = Img::new(bi, width, height);
        let free_whole = butteraugli(ai.as_ref(), bi.as_ref(), &params).unwrap();
        let free_strip = butteraugli_strip(ai.as_ref(), bi.as_ref(), &params, 64).unwrap();
        assert_eq!(free_whole.score.to_bits(), free_strip.score.to_bits());
        assert_eq!(map_bits(&free_whole), map_bits(&free_strip));
        assert!((free_whole.pnorm_3 - free_strip.pnorm_3).abs() < 1e-12);
    }
}

#[test]
fn fast_negative_control_for_cpp_oracles() {
    let _dispatch_lock = DISPATCH_LOCK.lock().unwrap();
    let params = ButteraugliParams::new();
    let mut misses = 0;
    for (w, h, score, p3) in oracle_cases() {
        let r = compare_pair(w, h, &params);
        eprintln!(
            "negative {w}x{h}: max={} p3={}",
            (r.score - score).abs(),
            (r.pnorm_3 - p3).abs()
        );
        if (r.score - score).abs() > 1e-6 || (r.pnorm_3 - p3).abs() > 1e-6 {
            misses += 1;
        }
    }
    assert!(misses > 0, "Fast must fail the Exact oracle bound");
}

fn assert_same(a: &butteraugli::ButteraugliResult, b: &butteraugli::ButteraugliResult) {
    assert_eq!(a.score.to_bits(), b.score.to_bits());
    assert_eq!(a.pnorm_3.to_bits(), b.pnorm_3.to_bits());
    assert_eq!(map_bits(a), map_bits(b));
}

#[test]
fn exact_all_srgb_reference_ingresses_agree() {
    let _dispatch_lock = DISPATCH_LOCK.lock().unwrap();
    let (w, h) = (65, 257);
    let (a_bytes, b_bytes) = pair_bytes(w, h);
    let params = exact_params();
    let reference = ButteraugliReference::new(&a_bytes, w, h, params.clone()).unwrap();
    let expected = reference.compare(&b_bytes).unwrap();
    for (cand_bytes, identical) in [(&a_bytes, true), (&b_bytes, false)] {
        let expected = if identical {
            reference.compare(&a_bytes).unwrap()
        } else {
            expected.clone()
        };
        assert_same(&expected, &reference.compare_strip(cand_bytes, 64).unwrap());
        if identical {
            assert_eq!(expected.score, 0.0);
            assert_eq!(expected.pnorm_3, 0.0);
        }
    }

    #[cfg(feature = "imgref")]
    {
        let (a, b) = pair(w, h);
        let a = Img::new(a, w, h);
        let b = Img::new(b, w, h);
        let from_srgb = ButteraugliReference::from_srgb(a.as_ref(), params).unwrap();
        for (candidate, identical) in [(&a, true), (&b, false)] {
            let expected = if identical {
                reference.compare(&a_bytes).unwrap()
            } else {
                expected.clone()
            };
            assert_same(
                &expected,
                &from_srgb.compare_srgb(candidate.as_ref()).unwrap(),
            );
            assert_same(
                &expected,
                &reference.compare_srgb(candidate.as_ref()).unwrap(),
            );
            assert_same(
                &expected,
                &reference
                    .compare_strip_srgb(candidate.as_ref(), 64)
                    .unwrap(),
            );
        }
    }
}

// Captured against 0e397e5e716cd70ca40605ad93d68df590869dda.
// Pin the default FIR x86-64 path; Exact has cross-architecture pins above.
#[cfg(all(target_arch = "x86_64", not(feature = "iir-blur")))]
#[test]
fn fast_outputs_match_frozen_main_bits() {
    let _dispatch_lock = DISPATCH_LOCK.lock().unwrap();
    use archmage::SimdToken;

    let _token_lock = archmage::testing::lock_token_testing();
    // Workspace dependencies expose the V4 token even in a serial build
    // without butteraugli's avx512 feature. The FIR V4 dispatch arms require
    // both the crate feature and a CPU that can run them.
    let fir_uses_v4 = cfg!(feature = "avx512") && archmage::X64V4Token::summon().is_some();
    let params = ButteraugliParams::new().with_compute_diffmap(true);
    for (w, h, score, p3, map) in [
        (
            16,
            16,
            0x3fff1e45a0000000,
            0x3ffe785b5a87e82c,
            0xc08ed22657e562f8,
        ),
        (
            17,
            19,
            0x3fff94f400000000,
            0x3ffe9d040e12ba20,
            0x32755cec8f8ecb01,
        ),
        (
            65,
            49,
            0x4000311e60000000,
            0x3ffe007b9806be00,
            0x931480216fd828ec,
        ),
        // Wide enough to exercise the independent-lane convolution groups
        // (8×8 at 96/97 px and 8×16 at 160/161 px), including odd-width tails.
        (
            96,
            49,
            0x400030b7a0000000,
            0x3ffe4e630241d51d,
            0x80bfbd3e9c5cbe3d,
        ),
        (
            97,
            49,
            0x4000249ac0000000,
            0x3ffe4ada44773c61,
            0x5a59c2e83fac0a08,
        ),
        (
            160,
            49,
            0x4000781ac0000000,
            0x3ffe81f1e25d7bab,
            0xf16700ee4d43356f,
        ),
        (
            161,
            49,
            0x40008a58a0000000,
            0x3ffe88df94a24b63,
            0xe62fd170eb063e0c,
        ),
    ] {
        // Use the same AVX2/FMA tier as the frozen capture on AVX-512 hosts too.
        archmage::X64V4Token::dangerously_disable_token_process_wide(true).unwrap();
        let r = compare_pair(w, h, &params);
        archmage::X64V4Token::dangerously_disable_token_process_wide(false).unwrap();
        assert_eq!(
            (
                r.score.to_bits(),
                r.pnorm_3.to_bits(),
                map_hash(&map_bits(&r))
            ),
            (score, p3, map),
            "{w}x{h} AVX2/FMA"
        );
        // The AVX2 and AVX-512 paths have the same frozen bits once rows are
        // wide enough that their vector tails agree; the two smallest cases
        // have different tier-specific boundary arithmetic on main, so pin
        // each tier to its own main capture.
        let expected = match (fir_uses_v4, w) {
            (true, 16) => (0x3fff1e3e80000000, 0x3ffe785b33beedc9, 0xeb174259edc0b475),
            (true, 17) => (0x3fff94eda0000000, 0x3ffe9d03f89508e5, 0x28bb52627d11681d),
            _ => (score, p3, map),
        };
        let r = compare_pair(w, h, &params);
        assert_eq!(
            (
                r.score.to_bits(),
                r.pnorm_3.to_bits(),
                map_hash(&map_bits(&r))
            ),
            expected,
            "{w}x{h} automatic dispatch (AVX-512 FIR: {fir_uses_v4})"
        );
    }
}
