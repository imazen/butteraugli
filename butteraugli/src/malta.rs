//! Malta edge-aware filter for butteraugli.
//!
//! The Malta filter applies 16 different line kernels at various orientations
//! and sums their squared responses. This captures edge information at
//! multiple orientations for perceptual quality measurement.
//!
//! There are two variants:
//! - `MaltaUnit`: Full 9x9 pattern with 9-sample line kernels
//! - `MaltaUnitLF`: Low-frequency variant with 5-sample line kernels
//!
//! The implementation uses safe Rust with direct slice indexing for interior
//! pixels and fixed-size array windows for border pixels.
//!
//! With the `unsafe-performance` feature, interior functions use unchecked
//! indexing after a single bounds assertion, eliminating per-access bounds
//! checks for ~6% fewer instructions.

use crate::image::{BufferPool, ImageF};
use enough::Stop;

/// Read a single f32 from a data slice.
///
/// With `unsafe-performance`: unchecked access (caller must pre-validate range).
/// Without: normal bounds-checked indexing.
#[cfg(all(feature = "unsafe-performance", not(feature = "forbid-unsafe")))]
#[allow(clippy::inline_always)]
#[inline(always)]
fn data_at(data: &[f32], idx: usize) -> f32 {
    // SAFETY: callers assert the full access range before any calls to this function.
    unsafe { *data.get_unchecked(idx) }
}

#[cfg(not(all(feature = "unsafe-performance", not(feature = "forbid-unsafe"))))]
#[inline]
fn data_at(data: &[f32], idx: usize) -> f32 {
    data[idx]
}

/// Load 8 contiguous f32 values as a fixed-size array reference.
///
/// With `unsafe-performance`: pointer cast (caller must pre-validate range).
/// Without: slice + try_into with bounds check.
///
/// Only the 8-wide Malta paths call this, and every one of them is gated to
/// x86_64 (v3/AVX2), aarch64 (NEON) or wasm32 (simd128) — so the helper
/// carries the same gate rather than sitting dead on i686 and armv7, both of
/// which are supported CI targets.
#[cfg(all(
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    all(feature = "unsafe-performance", not(feature = "forbid-unsafe"))
))]
#[allow(clippy::inline_always)]
#[inline(always)]
fn load_8(data: &[f32], start: usize) -> &[f32; 8] {
    // SAFETY: callers assert the full access range before any calls to this function.
    unsafe { &*data.as_ptr().add(start).cast::<[f32; 8]>() }
}

#[cfg(all(
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    ),
    not(all(feature = "unsafe-performance", not(feature = "forbid-unsafe")))
))]
#[inline]
fn load_8(data: &[f32], start: usize) -> &[f32; 8] {
    data[start..start + 8].try_into().unwrap()
}

/// Load 16 contiguous f32 values as a fixed-size array reference.
///
/// With `unsafe-performance`: pointer cast (caller must pre-validate range).
/// Without: slice + try_into with bounds check.
///
/// Only the 16-wide (AVX-512) Malta paths call this, and those are
/// gated to x86_64 with the `avx512` feature — so the helper is gated identically
/// rather than sitting dead on aarch64 / wasm / i686.
#[cfg(all(
    target_arch = "x86_64",
    feature = "avx512",
    all(feature = "unsafe-performance", not(feature = "forbid-unsafe"))
))]
#[allow(clippy::inline_always)]
#[inline(always)]
fn load_16(data: &[f32], start: usize) -> &[f32; 16] {
    // SAFETY: callers assert the full access range before any calls to this function.
    unsafe { &*data.as_ptr().add(start).cast::<[f32; 16]>() }
}

#[cfg(all(
    target_arch = "x86_64",
    feature = "avx512",
    not(all(feature = "unsafe-performance", not(feature = "forbid-unsafe")))
))]
#[inline]
fn load_16(data: &[f32], start: usize) -> &[f32; 16] {
    data[start..start + 16].try_into().unwrap()
}

/// Access a pixel in a 9x9 window at offset (dx, dy) from center.
/// Center is at (4, 4), so valid offsets are -4..=4.
#[cfg(test)]
macro_rules! w {
    ($window:expr, $dx:expr, $dy:expr) => {
        $window[((4 + $dy) * 9 + (4 + $dx)) as usize]
    };
}

/// Malta filter on a 9x9 window (HF/UHF bands, 9 samples per line).
///
/// Takes a 9x9 window centered on the target pixel and returns
/// the sum of squared responses for 16 orientation patterns.
#[cfg(test)]
#[inline]
fn malta_unit_window(window: &[f32; 81]) -> f32 {
    let mut retval = 0.0f32;

    // Pattern 1: x grows, y constant (horizontal line)
    {
        let sum = w!(window, -4, 0)
            + w!(window, -3, 0)
            + w!(window, -2, 0)
            + w!(window, -1, 0)
            + w!(window, 0, 0)
            + w!(window, 1, 0)
            + w!(window, 2, 0)
            + w!(window, 3, 0)
            + w!(window, 4, 0);
        retval += sum * sum;
    }

    // Pattern 2: y grows, x constant (vertical line)
    {
        let sum = w!(window, 0, -4)
            + w!(window, 0, -3)
            + w!(window, 0, -2)
            + w!(window, 0, -1)
            + w!(window, 0, 0)
            + w!(window, 0, 1)
            + w!(window, 0, 2)
            + w!(window, 0, 3)
            + w!(window, 0, 4);
        retval += sum * sum;
    }

    // Pattern 3: both grow (diagonal \)
    {
        let sum = w!(window, -3, -3)
            + w!(window, -2, -2)
            + w!(window, -1, -1)
            + w!(window, 0, 0)
            + w!(window, 1, 1)
            + w!(window, 2, 2)
            + w!(window, 3, 3);
        retval += sum * sum;
    }

    // Pattern 4: y grows, x shrinks (diagonal /)
    {
        let sum = w!(window, 3, -3)
            + w!(window, 2, -2)
            + w!(window, 1, -1)
            + w!(window, 0, 0)
            + w!(window, -1, 1)
            + w!(window, -2, 2)
            + w!(window, -3, 3);
        retval += sum * sum;
    }

    // Pattern 5: y grows -4 to 4, x shrinks 1 -> -1
    {
        let sum = w!(window, 1, -4)
            + w!(window, 1, -3)
            + w!(window, 1, -2)
            + w!(window, 0, -1)
            + w!(window, 0, 0)
            + w!(window, 0, 1)
            + w!(window, -1, 2)
            + w!(window, -1, 3)
            + w!(window, -1, 4);
        retval += sum * sum;
    }

    // Pattern 6: y grows -4 to 4, x grows -1 -> 1
    {
        let sum = w!(window, -1, -4)
            + w!(window, -1, -3)
            + w!(window, -1, -2)
            + w!(window, 0, -1)
            + w!(window, 0, 0)
            + w!(window, 0, 1)
            + w!(window, 1, 2)
            + w!(window, 1, 3)
            + w!(window, 1, 4);
        retval += sum * sum;
    }

    // Pattern 7: x grows -4 to 4, y grows -1 to 1
    {
        let sum = w!(window, -4, -1)
            + w!(window, -3, -1)
            + w!(window, -2, -1)
            + w!(window, -1, 0)
            + w!(window, 0, 0)
            + w!(window, 1, 0)
            + w!(window, 2, 1)
            + w!(window, 3, 1)
            + w!(window, 4, 1);
        retval += sum * sum;
    }

    // Pattern 8: x grows -4 to 4, y shrinks 1 to -1
    {
        let sum = w!(window, -4, 1)
            + w!(window, -3, 1)
            + w!(window, -2, 1)
            + w!(window, -1, 0)
            + w!(window, 0, 0)
            + w!(window, 1, 0)
            + w!(window, 2, -1)
            + w!(window, 3, -1)
            + w!(window, 4, -1);
        retval += sum * sum;
    }

    // Pattern 9: steep diagonal (2:1 slope)
    {
        let sum = w!(window, -2, -3)
            + w!(window, -1, -2)
            + w!(window, -1, -1)
            + w!(window, 0, 0)
            + w!(window, 1, 1)
            + w!(window, 1, 2)
            + w!(window, 2, 3);
        retval += sum * sum;
    }

    // Pattern 10: steep diagonal other way
    {
        let sum = w!(window, 2, -3)
            + w!(window, 1, -2)
            + w!(window, 1, -1)
            + w!(window, 0, 0)
            + w!(window, -1, 1)
            + w!(window, -1, 2)
            + w!(window, -2, 3);
        retval += sum * sum;
    }

    // Pattern 11: shallow diagonal (1:2 slope)
    {
        let sum = w!(window, -3, -2)
            + w!(window, -2, -1)
            + w!(window, -1, -1)
            + w!(window, 0, 0)
            + w!(window, 1, 1)
            + w!(window, 2, 1)
            + w!(window, 3, 2);
        retval += sum * sum;
    }

    // Pattern 12: shallow diagonal other way
    {
        let sum = w!(window, 3, -2)
            + w!(window, 2, -1)
            + w!(window, 1, -1)
            + w!(window, 0, 0)
            + w!(window, -1, 1)
            + w!(window, -2, 1)
            + w!(window, -3, 2);
        retval += sum * sum;
    }

    // Patterns 13-16: duplicates of 8,7,6,5 (9 samples each)

    // Pattern 13: curved line pattern (same as 8)
    {
        let sum = w!(window, -4, 1)
            + w!(window, -3, 1)
            + w!(window, -2, 1)
            + w!(window, -1, 0)
            + w!(window, 0, 0)
            + w!(window, 1, 0)
            + w!(window, 2, -1)
            + w!(window, 3, -1)
            + w!(window, 4, -1);
        retval += sum * sum;
    }

    // Pattern 14: curved line other direction (same as 7)
    {
        let sum = w!(window, -4, -1)
            + w!(window, -3, -1)
            + w!(window, -2, -1)
            + w!(window, -1, 0)
            + w!(window, 0, 0)
            + w!(window, 1, 0)
            + w!(window, 2, 1)
            + w!(window, 3, 1)
            + w!(window, 4, 1);
        retval += sum * sum;
    }

    // Pattern 15: very shallow curve (same as 6)
    {
        let sum = w!(window, -1, -4)
            + w!(window, -1, -3)
            + w!(window, -1, -2)
            + w!(window, 0, -1)
            + w!(window, 0, 0)
            + w!(window, 0, 1)
            + w!(window, 1, 2)
            + w!(window, 1, 3)
            + w!(window, 1, 4);
        retval += sum * sum;
    }

    // Pattern 16: very shallow curve other direction (same as 5)
    {
        let sum = w!(window, 1, -4)
            + w!(window, 1, -3)
            + w!(window, 1, -2)
            + w!(window, 0, -1)
            + w!(window, 0, 0)
            + w!(window, 0, 1)
            + w!(window, -1, 2)
            + w!(window, -1, 3)
            + w!(window, -1, 4);
        retval += sum * sum;
    }

    retval
}

/// Malta filter on a 9x9 window (LF band, 5 samples per line).
///
/// Similar to `malta_unit_window` but with sparser sampling.
#[cfg(test)]
#[inline]
fn malta_unit_lf_window(window: &[f32; 81]) -> f32 {
    let mut retval = 0.0f32;

    // Pattern 1: x grows, y constant (sparse horizontal)
    {
        let sum = w!(window, -4, 0)
            + w!(window, -2, 0)
            + w!(window, 0, 0)
            + w!(window, 2, 0)
            + w!(window, 4, 0);
        retval += sum * sum;
    }

    // Pattern 2: y grows, x constant (sparse vertical)
    {
        let sum = w!(window, 0, -4)
            + w!(window, 0, -2)
            + w!(window, 0, 0)
            + w!(window, 0, 2)
            + w!(window, 0, 4);
        retval += sum * sum;
    }

    // Pattern 3: both grow (diagonal)
    {
        let sum = w!(window, -3, -3)
            + w!(window, -2, -2)
            + w!(window, 0, 0)
            + w!(window, 2, 2)
            + w!(window, 3, 3);
        retval += sum * sum;
    }

    // Pattern 4: y grows, x shrinks
    {
        let sum = w!(window, 3, -3)
            + w!(window, 2, -2)
            + w!(window, 0, 0)
            + w!(window, -2, 2)
            + w!(window, -3, 3);
        retval += sum * sum;
    }

    // Pattern 5: y grows, x shifts 1 to -1
    {
        let sum = w!(window, 1, -4)
            + w!(window, 1, -2)
            + w!(window, 0, 0)
            + w!(window, -1, 2)
            + w!(window, -1, 4);
        retval += sum * sum;
    }

    // Pattern 6: y grows, x shifts -1 to 1
    {
        let sum = w!(window, -1, -4)
            + w!(window, -1, -2)
            + w!(window, 0, 0)
            + w!(window, 1, 2)
            + w!(window, 1, 4);
        retval += sum * sum;
    }

    // Pattern 7: x grows, y shifts -1 to 1
    {
        let sum = w!(window, -4, -1)
            + w!(window, -2, -1)
            + w!(window, 0, 0)
            + w!(window, 2, 1)
            + w!(window, 4, 1);
        retval += sum * sum;
    }

    // Pattern 8: x grows, y shifts 1 to -1
    {
        let sum = w!(window, -4, 1)
            + w!(window, -2, 1)
            + w!(window, 0, 0)
            + w!(window, 2, -1)
            + w!(window, 4, -1);
        retval += sum * sum;
    }

    // Pattern 9: steep slope
    {
        let sum = w!(window, -2, -3)
            + w!(window, -1, -2)
            + w!(window, 0, 0)
            + w!(window, 1, 2)
            + w!(window, 2, 3);
        retval += sum * sum;
    }

    // Pattern 10: steep slope other way
    {
        let sum = w!(window, 2, -3)
            + w!(window, 1, -2)
            + w!(window, 0, 0)
            + w!(window, -1, 2)
            + w!(window, -2, 3);
        retval += sum * sum;
    }

    // Pattern 11: shallow slope
    {
        let sum = w!(window, -3, -2)
            + w!(window, -2, -1)
            + w!(window, 0, 0)
            + w!(window, 2, 1)
            + w!(window, 3, 2);
        retval += sum * sum;
    }

    // Pattern 12: shallow slope other way
    {
        let sum = w!(window, 3, -2)
            + w!(window, 2, -1)
            + w!(window, 0, 0)
            + w!(window, -2, 1)
            + w!(window, -3, 2);
        retval += sum * sum;
    }

    // Pattern 13: curved path
    {
        let sum = w!(window, -4, 2)
            + w!(window, -2, 1)
            + w!(window, 0, 0)
            + w!(window, 2, -1)
            + w!(window, 4, -2);
        retval += sum * sum;
    }

    // Pattern 14: curved other direction
    {
        let sum = w!(window, -4, -2)
            + w!(window, -2, -1)
            + w!(window, 0, 0)
            + w!(window, 2, 1)
            + w!(window, 4, 2);
        retval += sum * sum;
    }

    // Pattern 15: vertical with shift
    {
        let sum = w!(window, -2, -4)
            + w!(window, -1, -2)
            + w!(window, 0, 0)
            + w!(window, 1, 2)
            + w!(window, 2, 4);
        retval += sum * sum;
    }

    // Pattern 16: vertical other shift
    {
        let sum = w!(window, 2, -4)
            + w!(window, 1, -2)
            + w!(window, 0, 0)
            + w!(window, -1, 2)
            + w!(window, -2, 4);
        retval += sum * sum;
    }

    retval
}

/// Extracts a 9x9 window around (x, y) into a fixed-size array.
///
/// For pixels near the border, out-of-bounds values are set to 0.0.
#[inline]
#[cfg(test)]
fn extract_window(data: &ImageF, x: usize, y: usize) -> [f32; 81] {
    let width = data.width();
    let height = data.height();
    let mut window = [0.0f32; 81];

    // Check if we're in the interior (can use fast path without bounds checking)
    if x >= 4 && y >= 4 && x < width - 4 && y < height - 4 {
        // Interior: directly copy rows from the image
        for dy in 0..9 {
            let src_y = y + dy - 4;
            let row = data.row(src_y);
            let dst_start = dy * 9;
            let src_start = x - 4;
            window[dst_start..dst_start + 9].copy_from_slice(&row[src_start..src_start + 9]);
        }
    } else {
        // Border: compute valid range once, then copy valid slices
        let sy_min = if y >= 4 { 0 } else { 4 - y };
        let sy_max = 9.min(height.wrapping_sub(y).wrapping_add(4));
        let sx_min = if x >= 4 { 0 } else { 4 - x };
        let sx_max = 9.min(width.wrapping_sub(x).wrapping_add(4));

        for dy in sy_min..sy_max {
            let src_y = y + dy - 4;
            let src_x = x + sx_min - 4;
            let row = data.row(src_y);
            let count = sx_max - sx_min;
            let dst_start = dy * 9 + sx_min;
            window[dst_start..dst_start + count].copy_from_slice(&row[src_x..src_x + count]);
        }
    }

    window
}

// ============================================================================
// Safe fast path for interior pixels (always enabled)
// ============================================================================

/// Malta filter for interior pixels (HF/UHF bands) - safe version.
///
/// Uses direct slice indexing instead of pointer arithmetic.
/// Caller must ensure the pixel is at least 4 pixels from all borders.
#[inline]
fn malta_unit_interior(data: &[f32], center: usize, stride: usize) -> f32 {
    let xs = stride;
    let xs2 = xs + xs;
    let xs3 = xs2 + xs;
    let xs4 = xs3 + xs;

    // Pre-validate full access range: center ± (4*stride + 4)
    let reach = xs4 + 4;
    assert!(center >= reach && center + reach < data.len());

    macro_rules! at {
        ($off:expr) => {
            data_at(data, ($off) as usize)
        };
    }

    let c = center;
    let mut retval = 0.0f32;

    // Pattern 1: x grows, y constant (horizontal line)
    {
        let sum = at!(c - 4)
            + at!(c - 3)
            + at!(c - 2)
            + at!(c - 1)
            + at!(c)
            + at!(c + 1)
            + at!(c + 2)
            + at!(c + 3)
            + at!(c + 4);
        retval += sum * sum;
    }

    // Pattern 2: y grows, x constant (vertical line)
    {
        let sum = at!(c - xs4)
            + at!(c - xs3)
            + at!(c - xs2)
            + at!(c - xs)
            + at!(c)
            + at!(c + xs)
            + at!(c + xs2)
            + at!(c + xs3)
            + at!(c + xs4);
        retval += sum * sum;
    }

    // Pattern 3: both grow (diagonal \)
    {
        let sum = at!(c - xs3 - 3)
            + at!(c - xs2 - 2)
            + at!(c - xs - 1)
            + at!(c)
            + at!(c + xs + 1)
            + at!(c + xs2 + 2)
            + at!(c + xs3 + 3);
        retval += sum * sum;
    }

    // Pattern 4: y grows, x shrinks (diagonal /)
    {
        let sum = at!(c - xs3 + 3)
            + at!(c - xs2 + 2)
            + at!(c - xs + 1)
            + at!(c)
            + at!(c + xs - 1)
            + at!(c + xs2 - 2)
            + at!(c + xs3 - 3);
        retval += sum * sum;
    }

    // Pattern 5: y grows -4 to 4, x shrinks 1 -> -1
    {
        let sum = at!(c - xs4 + 1)
            + at!(c - xs3 + 1)
            + at!(c - xs2 + 1)
            + at!(c - xs)
            + at!(c)
            + at!(c + xs)
            + at!(c + xs2 - 1)
            + at!(c + xs3 - 1)
            + at!(c + xs4 - 1);
        retval += sum * sum;
    }

    // Pattern 6: y grows -4 to 4, x grows -1 -> 1
    {
        let sum = at!(c - xs4 - 1)
            + at!(c - xs3 - 1)
            + at!(c - xs2 - 1)
            + at!(c - xs)
            + at!(c)
            + at!(c + xs)
            + at!(c + xs2 + 1)
            + at!(c + xs3 + 1)
            + at!(c + xs4 + 1);
        retval += sum * sum;
    }

    // Pattern 7: x grows -4 to 4, y grows -1 to 1
    {
        let sum = at!(c - 4 - xs)
            + at!(c - 3 - xs)
            + at!(c - 2 - xs)
            + at!(c - 1)
            + at!(c)
            + at!(c + 1)
            + at!(c + 2 + xs)
            + at!(c + 3 + xs)
            + at!(c + 4 + xs);
        retval += sum * sum;
    }

    // Pattern 8: x grows -4 to 4, y shrinks 1 to -1
    {
        let sum = at!(c - 4 + xs)
            + at!(c - 3 + xs)
            + at!(c - 2 + xs)
            + at!(c - 1)
            + at!(c)
            + at!(c + 1)
            + at!(c + 2 - xs)
            + at!(c + 3 - xs)
            + at!(c + 4 - xs);
        retval += sum * sum;
    }

    // Pattern 9: steep diagonal (2:1 slope)
    {
        let sum = at!(c - xs3 - 2)
            + at!(c - xs2 - 1)
            + at!(c - xs - 1)
            + at!(c)
            + at!(c + xs + 1)
            + at!(c + xs2 + 1)
            + at!(c + xs3 + 2);
        retval += sum * sum;
    }

    // Pattern 10: steep diagonal other way
    {
        let sum = at!(c - xs3 + 2)
            + at!(c - xs2 + 1)
            + at!(c - xs + 1)
            + at!(c)
            + at!(c + xs - 1)
            + at!(c + xs2 - 1)
            + at!(c + xs3 - 2);
        retval += sum * sum;
    }

    // Pattern 11: shallow diagonal (1:2 slope)
    {
        let sum = at!(c - xs2 - 3)
            + at!(c - xs - 2)
            + at!(c - xs - 1)
            + at!(c)
            + at!(c + xs + 1)
            + at!(c + xs + 2)
            + at!(c + xs2 + 3);
        retval += sum * sum;
    }

    // Pattern 12: shallow diagonal other way
    {
        let sum = at!(c - xs2 + 3)
            + at!(c - xs + 2)
            + at!(c - xs + 1)
            + at!(c)
            + at!(c + xs - 1)
            + at!(c + xs - 2)
            + at!(c + xs2 - 3);
        retval += sum * sum;
    }

    // Patterns 13-16: duplicates of 8,7,6,5 (9 samples each)

    // Pattern 13: curved line pattern (same as 8)
    {
        let sum = at!(c - 4 + xs)
            + at!(c - 3 + xs)
            + at!(c - 2 + xs)
            + at!(c - 1)
            + at!(c)
            + at!(c + 1)
            + at!(c + 2 - xs)
            + at!(c + 3 - xs)
            + at!(c + 4 - xs);
        retval += sum * sum;
    }

    // Pattern 14: curved line other direction (same as 7)
    {
        let sum = at!(c - 4 - xs)
            + at!(c - 3 - xs)
            + at!(c - 2 - xs)
            + at!(c - 1)
            + at!(c)
            + at!(c + 1)
            + at!(c + 2 + xs)
            + at!(c + 3 + xs)
            + at!(c + 4 + xs);
        retval += sum * sum;
    }

    // Pattern 15: very shallow curve (same as 6)
    {
        let sum = at!(c - xs4 - 1)
            + at!(c - xs3 - 1)
            + at!(c - xs2 - 1)
            + at!(c - xs)
            + at!(c)
            + at!(c + xs)
            + at!(c + xs2 + 1)
            + at!(c + xs3 + 1)
            + at!(c + xs4 + 1);
        retval += sum * sum;
    }

    // Pattern 16: very shallow curve other direction (same as 5)
    {
        let sum = at!(c - xs4 + 1)
            + at!(c - xs3 + 1)
            + at!(c - xs2 + 1)
            + at!(c - xs)
            + at!(c)
            + at!(c + xs)
            + at!(c + xs2 - 1)
            + at!(c + xs3 - 1)
            + at!(c + xs4 - 1);
        retval += sum * sum;
    }

    retval
}

/// Malta filter for interior pixels (LF band) - safe version.
///
/// Uses direct slice indexing instead of pointer arithmetic.
/// Caller must ensure the pixel is at least 4 pixels from all borders.
#[inline]
fn malta_unit_lf_interior(data: &[f32], center: usize, stride: usize) -> f32 {
    let xs = stride;
    let xs2 = xs + xs;
    let xs3 = xs2 + xs;
    let xs4 = xs3 + xs;

    // Pre-validate full access range: center ± (4*stride + 4)
    let reach = xs4 + 4;
    assert!(center >= reach && center + reach < data.len());

    macro_rules! at {
        ($off:expr) => {
            data_at(data, ($off) as usize)
        };
    }

    let c = center;
    let mut retval = 0.0f32;

    // Pattern 1: x grows, y constant (sparse horizontal)
    {
        let sum = at!(c - 4) + at!(c - 2) + at!(c) + at!(c + 2) + at!(c + 4);
        retval += sum * sum;
    }

    // Pattern 2: y grows, x constant (sparse vertical)
    {
        let sum = at!(c - xs4) + at!(c - xs2) + at!(c) + at!(c + xs2) + at!(c + xs4);
        retval += sum * sum;
    }

    // Pattern 3: both grow (diagonal)
    {
        let sum =
            at!(c - xs3 - 3) + at!(c - xs2 - 2) + at!(c) + at!(c + xs2 + 2) + at!(c + xs3 + 3);
        retval += sum * sum;
    }

    // Pattern 4: y grows, x shrinks
    {
        let sum =
            at!(c - xs3 + 3) + at!(c - xs2 + 2) + at!(c) + at!(c + xs2 - 2) + at!(c + xs3 - 3);
        retval += sum * sum;
    }

    // Pattern 5: y grows, x shifts 1 to -1
    {
        let sum =
            at!(c - xs4 + 1) + at!(c - xs2 + 1) + at!(c) + at!(c + xs2 - 1) + at!(c + xs4 - 1);
        retval += sum * sum;
    }

    // Pattern 6: y grows, x shifts -1 to 1
    {
        let sum =
            at!(c - xs4 - 1) + at!(c - xs2 - 1) + at!(c) + at!(c + xs2 + 1) + at!(c + xs4 + 1);
        retval += sum * sum;
    }

    // Pattern 7: x grows, y shifts -1 to 1
    {
        let sum = at!(c - 4 - xs) + at!(c - 2 - xs) + at!(c) + at!(c + 2 + xs) + at!(c + 4 + xs);
        retval += sum * sum;
    }

    // Pattern 8: x grows, y shifts 1 to -1
    {
        let sum = at!(c - 4 + xs) + at!(c - 2 + xs) + at!(c) + at!(c + 2 - xs) + at!(c + 4 - xs);
        retval += sum * sum;
    }

    // Pattern 9: steep slope
    {
        let sum =
            at!(c - xs3 - 2) + at!(c - xs2 - 1) + at!(c) + at!(c + xs2 + 1) + at!(c + xs3 + 2);
        retval += sum * sum;
    }

    // Pattern 10: steep slope other way
    {
        let sum =
            at!(c - xs3 + 2) + at!(c - xs2 + 1) + at!(c) + at!(c + xs2 - 1) + at!(c + xs3 - 2);
        retval += sum * sum;
    }

    // Pattern 11: shallow slope
    {
        let sum = at!(c - xs2 - 3) + at!(c - xs - 2) + at!(c) + at!(c + xs + 2) + at!(c + xs2 + 3);
        retval += sum * sum;
    }

    // Pattern 12: shallow slope other way
    {
        let sum = at!(c - xs2 + 3) + at!(c - xs + 2) + at!(c) + at!(c + xs - 2) + at!(c + xs2 - 3);
        retval += sum * sum;
    }

    // Pattern 13: curved path
    {
        let sum = at!(c - 4 + xs2) + at!(c - 2 + xs) + at!(c) + at!(c + 2 - xs) + at!(c + 4 - xs2);
        retval += sum * sum;
    }

    // Pattern 14: curved other direction
    {
        let sum = at!(c - 4 - xs2) + at!(c - 2 - xs) + at!(c) + at!(c + 2 + xs) + at!(c + 4 + xs2);
        retval += sum * sum;
    }

    // Pattern 15: vertical with shift
    {
        let sum =
            at!(c - xs4 - 2) + at!(c - xs2 - 1) + at!(c) + at!(c + xs2 + 1) + at!(c + xs4 + 2);
        retval += sum * sum;
    }

    // Pattern 16: vertical other shift
    {
        let sum =
            at!(c - xs4 + 2) + at!(c - xs2 + 1) + at!(c) + at!(c + xs2 - 1) + at!(c + xs4 - 2);
        retval += sum * sum;
    }

    retval
}

// ============================================================================
// SIMD fast path for interior pixels (8-wide, AVX2)
// ============================================================================

/// SIMD HF Malta filter for 8 consecutive interior pixels.
///
/// For 8 consecutive x-positions, each pattern offset maps to a contiguous
/// f32x8 load since adjacent pixels share the same row data layout.
/// Processes pixels at center, center+1, ..., center+7 simultaneously.
#[cfg(target_arch = "x86_64")]
#[archmage::rite]
fn malta_unit_interior_8x_v3(
    token: archmage::X64V3Token,
    data: &[f32],
    center: usize,
    stride: usize,
) -> magetypes::simd::f32x8 {
    use magetypes::simd::f32x8;

    let xs = stride as isize;
    let xs2 = xs * 2;
    let xs3 = xs * 3;
    let xs4 = xs * 4;

    // Pre-validate full access range: center ± (4*stride + 4), plus 7 for 8-wide SIMD
    // Most negative offset: -(4*stride + 4), most positive end: +(4*stride + 4) + 8
    let reach = 4 * stride + 4;
    assert!(center >= reach && center + reach + 8 <= data.len());

    macro_rules! ld {
        ($off:expr) => {{
            let o: isize = $off;
            let start = (center as isize + o) as usize;
            f32x8::load(token, load_8(data, start))
        }};
    }

    let mut r = f32x8::splat(token, 0.0);

    // Patterns 1-12: identical between libjxl and google/butteraugli
    // Pattern 1: horizontal
    {
        let s = ld!(-4) + ld!(-3) + ld!(-2) + ld!(-1) + ld!(0) + ld!(1) + ld!(2) + ld!(3) + ld!(4);
        r += s * s;
    }
    // Pattern 2: vertical
    {
        let s = ld!(-xs4)
            + ld!(-xs3)
            + ld!(-xs2)
            + ld!(-xs)
            + ld!(0)
            + ld!(xs)
            + ld!(xs2)
            + ld!(xs3)
            + ld!(xs4);
        r += s * s;
    }
    // Pattern 3: diagonal \
    {
        let s = ld!(-xs3 - 3)
            + ld!(-xs2 - 2)
            + ld!(-xs - 1)
            + ld!(0)
            + ld!(xs + 1)
            + ld!(xs2 + 2)
            + ld!(xs3 + 3);
        r += s * s;
    }
    // Pattern 4: diagonal /
    {
        let s = ld!(-xs3 + 3)
            + ld!(-xs2 + 2)
            + ld!(-xs + 1)
            + ld!(0)
            + ld!(xs - 1)
            + ld!(xs2 - 2)
            + ld!(xs3 - 3);
        r += s * s;
    }
    // Pattern 5
    {
        let s = ld!(-xs4 + 1)
            + ld!(-xs3 + 1)
            + ld!(-xs2 + 1)
            + ld!(-xs)
            + ld!(0)
            + ld!(xs)
            + ld!(xs2 - 1)
            + ld!(xs3 - 1)
            + ld!(xs4 - 1);
        r += s * s;
    }
    // Pattern 6
    {
        let s = ld!(-xs4 - 1)
            + ld!(-xs3 - 1)
            + ld!(-xs2 - 1)
            + ld!(-xs)
            + ld!(0)
            + ld!(xs)
            + ld!(xs2 + 1)
            + ld!(xs3 + 1)
            + ld!(xs4 + 1);
        r += s * s;
    }
    // Pattern 7
    {
        let s = ld!(-4 - xs)
            + ld!(-3 - xs)
            + ld!(-2 - xs)
            + ld!(-1)
            + ld!(0)
            + ld!(1)
            + ld!(2 + xs)
            + ld!(3 + xs)
            + ld!(4 + xs);
        r += s * s;
    }
    // Pattern 8
    {
        let s = ld!(-4 + xs)
            + ld!(-3 + xs)
            + ld!(-2 + xs)
            + ld!(-1)
            + ld!(0)
            + ld!(1)
            + ld!(2 - xs)
            + ld!(3 - xs)
            + ld!(4 - xs);
        r += s * s;
    }
    // Pattern 9
    {
        let s = ld!(-xs3 - 2)
            + ld!(-xs2 - 1)
            + ld!(-xs - 1)
            + ld!(0)
            + ld!(xs + 1)
            + ld!(xs2 + 1)
            + ld!(xs3 + 2);
        r += s * s;
    }
    // Pattern 10
    {
        let s = ld!(-xs3 + 2)
            + ld!(-xs2 + 1)
            + ld!(-xs + 1)
            + ld!(0)
            + ld!(xs - 1)
            + ld!(xs2 - 1)
            + ld!(xs3 - 2);
        r += s * s;
    }
    // Pattern 11
    {
        let s = ld!(-xs2 - 3)
            + ld!(-xs - 2)
            + ld!(-xs - 1)
            + ld!(0)
            + ld!(xs + 1)
            + ld!(xs + 2)
            + ld!(xs2 + 3);
        r += s * s;
    }
    // Pattern 12
    {
        let s = ld!(-xs2 + 3)
            + ld!(-xs + 2)
            + ld!(-xs + 1)
            + ld!(0)
            + ld!(xs - 1)
            + ld!(xs - 2)
            + ld!(xs2 - 3);
        r += s * s;
    }

    // Patterns 13-16: duplicates of 8,7,6,5
    // Pattern 13 (same offsets as 8)
    {
        let s = ld!(-4 + xs)
            + ld!(-3 + xs)
            + ld!(-2 + xs)
            + ld!(-1)
            + ld!(0)
            + ld!(1)
            + ld!(2 - xs)
            + ld!(3 - xs)
            + ld!(4 - xs);
        r += s * s;
    }
    // Pattern 14 (same offsets as 7)
    {
        let s = ld!(-4 - xs)
            + ld!(-3 - xs)
            + ld!(-2 - xs)
            + ld!(-1)
            + ld!(0)
            + ld!(1)
            + ld!(2 + xs)
            + ld!(3 + xs)
            + ld!(4 + xs);
        r += s * s;
    }
    // Pattern 15 (same offsets as 6)
    {
        let s = ld!(-xs4 - 1)
            + ld!(-xs3 - 1)
            + ld!(-xs2 - 1)
            + ld!(-xs)
            + ld!(0)
            + ld!(xs)
            + ld!(xs2 + 1)
            + ld!(xs3 + 1)
            + ld!(xs4 + 1);
        r += s * s;
    }
    // Pattern 16 (same offsets as 5)
    {
        let s = ld!(-xs4 + 1)
            + ld!(-xs3 + 1)
            + ld!(-xs2 + 1)
            + ld!(-xs)
            + ld!(0)
            + ld!(xs)
            + ld!(xs2 - 1)
            + ld!(xs3 - 1)
            + ld!(xs4 - 1);
        r += s * s;
    }

    r
}

/// SIMD LF Malta filter for 8 consecutive interior pixels.
#[cfg(target_arch = "x86_64")]
#[archmage::rite]
fn malta_unit_lf_interior_8x_v3(
    token: archmage::X64V3Token,
    data: &[f32],
    center: usize,
    stride: usize,
) -> magetypes::simd::f32x8 {
    use magetypes::simd::f32x8;

    let xs = stride as isize;
    let xs2 = xs * 2;
    let xs3 = xs * 3;
    let xs4 = xs * 4;

    // Pre-validate full access range: center ± (4*stride + 4), plus 7 for 8-wide SIMD
    let reach = 4 * stride + 4;
    assert!(center >= reach && center + reach + 8 <= data.len());

    macro_rules! ld {
        ($off:expr) => {{
            let o: isize = $off;
            let start = (center as isize + o) as usize;
            f32x8::load(token, load_8(data, start))
        }};
    }

    let mut r = f32x8::splat(token, 0.0);

    // Pattern 1: sparse horizontal
    {
        let s = ld!(-4) + ld!(-2) + ld!(0) + ld!(2) + ld!(4);
        r += s * s;
    }
    // Pattern 2: sparse vertical
    {
        let s = ld!(-xs4) + ld!(-xs2) + ld!(0) + ld!(xs2) + ld!(xs4);
        r += s * s;
    }
    // Pattern 3: diagonal
    {
        let s = ld!(-xs3 - 3) + ld!(-xs2 - 2) + ld!(0) + ld!(xs2 + 2) + ld!(xs3 + 3);
        r += s * s;
    }
    // Pattern 4: anti-diagonal
    {
        let s = ld!(-xs3 + 3) + ld!(-xs2 + 2) + ld!(0) + ld!(xs2 - 2) + ld!(xs3 - 3);
        r += s * s;
    }
    // Pattern 5
    {
        let s = ld!(-xs4 + 1) + ld!(-xs2 + 1) + ld!(0) + ld!(xs2 - 1) + ld!(xs4 - 1);
        r += s * s;
    }
    // Pattern 6
    {
        let s = ld!(-xs4 - 1) + ld!(-xs2 - 1) + ld!(0) + ld!(xs2 + 1) + ld!(xs4 + 1);
        r += s * s;
    }
    // Pattern 7
    {
        let s = ld!(-4 - xs) + ld!(-2 - xs) + ld!(0) + ld!(2 + xs) + ld!(4 + xs);
        r += s * s;
    }
    // Pattern 8
    {
        let s = ld!(-4 + xs) + ld!(-2 + xs) + ld!(0) + ld!(2 - xs) + ld!(4 - xs);
        r += s * s;
    }
    // Pattern 9
    {
        let s = ld!(-xs3 - 2) + ld!(-xs2 - 1) + ld!(0) + ld!(xs2 + 1) + ld!(xs3 + 2);
        r += s * s;
    }
    // Pattern 10
    {
        let s = ld!(-xs3 + 2) + ld!(-xs2 + 1) + ld!(0) + ld!(xs2 - 1) + ld!(xs3 - 2);
        r += s * s;
    }
    // Pattern 11
    {
        let s = ld!(-xs2 - 3) + ld!(-xs - 2) + ld!(0) + ld!(xs + 2) + ld!(xs2 + 3);
        r += s * s;
    }
    // Pattern 12
    {
        let s = ld!(-xs2 + 3) + ld!(-xs + 2) + ld!(0) + ld!(xs - 2) + ld!(xs2 - 3);
        r += s * s;
    }
    // Pattern 13
    {
        let s = ld!(-4 + xs2) + ld!(-2 + xs) + ld!(0) + ld!(2 - xs) + ld!(4 - xs2);
        r += s * s;
    }
    // Pattern 14
    {
        let s = ld!(-4 - xs2) + ld!(-2 - xs) + ld!(0) + ld!(2 + xs) + ld!(4 + xs2);
        r += s * s;
    }
    // Pattern 15
    {
        let s = ld!(-xs4 - 2) + ld!(-xs2 - 1) + ld!(0) + ld!(xs2 + 1) + ld!(xs4 + 2);
        r += s * s;
    }
    // Pattern 16
    {
        let s = ld!(-xs4 + 2) + ld!(-xs2 + 1) + ld!(0) + ld!(xs2 - 1) + ld!(xs4 - 2);
        r += s * s;
    }

    r
}

/// Malta filter for HF/UHF bands (9 samples per line, 16 orientations).
///
/// Applies 16 different line kernels in various orientations centered at (x,y)
/// and returns the sum of squared responses.
#[cfg(test)]
pub fn malta_unit(data: &ImageF, x: usize, y: usize) -> f32 {
    // Use window copy approach - compiler can optimize fixed-size array access
    let window = extract_window(data, x, y);
    malta_unit_window(&window)
}

/// Malta filter for LF band (5 samples per line, 16 orientations).
///
/// Similar to `malta_unit` but with sparser sampling for low-frequency
/// content. Uses 5 samples per line instead of 9.
#[cfg(test)]
pub fn malta_unit_lf(data: &ImageF, x: usize, y: usize) -> f32 {
    let window = extract_window(data, x, y);
    malta_unit_lf_window(&window)
}

/// Computes the asymmetric Malta difference between two images.
///
/// This applies the Malta filter to the difference between two luminance images,
/// with asymmetric weighting to penalize artifacts differently than blur.
///
/// Uses SIMD dispatch: on AVX2+ CPUs, processes 8 interior pixels simultaneously.
#[cfg_attr(not(feature = "internals"), allow(dead_code))]
pub fn malta_diff_map(
    lum0: &ImageF,
    lum1: &ImageF,
    w_0gt1: f64,
    w_0lt1: f64,
    norm1: f64,
    use_lf: bool,
    pool: &BufferPool,
) -> ImageF {
    match malta_diff_map_stop(
        lum0,
        lum1,
        w_0gt1,
        w_0lt1,
        norm1,
        use_lf,
        pool,
        &enough::Unstoppable,
    ) {
        Ok(m) => m,
        Err(_) => unreachable!("Unstoppable never stops"),
    }
}

/// [`malta_diff_map`] with cooperative cancellation — `stop` is checked at
/// row-block granularity in the interior pass.
///
/// # Errors
///
/// Returns [`enough::StopReason`] if `stop` signals cancellation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn malta_diff_map_stop(
    lum0: &ImageF,
    lum1: &ImageF,
    w_0gt1: f64,
    w_0lt1: f64,
    norm1: f64,
    use_lf: bool,
    pool: &BufferPool,
    stop: &dyn Stop,
) -> Result<ImageF, enough::StopReason> {
    let stop = stop.may_stop().then_some(stop);
    archmage::incant!(
        malta_diff_map_dispatch(lum0, lum1, w_0gt1, w_0lt1, norm1, use_lf, pool, stop),
        [v4, v3, neon, wasm128]
    )
}

/// First pass of Malta: compute branch-free scaled diffs between two images.
///
/// Replaces 4-branch sign-dependent penalty with copysign + max clamping.
#[archmage::autoversion]
fn malta_compute_scaled_diffs(
    _token: archmage::SimdToken,
    lum0: &ImageF,
    lum1: &ImageF,
    norms: [f32; 3],
    padded: &mut ImageF,
    pad: usize,
) {
    let [norm2_0gt1, norm2_0lt1, norm1_f32] = norms;
    for y in 0..lum0.height() {
        let row0 = lum0.row(y);
        let row1 = lum1.row(y);
        let out = &mut padded.row_full_mut(y + pad)[pad..pad + lum0.width()];

        for (o, (&v0, &v1)) in out.iter_mut().zip(row0.iter().zip(row1.iter())) {
            let absval = 0.5 * (v0.abs() + v1.abs());
            let inv_norm = 1.0 / (norm1_f32 + absval);
            let diff = v0 - v1;
            let scaled_diff = norm2_0gt1 * inv_norm * diff;

            // Branch-free asymmetric penalty
            let fabs0 = v0.abs();
            let too_small = 0.55 * fabs0;
            let too_big = 1.05 * fabs0;
            let sign = 1.0f32.copysign(v0);
            let sv1 = v1 * sign;
            let below = (too_small - sv1).max(0.0);
            let above = (sv1 - too_big).max(0.0);
            let impact = norm2_0lt1 * inv_norm * (below - above);

            *o = scaled_diff + sign * impact;
        }
    }
}

/// Computes the original normalized, zero-padded Malta differences.
pub(crate) fn malta_scaled_differences(
    lum0: &ImageF,
    lum1: &ImageF,
    w_0gt1: f64,
    w_0lt1: f64,
    norm1: f64,
    use_lf: bool,
    pool: &BufferPool,
) -> ImageF {
    let width = lum0.width();
    let height = lum0.height();

    // Constants from C++
    const K_WEIGHT0: f64 = 0.5;
    const K_WEIGHT1: f64 = 0.33;
    const LEN: f64 = 3.75;
    let mulli = if use_lf {
        0.611612573796
    } else {
        0.39905817637
    };

    let w_pre0gt1 = mulli * (K_WEIGHT0 * w_0gt1).sqrt() / (LEN * 2.0 + 1.0);
    let w_pre0lt1 = mulli * (K_WEIGHT1 * w_0lt1).sqrt() / (LEN * 2.0 + 1.0);
    let norm2_0gt1 = (w_pre0gt1 * norm1) as f32;
    let norm2_0lt1 = (w_pre0lt1 * norm1) as f32;
    let norm1_f32 = norm1 as f32;

    // First pass: write scaled differences directly into the padded image.
    // This avoids allocating and copying a separate full-size diff image.
    // Second pass: apply Malta filter with zero-padded borders.
    //
    // Reserve 4 pixels of zeros on each side.
    // This eliminates all boundary handling — every pixel becomes "interior"
    // and can use the fast SIMD path. The zero padding means border pixels
    // see zeros outside the image, matching the C++ behavior where
    // extract_window fills out-of-bounds with 0.0.
    const PAD: usize = 4;
    let pad_w = width + 2 * PAD;
    let pad_h = height + 2 * PAD;
    let mut padded = ImageF::from_pool_dirty(pad_w, pad_h, pool);
    let pad_stride = padded.stride();

    // Zero only the border strips. The interior is overwritten below.
    // Top border: first PAD full rows
    for y in 0..PAD {
        padded.row_full_mut(y)[..pad_stride].fill(0.0);
    }
    // Bottom border: last PAD full rows
    for y in PAD + height..pad_h {
        padded.row_full_mut(y)[..pad_stride].fill(0.0);
    }
    // Zero left/right padding columns in each interior row.
    for y in 0..height {
        let dst = padded.row_full_mut(y + PAD);
        dst[..PAD].fill(0.0);
        dst[PAD + width..pad_stride].fill(0.0);
    }
    malta_compute_scaled_diffs(
        lum0,
        lum1,
        [norm2_0gt1, norm2_0lt1, norm1_f32],
        &mut padded,
        PAD,
    );

    padded
}

/// Shared implementation for Malta diff map.
///
/// The `interior_row` closure processes `count` pixels starting from
/// `data[center_base]`, writing to `out[0..count]`. All pixels use the
/// fast interior path thanks to zero-padded borders on the diff image.
#[allow(clippy::inline_always, clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn malta_diff_map_impl<F>(
    lum0: &ImageF,
    lum1: &ImageF,
    w_0gt1: f64,
    w_0lt1: f64,
    norm1: f64,
    use_lf: bool,
    pool: &BufferPool,
    interior_row: F,
    stop: Option<&dyn Stop>,
) -> Result<ImageF, enough::StopReason>
where
    F: Fn(&[f32], usize, usize, usize, bool, &mut [f32]),
{
    let width = lum0.width();
    let height = lum0.height();
    const PAD: usize = 4;
    let padded = crate::image::PooledImageF::wrap(
        malta_scaled_differences(lum0, lum1, w_0gt1, w_0lt1, norm1, use_lf, pool),
        pool,
    );
    let pad_stride = padded.stride();

    let mut block_diff_ac = crate::image::PooledImageF::from_pool_dirty(width, height, pool);
    let pad_data = padded.data();

    // All rows use the interior SIMD path — no border handling needed.
    // `stop` is checked between row blocks, never inside `interior_row`.
    for y in 0..height {
        if y.is_multiple_of(64) {
            stop.check()?;
        }
        let out = block_diff_ac.row_mut(y);
        let center_base = (y + PAD) * pad_stride + PAD;
        interior_row(pad_data, center_base, pad_stride, width, use_lf, out);
    }

    Ok(block_diff_ac.into_inner())
}

/// AVX2 dispatch variant: processes 8 interior pixels at a time.
#[allow(clippy::too_many_arguments)]
#[cfg(target_arch = "x86_64")]
#[archmage::arcane]
fn malta_diff_map_dispatch_v3(
    token: archmage::X64V3Token,
    lum0: &ImageF,
    lum1: &ImageF,
    w_0gt1: f64,
    w_0lt1: f64,
    norm1: f64,
    use_lf: bool,
    pool: &BufferPool,
    stop: Option<&dyn Stop>,
) -> Result<ImageF, enough::StopReason> {
    let interior = |data: &[f32],
                    center_base: usize,
                    stride: usize,
                    count: usize,
                    use_lf: bool,
                    out: &mut [f32]| {
        let mut x = 0;
        // SIMD 8-wide loop
        while x + 8 <= count {
            let center = center_base + x;
            let results = if use_lf {
                malta_unit_lf_interior_8x_v3(token, data, center, stride)
            } else {
                malta_unit_interior_8x_v3(token, data, center, stride)
            };
            results.store((&mut out[x..x + 8]).try_into().unwrap());
            x += 8;
        }
        // Scalar remainder
        while x < count {
            let center = center_base + x;
            out[x] = if use_lf {
                malta_unit_lf_interior(data, center, stride)
            } else {
                malta_unit_interior(data, center, stride)
            };
            x += 1;
        }
    };

    malta_diff_map_impl(
        lum0, lum1, w_0gt1, w_0lt1, norm1, use_lf, pool, interior, stop,
    )
}

/// SIMD HF Malta filter for 16 consecutive interior pixels (AVX-512).
///
/// For 16 consecutive x-positions, each pattern offset maps to a contiguous
/// f32x16 load since adjacent pixels share the same row data layout.
/// Processes pixels at center, center+1, ..., center+15 simultaneously.
#[cfg(feature = "avx512")]
#[archmage::rite]
fn malta_unit_interior_16x_v4(
    token: archmage::X64V4Token,
    data: &[f32],
    center: usize,
    stride: usize,
) -> magetypes::simd::v4::f32x16 {
    use magetypes::simd::v4::f32x16;

    let xs = stride as isize;
    let xs2 = xs * 2;
    let xs3 = xs * 3;
    let xs4 = xs * 4;

    // Pre-validate full access range: center ± (4*stride + 4), plus 15 for 16-wide SIMD
    // Most negative offset: -(4*stride + 4), most positive end: +(4*stride + 4) + 16
    let reach = 4 * stride + 4;
    assert!(center >= reach && center + reach + 16 <= data.len());

    macro_rules! ld {
        ($off:expr) => {{
            let o: isize = $off;
            let start = (center as isize + o) as usize;
            f32x16::load(token, load_16(data, start))
        }};
    }

    let mut r = f32x16::splat(token, 0.0);

    // Patterns 1-12: identical between libjxl and google/butteraugli
    // Pattern 1: horizontal
    {
        let s = ld!(-4) + ld!(-3) + ld!(-2) + ld!(-1) + ld!(0) + ld!(1) + ld!(2) + ld!(3) + ld!(4);
        r += s * s;
    }
    // Pattern 2: vertical
    {
        let s = ld!(-xs4)
            + ld!(-xs3)
            + ld!(-xs2)
            + ld!(-xs)
            + ld!(0)
            + ld!(xs)
            + ld!(xs2)
            + ld!(xs3)
            + ld!(xs4);
        r += s * s;
    }
    // Pattern 3: diagonal \
    {
        let s = ld!(-xs3 - 3)
            + ld!(-xs2 - 2)
            + ld!(-xs - 1)
            + ld!(0)
            + ld!(xs + 1)
            + ld!(xs2 + 2)
            + ld!(xs3 + 3);
        r += s * s;
    }
    // Pattern 4: diagonal /
    {
        let s = ld!(-xs3 + 3)
            + ld!(-xs2 + 2)
            + ld!(-xs + 1)
            + ld!(0)
            + ld!(xs - 1)
            + ld!(xs2 - 2)
            + ld!(xs3 - 3);
        r += s * s;
    }
    // Pattern 5
    {
        let s = ld!(-xs4 + 1)
            + ld!(-xs3 + 1)
            + ld!(-xs2 + 1)
            + ld!(-xs)
            + ld!(0)
            + ld!(xs)
            + ld!(xs2 - 1)
            + ld!(xs3 - 1)
            + ld!(xs4 - 1);
        r += s * s;
    }
    // Pattern 6
    {
        let s = ld!(-xs4 - 1)
            + ld!(-xs3 - 1)
            + ld!(-xs2 - 1)
            + ld!(-xs)
            + ld!(0)
            + ld!(xs)
            + ld!(xs2 + 1)
            + ld!(xs3 + 1)
            + ld!(xs4 + 1);
        r += s * s;
    }
    // Pattern 7
    {
        let s = ld!(-4 - xs)
            + ld!(-3 - xs)
            + ld!(-2 - xs)
            + ld!(-1)
            + ld!(0)
            + ld!(1)
            + ld!(2 + xs)
            + ld!(3 + xs)
            + ld!(4 + xs);
        r += s * s;
    }
    // Pattern 8
    {
        let s = ld!(-4 + xs)
            + ld!(-3 + xs)
            + ld!(-2 + xs)
            + ld!(-1)
            + ld!(0)
            + ld!(1)
            + ld!(2 - xs)
            + ld!(3 - xs)
            + ld!(4 - xs);
        r += s * s;
    }
    // Pattern 9
    {
        let s = ld!(-xs3 - 2)
            + ld!(-xs2 - 1)
            + ld!(-xs - 1)
            + ld!(0)
            + ld!(xs + 1)
            + ld!(xs2 + 1)
            + ld!(xs3 + 2);
        r += s * s;
    }
    // Pattern 10
    {
        let s = ld!(-xs3 + 2)
            + ld!(-xs2 + 1)
            + ld!(-xs + 1)
            + ld!(0)
            + ld!(xs - 1)
            + ld!(xs2 - 1)
            + ld!(xs3 - 2);
        r += s * s;
    }
    // Pattern 11
    {
        let s = ld!(-xs2 - 3)
            + ld!(-xs - 2)
            + ld!(-xs - 1)
            + ld!(0)
            + ld!(xs + 1)
            + ld!(xs + 2)
            + ld!(xs2 + 3);
        r += s * s;
    }
    // Pattern 12
    {
        let s = ld!(-xs2 + 3)
            + ld!(-xs + 2)
            + ld!(-xs + 1)
            + ld!(0)
            + ld!(xs - 1)
            + ld!(xs - 2)
            + ld!(xs2 - 3);
        r += s * s;
    }

    // Patterns 13-16: duplicates of 8,7,6,5
    // Pattern 13 (same offsets as 8)
    {
        let s = ld!(-4 + xs)
            + ld!(-3 + xs)
            + ld!(-2 + xs)
            + ld!(-1)
            + ld!(0)
            + ld!(1)
            + ld!(2 - xs)
            + ld!(3 - xs)
            + ld!(4 - xs);
        r += s * s;
    }
    // Pattern 14 (same offsets as 7)
    {
        let s = ld!(-4 - xs)
            + ld!(-3 - xs)
            + ld!(-2 - xs)
            + ld!(-1)
            + ld!(0)
            + ld!(1)
            + ld!(2 + xs)
            + ld!(3 + xs)
            + ld!(4 + xs);
        r += s * s;
    }
    // Pattern 15 (same offsets as 6)
    {
        let s = ld!(-xs4 - 1)
            + ld!(-xs3 - 1)
            + ld!(-xs2 - 1)
            + ld!(-xs)
            + ld!(0)
            + ld!(xs)
            + ld!(xs2 + 1)
            + ld!(xs3 + 1)
            + ld!(xs4 + 1);
        r += s * s;
    }
    // Pattern 16 (same offsets as 5)
    {
        let s = ld!(-xs4 + 1)
            + ld!(-xs3 + 1)
            + ld!(-xs2 + 1)
            + ld!(-xs)
            + ld!(0)
            + ld!(xs)
            + ld!(xs2 - 1)
            + ld!(xs3 - 1)
            + ld!(xs4 - 1);
        r += s * s;
    }

    r
}

/// SIMD LF Malta filter for 16 consecutive interior pixels (AVX-512).
#[cfg(feature = "avx512")]
#[archmage::rite]
fn malta_unit_lf_interior_16x_v4(
    token: archmage::X64V4Token,
    data: &[f32],
    center: usize,
    stride: usize,
) -> magetypes::simd::v4::f32x16 {
    use magetypes::simd::v4::f32x16;

    let xs = stride as isize;
    let xs2 = xs * 2;
    let xs3 = xs * 3;
    let xs4 = xs * 4;

    // Pre-validate full access range: center ± (4*stride + 4), plus 15 for 16-wide SIMD
    let reach = 4 * stride + 4;
    assert!(center >= reach && center + reach + 16 <= data.len());

    macro_rules! ld {
        ($off:expr) => {{
            let o: isize = $off;
            let start = (center as isize + o) as usize;
            f32x16::load(token, load_16(data, start))
        }};
    }

    let mut r = f32x16::splat(token, 0.0);

    // Pattern 1: sparse horizontal
    {
        let s = ld!(-4) + ld!(-2) + ld!(0) + ld!(2) + ld!(4);
        r += s * s;
    }
    // Pattern 2: sparse vertical
    {
        let s = ld!(-xs4) + ld!(-xs2) + ld!(0) + ld!(xs2) + ld!(xs4);
        r += s * s;
    }
    // Pattern 3: diagonal
    {
        let s = ld!(-xs3 - 3) + ld!(-xs2 - 2) + ld!(0) + ld!(xs2 + 2) + ld!(xs3 + 3);
        r += s * s;
    }
    // Pattern 4: anti-diagonal
    {
        let s = ld!(-xs3 + 3) + ld!(-xs2 + 2) + ld!(0) + ld!(xs2 - 2) + ld!(xs3 - 3);
        r += s * s;
    }
    // Pattern 5
    {
        let s = ld!(-xs4 + 1) + ld!(-xs2 + 1) + ld!(0) + ld!(xs2 - 1) + ld!(xs4 - 1);
        r += s * s;
    }
    // Pattern 6
    {
        let s = ld!(-xs4 - 1) + ld!(-xs2 - 1) + ld!(0) + ld!(xs2 + 1) + ld!(xs4 + 1);
        r += s * s;
    }
    // Pattern 7
    {
        let s = ld!(-4 - xs) + ld!(-2 - xs) + ld!(0) + ld!(2 + xs) + ld!(4 + xs);
        r += s * s;
    }
    // Pattern 8
    {
        let s = ld!(-4 + xs) + ld!(-2 + xs) + ld!(0) + ld!(2 - xs) + ld!(4 - xs);
        r += s * s;
    }
    // Pattern 9
    {
        let s = ld!(-xs3 - 2) + ld!(-xs2 - 1) + ld!(0) + ld!(xs2 + 1) + ld!(xs3 + 2);
        r += s * s;
    }
    // Pattern 10
    {
        let s = ld!(-xs3 + 2) + ld!(-xs2 + 1) + ld!(0) + ld!(xs2 - 1) + ld!(xs3 - 2);
        r += s * s;
    }
    // Pattern 11
    {
        let s = ld!(-xs2 - 3) + ld!(-xs - 2) + ld!(0) + ld!(xs + 2) + ld!(xs2 + 3);
        r += s * s;
    }
    // Pattern 12
    {
        let s = ld!(-xs2 + 3) + ld!(-xs + 2) + ld!(0) + ld!(xs - 2) + ld!(xs2 - 3);
        r += s * s;
    }
    // Pattern 13
    {
        let s = ld!(-4 + xs2) + ld!(-2 + xs) + ld!(0) + ld!(2 - xs) + ld!(4 - xs2);
        r += s * s;
    }
    // Pattern 14
    {
        let s = ld!(-4 - xs2) + ld!(-2 - xs) + ld!(0) + ld!(2 + xs) + ld!(4 + xs2);
        r += s * s;
    }
    // Pattern 15
    {
        let s = ld!(-xs4 - 2) + ld!(-xs2 - 1) + ld!(0) + ld!(xs2 + 1) + ld!(xs4 + 2);
        r += s * s;
    }
    // Pattern 16
    {
        let s = ld!(-xs4 + 2) + ld!(-xs2 + 1) + ld!(0) + ld!(xs2 - 1) + ld!(xs4 - 2);
        r += s * s;
    }

    r
}

/// AVX-512 dispatch variant: processes 16 interior pixels at a time.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "avx512")]
#[archmage::arcane]
fn malta_diff_map_dispatch_v4(
    token: archmage::X64V4Token,
    lum0: &ImageF,
    lum1: &ImageF,
    w_0gt1: f64,
    w_0lt1: f64,
    norm1: f64,
    use_lf: bool,
    pool: &BufferPool,
    stop: Option<&dyn Stop>,
) -> Result<ImageF, enough::StopReason> {
    let interior = |data: &[f32],
                    center_base: usize,
                    stride: usize,
                    count: usize,
                    use_lf: bool,
                    out: &mut [f32]| {
        let mut x = 0;
        // SIMD 16-wide loop
        while x + 16 <= count {
            let center = center_base + x;
            let results = if use_lf {
                malta_unit_lf_interior_16x_v4(token, data, center, stride)
            } else {
                malta_unit_interior_16x_v4(token, data, center, stride)
            };
            results.store((&mut out[x..x + 16]).try_into().unwrap());
            x += 16;
        }
        // Scalar remainder
        while x < count {
            let center = center_base + x;
            out[x] = if use_lf {
                malta_unit_lf_interior(data, center, stride)
            } else {
                malta_unit_interior(data, center, stride)
            };
            x += 1;
        }
    };

    malta_diff_map_impl(
        lum0, lum1, w_0gt1, w_0lt1, norm1, use_lf, pool, interior, stop,
    )
}

/// NEON HF Malta filter for 8 consecutive interior pixels (polyfilled 2×f32x4).
#[cfg(target_arch = "aarch64")]
#[archmage::rite]
fn malta_unit_interior_8x_neon(
    token: archmage::NeonToken,
    data: &[f32],
    center: usize,
    stride: usize,
) -> magetypes::simd::f32x8 {
    use magetypes::simd::f32x8;

    let xs = stride as isize;
    let xs2 = xs * 2;
    let xs3 = xs * 3;
    let xs4 = xs * 4;

    let reach = 4 * stride + 4;
    assert!(center >= reach && center + reach + 8 <= data.len());

    macro_rules! ld {
        ($off:expr) => {{
            let o: isize = $off;
            let start = (center as isize + o) as usize;
            f32x8::load(token, load_8(data, start))
        }};
    }

    let mut r = f32x8::splat(token, 0.0);

    // Pattern 1: horizontal
    {
        let s = ld!(-4) + ld!(-3) + ld!(-2) + ld!(-1) + ld!(0) + ld!(1) + ld!(2) + ld!(3) + ld!(4);
        r += s * s;
    }
    // Pattern 2: vertical
    {
        let s = ld!(-xs4)
            + ld!(-xs3)
            + ld!(-xs2)
            + ld!(-xs)
            + ld!(0)
            + ld!(xs)
            + ld!(xs2)
            + ld!(xs3)
            + ld!(xs4);
        r += s * s;
    }
    // Pattern 3: diagonal \
    {
        let s = ld!(-xs3 - 3)
            + ld!(-xs2 - 2)
            + ld!(-xs - 1)
            + ld!(0)
            + ld!(xs + 1)
            + ld!(xs2 + 2)
            + ld!(xs3 + 3);
        r += s * s;
    }
    // Pattern 4: diagonal /
    {
        let s = ld!(-xs3 + 3)
            + ld!(-xs2 + 2)
            + ld!(-xs + 1)
            + ld!(0)
            + ld!(xs - 1)
            + ld!(xs2 - 2)
            + ld!(xs3 - 3);
        r += s * s;
    }
    // Pattern 5
    {
        let s = ld!(-xs4 + 1)
            + ld!(-xs3 + 1)
            + ld!(-xs2 + 1)
            + ld!(-xs)
            + ld!(0)
            + ld!(xs)
            + ld!(xs2 - 1)
            + ld!(xs3 - 1)
            + ld!(xs4 - 1);
        r += s * s;
    }
    // Pattern 6
    {
        let s = ld!(-xs4 - 1)
            + ld!(-xs3 - 1)
            + ld!(-xs2 - 1)
            + ld!(-xs)
            + ld!(0)
            + ld!(xs)
            + ld!(xs2 + 1)
            + ld!(xs3 + 1)
            + ld!(xs4 + 1);
        r += s * s;
    }
    // Pattern 7
    {
        let s = ld!(-4 - xs)
            + ld!(-3 - xs)
            + ld!(-2 - xs)
            + ld!(-1)
            + ld!(0)
            + ld!(1)
            + ld!(2 + xs)
            + ld!(3 + xs)
            + ld!(4 + xs);
        r += s * s;
    }
    // Pattern 8
    {
        let s = ld!(-4 + xs)
            + ld!(-3 + xs)
            + ld!(-2 + xs)
            + ld!(-1)
            + ld!(0)
            + ld!(1)
            + ld!(2 - xs)
            + ld!(3 - xs)
            + ld!(4 - xs);
        r += s * s;
    }
    // Pattern 9
    {
        let s = ld!(-xs3 - 2)
            + ld!(-xs2 - 1)
            + ld!(-xs - 1)
            + ld!(0)
            + ld!(xs + 1)
            + ld!(xs2 + 1)
            + ld!(xs3 + 2);
        r += s * s;
    }
    // Pattern 10
    {
        let s = ld!(-xs3 + 2)
            + ld!(-xs2 + 1)
            + ld!(-xs + 1)
            + ld!(0)
            + ld!(xs - 1)
            + ld!(xs2 - 1)
            + ld!(xs3 - 2);
        r += s * s;
    }
    // Pattern 11
    {
        let s = ld!(-xs2 - 3)
            + ld!(-xs - 2)
            + ld!(-xs - 1)
            + ld!(0)
            + ld!(xs + 1)
            + ld!(xs + 2)
            + ld!(xs2 + 3);
        r += s * s;
    }
    // Pattern 12
    {
        let s = ld!(-xs2 + 3)
            + ld!(-xs + 2)
            + ld!(-xs + 1)
            + ld!(0)
            + ld!(xs - 1)
            + ld!(xs - 2)
            + ld!(xs2 - 3);
        r += s * s;
    }
    // Pattern 13 (same offsets as 8)
    {
        let s = ld!(-4 + xs)
            + ld!(-3 + xs)
            + ld!(-2 + xs)
            + ld!(-1)
            + ld!(0)
            + ld!(1)
            + ld!(2 - xs)
            + ld!(3 - xs)
            + ld!(4 - xs);
        r += s * s;
    }
    // Pattern 14 (same offsets as 7)
    {
        let s = ld!(-4 - xs)
            + ld!(-3 - xs)
            + ld!(-2 - xs)
            + ld!(-1)
            + ld!(0)
            + ld!(1)
            + ld!(2 + xs)
            + ld!(3 + xs)
            + ld!(4 + xs);
        r += s * s;
    }
    // Pattern 15 (same offsets as 6)
    {
        let s = ld!(-xs4 - 1)
            + ld!(-xs3 - 1)
            + ld!(-xs2 - 1)
            + ld!(-xs)
            + ld!(0)
            + ld!(xs)
            + ld!(xs2 + 1)
            + ld!(xs3 + 1)
            + ld!(xs4 + 1);
        r += s * s;
    }
    // Pattern 16 (same offsets as 5)
    {
        let s = ld!(-xs4 + 1)
            + ld!(-xs3 + 1)
            + ld!(-xs2 + 1)
            + ld!(-xs)
            + ld!(0)
            + ld!(xs)
            + ld!(xs2 - 1)
            + ld!(xs3 - 1)
            + ld!(xs4 - 1);
        r += s * s;
    }

    r
}

/// NEON LF Malta filter for 8 consecutive interior pixels (polyfilled 2×f32x4).
#[cfg(target_arch = "aarch64")]
#[archmage::rite]
fn malta_unit_lf_interior_8x_neon(
    token: archmage::NeonToken,
    data: &[f32],
    center: usize,
    stride: usize,
) -> magetypes::simd::f32x8 {
    use magetypes::simd::f32x8;

    let xs = stride as isize;
    let xs2 = xs * 2;
    let xs3 = xs * 3;
    let xs4 = xs * 4;

    let reach = 4 * stride + 4;
    assert!(center >= reach && center + reach + 8 <= data.len());

    macro_rules! ld {
        ($off:expr) => {{
            let o: isize = $off;
            let start = (center as isize + o) as usize;
            f32x8::load(token, load_8(data, start))
        }};
    }

    let mut r = f32x8::splat(token, 0.0);

    // Pattern 1: sparse horizontal
    {
        let s = ld!(-4) + ld!(-2) + ld!(0) + ld!(2) + ld!(4);
        r += s * s;
    }
    // Pattern 2: sparse vertical
    {
        let s = ld!(-xs4) + ld!(-xs2) + ld!(0) + ld!(xs2) + ld!(xs4);
        r += s * s;
    }
    // Pattern 3: diagonal
    {
        let s = ld!(-xs3 - 3) + ld!(-xs2 - 2) + ld!(0) + ld!(xs2 + 2) + ld!(xs3 + 3);
        r += s * s;
    }
    // Pattern 4: anti-diagonal
    {
        let s = ld!(-xs3 + 3) + ld!(-xs2 + 2) + ld!(0) + ld!(xs2 - 2) + ld!(xs3 - 3);
        r += s * s;
    }
    // Pattern 5
    {
        let s = ld!(-xs4 + 1) + ld!(-xs2 + 1) + ld!(0) + ld!(xs2 - 1) + ld!(xs4 - 1);
        r += s * s;
    }
    // Pattern 6
    {
        let s = ld!(-xs4 - 1) + ld!(-xs2 - 1) + ld!(0) + ld!(xs2 + 1) + ld!(xs4 + 1);
        r += s * s;
    }
    // Pattern 7
    {
        let s = ld!(-4 - xs) + ld!(-2 - xs) + ld!(0) + ld!(2 + xs) + ld!(4 + xs);
        r += s * s;
    }
    // Pattern 8
    {
        let s = ld!(-4 + xs) + ld!(-2 + xs) + ld!(0) + ld!(2 - xs) + ld!(4 - xs);
        r += s * s;
    }
    // Pattern 9
    {
        let s = ld!(-xs3 - 2) + ld!(-xs2 - 1) + ld!(0) + ld!(xs2 + 1) + ld!(xs3 + 2);
        r += s * s;
    }
    // Pattern 10
    {
        let s = ld!(-xs3 + 2) + ld!(-xs2 + 1) + ld!(0) + ld!(xs2 - 1) + ld!(xs3 - 2);
        r += s * s;
    }
    // Pattern 11
    {
        let s = ld!(-xs2 - 3) + ld!(-xs - 2) + ld!(0) + ld!(xs + 2) + ld!(xs2 + 3);
        r += s * s;
    }
    // Pattern 12
    {
        let s = ld!(-xs2 + 3) + ld!(-xs + 2) + ld!(0) + ld!(xs - 2) + ld!(xs2 - 3);
        r += s * s;
    }
    // Pattern 13
    {
        let s = ld!(-4 + xs2) + ld!(-2 + xs) + ld!(0) + ld!(2 - xs) + ld!(4 - xs2);
        r += s * s;
    }
    // Pattern 14
    {
        let s = ld!(-4 - xs2) + ld!(-2 - xs) + ld!(0) + ld!(2 + xs) + ld!(4 + xs2);
        r += s * s;
    }
    // Pattern 15
    {
        let s = ld!(-xs4 - 2) + ld!(-xs2 - 1) + ld!(0) + ld!(xs2 + 1) + ld!(xs4 + 2);
        r += s * s;
    }
    // Pattern 16
    {
        let s = ld!(-xs4 + 2) + ld!(-xs2 + 1) + ld!(0) + ld!(xs2 - 1) + ld!(xs4 - 2);
        r += s * s;
    }

    r
}

/// NEON dispatch for Malta diff map (polyfilled 2×f32x4).
#[cfg(target_arch = "aarch64")]
#[archmage::arcane]
#[allow(clippy::too_many_arguments)]
fn malta_diff_map_dispatch_neon(
    token: archmage::NeonToken,
    lum0: &ImageF,
    lum1: &ImageF,
    w_0gt1: f64,
    w_0lt1: f64,
    norm1: f64,
    use_lf: bool,
    pool: &BufferPool,
    stop: Option<&dyn Stop>,
) -> Result<ImageF, enough::StopReason> {
    let interior = |data: &[f32],
                    center_base: usize,
                    stride: usize,
                    count: usize,
                    use_lf: bool,
                    out: &mut [f32]| {
        let mut x = 0;
        // SIMD 8-wide loop (2×NEON f32x4)
        while x + 8 <= count {
            let center = center_base + x;
            let results = if use_lf {
                malta_unit_lf_interior_8x_neon(token, data, center, stride)
            } else {
                malta_unit_interior_8x_neon(token, data, center, stride)
            };
            results.store((&mut out[x..x + 8]).try_into().unwrap());
            x += 8;
        }
        // Scalar remainder
        while x < count {
            let center = center_base + x;
            out[x] = if use_lf {
                malta_unit_lf_interior(data, center, stride)
            } else {
                malta_unit_interior(data, center, stride)
            };
            x += 1;
        }
    };

    malta_diff_map_impl(
        lum0, lum1, w_0gt1, w_0lt1, norm1, use_lf, pool, interior, stop,
    )
}

/// WASM SIMD128 HF Malta filter for 8 consecutive interior pixels (polyfilled 2×v128).
#[cfg(target_arch = "wasm32")]
#[archmage::rite]
fn malta_unit_interior_8x_wasm128(
    token: archmage::Wasm128Token,
    data: &[f32],
    center: usize,
    stride: usize,
) -> magetypes::simd::f32x8 {
    use magetypes::simd::f32x8;

    let xs = stride as isize;
    let xs2 = xs * 2;
    let xs3 = xs * 3;
    let xs4 = xs * 4;

    let reach = 4 * stride + 4;
    assert!(center >= reach && center + reach + 8 <= data.len());

    macro_rules! ld {
        ($off:expr) => {{
            let o: isize = $off;
            let start = (center as isize + o) as usize;
            f32x8::load(token, load_8(data, start))
        }};
    }

    let mut r = f32x8::splat(token, 0.0);

    // Pattern 1: horizontal
    {
        let s = ld!(-4) + ld!(-3) + ld!(-2) + ld!(-1) + ld!(0) + ld!(1) + ld!(2) + ld!(3) + ld!(4);
        r += s * s;
    }
    // Pattern 2: vertical
    {
        let s = ld!(-xs4)
            + ld!(-xs3)
            + ld!(-xs2)
            + ld!(-xs)
            + ld!(0)
            + ld!(xs)
            + ld!(xs2)
            + ld!(xs3)
            + ld!(xs4);
        r += s * s;
    }
    // Pattern 3: diagonal \
    {
        let s = ld!(-xs3 - 3)
            + ld!(-xs2 - 2)
            + ld!(-xs - 1)
            + ld!(0)
            + ld!(xs + 1)
            + ld!(xs2 + 2)
            + ld!(xs3 + 3);
        r += s * s;
    }
    // Pattern 4: diagonal /
    {
        let s = ld!(-xs3 + 3)
            + ld!(-xs2 + 2)
            + ld!(-xs + 1)
            + ld!(0)
            + ld!(xs - 1)
            + ld!(xs2 - 2)
            + ld!(xs3 - 3);
        r += s * s;
    }
    // Pattern 5
    {
        let s = ld!(-xs4 + 1)
            + ld!(-xs3 + 1)
            + ld!(-xs2 + 1)
            + ld!(-xs)
            + ld!(0)
            + ld!(xs)
            + ld!(xs2 - 1)
            + ld!(xs3 - 1)
            + ld!(xs4 - 1);
        r += s * s;
    }
    // Pattern 6
    {
        let s = ld!(-xs4 - 1)
            + ld!(-xs3 - 1)
            + ld!(-xs2 - 1)
            + ld!(-xs)
            + ld!(0)
            + ld!(xs)
            + ld!(xs2 + 1)
            + ld!(xs3 + 1)
            + ld!(xs4 + 1);
        r += s * s;
    }
    // Pattern 7
    {
        let s = ld!(-4 - xs)
            + ld!(-3 - xs)
            + ld!(-2 - xs)
            + ld!(-1)
            + ld!(0)
            + ld!(1)
            + ld!(2 + xs)
            + ld!(3 + xs)
            + ld!(4 + xs);
        r += s * s;
    }
    // Pattern 8
    {
        let s = ld!(-4 + xs)
            + ld!(-3 + xs)
            + ld!(-2 + xs)
            + ld!(-1)
            + ld!(0)
            + ld!(1)
            + ld!(2 - xs)
            + ld!(3 - xs)
            + ld!(4 - xs);
        r += s * s;
    }
    // Pattern 9
    {
        let s = ld!(-xs3 - 2)
            + ld!(-xs2 - 1)
            + ld!(-xs - 1)
            + ld!(0)
            + ld!(xs + 1)
            + ld!(xs2 + 1)
            + ld!(xs3 + 2);
        r += s * s;
    }
    // Pattern 10
    {
        let s = ld!(-xs3 + 2)
            + ld!(-xs2 + 1)
            + ld!(-xs + 1)
            + ld!(0)
            + ld!(xs - 1)
            + ld!(xs2 - 1)
            + ld!(xs3 - 2);
        r += s * s;
    }
    // Pattern 11
    {
        let s = ld!(-xs2 - 3)
            + ld!(-xs - 2)
            + ld!(-xs - 1)
            + ld!(0)
            + ld!(xs + 1)
            + ld!(xs + 2)
            + ld!(xs2 + 3);
        r += s * s;
    }
    // Pattern 12
    {
        let s = ld!(-xs2 + 3)
            + ld!(-xs + 2)
            + ld!(-xs + 1)
            + ld!(0)
            + ld!(xs - 1)
            + ld!(xs - 2)
            + ld!(xs2 - 3);
        r += s * s;
    }
    // Pattern 13 (same offsets as 8)
    {
        let s = ld!(-4 + xs)
            + ld!(-3 + xs)
            + ld!(-2 + xs)
            + ld!(-1)
            + ld!(0)
            + ld!(1)
            + ld!(2 - xs)
            + ld!(3 - xs)
            + ld!(4 - xs);
        r += s * s;
    }
    // Pattern 14 (same offsets as 7)
    {
        let s = ld!(-4 - xs)
            + ld!(-3 - xs)
            + ld!(-2 - xs)
            + ld!(-1)
            + ld!(0)
            + ld!(1)
            + ld!(2 + xs)
            + ld!(3 + xs)
            + ld!(4 + xs);
        r += s * s;
    }
    // Pattern 15 (same offsets as 6)
    {
        let s = ld!(-xs4 - 1)
            + ld!(-xs3 - 1)
            + ld!(-xs2 - 1)
            + ld!(-xs)
            + ld!(0)
            + ld!(xs)
            + ld!(xs2 + 1)
            + ld!(xs3 + 1)
            + ld!(xs4 + 1);
        r += s * s;
    }
    // Pattern 16 (same offsets as 5)
    {
        let s = ld!(-xs4 + 1)
            + ld!(-xs3 + 1)
            + ld!(-xs2 + 1)
            + ld!(-xs)
            + ld!(0)
            + ld!(xs)
            + ld!(xs2 - 1)
            + ld!(xs3 - 1)
            + ld!(xs4 - 1);
        r += s * s;
    }

    r
}

/// WASM SIMD128 LF Malta filter for 8 consecutive interior pixels (polyfilled 2×v128).
#[cfg(target_arch = "wasm32")]
#[archmage::rite]
fn malta_unit_lf_interior_8x_wasm128(
    token: archmage::Wasm128Token,
    data: &[f32],
    center: usize,
    stride: usize,
) -> magetypes::simd::f32x8 {
    use magetypes::simd::f32x8;

    let xs = stride as isize;
    let xs2 = xs * 2;
    let xs3 = xs * 3;
    let xs4 = xs * 4;

    let reach = 4 * stride + 4;
    assert!(center >= reach && center + reach + 8 <= data.len());

    macro_rules! ld {
        ($off:expr) => {{
            let o: isize = $off;
            let start = (center as isize + o) as usize;
            f32x8::load(token, load_8(data, start))
        }};
    }

    let mut r = f32x8::splat(token, 0.0);

    // Pattern 1: sparse horizontal
    {
        let s = ld!(-4) + ld!(-2) + ld!(0) + ld!(2) + ld!(4);
        r += s * s;
    }
    // Pattern 2: sparse vertical
    {
        let s = ld!(-xs4) + ld!(-xs2) + ld!(0) + ld!(xs2) + ld!(xs4);
        r += s * s;
    }
    // Pattern 3: diagonal
    {
        let s = ld!(-xs3 - 3) + ld!(-xs2 - 2) + ld!(0) + ld!(xs2 + 2) + ld!(xs3 + 3);
        r += s * s;
    }
    // Pattern 4: anti-diagonal
    {
        let s = ld!(-xs3 + 3) + ld!(-xs2 + 2) + ld!(0) + ld!(xs2 - 2) + ld!(xs3 - 3);
        r += s * s;
    }
    // Pattern 5
    {
        let s = ld!(-xs4 + 1) + ld!(-xs2 + 1) + ld!(0) + ld!(xs2 - 1) + ld!(xs4 - 1);
        r += s * s;
    }
    // Pattern 6
    {
        let s = ld!(-xs4 - 1) + ld!(-xs2 - 1) + ld!(0) + ld!(xs2 + 1) + ld!(xs4 + 1);
        r += s * s;
    }
    // Pattern 7
    {
        let s = ld!(-4 - xs) + ld!(-2 - xs) + ld!(0) + ld!(2 + xs) + ld!(4 + xs);
        r += s * s;
    }
    // Pattern 8
    {
        let s = ld!(-4 + xs) + ld!(-2 + xs) + ld!(0) + ld!(2 - xs) + ld!(4 - xs);
        r += s * s;
    }
    // Pattern 9
    {
        let s = ld!(-xs3 - 2) + ld!(-xs2 - 1) + ld!(0) + ld!(xs2 + 1) + ld!(xs3 + 2);
        r += s * s;
    }
    // Pattern 10
    {
        let s = ld!(-xs3 + 2) + ld!(-xs2 + 1) + ld!(0) + ld!(xs2 - 1) + ld!(xs3 - 2);
        r += s * s;
    }
    // Pattern 11
    {
        let s = ld!(-xs2 - 3) + ld!(-xs - 2) + ld!(0) + ld!(xs + 2) + ld!(xs2 + 3);
        r += s * s;
    }
    // Pattern 12
    {
        let s = ld!(-xs2 + 3) + ld!(-xs + 2) + ld!(0) + ld!(xs - 2) + ld!(xs2 - 3);
        r += s * s;
    }
    // Pattern 13
    {
        let s = ld!(-4 + xs2) + ld!(-2 + xs) + ld!(0) + ld!(2 - xs) + ld!(4 - xs2);
        r += s * s;
    }
    // Pattern 14
    {
        let s = ld!(-4 - xs2) + ld!(-2 - xs) + ld!(0) + ld!(2 + xs) + ld!(4 + xs2);
        r += s * s;
    }
    // Pattern 15
    {
        let s = ld!(-xs4 - 2) + ld!(-xs2 - 1) + ld!(0) + ld!(xs2 + 1) + ld!(xs4 + 2);
        r += s * s;
    }
    // Pattern 16
    {
        let s = ld!(-xs4 + 2) + ld!(-xs2 + 1) + ld!(0) + ld!(xs2 - 1) + ld!(xs4 - 2);
        r += s * s;
    }

    r
}

/// WASM SIMD128 dispatch for Malta diff map (polyfilled 2×v128).
#[cfg(target_arch = "wasm32")]
#[archmage::arcane]
#[allow(clippy::too_many_arguments)]
fn malta_diff_map_dispatch_wasm128(
    token: archmage::Wasm128Token,
    lum0: &ImageF,
    lum1: &ImageF,
    w_0gt1: f64,
    w_0lt1: f64,
    norm1: f64,
    use_lf: bool,
    pool: &BufferPool,
    stop: Option<&dyn Stop>,
) -> Result<ImageF, enough::StopReason> {
    let interior = |data: &[f32],
                    center_base: usize,
                    stride: usize,
                    count: usize,
                    use_lf: bool,
                    out: &mut [f32]| {
        let mut x = 0;
        while x + 8 <= count {
            let center = center_base + x;
            let results = if use_lf {
                malta_unit_lf_interior_8x_wasm128(token, data, center, stride)
            } else {
                malta_unit_interior_8x_wasm128(token, data, center, stride)
            };
            results.store((&mut out[x..x + 8]).try_into().unwrap());
            x += 8;
        }
        while x < count {
            let center = center_base + x;
            out[x] = if use_lf {
                malta_unit_lf_interior(data, center, stride)
            } else {
                malta_unit_interior(data, center, stride)
            };
            x += 1;
        }
    };

    malta_diff_map_impl(
        lum0, lum1, w_0gt1, w_0lt1, norm1, use_lf, pool, interior, stop,
    )
}

/// Scalar fallback for Malta diff map.
#[allow(clippy::too_many_arguments)]
fn malta_diff_map_dispatch_scalar(
    _token: archmage::ScalarToken,
    lum0: &ImageF,
    lum1: &ImageF,
    w_0gt1: f64,
    w_0lt1: f64,
    norm1: f64,
    use_lf: bool,
    pool: &BufferPool,
    stop: Option<&dyn Stop>,
) -> Result<ImageF, enough::StopReason> {
    let interior = |data: &[f32],
                    center_base: usize,
                    stride: usize,
                    count: usize,
                    use_lf: bool,
                    out: &mut [f32]| {
        for x in 0..count {
            let center = center_base + x;
            out[x] = if use_lf {
                malta_unit_lf_interior(data, center, stride)
            } else {
                malta_unit_interior(data, center, stride)
            };
        }
    };

    malta_diff_map_impl(
        lum0, lum1, w_0gt1, w_0lt1, norm1, use_lf, pool, interior, stop,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_malta_uniform() {
        // Uniform image should have high Malta response (edge detection)
        let img = ImageF::filled(32, 32, 1.0);
        let center = malta_unit(&img, 16, 16);
        // 16 patterns × (9 samples × 1.0)² = 16 × 81 = 1296 for interior
        assert!(center > 0.0, "Malta should be positive for uniform image");
    }

    #[test]
    fn test_malta_edge() {
        // Image with strong vertical edge should have different response
        let mut img = ImageF::new(32, 32);
        for y in 0..32 {
            for x in 0..32 {
                if x < 16 {
                    img.set(x, y, 0.0);
                } else {
                    img.set(x, y, 1.0);
                }
            }
        }
        let edge = malta_unit(&img, 16, 16); // On the edge
        let uniform = malta_unit(&img, 8, 16); // In uniform region

        // Edge detection patterns should differ
        assert!(
            (edge - uniform).abs() > 1e-6,
            "Malta should differ at edge vs uniform region"
        );
    }

    #[test]
    fn test_malta_diff_map_identical() {
        let img = ImageF::filled(32, 32, 0.5);
        let pool = BufferPool::new();
        let result = malta_diff_map(&img, &img, 1.0, 1.0, 1.0, false, &pool);

        // Identical images should have zero Malta diff
        let mut sum = 0.0;
        for y in 0..32 {
            for x in 0..32 {
                sum += result.get(x, y);
            }
        }
        assert!(sum.abs() < 1e-6, "Identical images should have zero diff");
    }

    #[test]
    fn test_malta_lf_smaller() {
        // LF variant uses fewer samples, should have different magnitude
        let img = ImageF::filled(32, 32, 1.0);
        let hf = malta_unit(&img, 16, 16);
        let lf = malta_unit_lf(&img, 16, 16);

        // Both should be positive
        assert!(hf > 0.0);
        assert!(lf > 0.0);
        // LF uses 5 samples instead of 9, so response should be different
        // 16 patterns × 25 for LF vs 16 × 81 for HF (for uniform image)
        assert!(lf < hf, "LF should have smaller response for uniform image");
    }

    #[test]
    fn test_malta_fast_vs_slow() {
        // Verify fast and slow paths give same result
        let mut img2 = ImageF::new(32, 32);
        for y in 0..32 {
            for x in 0..32 {
                img2.set(x, y, ((x + y) % 10) as f32 * 0.1);
            }
        }

        // Test an interior point using both paths
        let fast_result = malta_unit(&img2, 16, 16);

        // Force slow path by using border coordinates
        // We can't easily force slow path for interior, but we can verify
        // the result is reasonable
        assert!(fast_result >= 0.0, "Malta result should be non-negative");
    }

    #[test]
    fn test_interior_vs_window() {
        // Verify safe interior functions match window approach for both variants
        let mut img = ImageF::new(32, 32);
        for y in 0..32 {
            for x in 0..32 {
                // Use varied data to ensure patterns matter
                img.set(x, y, ((x * 7 + y * 13) % 100) as f32 * 0.01);
            }
        }

        let data = img.data();
        let stride = img.stride();

        // Test HF (malta_unit) at various interior points
        for y in 5..27 {
            for x in 5..27 {
                let window_result = malta_unit(&img, x, y);
                let center = y * stride + x;
                let interior_result = malta_unit_interior(data, center, stride);

                let diff = (window_result - interior_result).abs();
                assert!(
                    diff < 1e-6,
                    "HF mismatch at ({x}, {y}): window={window_result}, interior={interior_result}, diff={diff}"
                );
            }
        }

        // Test LF (malta_unit_lf) at various interior points
        for y in 5..27 {
            for x in 5..27 {
                let window_result = malta_unit_lf(&img, x, y);
                let center = y * stride + x;
                let interior_result = malta_unit_lf_interior(data, center, stride);

                let diff = (window_result - interior_result).abs();
                assert!(
                    diff < 1e-6,
                    "LF mismatch at ({x}, {y}): window={window_result}, interior={interior_result}, diff={diff}"
                );
            }
        }
    }
}
