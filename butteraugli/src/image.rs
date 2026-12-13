//! Image buffer types for butteraugli.
//!
//! These types provide efficient storage for floating-point image data
//! with row-stride support for cache-friendly access patterns.

#[cfg(feature = "imgref")]
use imgref::ImgVec;
use std::ops::{Index, IndexMut};
use std::sync::{Mutex, PoisonError};

/// Crate-internal borrowed 2D strided view over a slice of elements.
///
/// Used throughout crate internals so non-gated code has zero dependency on
/// `imgref` or `rgb`.
#[derive(Debug)]
pub(crate) struct PlaneView<'a, T = f32> {
    buf: &'a [T],
    width: usize,
    height: usize,
    stride: usize,
}

impl<T> Clone for PlaneView<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for PlaneView<'_, T> {}

impl<'a, T> PlaneView<'a, T> {
    /// Tightly packed view (`stride == width`).
    #[inline]
    pub(crate) fn new(buf: &'a [T], width: usize, height: usize) -> Self {
        Self::new_stride(buf, width, height, width)
    }

    /// Strided view (`stride >= width`); trailing padding after the final row
    /// is optional (`buf.len() >= (height - 1) * stride + width`).
    #[inline]
    pub(crate) fn new_stride(buf: &'a [T], width: usize, height: usize, stride: usize) -> Self {
        if width > 0 && height > 0 {
            assert!(
                stride >= width,
                "PlaneView stride ({stride}) < width ({width})"
            );
            let needed = (height - 1)
                .checked_mul(stride)
                .and_then(|n| n.checked_add(width))
                .expect("PlaneView dimensions overflow");
            assert!(
                buf.len() >= needed,
                "PlaneView buffer too short: {} < {needed}",
                buf.len()
            );
        }
        Self {
            buf,
            width,
            height,
            stride,
        }
    }

    #[cfg(feature = "imgref")]
    #[inline]
    pub(crate) fn from_imgref(img: imgref::ImgRef<'a, T>) -> Self {
        Self::new_stride(img.buf(), img.width(), img.height(), img.stride())
    }

    #[cfg(feature = "imgref")]
    #[inline]
    pub(crate) fn into_imgref(self) -> imgref::ImgRef<'a, T> {
        imgref::ImgRef::new_stride(self.buf, self.width, self.height, self.stride)
    }

    #[inline]
    pub(crate) fn width(&self) -> usize {
        self.width
    }

    #[inline]
    pub(crate) fn height(&self) -> usize {
        self.height
    }

    #[inline]
    pub(crate) fn stride(&self) -> usize {
        self.stride
    }

    #[inline]
    pub(crate) fn buf(&self) -> &'a [T] {
        self.buf
    }

    #[inline]
    pub(crate) fn rows(&self) -> impl Iterator<Item = &'a [T]> + 'a {
        let width = self.width;
        let stride = self.stride;
        let buf = self.buf;
        (0..self.height).map(move |y| {
            let start = y * stride;
            &buf[start..start + width]
        })
    }
}

/// Row stride used by owned image planes.
///
/// Rows stay aligned to 16 floats (64 bytes) for SIMD. If the aligned row
/// stride is a multiple of 16 cache-line groups, vertical filter windows can
/// place more row starts in one L1 cache set than the set has ways. Add one
/// lane group in that case; because 64 is a power of two, the resulting odd
/// group count distributes consecutive rows across cache sets. Other strides
/// already distribute the longest kernel window well enough, so they do not
/// pay for extra padding. Padding is never read, making this a pure layout
/// change.
pub(crate) fn aligned_stride(width: usize) -> usize {
    checked_aligned_stride(width).expect("aligned_stride width overflow")
}

/// Checked variant of [`aligned_stride`] for pre-allocation admission math.
pub(crate) fn checked_aligned_stride(width: usize) -> Option<usize> {
    if width == 0 {
        return Some(0);
    }
    let units = width.div_ceil(16);
    units
        .checked_add(usize::from(units.is_multiple_of(16)))?
        .checked_mul(16)
}

/// Largest padded plane used by Malta and transposed blur, in bytes.
pub(crate) fn padded_plane_bytes(width: usize, height: usize) -> Option<usize> {
    let w = width.checked_add(8)?;
    let h = height.checked_add(8)?;
    let rows = checked_aligned_stride(w)?.checked_mul(h)?;
    let transposed = checked_aligned_stride(h)?.checked_mul(w)?;
    rows.max(transposed).checked_mul(size_of::<f32>())
}

/// Image-sized reuse for small references, bounded retention for large ones.
pub(crate) fn automatic_scratch_cache_bytes(width: usize, height: usize) -> Option<usize> {
    Some(
        padded_plane_bytes(width, height)?
            .saturating_mul(24)
            .min(256 * 1024 * 1024),
    )
}

/// Reusable buffer pool for `ImageF` allocations.
///
/// Avoids repeated mmap/munmap for large temporary buffers. Thread-safe via
/// `Mutex`, so it can be shared across rayon tasks. Owned by the caller
/// (typically `ButteraugliReference` or a local in standalone API functions).
/// When the pool is dropped, all cached buffers are freed.
pub struct BufferPool {
    buffers: Mutex<Vec<Vec<f32>>>,
    max_buffers: usize,
    max_bytes: Option<usize>,
    reuse_padding: bool,
}

impl core::fmt::Debug for BufferPool {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let count = self
            .buffers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len();
        f.debug_struct("BufferPool")
            .field("cached_buffers", &count)
            .field("max_buffers", &self.max_buffers)
            .field("max_bytes", &self.max_bytes)
            .field("reuse_padding", &self.reuse_padding)
            .finish()
    }
}

impl Default for BufferPool {
    fn default() -> Self {
        Self::with_capacity(MAX_POOL_BUFFERS)
    }
}

impl BufferPool {
    #[cfg(test)]
    pub(crate) fn contains_buffer(&self, ptr: *const f32) -> bool {
        self.buffers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .any(|v| v.as_ptr() == ptr)
    }

    #[cfg(test)]
    pub(crate) fn cached_count(&self) -> usize {
        self.buffers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }
    /// Creates a new empty buffer pool.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an internally bounded pool; the public default remains eight.
    pub(crate) fn with_capacity(max_buffers: usize) -> Self {
        Self {
            buffers: Mutex::new(Vec::new()),
            max_buffers,
            max_bytes: None,
            reuse_padding: false,
        }
    }

    /// Creates a stage-local pool bounded to [`MAX_POOL_BUFFERS`] that allows
    /// slightly padded scratch buffers (such as Malta's `(w+8)×(h+8)`
    /// border-padded plane) to satisfy subsequent `w × h` requests in the same
    /// stage instead of allocating another full-size plane.
    pub(crate) fn with_padding_reuse() -> Self {
        Self {
            buffers: Mutex::new(Vec::new()),
            max_buffers: MAX_POOL_BUFFERS,
            max_bytes: None,
            reuse_padding: true,
        }
    }

    /// Configure only the comparison cache after persistent planes are built.
    pub(crate) fn configure(&mut self, bytes: Option<usize>) {
        self.max_bytes = bytes;
        if let Some(limit) = bytes {
            self.max_buffers = MAX_CONFIGURED_POOL_BUFFERS;
            // Reference construction used an exact-shape, eight-buffer pool.
            // Trim its idle storage before the first configured comparison.
            let mut pool = self.buffers.lock().unwrap_or_else(PoisonError::into_inner);
            let additional = MAX_CONFIGURED_POOL_BUFFERS.saturating_sub(pool.len());
            pool.reserve_exact(additional);
            while pool
                .iter()
                .map(|b| b.capacity() * size_of::<f32>())
                .sum::<usize>()
                > limit
            {
                pool.pop();
            }
            self.reuse_padding = true;
        } else {
            self.max_buffers = MAX_POOL_BUFFERS;
            self.reuse_padding = false;
            let mut pool = self.buffers.lock().unwrap_or_else(PoisonError::into_inner);
            while pool.len() > self.max_buffers {
                if let Some((idx, _)) = pool
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, cached)| cached.capacity())
                {
                    pool.swap_remove(idx);
                } else {
                    break;
                }
            }
        }
    }

    /// Takes a buffer for `needed` elements, preferring exact capacity.
    /// Reused buffers may contain stale data — caller must zero-fill if needed.
    /// Fresh allocations are zero-filled.
    pub(crate) fn take(&self, needed: usize) -> Vec<f32> {
        let mut pool = self.buffers.lock().unwrap_or_else(PoisonError::into_inner);
        // Exact shapes remain preferred. Configured comparison caches may
        // reuse padding-sized allocations within a scale, never full planes
        // for half-size inputs. Persistent construction remains exact-sized.
        let best_idx = pool
            .iter()
            .position(|buf| buf.capacity() == needed)
            .or_else(|| {
                if !self.reuse_padding {
                    return None;
                }
                let largest = needed.saturating_add(needed / 8);
                pool.iter()
                    .enumerate()
                    .filter(|(_, buf)| buf.capacity() >= needed && buf.capacity() <= largest)
                    .min_by_key(|(_, buf)| buf.capacity())
                    .map(|(idx, _)| idx)
            });
        if let Some(idx) = best_idx {
            let mut buf = pool.swap_remove(idx);
            drop(pool); // release lock before potential realloc
            buf.truncate(needed);
            if buf.len() < needed {
                buf.resize(needed, 0.0);
            }
            buf
        } else {
            drop(pool); // release lock before allocation
            vec![0.0; needed]
        }
    }

    /// Returns a buffer to the pool, retaining the largest buffers when full.
    ///
    /// The cap was 48 in 0.9.3; reduced to [`MAX_POOL_BUFFERS`] = 8 in
    /// 0.9.4 after the CPU sweep (`benchmarks/heaptrack/summary*.tsv`,
    /// 2026-05-28) showed warm-ref peak heap +18% over the cold path at
    /// 16 MP because the persistent reference pool accumulated up to 48
    /// full-image planes between compares. At 8, three-trial median peak
    /// heap on the cpu-profile driver (4096×4096, ButteraugliReference +
    /// compare) is 3.23 GB vs the cold-path 3.26 GB — i.e. warm-ref ≤
    /// cold-path, matching the design intent. Smaller caps (down to 8)
    /// did not measurably improve heap further, and larger caps
    /// (16 / 24 / 48) reintroduced the regression in proportion to the
    /// cap.
    pub(crate) fn put(&self, buf: Vec<f32>) {
        // Preserve the default eight-buffer path without byte accounting.
        if self.max_bytes.is_none() {
            let mut pool = self.buffers.lock().unwrap_or_else(PoisonError::into_inner);
            if pool.len() < self.max_buffers {
                pool.push(buf);
            } else if let Some((idx, smallest)) =
                pool.iter().enumerate().min_by_key(|(_, b)| b.capacity())
                && smallest.capacity() < buf.capacity()
            {
                let displaced = core::mem::replace(&mut pool[idx], buf);
                drop(pool);
                drop(displaced);
            }
            return;
        }
        let buf_bytes = buf.capacity().saturating_mul(size_of::<f32>());
        if self.max_bytes.is_some_and(|limit| buf_bytes > limit) {
            return; // An oversized plane must not evict smaller, usable buffers.
        }
        let mut pool = self.buffers.lock().unwrap_or_else(PoisonError::into_inner);
        // Never evict smaller usable buffers if `buf` still would not fit after
        // dropping every strictly smaller cached buffer.
        let mut ge_count = 0usize;
        let mut ge_bytes = 0usize;
        for cached in pool.iter() {
            if cached.capacity() >= buf.capacity() {
                ge_count += 1;
                ge_bytes =
                    ge_bytes.saturating_add(cached.capacity().saturating_mul(size_of::<f32>()));
            }
        }
        if ge_count >= self.max_buffers
            || self
                .max_bytes
                .is_some_and(|limit| ge_bytes.saturating_add(buf_bytes) > limit)
        {
            return;
        }
        let mut displaced = Vec::new();
        loop {
            let retained: usize = pool
                .iter()
                .map(|b| b.capacity().saturating_mul(size_of::<f32>()))
                .sum();
            let fits = self
                .max_bytes
                .is_none_or(|limit| retained.saturating_add(buf_bytes) <= limit);
            if pool.len() < self.max_buffers && fits {
                pool.push(buf);
                break;
            }
            let Some((idx, smallest)) = pool
                .iter()
                .enumerate()
                .min_by_key(|(_, cached)| cached.capacity())
            else {
                break;
            };
            if smallest.capacity() >= buf.capacity() {
                break;
            }
            displaced.push(pool.swap_remove(idx));
        }
        drop(pool);
        drop(displaced);
    }

    /// Drains all cached buffers from the pool, freeing the memory.
    ///
    /// Called by `ButteraugliReference::shrink_to_fit` to release the
    /// persistent pool footprint between batches.
    pub(crate) fn clear(&self) {
        self.buffers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    /// Heap bytes currently retained by idle pooled buffers (sum of
    /// capacities). Transient — a freshly-built reference may hold up to
    /// [`MAX_POOL_BUFFERS`] recycled buffers here. Used by
    /// [`crate::ButteraugliReference::memory_bytes`].
    pub(crate) fn retained_bytes(&self) -> usize {
        self.buffers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|b| b.capacity() * core::mem::size_of::<f32>())
            .sum()
    }
}

/// Default maximum number of cached buffers retained by a [`BufferPool`].
///
/// See [`BufferPool::put`] for the rationale behind 8 (down from 48 in
/// butteraugli 0.9.3). Exposed `pub(crate)` so the precompute module's
/// tests can assert the cap is honored.
pub(crate) const MAX_POOL_BUFFERS: usize = 8;

/// Descriptor bound when the caller supplies an explicit byte budget.
pub(crate) const MAX_CONFIGURED_POOL_BUFFERS: usize = 48;

impl Clone for BufferPool {
    /// Clone creates a fresh empty pool — the clone does not share buffers.
    fn clone(&self) -> Self {
        let mut clone = Self::with_capacity(self.max_buffers);
        if self.max_bytes.is_some() {
            // Avoid Vec growth rounding 48 descriptors up to 64, which would
            // exceed the configured-cache metadata used by admission estimates.
            clone.buffers = Mutex::new(Vec::with_capacity(self.max_buffers));
        }
        clone.max_bytes = self.max_bytes;
        clone.reuse_padding = self.reuse_padding;
        clone
    }
}

// Reference-only shared storage makes crops O(1) without changing kernel row strides.
#[derive(Debug, Clone)]
enum PlaneStorage {
    Owned(Vec<f32>),
    Shared {
        data: std::sync::Arc<Vec<f32>>,
        offset: usize,
        len: usize,
    },
}
impl core::ops::Deref for PlaneStorage {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        match self {
            Self::Owned(v) => v,
            Self::Shared { data, offset, len } => &data[*offset..*offset + *len],
        }
    }
}
impl core::ops::DerefMut for PlaneStorage {
    fn deref_mut(&mut self) -> &mut [f32] {
        // Frozen reference planes never enter mutable kernels. Preserve ordinary
        // ImageF clone/mutation semantics if an internal caller does mutate one.
        if matches!(self, Self::Shared { .. }) {
            *self = Self::Owned(self.to_vec());
        }
        match self {
            Self::Owned(v) => v,
            Self::Shared { .. } => unreachable!(),
        }
    }
}
impl PlaneStorage {
    fn into_vec(self) -> Vec<f32> {
        match self {
            Self::Owned(v) => v,
            shared @ Self::Shared { .. } => shared.to_vec(),
        }
    }
}

/// Single-channel floating point image.
///
/// This is the primary image type used throughout butteraugli for
/// intermediate computations. It stores pixel values as f32 with
/// optional row padding for alignment.
#[derive(Debug, Clone)]
pub struct ImageF {
    data: PlaneStorage,
    width: usize,
    height: usize,
    stride: usize, // pixels per row (may be > width for alignment)
}

impl ImageF {
    pub(crate) fn freeze(&mut self) {
        if let PlaneStorage::Owned(v) = &mut self.data {
            let data = std::sync::Arc::new(core::mem::take(v));
            let len = data.len();
            self.data = PlaneStorage::Shared {
                data,
                offset: 0,
                len,
            };
        }
    }

    pub(crate) fn cached_region(&self, x: usize, y: usize, width: usize, height: usize) -> Self {
        assert!(width > 0 && height > 0 && x + width <= self.width && y + height <= self.height);
        let PlaneStorage::Shared { data, offset, .. } = &self.data else {
            panic!("reference planes must be frozen before slicing");
        };
        Self {
            data: PlaneStorage::Shared {
                data: data.clone(),
                offset: offset + y * self.stride + x,
                len: (height - 1) * self.stride + width,
            },
            width,
            height,
            stride: self.stride,
        }
    }

    /// Creates a new image filled with zeros.
    #[must_use]
    pub fn new(width: usize, height: usize) -> Self {
        let stride = aligned_stride(width);
        Self {
            data: PlaneStorage::Owned(vec![0.0; stride * height]),
            width,
            height,
            stride,
        }
    }

    /// Creates an image from existing data.
    ///
    /// # Panics
    /// Panics if data length doesn't match width * height.
    #[must_use]
    pub fn from_vec(data: Vec<f32>, width: usize, height: usize) -> Self {
        assert_eq!(data.len(), width * height);
        // For imported data, don't add padding
        Self {
            data: PlaneStorage::Owned(data),
            width,
            height,
            stride: width,
        }
    }

    /// Creates an image with padding for aligned rows.
    #[must_use]
    pub fn from_vec_padded(data: Vec<f32>, width: usize, height: usize, stride: usize) -> Self {
        assert!(stride >= width);
        assert_eq!(data.len(), stride * height);
        Self {
            data: PlaneStorage::Owned(data),
            width,
            height,
            stride,
        }
    }

    /// Keep the top-left rectangle and preserve the row stride.
    pub(crate) fn crop(self, width: usize, height: usize) -> Self {
        assert!(width <= self.width && height <= self.height);
        let mut data = self.data.into_vec();
        data.truncate(self.stride * height);
        Self::from_vec_padded(data, width, height, self.stride)
    }

    /// Creates an image filled with a constant value.
    #[must_use]
    pub fn filled(width: usize, height: usize, value: f32) -> Self {
        let stride = aligned_stride(width);
        Self {
            data: PlaneStorage::Owned(vec![value; stride * height]),
            width,
            height,
            stride,
        }
    }

    /// Image width in pixels.
    #[inline]
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Image height in pixels.
    #[inline]
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Number of pixels per row (may include padding).
    #[inline]
    #[must_use]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Heap bytes backing this plane (`stride * height * size_of::<f32>()`),
    /// including SIMD-alignment row padding. Used by
    /// [`crate::ButteraugliReference::memory_bytes`] for memory introspection.
    #[inline]
    #[must_use]
    pub(crate) fn byte_size(&self) -> usize {
        self.data.len() * core::mem::size_of::<f32>()
    }

    /// Returns a reference to a row.
    #[inline]
    #[must_use]
    pub fn row(&self, y: usize) -> &[f32] {
        let start = y * self.stride;
        &self.data[start..start + self.width]
    }

    /// Returns a mutable reference to a row.
    #[inline]
    pub fn row_mut(&mut self, y: usize) -> &mut [f32] {
        let start = y * self.stride;
        &mut self.data[start..start + self.width]
    }

    /// Returns a reference to a full row including padding.
    #[inline]
    #[must_use]
    pub fn row_full(&self, y: usize) -> &[f32] {
        let start = y * self.stride;
        &self.data[start..start + self.stride]
    }

    /// Returns a mutable reference to a full row including padding.
    #[inline]
    pub fn row_full_mut(&mut self, y: usize) -> &mut [f32] {
        let start = y * self.stride;
        &mut self.data[start..start + self.stride]
    }

    /// Gets a pixel value.
    #[inline]
    #[must_use]
    pub fn get(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.stride + x]
    }

    /// Sets a pixel value.
    #[inline]
    pub fn set(&mut self, x: usize, y: usize, value: f32) {
        self.data[y * self.stride + x] = value;
    }

    /// Returns a raw pointer to the data for SIMD operations.
    #[inline]
    #[must_use]
    pub fn as_ptr(&self) -> *const f32 {
        self.data.as_ptr()
    }

    /// Returns a mutable raw pointer to the data for SIMD operations.
    #[inline]
    #[must_use]
    pub fn as_mut_ptr(&mut self) -> *mut f32 {
        self.data.as_mut_ptr()
    }

    /// Returns the raw data as a slice.
    #[inline]
    #[must_use]
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Returns the raw data as a mutable slice.
    #[inline]
    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Creates a new image using a pooled buffer if available, WITHOUT zero-filling.
    ///
    /// The buffer may contain stale data from a previous use. Only use this when
    /// the caller will overwrite every pixel (e.g., blur output buffers).
    #[must_use]
    pub fn from_pool_dirty(width: usize, height: usize, pool: &BufferPool) -> Self {
        let stride = aligned_stride(width);
        let needed = stride * height;
        let data = pool.take(needed);

        Self {
            data: PlaneStorage::Owned(data),
            width,
            height,
            stride,
        }
    }

    /// Creates a new zero-filled image using a pooled buffer if available.
    ///
    /// Use for accumulator images that need zeroing before `+=` operations.
    /// Saves mmap/munmap syscalls on repeated calls when the pool is warm.
    #[must_use]
    pub fn from_pool_zeroed(width: usize, height: usize, pool: &BufferPool) -> Self {
        let mut img = Self::from_pool_dirty(width, height, pool);
        img.data.fill(0.0);
        img
    }

    /// Returns the internal buffer to the pool for reuse.
    ///
    /// If the pool is full (32 buffers), the buffer is dropped normally.
    /// Forgetting to call this is not a bug — the buffer is freed as usual.
    pub fn recycle(self, pool: &BufferPool) {
        if let PlaneStorage::Owned(data) = self.data {
            pool.put(data);
        }
    }

    /// Checks if two images have the same dimensions.
    #[must_use]
    pub fn same_size(&self, other: &Self) -> bool {
        self.width == other.width && self.height == other.height
    }

    /// Copies data from another image.
    ///
    /// # Panics
    /// Panics if dimensions don't match.
    pub fn copy_from(&mut self, other: &Self) {
        assert!(self.same_size(other));
        for y in 0..self.height {
            self.row_mut(y).copy_from_slice(other.row(y));
        }
    }

    /// Fills the image with a constant value.
    pub fn fill(&mut self, value: f32) {
        self.data.fill(value);
    }

    /// Converts this image into a tightly packed row-major `Vec<f32>`
    /// (`width * height` elements).
    ///
    /// If the image has padding (`stride > width`), the data is copied to
    /// remove the padding. Otherwise, ownership is transferred directly.
    #[must_use]
    pub(crate) fn into_packed_vec(self) -> Vec<f32> {
        if self.stride == self.width {
            self.data.into_vec()
        } else {
            // Copy to remove padding
            let mut out = Vec::with_capacity(self.width * self.height);
            for y in 0..self.height {
                let start = y * self.stride;
                out.extend_from_slice(&self.data[start..start + self.width]);
            }
            out
        }
    }

    /// Converts this image to an `ImgVec<f32>` for return to users.
    ///
    /// If the image has padding (stride > width), the data is copied
    /// to remove the padding. Otherwise, ownership is transferred directly.
    #[cfg(feature = "imgref")]
    #[must_use]
    pub(crate) fn into_imgvec(self) -> ImgVec<f32> {
        let (width, height) = (self.width, self.height);
        ImgVec::new(self.into_packed_vec(), width, height)
    }
}

impl Index<(usize, usize)> for ImageF {
    type Output = f32;

    #[inline]
    fn index(&self, (x, y): (usize, usize)) -> &Self::Output {
        &self.data[y * self.stride + x]
    }
}

impl IndexMut<(usize, usize)> for ImageF {
    #[inline]
    fn index_mut(&mut self, (x, y): (usize, usize)) -> &mut Self::Output {
        &mut self.data[y * self.stride + x]
    }
}

/// Three-channel floating point image (for XYB data).
#[derive(Debug, Clone)]
pub struct Image3F {
    planes: [ImageF; 3],
}

impl Image3F {
    /// Creates a new 3-channel image filled with zeros.
    #[must_use]
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            planes: [
                ImageF::new(width, height),
                ImageF::new(width, height),
                ImageF::new(width, height),
            ],
        }
    }

    /// Creates a new 3-channel image using pooled buffers (dirty, caller must overwrite).
    #[must_use]
    pub(crate) fn from_pool_dirty(width: usize, height: usize, pool: &BufferPool) -> Self {
        Self {
            planes: [
                ImageF::from_pool_dirty(width, height, pool),
                ImageF::from_pool_dirty(width, height, pool),
                ImageF::from_pool_dirty(width, height, pool),
            ],
        }
    }

    /// Recycles all three planes back to the pool.
    pub(crate) fn recycle(self, pool: &BufferPool) {
        let [p0, p1, p2] = self.planes;
        p0.recycle(pool);
        p1.recycle(pool);
        p2.recycle(pool);
    }

    /// Creates from three separate planes.
    #[must_use]
    pub fn from_planes(plane0: ImageF, plane1: ImageF, plane2: ImageF) -> Self {
        assert!(plane0.same_size(&plane1));
        assert!(plane0.same_size(&plane2));
        Self {
            planes: [plane0, plane1, plane2],
        }
    }

    /// Image width.
    #[inline]
    #[must_use]
    pub fn width(&self) -> usize {
        self.planes[0].width()
    }

    /// Image height.
    #[inline]
    #[must_use]
    pub fn height(&self) -> usize {
        self.planes[0].height()
    }

    /// Heap bytes backing all three planes. See [`ImageF::byte_size`].
    #[inline]
    #[must_use]
    pub(crate) fn byte_size(&self) -> usize {
        self.planes[0].byte_size() + self.planes[1].byte_size() + self.planes[2].byte_size()
    }

    /// Returns a reference to a specific plane.
    #[inline]
    #[must_use]
    pub fn plane(&self, index: usize) -> &ImageF {
        &self.planes[index]
    }

    /// Returns a mutable reference to a specific plane.
    #[inline]
    pub fn plane_mut(&mut self, index: usize) -> &mut ImageF {
        &mut self.planes[index]
    }

    /// Returns a row from a specific plane.
    #[inline]
    #[must_use]
    pub fn plane_row(&self, plane: usize, y: usize) -> &[f32] {
        self.planes[plane].row(y)
    }

    /// Returns a mutable row from a specific plane.
    #[inline]
    pub fn plane_row_mut(&mut self, plane: usize, y: usize) -> &mut [f32] {
        self.planes[plane].row_mut(y)
    }

    /// Returns mutable references to all three planes simultaneously.
    ///
    /// This uses array destructuring to allow safe split borrows,
    /// avoiding the need for unsafe code when writing to multiple planes.
    #[inline]
    pub fn planes_mut(&mut self) -> (&mut ImageF, &mut ImageF, &mut ImageF) {
        let [p0, p1, p2] = &mut self.planes;
        (p0, p1, p2)
    }
}

impl Index<usize> for Image3F {
    type Output = ImageF;

    fn index(&self, index: usize) -> &Self::Output {
        &self.planes[index]
    }
}

impl IndexMut<usize> for Image3F {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.planes[index]
    }
}

/// RAII guard that automatically recycles a pooled [`ImageF`] on drop unless
/// ownership is explicitly transferred with [`Self::into_inner`].
pub(crate) struct PooledImageF<'a> {
    img: Option<ImageF>,
    pool: &'a BufferPool,
}

impl<'a> PooledImageF<'a> {
    pub(crate) fn from_pool_dirty(width: usize, height: usize, pool: &'a BufferPool) -> Self {
        Self::wrap(ImageF::from_pool_dirty(width, height, pool), pool)
    }

    pub(crate) fn wrap(img: ImageF, pool: &'a BufferPool) -> Self {
        Self {
            img: Some(img),
            pool,
        }
    }

    pub(crate) fn into_inner(mut self) -> ImageF {
        self.img.take().expect("PooledImageF still holds image")
    }
}

impl core::ops::Deref for PooledImageF<'_> {
    type Target = ImageF;

    fn deref(&self) -> &ImageF {
        self.img.as_ref().expect("PooledImageF still holds image")
    }
}

impl core::ops::DerefMut for PooledImageF<'_> {
    fn deref_mut(&mut self) -> &mut ImageF {
        self.img.as_mut().expect("PooledImageF still holds image")
    }
}

impl Drop for PooledImageF<'_> {
    fn drop(&mut self) {
        if let Some(img) = self.img.take() {
            img.recycle(self.pool);
        }
    }
}

/// RAII guard that automatically recycles a pooled [`Image3F`] on drop.
pub(crate) struct PooledImage3F<'a> {
    img: Option<Image3F>,
    pool: &'a BufferPool,
}

impl<'a> PooledImage3F<'a> {
    pub(crate) fn into_inner(mut self) -> Image3F {
        self.img.take().expect("PooledImage3F still holds image")
    }

    pub(crate) fn from_pool_dirty(width: usize, height: usize, pool: &'a BufferPool) -> Self {
        Self {
            img: Some(Image3F::from_pool_dirty(width, height, pool)),
            pool,
        }
    }
}

impl core::ops::Deref for PooledImage3F<'_> {
    type Target = Image3F;

    fn deref(&self) -> &Image3F {
        self.img.as_ref().expect("PooledImage3F still holds image")
    }
}

impl core::ops::DerefMut for PooledImage3F<'_> {
    fn deref_mut(&mut self) -> &mut Image3F {
        self.img.as_mut().expect("PooledImage3F still holds image")
    }
}

impl Drop for PooledImage3F<'_> {
    fn drop(&mut self) {
        if let Some(img) = self.img.take() {
            img.recycle(self.pool);
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn poisoned_pool_keeps_cached_planes_reusable() {
        let pool = BufferPool::new();
        pool.put(vec![3.0; 16]);
        let result = std::panic::catch_unwind(|| {
            let _guard = pool.buffers.lock().unwrap_or_else(PoisonError::into_inner);
            panic!("interrupt a scratch pool user");
        });
        assert!(result.is_err());
        assert!(pool.buffers.is_poisoned());

        assert_eq!(pool.take(16), vec![3.0; 16]);
        pool.put(vec![2.0; 8]);
        assert_eq!(pool.retained_bytes(), 8 * size_of::<f32>());
        pool.clear();
        assert_eq!(pool.retained_bytes(), 0);
    }

    #[test]
    fn full_pool_reuses_larger_planes_without_growing() {
        let pool = super::BufferPool::with_capacity(2);
        pool.put(vec![1.0; 4]);
        pool.put(vec![2.0; 8]);
        pool.put(vec![3.0; 16]);
        assert_eq!(
            pool.buffers
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .len(),
            2
        );
        assert_eq!(pool.take(16), vec![3.0; 16]);
        assert_eq!(pool.take(8), vec![2.0; 8]);
        let fresh = pool.take(4);
        assert_eq!(fresh.len(), 4);
        assert_eq!(fresh.capacity(), 4);
        assert_eq!(fresh, vec![0.0; 4]);
    }

    #[test]
    fn pool_reuse_preserves_requested_capacity() {
        let pool = super::BufferPool::new();
        pool.put(vec![0.0; 4096]);
        let small = pool.take(1024);
        assert_eq!(small.capacity(), 1024);
        pool.put(small);
        let large = pool.take(4096);
        assert_eq!(large.capacity(), 4096);
        assert_eq!(pool.retained_bytes(), 1024 * core::mem::size_of::<f32>());
    }

    #[test]
    fn byte_limited_pool_does_not_evict_when_new_buffer_still_cannot_fit() {
        let mut pool = super::BufferPool::new();
        // Limit = 100 f32s (400 bytes). Hold [16, 40, 40] = 96 f32s.
        pool.configure(Some(100 * core::mem::size_of::<f32>()));
        pool.put(Vec::with_capacity(16));
        pool.put(Vec::with_capacity(40));
        pool.put(Vec::with_capacity(40));
        assert_eq!(pool.cached_count(), 3);
        assert_eq!(pool.retained_bytes(), 96 * core::mem::size_of::<f32>());

        // Incoming 32-f32 buffer cannot fit alongside the two 40-f32 buffers
        // (40 + 40 + 32 = 112 > 100), so the smaller 16-f32 buffer must NOT
        // be evicted.
        pool.put(Vec::with_capacity(32));
        assert_eq!(pool.cached_count(), 3);
        assert_eq!(pool.retained_bytes(), 96 * core::mem::size_of::<f32>());
    }

    #[test]
    fn configure_none_resets_default_limits() {
        let mut pool = super::BufferPool::new();
        pool.configure(Some(1024 * 1024));
        for _ in 0..12 {
            pool.put(Vec::with_capacity(64));
        }
        assert_eq!(pool.cached_count(), 12);
        pool.configure(None);
        assert_eq!(pool.cached_count(), super::MAX_POOL_BUFFERS);
        assert!(!pool.reuse_padding);
    }

    #[test]
    fn padding_reuse_pool_reuses_malta_padded_plane_for_image_plane() {
        let pool = super::BufferPool::with_padding_reuse();
        let (w, h) = (1920, 1080);
        let padded = ImageF::from_pool_dirty(w + 8, h + 8, &pool);
        let padded_ptr = padded.data().as_ptr();
        padded.recycle(&pool);
        assert_eq!(pool.cached_count(), 1);

        // Masking requests w×h; within +12.5% capacity slack, so Malta's padded buffer is reused.
        let reused = ImageF::from_pool_dirty(w, h, &pool);
        assert_eq!(reused.data().as_ptr(), padded_ptr);
        assert_eq!(reused.data().len(), super::aligned_stride(w) * h);
        assert_eq!(pool.cached_count(), 0);
        reused.recycle(&pool);

        // Half-resolution planes are well outside the +12.5% slack and must NOT steal the full plane.
        let half = ImageF::from_pool_dirty(w / 2, h / 2, &pool);
        assert_ne!(half.data().as_ptr(), padded_ptr);
        assert_eq!(pool.cached_count(), 1);
    }

    use super::*;

    #[test]
    fn test_image_creation() {
        let img = ImageF::new(100, 50);
        assert_eq!(img.width(), 100);
        assert_eq!(img.height(), 50);
        assert!(img.stride() >= 100);
        assert_eq!(img.stride() % 16, 0); // Aligned
    }

    #[test]
    fn aligned_stride_pads_only_cache_alias_prone_widths() {
        assert_eq!(super::aligned_stride(0), 0);
        for width in [1, 15, 16, 17, 100, 512, 768, 1024, 1536, 1920, 2048] {
            let stride = super::aligned_stride(width);
            assert!(stride >= width);
            assert_eq!(stride % 16, 0);
        }

        // Multiples of 16 cache-line groups can overflow one L1 set in the
        // longest vertical kernel window; shifting by one group avoids that.
        assert_eq!(super::aligned_stride(512), 528);
        assert_eq!(super::aligned_stride(768), 784);
        assert_eq!(super::aligned_stride(1024), 1040);
        assert_eq!(super::aligned_stride(1536), 1552);
        assert_eq!(super::aligned_stride(2048), 2064);

        // Other widths already distribute consecutive rows across enough
        // cache sets, so they keep the smallest aligned stride.
        assert_eq!(super::aligned_stride(100), 112);
        assert_eq!(super::aligned_stride(1920), 1920);
    }

    #[test]
    fn test_pixel_access() {
        let mut img = ImageF::new(10, 10);
        img.set(5, 3, 42.0);
        assert!((img.get(5, 3) - 42.0).abs() < 0.001);
        assert!((img[(5, 3)] - 42.0).abs() < 0.001);
    }

    #[test]
    fn test_row_access() {
        let mut img = ImageF::new(10, 10);
        img.row_mut(5)[3] = 99.0;
        assert!((img.row(5)[3] - 99.0).abs() < 0.001);
    }

    #[test]
    fn test_image3f() {
        let img = Image3F::new(100, 50);
        assert_eq!(img.width(), 100);
        assert_eq!(img.height(), 50);
    }
}
