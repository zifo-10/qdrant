use std::borrow::Cow;
use std::ops::{Deref, RangeTo};

use aligned_vec::{AVec, Alignment, RuntimeAlign};
use bytemuck::PodCastError;

use crate::zeros::ZEROS;

/// Like [`Vec<u8>`], but `&buf[i]` is aligned as if it lived at
/// `file_offset + i` in a file.
///
/// # Motivational example
///
/// Suppose a file that contains fields with mixed types and alignments. We want
/// to read 12-byte entry starting from `file_offset = 0xABC3` into a buffer.
///
/// ```text
///  file_offset=0xABC3  file_offset=0xABC8
///          ↓                   ↓
/// ───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬──
///    │   │ 0 │ 1 │ 2 │ 3 │ 4 │ 5 │ 6 │ 7 │ 8 │ 9 │10 │11 │12 │   │
/// ───┴───┼───┴───┼───┴───┴───┼───┴───┴───┴───┴───┴───┴───┴───┼───┴──
///        │ val_1 │  padding  │             val_2             │
///        │[u8; 2]│  [u8; 3]  │              u64              │
///  
/// ```
///
/// For `val_2: u64`, its file offset is aligned by 8 bytes, but its position in
/// the buffer is not. So, to make it work, `&buf[5]` should be aligned.
/// So, the invariant (for some `align` that is large enough):
///
/// `ptr_of(&buf[buf_pos]) % align  ==  (file_offset + buf_pos) % align`
///
/// Files read through mmaps satisfy this invariant: mmaps' natural assignment is
/// 4096 bytes (usually), which is more than enough. This structure mimics that
/// fraction of mmap's power.
pub struct AlignedBuf {
    buf: AVec<u8, RuntimeAlign>,
    offset: usize,
}

impl AlignedBuf {
    /// Creates [`AlignedBuf`]. It will hold the alignment invariant for `align`,
    /// assuming we will read starting from `file_offset`.
    pub fn new_for_offset(file_offset: u64, align: usize) -> Self {
        assert!(align.is_power_of_two(), "Alignment must be a power of two");
        Self {
            buf: AVec::new(align),
            offset: (file_offset & (align as u64 - 1)) as usize,
        }
    }

    /// Just like [`Vec::extend_from_slice`].
    pub fn extend_from_slice(&mut self, data: &[u8]) {
        if self.buf.is_empty() && self.offset > 0 {
            self.buf.reserve(self.offset + data.len());
            self.buf.extend_from_slice(&ZEROS[..self.offset]);
        }
        self.buf.extend_from_slice(data);
    }

    /// Drop the first `count` bytes from the front, like `vec.drain(..count)`.
    ///
    /// Preserves alignment:
    /// `&buf[i]` was aligned before => `&buf[i - count]` will be aligned after.
    pub fn remove_prefix(&mut self, range: RangeTo<usize>) {
        let RangeTo { end: count } = range;
        self.offset += count;
        let to_drop = self.offset & !(self.buf.alignment() - 1);
        self.offset &= self.buf.alignment() - 1;
        if to_drop > 0 {
            self.buf.copy_within(to_drop.., 0);
            self.buf.truncate(self.buf.len() - to_drop);
        }
    }
}

impl Deref for AlignedBuf {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        if self.buf.is_empty() {
            &[]
        } else {
            &self.buf[self.offset..]
        }
    }
}

#[derive(Debug)]
pub enum ACow<'a> {
    Borrowed(&'a [u8]),
    Owned(AVec<u8, RuntimeAlign>),
}

impl<'a> ACow<'a> {
    pub fn try_cast_bytemuck<T: bytemuck::Pod>(self) -> Result<Cow<'a, [T]>, PodCastError> {
        Ok(match self {
            ACow::Borrowed(slice) => Cow::Borrowed(bytemuck::try_cast_slice(slice)?),
            ACow::Owned(vec) => Cow::Owned(
                cast_avec(vec, bytemuck::try_cast_slice, PodCastError::SizeMismatch)
                    .map_err(|(_, e)| e)?,
            ),
        })
    }
}

impl Deref for ACow<'_> {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        match self {
            ACow::Borrowed(slice) => slice,
            ACow::Owned(vec) => vec,
        }
    }
}

/// Try to transmute an `AVec<T1>` into `Vec<T2>`.
fn cast_avec<T1, T2, E, A: Alignment>(
    avec: AVec<T1, A>,
    cast_slice: impl FnOnce(&[T1]) -> Result<&[T2], E>,
    err: E,
) -> Result<Vec<T2>, (AVec<T1, A>, E)> {
    let slice_t1 = avec.as_slice();
    let slice_t1_start = slice_t1.as_ptr_range().start.cast::<u8>();
    let slice_t1_end = slice_t1.as_ptr_range().end.cast::<u8>();

    let slice_t2 = match cast_slice(slice_t1) {
        Ok(slice_t2) => slice_t2,
        Err(e) => return Err((avec, e)),
    };
    let slice_t2_start = slice_t2.as_ptr_range().start.cast::<u8>();
    let slice_t2_end = slice_t2.as_ptr_range().end.cast::<u8>();

    if slice_t1_start != slice_t2_start || slice_t1_end != slice_t2_end {
        return Err((avec, err));
    }

    if avec.alignment() != align_of::<T2>() {
        // The pointer passed into Vec::from_raw_parts should be
        // allocated with _the same_ alignment as T2 (not just compatible).
        //
        // Why: `Vec::<T2>::drop()` will call `dealloc(ptr, layout)`, and
        // `layout.align()` must be the same as the one used for allocation.
        // What if it isn't? Honestly, not a big deal, but the documentation
        // says it's an UB.
        return Err((avec, err));
    }
    let (Some(len_t2), Some(cap_t2)) = (
        cast_len::<T1, T2>(avec.len()),
        cast_len::<T1, T2>(avec.capacity()),
    ) else {
        return Err((avec, err));
    };
    assert_eq!(slice_t2.len(), len_t2);

    let (ptr, _alignment, _len, _cap) = avec.into_raw_parts();
    // SAFETY: We made excessive checks above:
    // - ZST are not supported for simplicity (`cast_len` rejects them).
    // - Alignment requirements are met.
    // - Size/capacity are correctly converted by `cast_len`.
    // - Bytes are valid values of T2 (checked by `cast_slice`).
    unsafe { Ok(Vec::<T2>::from_raw_parts(ptr.cast(), len_t2, cap_t2)) }
}

/// Checked version of `len_t1 * size_of::<T1>() / size_of::<T2>()`.
fn cast_len<T1, T2>(len_t1: usize) -> Option<usize> {
    if size_of::<T1>() == 0 || size_of::<T2>() == 0 {
        return None;
    }
    let len_bytes = len_t1.checked_mul(size_of::<T1>())?;
    if !len_bytes.is_multiple_of(size_of::<T2>()) {
        return None;
    }
    len_bytes.checked_div(size_of::<T2>())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_aligned_buf() {
        let digits = (0..123).collect::<Vec<u8>>();
        let ptr_of = |x: &u8| x as *const _ as usize;

        let mut buf = AlignedBuf::new_for_offset(0xABC3, align_of::<u128>());
        assert_eq!(buf.buf.capacity(), 0, "The constructor shouldn't allocate");
        assert_eq!(&buf[..], [] as [u8; 0]);

        buf.extend_from_slice(&digits[0..12]);
        assert_eq!(&buf[..], &digits[0..12]);
        assert_eq!(ptr_of(&buf[5]) % align_of::<u64>(), 0); // 0xABC3 + 5

        buf.extend_from_slice(&digits[12..123]);
        assert_eq!(&buf[..], &digits[0..123]);
        assert_eq!(ptr_of(&buf[5]) % align_of::<u64>(), 0); // 0xABC3 + 5

        buf.remove_prefix(..26);
        assert_eq!(&buf[..], &digits[26..123]);
        assert_eq!(ptr_of(&buf[3]) % align_of::<u64>(), 0); // 0xABC3 + 26 + 3
    }
}
