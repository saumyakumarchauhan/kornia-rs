//! Flip kernels; each is byte-exact with its CPU path in
//! `crates/kornia-imgproc/src/flip.rs`.

use cuda_device::{kernel, thread};

/// Shared body of the horizontal flips: each thread writes 4 pixels of one
/// row, read from the mirrored position.
///
/// Whole words are used when both pointers and every row start are 4-byte
/// aligned: one per pixel for `C == 4`, else `C` per 4 pixels when `width` is a
/// multiple of 4. Otherwise pixels are copied byte by byte.
///
/// # Safety
///
/// `src` and `dst` each hold `width * height * C` bytes and do not overlap;
/// `C` is 1, 3 or 4; `width` and `height` are at most `i32::MAX`; the 2-D grid
/// has at least `width.div_ceil(4)` x `height` threads.
#[inline(always)]
unsafe fn horizontal_flip_u8<const C: usize>(
    src: *const u8,
    dst: *mut u8,
    width: u32,
    height: u32,
) {
    let y = thread::blockIdx_y() * thread::blockDim_y() + thread::threadIdx_y();
    if y >= height {
        return;
    }
    let (dim, t) = (thread::blockDim_x(), thread::threadIdx_x());
    let block = thread::blockIdx_x() * dim;
    let x = (block + t) * 4;
    let row = y as usize * width as usize;

    let words = (src as usize | dst as usize) % 4 == 0 && (C == 4 || width % 4 == 0);
    if words && C != 4 {
        if x >= width {
            return;
        }
        // SAFETY: `x` and `width` are multiples of 4, so `x + 4 <= width` and
        // the mirrored pixels `width - 4 - x..width - x` are inside row `y`.
        // `words` makes the address 4-byte aligned; the group is `C` words long.
        let s = unsafe { src.add((row + (width - 4 - x) as usize) * C) as *const u32 };
        // SAFETY: as above, for destination pixels `x..x + 4`.
        let d = unsafe { dst.add((row + x as usize) * C) as *mut u32 };
        if C == 1 {
            // SAFETY: one word each, by the bounds above.
            unsafe { *d = (*s).swap_bytes() };
        } else {
            // SAFETY: three words, by the bounds above.
            let (w0, w1, w2) = unsafe { (*s, *s.add(1), *s.add(2)) };
            // w0 = r0 g0 b0 r1 | w1 = g1 b1 r2 g2 | w2 = b2 r3 g3 b3
            let p0 = w0 & 0x00FF_FFFF;
            let p1 = (w0 >> 24) | ((w1 & 0xFFFF) << 8);
            let p2 = (w1 >> 16) | ((w2 & 0xFF) << 16);
            let p3 = w2 >> 8;
            // d = r3 g3 b3 r2 | g2 b2 r1 g1 | b1 r0 g0 b0
            // SAFETY: three words, by the bounds above.
            unsafe {
                *d = p3 | (p2 << 24);
                *d.add(1) = (p2 >> 8) | (p1 << 16);
                *d.add(2) = (p1 >> 16) | (p0 << 8);
            }
        }
    } else if words {
        // One word per pixel, a thread's pixels one block stride apart, so a
        // block's threads touch consecutive pixels (as in `apply_colormap_u8`).
        let (mut i, n) = (block * 4 + t, dim as usize);
        if i + 3 * dim < width {
            // All loads before the stores: one pixel at a time took 1.6x as long.
            // SAFETY: pixels `i + k * dim`, `k < 4`, and their mirrors are
            // inside row `y`; each is one aligned word.
            unsafe {
                let s = (src as *const u32).add(row + (width - 1 - i) as usize);
                let d = (dst as *mut u32).add(row + i as usize);
                let (p0, p1, p2, p3) = (*s, *s.sub(n), *s.sub(2 * n), *s.sub(3 * n));
                (*d, *d.add(n), *d.add(2 * n), *d.add(3 * n)) = (p0, p1, p2, p3);
            }
            return;
        }
        while i < width {
            // SAFETY: as above, for the one pixel `i < width`.
            unsafe {
                let p = *(src as *const u32).add(row + (width - 1 - i) as usize);
                *(dst as *mut u32).add(row + i as usize) = p;
            }
            i += dim;
        }
    } else {
        // The same pixels per thread, byte by byte.
        for k in 0..4 {
            let i = block * 4 + t + k * dim;
            if i >= width {
                return;
            }
            // SAFETY: `i < width`, so the mirrored pixel is inside row `y`.
            let s = unsafe { src.add((row + (width - 1 - i) as usize) * C) };
            // SAFETY: byte 0 of that pixel.
            let c0 = unsafe { *s };
            // SAFETY: bytes 1 and 2, read only when the pixel has them.
            let (c1, c2) = if C > 1 {
                unsafe { (*s.add(1), *s.add(2)) }
            } else {
                (0, 0)
            };
            // SAFETY: byte 3, read only when the pixel has it.
            let c3 = if C > 3 { unsafe { *s.add(3) } } else { 0 };
            // SAFETY: `i < width`; the `C` bytes written are pixel `i` of row `y`.
            unsafe {
                let d = dst.add((row + i as usize) * C);
                *d = c0;
                if C > 1 {
                    *d.add(1) = c1;
                    *d.add(2) = c2;
                }
                if C > 3 {
                    *d.add(3) = c3;
                }
            }
        }
    }
}

/// Mirror each row of a 1-channel u8 image, 4 px/thread.
///
/// # Safety
///
/// As [`horizontal_flip_u8`]; `launch_horizontal_flip_u8` checks the lengths
/// and sizes the grid.
#[kernel]
pub unsafe fn horizontal_flip_u8_c1(src: *const u8, dst: *mut u8, width: u32, height: u32) {
    // SAFETY: the caller upholds this kernel's contract, which is the helper's.
    unsafe { horizontal_flip_u8::<1>(src, dst, width, height) }
}

/// Mirror each row of a 3-channel interleaved u8 image, 4 px/thread.
///
/// # Safety
///
/// As [`horizontal_flip_u8_c1`], with `C == 3`.
#[kernel]
pub unsafe fn horizontal_flip_u8_c3(src: *const u8, dst: *mut u8, width: u32, height: u32) {
    // SAFETY: the caller upholds this kernel's contract, which is the helper's.
    unsafe { horizontal_flip_u8::<3>(src, dst, width, height) }
}

/// Mirror each row of a 4-channel interleaved u8 image, 4 px/thread.
///
/// # Safety
///
/// As [`horizontal_flip_u8_c1`], with `C == 4`.
#[kernel]
pub unsafe fn horizontal_flip_u8_c4(src: *const u8, dst: *mut u8, width: u32, height: u32) {
    // SAFETY: the caller upholds this kernel's contract, which is the helper's.
    unsafe { horizontal_flip_u8::<4>(src, dst, width, height) }
}
