//! Flip kernels; each is byte-exact with its CPU path in
//! `crates/kornia-imgproc/src/flip.rs`.

use cuda_device::{kernel, thread};

/// Shared body of the horizontal flips: each thread writes 4 pixels of one
/// row, read from the mirrored position.
///
/// Whole words are used when both pointers and every row start are 4-byte
/// aligned (always for `C == 4`, else when `width` is a multiple of 4).
/// Otherwise pixels are copied byte by byte.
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
    if words && x + 4 <= width {
        // SAFETY: `x + 4 <= width`, so the mirrored source pixels
        // `width - 4 - x..width - x` are inside row `y`. `words` makes the
        // address 4-byte aligned; the group is `C` words long.
        let s = unsafe { src.add((row + (width - 4 - x) as usize) * C) as *const u32 };
        // SAFETY: as above, for destination pixels `x..x + 4`.
        let d = unsafe { dst.add((row + x as usize) * C) as *mut u32 };
        if C == 1 {
            // SAFETY: one word each, by the bounds above.
            unsafe { *d = (*s).swap_bytes() };
        } else if C == 3 {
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
        } else {
            // SAFETY: four words, by the bounds above.
            let (w0, w1, w2, w3) = unsafe { (*s, *s.add(1), *s.add(2), *s.add(3)) };
            // SAFETY: four words, by the bounds above.
            unsafe { (*d, *d.add(1), *d.add(2), *d.add(3)) = (w3, w2, w1, w0) };
        }
    } else if words {
        // The last partial group of a row: only `C == 4`, one word per pixel.
        for i in x..width {
            // SAFETY: `i < width`, so pixel `i` and its mirror are inside row
            // `y`; with `words` both are aligned words.
            unsafe {
                let w = *(src as *const u32).add(row + (width - 1 - i) as usize);
                *(dst as *mut u32).add(row + i as usize) = w;
            }
        }
    } else {
        // Pixels one block stride apart, so a block's threads touch
        // consecutive pixels (as in `apply_colormap_u8`).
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
