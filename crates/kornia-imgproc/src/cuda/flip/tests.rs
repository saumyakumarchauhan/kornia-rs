use std::mem::ManuallyDrop;

use super::*;
use crate::cuda::color::test_utils::default_stream;
use crate::flip::horizontal_flip;
use cudarc::driver::DevicePtr;
use kornia_image::ImageSize;

const PAD: usize = 16;
const SENTINEL: u8 = 0xA5;

/// Every width mod 4, single rows and columns, block edges (128 px), HD.
const SIZES: [(usize, usize); 19] = [
    (1, 1),
    (2, 1),
    (3, 2),
    (4, 1),
    (5, 3),
    (6, 9),
    (7, 8),
    (8, 7),
    (1, 1031),
    (4099, 1),
    (4100, 1),
    (33, 17),
    (127, 5),
    (128, 5),
    (129, 5),
    (132, 5),
    (641, 479),
    (640, 480),
    (1920, 1080),
];

/// Pixel `i` holds the low `C` bytes of `i * odd`: all pixels differ for 3 and
/// 4 channels, and any 256 consecutive ones for 1 channel.
fn distinct_pixels<const C: usize>(width: usize, height: usize) -> Image<u8, C> {
    let data = (0..(width * height) as u32)
        .flat_map(|i| {
            i.wrapping_mul(0x9E37_79B1)
                .to_le_bytes()
                .into_iter()
                .take(C)
        })
        .collect();
    Image::new(ImageSize { width, height }, data).unwrap()
}

fn cpu_flip<const C: usize>(src: &Image<u8, C>) -> Vec<u8> {
    let mut dst = Image::<u8, C>::from_size_val(src.size(), 0).unwrap();
    horizontal_flip(src, &mut dst).unwrap();
    dst.as_slice().to_vec()
}

/// Flip through slices that start `src_off` / `dst_off` bytes into their
/// buffers, and compare with the CPU; nothing outside the image may change.
fn check_launch<const C: usize>(
    (width, height): (usize, usize),
    (src_off, dst_off): (usize, usize),
    which: FlipKernel,
) {
    let stream = default_stream();
    let src = distinct_pixels::<C>(width, height);
    let n = width * height * C;
    let mut src_buf = vec![0xEE; src_off];
    src_buf.extend_from_slice(src.as_slice());
    let d_src = stream.clone_htod(&src_buf).unwrap();
    let d_dst = stream
        .clone_htod(&vec![SENTINEL; dst_off + n + PAD])
        .unwrap();
    let (src_ptr, dst_ptr) = (d_src.device_ptr(&stream).0, d_dst.device_ptr(&stream).0);
    // SAFETY: both aliases stay inside `d_src` / `d_dst`, which outlive them,
    // and `ManuallyDrop` keeps them from freeing borrowed memory.
    let (a_src, mut a_dst) = unsafe {
        (
            ManuallyDrop::new(stream.upgrade_device_ptr::<u8>(src_ptr + src_off as u64, n)),
            ManuallyDrop::new(stream.upgrade_device_ptr::<u8>(dst_ptr + dst_off as u64, n)),
        )
    };
    let dims = (width as u32, height as u32);
    launch_horizontal_flip_u8(&stream, &a_src, &mut a_dst, dims, C, which).unwrap();

    let out: Vec<u8> = stream.clone_dtoh(&d_dst).unwrap();
    stream.synchronize().unwrap();
    let what = format!("{width}x{height}x{C} offsets ({src_off}, {dst_off})");
    let (before, rest) = out.split_at(dst_off);
    // `assert!`, not `assert_eq!`: a failure must not print a whole image.
    assert!(rest[..n] == cpu_flip(&src)[..], "GPU != CPU: {what}");
    assert!(
        before.iter().chain(&rest[n..]).all(|&b| b == SENTINEL),
        "wrote outside the image: {what}"
    );
}

/// The public function on device images, and the launcher on padded buffers.
fn check_bit_exact<const C: usize>() {
    let stream = default_stream();
    for (width, height) in SIZES {
        check_launch::<C>((width, height), (0, 0), FlipKernel::Auto);

        let src = distinct_pixels::<C>(width, height);
        let mut dst = Image::<u8, C>::zeros_cuda(src.size(), &stream).unwrap();
        horizontal_flip(&src.to_cuda(&stream).unwrap(), &mut dst).unwrap();
        let out = dst.to_host_owned().unwrap();
        assert!(out.as_slice() == cpu_flip(&src), "{width}x{height}x{C}");
    }
}

#[test]
fn horizontal_flip_u8_c1_bit_exact() {
    check_bit_exact::<1>();
}

#[test]
fn horizontal_flip_u8_c3_bit_exact() {
    check_bit_exact::<3>();
}

#[test]
fn horizontal_flip_u8_c4_bit_exact() {
    check_bit_exact::<4>();
}

fn check_nvrtc_fallback<const C: usize>() {
    for size in SIZES {
        check_launch::<C>(size, (0, 0), FlipKernel::Nvrtc);
    }
}

#[test]
fn horizontal_flip_u8_c1_nvrtc_fallback_bit_exact() {
    check_nvrtc_fallback::<1>();
}

#[test]
fn horizontal_flip_u8_c3_nvrtc_fallback_bit_exact() {
    check_nvrtc_fallback::<3>();
}

#[test]
fn horizontal_flip_u8_c4_nvrtc_fallback_bit_exact() {
    check_nvrtc_fallback::<4>();
}

/// Buffers that are not 4-byte aligned (a DLPack view) take the byte path.
#[test]
fn horizontal_flip_u8_misaligned() {
    for offsets in [(1, 0), (0, 1), (2, 2), (3, 1)] {
        for size in [(4, 3), (7, 3), (128, 2), (300, 9), (1025, 2)] {
            check_launch::<1>(size, offsets, FlipKernel::Auto);
            check_launch::<3>(size, offsets, FlipKernel::Auto);
            check_launch::<4>(size, offsets, FlipKernel::Auto);
        }
    }
}

/// Heights around the 65535-block grid limit of 4-row blocks, and the maximum.
#[test]
fn horizontal_flip_u8_tall_images() {
    for height in [65_535 * 4, 65_535 * 4 + 1, 524_281, 65_535 * 32] {
        check_launch::<1>((3, height), (0, 0), FlipKernel::Auto);
        check_launch::<4>((1, height), (0, 0), FlipKernel::Nvrtc);
    }
}

/// `Auto` picks the cuda-oxide kernel wherever it can load.
#[test]
fn horizontal_flip_u8_kernel_selection() {
    let stream = default_stream();
    let cc = stream.context().compute_capability().unwrap();
    let oxide_runs = !oxide::IS_STUB && cc >= oxide::MIN_SM;
    for channels in [1, 3, 4] {
        let px = |which| {
            horizontal_flip_u8_kernel(&stream, channels, which)
                .unwrap()
                .1
        };
        assert_eq!(px(FlipKernel::Auto), if oxide_runs { 4 } else { 1 });
        assert_eq!(px(FlipKernel::Nvrtc), 1);
    }
}

#[test]
fn horizontal_flip_u8_launcher_rejects_bad_sizes() {
    let stream = default_stream();
    let src = stream.clone_htod(&[7u8; 12]).unwrap();
    let mut dst = stream.clone_htod(&[SENTINEL; 11]).unwrap();
    let mut launch =
        |dims, c| launch_horizontal_flip_u8(&stream, &src, &mut dst, dims, c, FlipKernel::Auto);
    // The message names the check that fired; these buffers are short for all.
    for (dims, channels, message) in [
        ((4, 1), 3, "is shorter than"),
        ((13, 1), 1, "is shorter than"),
        ((i32::MAX as u32, 2_097_120), 4, "is shorter than"),
        ((i32::MAX as u32 + 1, 1), 1, "is too large"),
        ((1, 65_535 * 32 + 1), 1, "is too large"),
        ((2, 1), 2, "1, 3 or 4 channels"),
    ] {
        let err = launch(dims, channels).unwrap_err().to_string();
        assert!(err.contains(message), "{dims:?}x{channels}: {err}");
    }
    assert!(launch((0, 5), 3).is_ok() && launch((5, 0), 3).is_ok());
    let out: Vec<u8> = stream.clone_dtoh(&dst).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(out, [SENTINEL; 11]);
}

/// Every device image without a kernel, and every bad pair, is a typed error;
/// none may reach the CPU path, which would read device pointers.
#[test]
fn horizontal_flip_device_errors_and_empty_images() {
    fn device<T, const C: usize>(width: usize, height: usize) -> Image<T, C>
    where
        T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits + Clone + Default + 'static,
    {
        Image::zeros_cuda(ImageSize { width, height }, &default_stream()).unwrap()
    }
    let no_kernel = |r| matches!(r, Err(ImageError::Cuda(m)) if m.contains("1, 3 or 4 channels"));
    assert!(no_kernel(horizontal_flip(
        &device::<f32, 3>(4, 2),
        &mut device(4, 2)
    )));
    assert!(no_kernel(horizontal_flip(
        &device::<u8, 2>(4, 2),
        &mut device(4, 2)
    )));

    let mut host = distinct_pixels::<3>(4, 2);
    assert!(matches!(
        horizontal_flip(&device(4, 2), &mut host),
        Err(ImageError::MixedResidency)
    ));
    assert!(matches!(
        horizontal_flip(&host, &mut device(4, 2)),
        Err(ImageError::MixedResidency)
    ));
    assert!(matches!(
        horizontal_flip(&device::<u8, 3>(4, 2), &mut device(2, 4)),
        Err(ImageError::InvalidImageSize(4, 2, 2, 4))
    ));
    for (w, h) in [(0, 0), (0, 5), (5, 0)] {
        horizontal_flip(&device::<u8, 3>(w, h), &mut device(w, h)).unwrap();
    }
}
