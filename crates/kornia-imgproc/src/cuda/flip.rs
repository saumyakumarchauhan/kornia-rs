//! CUDA horizontal flip for u8 images with 1, 3 or 4 channels, byte-exact with
//! the CPU path in `flip.rs`.
//!
//! The kernels are written in Rust (`kornia-oxide-kernels/device/src/flip.rs`,
//! 4 px/thread). The NVRTC twins below (1 px/thread) run on GPUs older than
//! sm_75, in builds without real PTX, or if that module fails to load.

use std::any::TypeId;
use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaSlice, CudaStream};
use kornia_image::{Image, ImageError};
use kornia_oxide_kernels as oxide;
use kornia_tensor::CudaKernel;

use super::dispatch::{
    device_slices, dims_u32, is_device, no_gpu_kernel_err, pair_residency, untyped_device_err,
    Residency,
};

static HORIZONTAL_FLIP_U8_SRC: &str = r#"
#define HORIZONTAL_FLIP_U8(C)                                                 \
extern "C" __global__ void horizontal_flip_u8_c##C(                           \
    const unsigned char* __restrict__ src, unsigned char* __restrict__ dst,   \
    unsigned int width, unsigned int height)                                  \
{                                                                             \
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;                   \
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;                   \
    if (x >= width || y >= height) return;                                    \
    size_t row = (size_t)y * width;                                           \
    const unsigned char* s = src + (row + (width - 1u - x)) * C;              \
    unsigned char* d = dst + (row + x) * C;                                   \
    for (int c = 0; c < C; ++c) d[c] = s[c];                                  \
}
HORIZONTAL_FLIP_U8(1)
HORIZONTAL_FLIP_U8(3)
HORIZONTAL_FLIP_U8(4)
"#;

/// Which kernel to launch; tests force the fallback.
#[derive(Clone, Copy)]
enum FlipKernel {
    /// cuda-oxide, else NVRTC.
    Auto,
    /// NVRTC only. Only tests pick it.
    #[cfg_attr(not(test), allow(dead_code))]
    Nvrtc,
}

fn unsupported() -> ImageError {
    no_gpu_kernel_err("horizontal_flip", "u8 images with 1, 3 or 4 channels")
}

/// The kernel for `channels` and the pixels each of its threads writes.
fn horizontal_flip_u8_kernel(
    stream: &Arc<CudaStream>,
    channels: usize,
    which: FlipKernel,
) -> Result<(&'static CudaKernel, u32), ImageError> {
    static NVRTC: [OnceLock<Result<CudaKernel, String>>; 3] = [const { OnceLock::new() }; 3];
    let (cell, entry) = match channels {
        1 => (&NVRTC[0], oxide::entry::HORIZONTAL_FLIP_U8_C1),
        3 => (&NVRTC[1], oxide::entry::HORIZONTAL_FLIP_U8_C3),
        4 => (&NVRTC[2], oxide::entry::HORIZONTAL_FLIP_U8_C4),
        _ => return Err(unsupported()),
    };
    if let FlipKernel::Auto = which {
        // Any oxide error (old GPU, stub PTX, failed load) means NVRTC.
        if let Ok(k) = oxide::__private::kernel(stream, entry) {
            return Ok((k, 4));
        }
    }
    super::get_kernel_cached(cell, stream.context(), HORIZONTAL_FLIP_U8_SRC, entry)
        .map(|k| (k, 1))
        .map_err(ImageError::Cuda)
}

/// Rows per thread block. Four was up to 8% faster than the default eight for
/// images that fit in the L2 cache; taller images need more, see below.
const BLOCK_ROWS: u32 = 4;
/// Most rows per block: 32 threads wide, a block holds at most 1024 threads.
const MAX_BLOCK_ROWS: u32 = 32;
/// Most blocks a launch may have in y (`CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y`).
const MAX_GRID_Y: u32 = 65_535;

/// Mirror each row of `src` into `dst` (tightly packed, interleaved). A zero
/// dimension is a no-op.
fn launch_horizontal_flip_u8(
    stream: &Arc<CudaStream>,
    src: &CudaSlice<u8>,
    dst: &mut CudaSlice<u8>,
    (width, height): (u32, u32),
    channels: usize,
    which: FlipKernel,
) -> Result<(), ImageError> {
    if width == 0 || height == 0 {
        return Ok(());
    }
    let block_rows = height.div_ceil(MAX_GRID_Y).max(BLOCK_ROWS);
    // The width bound keeps the kernels' 32-bit pixel index from wrapping.
    if width > i32::MAX as u32 || block_rows > MAX_BLOCK_ROWS {
        let msg = format!("horizontal_flip: {width}x{height} is too large for a GPU launch");
        return Err(ImageError::Cuda(msg));
    }
    let need = (width as usize * height as usize).checked_mul(channels);
    if need.is_none_or(|n| src.len() < n || dst.len() < n) {
        let msg =
            format!("horizontal_flip: src or dst is shorter than {width}x{height}x{channels}");
        return Err(ImageError::Cuda(msg));
    }
    let (kernel, px_per_thread) = horizontal_flip_u8_kernel(stream, channels, which)?;
    let columns = width.div_ceil(px_per_thread);
    let block = (columns.min(super::BLOCK_W), block_rows);
    kernel
        .launch_builder(stream)
        .arg(src)
        .arg(dst)
        .arg(&width)
        .arg(&height)
        .launch_cfg(super::make_config(columns, height, Some(block)))
        .map_err(|e| ImageError::Cuda(e.to_string()))
}

/// Device arm of [`crate::flip::horizontal_flip`], called when either image is
/// on the device; the caller has checked that the sizes match.
pub(crate) fn horizontal_flip_device<T: 'static, const C: usize>(
    src: &Image<T, C>,
    dst: &mut Image<T, C>,
) -> Result<(), ImageError> {
    if is_device(src) != is_device(dst) {
        return Err(ImageError::MixedResidency);
    }
    if TypeId::of::<T>() != TypeId::of::<u8>() || !matches!(C, 1 | 3 | 4) {
        return Err(unsupported());
    }
    // SAFETY: T is u8, checked above, so this casts the image to its own type.
    let src = unsafe { &*(src as *const Image<T, C> as *const Image<u8, C>) };
    // SAFETY: as above; the `&mut` borrow stays unique.
    let dst = unsafe { &mut *(dst as *mut Image<T, C> as *mut Image<u8, C>) };
    let Residency::Device(exec) = pair_residency(src, dst)? else {
        return Err(ImageError::MixedResidency);
    };
    exec.run(|stream| {
        let dims = dims_u32(src)?;
        let (s, d) = device_slices!(src, dst);
        launch_horizontal_flip_u8(stream, s, d, dims, C, FlipKernel::Auto)
    })
}

#[cfg(test)]
mod tests;
