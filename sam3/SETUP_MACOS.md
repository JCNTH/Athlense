# SAM3 Setup on macOS (Apple Silicon)

This document describes the setup completed for running SAM3 on macOS ARM64.

## What Was Fixed

### 1. **detectron2** (C++ build)
- **Issue**: Conda's clang conflicted with Xcode headers (`cassert` not found, `std::size_t` errors)
- **Fix**: Use system clang when building:
  ```bash
  export CC=/usr/bin/clang CXX=/usr/bin/clang++
  export SDKROOT=$(xcrun --show-sdk-path)
  pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
  ```

### 2. **numpy / opencv-python conflict**
- **Issue**: sam3 requires `numpy<2`, opencv-python 4.13+ requires `numpy>=2`
- **Fix**: Use opencv-python 4.9.x which works with numpy 1.x:
  ```bash
  pip install "numpy>=1.26,<2" "opencv-python>=4.5,<4.10"
  ```

### 3. **decord** (video loading)
- **Issue**: No pre-built wheels for macOS ARM64; source build fails with newer FFmpeg
- **Fix**: sam3 was patched to fall back to OpenCV (`cv2.VideoCapture`) when decord is unavailable
- **Note**: Video notebooks may have limited functionality without decord

### 4. **Triton** (GPU kernels)
- **Issue**: Triton is Linux/CUDA-only; not available on macOS
- **Fix**: sam3 was patched to use CPU/OpenCV fallback for EDT when Triton is unavailable

### 5. **iopath version**
- **Conflict**: detectron2 wants `iopath<0.1.10`, sam3 wants `iopath>=0.1.10`
- **Status**: iopath 0.1.10 is installed; detectron2 works with it despite the constraint

## Quick Reinstall (if needed)

```bash
conda activate sam_3d_body

# Core deps
pip install "numpy>=1.26,<2" "opencv-python>=4.5,<4.10" psutil

# detectron2 (use system clang)
export CC=/usr/bin/clang CXX=/usr/bin/clang++
export SDKROOT=$(xcrun --show-sdk-path)
pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'

# sam3 (editable)
cd sam3 && pip install -e .
```

## Limitations on macOS

- **No CUDA**: SAM3 will run on CPU/MPS (Metal). Performance will be slower than on GPU.
- **decord**: Video loading in training uses OpenCV fallback. Some video features may differ.
- **Triton**: All Triton-accelerated paths use CPU/OpenCV fallbacks.
