#!/usr/bin/env bash
# Installs face_recognition with a CUDA build of dlib into ~/.local (no root, no driver change).
# Needs an NVIDIA driver that supports CUDA 13 and the build tools:
#   Fedora: sudo dnf install cmake gcc-c++ python3-devel
#   Pop/Ubuntu: sudo apt install cmake g++ python3-dev
# Without an NVIDIA GPU, plain `pip3 install --user face_recognition` works (CPU: far slower, ~7 GB RAM per worker).
# Rerun after a Python upgrade: user packages are per Python version.
set -euo pipefail

# The CUDA compiler and libraries come as PyPI wheels.
pip3 install --user nvidia-cuda-nvcc nvidia-cuda-cccl nvidia-cudnn-cu13 nvidia-cublas nvidia-cusolver nvidia-curand
nv="$(python3 -m site --user-site)/nvidia"

# dlib's CMake wants one toolkit root with unversioned library names.
tk=$(mktemp -d)
trap 'rm -rf "$tk"' EXIT
mkdir "$tk/lib64"
ln -s "$nv/cu13/bin" "$tk/bin"
cp -rs "$nv/cu13/include" "$tk/include"
cp -rs "$nv/cudnn/include/." "$tk/include/"
for f in "$nv"/cu13/lib/* "$nv"/cudnn/lib/*; do
  ln -sf "$f" "$tk/lib64/"
  n=${f##*/}
  [[ $n == *.so.* ]] && ln -sf "$f" "$tk/lib64/${n%%.so.*}.so"
done

# The rpath lets dlib find the CUDA libraries at run time without LD_LIBRARY_PATH.
CUDAToolkit_ROOT="$tk" CUDACXX="$tk/bin/nvcc" CUDAARCHS=native CUDNN_INCLUDE_DIR="$tk/include" CUDNN_ROOT_DIR="$tk" \
  DLIB_USE_CUDA=1 LIBRARY_PATH="$tk/lib64" LDFLAGS="-Wl,-rpath,$nv/cu13/lib:$nv/cudnn/lib" \
  pip3 install --user --force-reinstall --no-deps --no-cache-dir --no-build-isolation dlib
pip3 install --user face_recognition
python3 -W ignore -c 'import dlib; assert dlib.DLIB_USE_CUDA, "dlib was built without CUDA"; print("dlib uses CUDA")'
