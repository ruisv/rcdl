#!/usr/bin/env bash
# Builds ffmpeg-rcdl on the board: FFmpeg with the board's video decoder and
# encoder (rkmpp), RGA scaling (scale_rcdl), box drawing (drawbox_rcdl) and
# detection on the NPU (dnn_detect=dnn_backend=rcdl), the last three through
# RCDL. See README.md.
#
#   ffmpeg/build.sh                    # FFmpeg n9.1 into ffmpeg/build/, then installed there
#   RCDL_PREFIX=$CONDA_PREFIX ffmpeg/build.sh --enable-gpl --enable-libx264   # more configure options
#   FFMPEG_SRC=/path/to/ffmpeg-9.1 ffmpeg/build.sh     # an unpacked FFmpeg 9.1 source instead of a clone
#   INSTALL_TARGET=install-progs ffmpeg/build.sh       # install the programs only
#
# Needs: librcdl and its headers (RCDL_PREFIX; default the active conda
# environment), MPP's development files (rockchip_mpp.pc >= 1.3.8) and libdrm's,
# git, make and a C/C++ compiler. FFmpeg counts rkmpp as version 3 (MPP is
# Apache-2.0): the programs are LGPL version 3. The libraries of FFmpeg are linked in
# statically, so the programs do not collide with another FFmpeg in the same
# environment; librcdl stays a shared library.
set -euo pipefail
# FFmpeg's makefiles define their rules only while SUBDIR is unset, and conda's build
# environment exports one (the platform).
unset SUBDIR

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERSION="${FFMPEG_VERSION:-n9.1}"
WORK="${FFMPEG_WORK:-${HERE}/build}"
SRC="${FFMPEG_SRC:-${WORK}/ffmpeg-${VERSION}}"
PREFIX="${PREFIX:-${WORK}/install}"
RCDL_PREFIX="${RCDL_PREFIX:-${CONDA_PREFIX:-/usr/local}}"
JOBS="${JOBS:-$(nproc)}"

mkdir -p "${WORK}"
if [ ! -d "${SRC}" ]; then
  git clone -q --depth 1 --branch "${VERSION}" https://git.ffmpeg.org/ffmpeg.git "${SRC}"
fi
cd "${SRC}"
# The edits (configure, the rkmpp codecs, the filter list, the DNN interface), once; then RCDL's sources.
if ! git apply --reverse --check "${HERE}/rcdl.patch" 2>/dev/null; then
  git apply "${HERE}/rcdl.patch"
fi
cp "${HERE}/rcdl/rcdl_glue.h" "${HERE}/rcdl/rcdl_glue.cpp" "${HERE}/rcdl/vf_scale_rcdl.c" \
   "${HERE}/rcdl/vf_drawbox_rcdl.c" libavfilter/
cp "${HERE}/rcdl/dnn_backend_rcdl.c" libavfilter/dnn/
cp "${HERE}/rcdl/rkmpp_signals.h" libavcodec/

# MPP's and libdrm's pkg-config files: the conda environment's first, then the system's.
export PKG_CONFIG_PATH="${RCDL_PREFIX}/lib/pkgconfig:${PKG_CONFIG_PATH:-}:/usr/lib/aarch64-linux-gnu/pkgconfig:/usr/share/pkgconfig"

./configure --prefix="${PREFIX}" --progs-suffix=-rcdl \
  --disable-shared --enable-static --disable-doc --disable-debug --enable-pic \
  --enable-version3 --enable-rkmpp --enable-libdrm --enable-librcdl \
  --extra-cflags="-I${RCDL_PREFIX}/include" --extra-cxxflags="-I${RCDL_PREFIX}/include" \
  --extra-ldflags="-L${RCDL_PREFIX}/lib -Wl,-rpath,${RCDL_PREFIX}/lib" \
  "$@"
make -j"${JOBS}"
make "${INSTALL_TARGET:-install}"
echo ">> ${PREFIX}/bin/ffmpeg-rcdl"
