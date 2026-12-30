# Installing RCDL

[中文](INSTALL.zh.md)

RCDL runs **on the board**. Its libraries talk to the RKNPU, RGA and MPP kernel
drivers, so there is nothing to install on an x86 workstation except an editor.

## What the board has to provide

| | |
|---|---|
| SoC | RCDL's own NPU stack (`.rnpu`): RK3588 / RK3588S and RK3576, language models included. Rockchip's runtime (`.rknn`): RK3588 / RK3588S, RK3576, RK356x (the RKNPU2 runtime's platforms), tested on RK3588 / RK3588S and, with a few models (ResNet-18, YOLOv8n, Silero VAD, Vocos) and 1080p video, on one RK3576 board; RK356x not tested. On another SoC, use `.rknn` files compiled for it |
| OS | Linux, aarch64, glibc ≥ 2.28. **Android is untested by us**: the source has some code for it, but we have never built or run RCDL there, and there is no package |
| Kernel drivers | a Rockchip BSP kernel's RKNPU 0.9.x (a `/dev/dri/renderD*` node; Rockchip's own build or RCDL's [rknpu-rcdl](NPU_DRIVER.md)), RGA (`/dev/rga`), MPP (`/dev/mpp_service`) |
| NPU runtime | none for `.rnpu` models (RCDL's own); for `.rknn` models, `librknnrt.so` ≥ 2.3.2, in `/usr/lib` on Rockchip's images ([below](#librknnrt)) |
| dma-heap | every node in `/dev/dma_heap/` readable and writable by your user ([which ones are used](#permissions)) |

Verified stack: kernel 6.1, RKNPU driver 0.9.8, librga 1.10.6, `rockchip-mpp` 1.1.0
build 2; librknnrt 2.3.2 and 2.5.0, both on RK3588S and on RK3576. The whole suite is
about 2,100 tests, those of the NPU compiler and runtime included.

`librga`, `librockchip_mpp` and OpenCV come with the conda packages. A vendor image
that already ships them in `/usr/lib` is fine too; the conda environment's copies
take precedence inside the environment. The `rockchip-mpp` package carries fixes for
video decoding that an image's own MPP lacks, so prefer it for video (the
[changelog](../CHANGELOG.en.md) lists them).

### librknnrt

Since 0.2.1 the conda packages do not include `librknnrt`, Rockchip's NPU runtime:
the license it has had since 2.5.0 does not clearly allow passing the library on.
Rockchip's board images carry it. See what yours has:

```bash
strings /usr/lib/librknnrt.so | grep -m1 "librknnrt version"
```

RCDL loads `librknnrt` when an `.rknn` model first needs it, not when the library
loads: without it RCDL still imports, and the open NPU backend runs `.rnpu`
models (see [OPEN_NPU.md](OPEN_NPU.md)); an `.rknn` model then fails with a
message saying what to install. `RCDL_RKNNRT=/path/to/librknnrt.so` picks a
library outside the loader's search path.

If it is missing or older than 2.3.2, take it from Rockchip's repository. Read the
license there first; from 2.5.0 on, downloading the library accepts it:

```bash
curl -LO https://github.com/airockchip/rknn-toolkit2/raw/v2.5.0/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so
sudo install -m 644 librknnrt.so /usr/lib/ && sudo ldconfig     # the whole board, or:
install -m 644 librknnrt.so "$CONDA_PREFIX/lib/"                # one environment; it is found first
```

A model converted with rknn-toolkit2 X.Y needs `librknnrt` X.Y or newer. The
published models are built with 2.3.2.

If you convert models yourself with 2.5.0: graphs with YOLO's attention block
(YOLO26, YOLOE) stop in its fusion rules with `IndexError: list index out of range`
(in `..._to_sdpa`). Passing
`disable_rules=["fuse_exmatmul_add_mul_exsoftmax13_exmatmul_to_sdpa"]` to
`rknn.config` skips that rule.

### Permissions

The device nodes are usually owned by group `video`, and the NPU's render node
by group `render`:

```bash
sudo usermod -aG video,render $USER      # then log out and back in
ls -l /dev/dma_heap/ /dev/rga /dev/mpp_service /dev/dri/renderD*
```

If your image creates `/dev/dma_heap/*` as `root:root`, add a udev rule:

```bash
echo 'SUBSYSTEM=="dma_heap", GROUP="video", MODE="0660"' | sudo tee /etc/udev/rules.d/99-dma-heap.rules
sudo udevadm control --reload && sudo udevadm trigger
```

The rule covers every dma-heap; open all of them, not `system` alone:

| node in `/dev/dma_heap/` | who uses it | without it |
|---|---|---|
| `system` | RCDL: decoded frames, `Image`, `DmaBuf`, buffers for RGA | `open dma-heap failed` |
| `system-uncached` | the codec library (MPP), for buffers of its own such as the encoder's output | MPP takes the cached `system` heap instead and says nothing; that path is less tested, so do not rely on it |
| `system-dma32` | RCDL, only when you ask for it (`VideoDecoder(pool_heap="system-dma32")`, `DmaBuf`), to reach RGA2 on an RK3588 with more than 4 GB | the decoder takes `system`, and RGA2-only operations run on the CPU or are refused; `DmaBuf.alloc()` fails |

Not every kernel has all of them.

### In a Docker container

Models and RGA need the device nodes and the two groups, by their numbers on the
board. Pass the whole directory `/dev/dma_heap`, not `system` alone:

```bash
docker run --rm --user 1000:1000 \
  --group-add $(getent group video | cut -d: -f3) --group-add $(getent group render | cut -d: -f3) \
  --device /dev/dri --device /dev/rga --device /dev/dma_heap --device /dev/mpp_service IMAGE
```

Video and JPEG need more. The codec library reads the chip's name from
`/proc/device-tree`, which Docker hides and its AppArmor profile forbids; without
it `VideoDecoder`, `VideoEncoder` and the JPEG classes end with `mpp_init failed`.
Mounting the device tree into the container does not help. Add these options, all
of them, before `IMAGE`:

```bash
  --security-opt systempaths=unconfined --security-opt apparmor=unconfined \
  --cap-drop ALL --security-opt no-new-privileges
```

The first two also open other parts of `/proc` and `/sys` that Docker hides, so leave
them out when you do not need video. Tested on an RK3576 with Docker 29.10 and
Ubuntu 24.04 in the container.

## conda (recommended)

No conda on the board yet? Install [Miniforge](https://github.com/conda-forge/miniforge)
once:

```bash
curl -LO https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash Miniforge3-Linux-aarch64.sh -b -p ~/miniforge3 && ~/miniforge3/bin/conda init && exec "$SHELL"
```

Then, in a new environment (or `conda install` the same channels into one you
already have):

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge rcdl
conda activate rcdl
python -c "import rcdl; print(rcdl.__version__); print(rcdl.rga_version())"
```

| package | what it is |
|---|---|
| `rcdl` | Python bindings (3.10–3.14); depends on `librcdl` |
| `librcdl` | `librcdl.so`, headers, `find_package(rcdl)` CMake config, and [`rcdl-cli`](LLM.md#rcdl-cli-without-python), a chat with a language model without Python |
| `librga` · `rockchip-mpp` | Rockchip's 2-D and codec libraries and headers, pulled in automatically |
| `ffmpeg-rcdl` | optional: the programs `ffmpeg-rcdl` / `ffprobe-rcdl`, FFmpeg with the board's codecs, RGA and NPU detection ([guide](../ffmpeg/README.md)) |

Then fetch a model. The prebuilt ones are on Hugging Face (see
[`model_zoo/README.md`](../model_zoo/README.md)):

```bash
curl -LO https://huggingface.co/ruisv/rcdl-yolo/resolve/main/yolov8n_rk3588.rknn
```

To make the channel permanent for an environment:

```bash
conda config --env --add channels conda-forge
conda config --env --add channels https://mirrors.ruis.ai/conda
```

### Updating

Name the version you want:

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge "rcdl>=0.15.0"     # C++ only: librcdl>=0.15.0
python -c "import rcdl; print(rcdl.__version__)"
```

With `ffmpeg-rcdl` installed, `conda update rcdl` can end without an error and stay on
the old version, because `ffmpeg-rcdl` needs the `librcdl` of its own version. The
command above moves them together. If `ffmpeg-rcdl` was installed with an exact version
(`ffmpeg-rcdl=0.12.1`, for example), conda says
`package ffmpeg-rcdl-0.12.1-... requires librcdl ...` and changes nothing. Name both then:

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge "rcdl>=0.15.0" "ffmpeg-rcdl>=0.15.0"
```

Whether a C++ program has to be recompiled after an
update is in the [changelog](../CHANGELOG.en.md).

### Using the C++ library

```cmake
cmake_minimum_required(VERSION 3.18)
project(app LANGUAGES CXX)
find_package(rcdl REQUIRED)
add_executable(app main.cc)
target_link_libraries(app PRIVATE rcdl::rcdl)
```

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge librcdl cmake ninja cxx-compiler
cmake -S . -B build -G Ninja -DCMAKE_PREFIX_PATH=$CONDA_PREFIX && cmake --build build
```

RCDL's headers are its own (`rcdl::TensorInfo` describes a model's
tensors, whichever runtime runs the model), so an application builds
without any Rockchip header.

## Building from source

On the board:

```bash
git clone https://github.com/ruisv/rcdl.git && cd rcdl
conda env create -f env/environment.yml && conda activate rcdl   # cmake, ninja, nanobind, numpy, OpenCV, zlib
scripts/fetch_sdk.sh      # optional: rknn_api.h, for .rknn models (most board images ship librknnrt.so without it)
scripts/build.sh          # --no-python, --no-examples, --install PREFIX, --pip
```

Rockchip's `rknn_api.h` is needed only for the `.rknn` path (models built
with rknn-toolkit2, run by `librknnrt`, which RCDL loads when the first one
is opened): without it the configure log says `RCDL_WITH_RKNN: OFF`, and
RCDL builds whole and runs `.rnpu` models (its own compiler's,
`scripts/rnpu`) while refusing `.rknn` ones. The build links `librga` /
`librockchip_mpp` from the conda environment when they are there,
otherwise from the board image (`/usr/lib`, `/usr/include/rga`,
`/usr/include/rockchip`). RGA and MPP are
optional at configure time — check the configure log for
`RGA hardware preproc: enabled` and `MPP video/JPEG codecs: enabled`, because
without them RCDL still builds: without RGA the CPU quietly does the image
operations, and without MPP there is no video or JPEG coding.

Containers and network streams (`MediaReader`, `MediaWriter`), and decoding on the CPU
what the VPU cannot decode, need FFmpeg's libraries. If the configure log says
`FFmpeg containers / network streams: disabled`, install `ffmpeg` and `pkg-config` in
the environment and configure again.

Then:

```bash
./build/model_info  model.rknn            # I/O signature, runtime and driver versions, latency
./build/npu_bench   model.rknn 5 0,1,2    # throughput across the three NPU cores (an RK3576 has two: 0,1)
./build/dma_buf_probe                     # can this user allocate from each dma-heap?
./build/rga_probe                         # what each RGA core can reach on this board and kernel
PYTHONPATH=build:python python -m pytest tests/ --model model.rknn
```

`scripts/fetch_models.sh` puts every published model into `models/`, where the
tests, examples and benchmarks look first. Tests that need a model or a video
stream skip cleanly when it is not there.

## Troubleshooting

**`open dma-heap failed: Permission denied`** — your user cannot open the heap
the message names. Open all of `/dev/dma_heap/`, not that one alone: the codec
library does not report one it cannot open. See [Permissions](#permissions).

**`RGA_MMU unsupported memory larger than 4G` in `dmesg`** — something asked the
RGA2 core to touch memory above 4 GB, which its 32-bit MMU cannot. RCDL's own
paths avoid this (it pins each operation to a core that can reach the buffer).
On an RK3588, if you call RGA fills or GRAY8 output on your own buffers, allocate
them from the `system-dma32` heap (`DmaBuf::Heap::SystemDma32`). Details and
measurements: [`RGA.md`](RGA.md) §3.

**A model loads but the results are slightly off** — the two properties a
`.rknn` does not carry are the input channel order (`rgb` / `bgr`) and whether
the sigmoid / softmax is inside the graph. [`MODELS.md`](MODELS.md) records both
for every verified model.

**`rknn_init` fails, or the model is rejected** — a `.rknn` is compiled for one
SoC, and it must have been converted with an rknn-toolkit2 no newer than the
runtime on the board. `model_info` prints the runtime and driver versions.

**CPU stages are several times slower than the benchmark table** — under the
`schedutil` governor the CPU clocks down while the pipeline waits on the NPU,
and post-processing then starts at a low clock. For a fair measurement:

```bash
for p in /sys/devices/system/cpu/cpufreq/policy*; do echo performance | sudo tee $p/scaling_governor; done
```

**A frame was unexpectedly slow** — check which preprocessing backend ran:
`det.backend` in Python, `DetectionPipeline::lastBackend()` in C++. `"cpu"` means
RGA declined the request; `rcdl::rgaCanHandle(dst, src, &why)` says why.

**A sheared or striped picture from a decoded frame** — the VPU pads rows.
Read frames at `width_stride`, not `width`, or use `frame.to_numpy()`, which
removes the padding.
