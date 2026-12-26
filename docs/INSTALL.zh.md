# 安装 RCDL

[English](INSTALL.md)

RCDL **在板子上**运行。它的库要直接和 RKNPU、RGA、MPP 的内核驱动打交道，所以 x86 电脑上除了编辑器，
什么都不用装。

## 板子要具备什么

| | |
|---|---|
| 芯片 | RCDL 自己的 NPU 栈（`.rnpu`）：RK3588 / RK3588S 和 RK3576，包括大语言模型。瑞芯微的运行时（`.rknn`）：RK3588 / RK3588S、RK3576、RK356x（RKNPU2 运行时支持的平台），在 RK3588 / RK3588S 上测过；RK3576 在一块板子上用少量模型（ResNet-18、YOLOv8n、Silero VAD、Vocos）和 1080p 视频测过；RK356x 没有测过。换一种芯片，就要用为它编译的 `.rknn` 文件 |
| 系统 | Linux，aarch64，glibc ≥ 2.28。**我们没有在 Android 上测试过**：源码里有一些相关代码，但我们从未在上面编译或运行过 RCDL，也没有安装包 |
| 内核驱动 | 瑞芯微 BSP 内核的 RKNPU 0.9.x（有 `/dev/dri/renderD*` 节点；瑞芯微自己的构建或 RCDL 的 [rknpu-rcdl](NPU_DRIVER.zh.md)）、RGA（`/dev/rga`）、MPP（`/dev/mpp_service`） |
| NPU 运行时 | `.rnpu` 模型不需要（用 RCDL 自己的）；`.rknn` 模型需要 `librknnrt.so` ≥ 2.3.2，瑞芯微的镜像放在 `/usr/lib`（[见下](#librknnrt)） |
| dma-heap | 当前用户能读写 `/dev/dma_heap/` 下的每一个节点（[各由谁使用](#permissions)） |

验证过的组合：内核 6.1、RKNPU 驱动 0.9.8、librga 1.10.6、`rockchip-mpp` 1.1.0 第 2 次重编；
RK3588S 和 RK3576 上 librknnrt 2.3.2 与 2.5.0 都测过。整套测试约 2100 项，包括 NPU 编译器和运行时的测试。

`librga`、`librockchip_mpp` 和 OpenCV 随 conda 包一起装好。厂商镜像在 `/usr/lib` 里自带的也能用；
在 conda 环境里，优先用环境自己的那一份。`rockchip-mpp` 包带有视频解码的修复，镜像自带的 MPP 没有，
所以处理视频时建议用包里的（修了什么见 [CHANGELOG](../CHANGELOG.md)）。

<a id="librknnrt"></a>
### librknnrt

从 0.2.1 起，conda 包不再附带瑞芯微的 NPU 运行时 `librknnrt`：它从 2.5.0 起使用的许可证没有明确允许转发这个库。
瑞芯微的板子镜像里自带。看看你的板子上是哪个版本：

```bash
strings /usr/lib/librknnrt.so | grep -m1 "librknnrt version"
```

RCDL 在第一次打开 `.rknn` 模型时才加载 `librknnrt`，加载 RCDL 本身时不需要它：没有它，RCDL 照样能导入，
自研 NPU 后端照样运行 `.rnpu` 模型（见 [OPEN_NPU.zh.md](OPEN_NPU.zh.md)）；这时打开 `.rknn` 模型会报错，并说明要装什么。
库不在加载器的搜索路径里时，用 `RCDL_RKNNRT=/path/to/librknnrt.so` 指定。

没有这个库，或者版本低于 2.3.2，就从瑞芯微的仓库下载。请先在那里阅读许可证；从 2.5.0 起，下载就表示接受：

```bash
curl -LO https://github.com/airockchip/rknn-toolkit2/raw/v2.5.0/rknpu2/runtime/Linux/librknn_api/aarch64/librknnrt.so
sudo install -m 644 librknnrt.so /usr/lib/ && sudo ldconfig     # 装给整块板子，或者：
install -m 644 librknnrt.so "$CONDA_PREFIX/lib/"                # 只装进一个环境，它会先被找到
```

用 rknn-toolkit2 X.Y 转换的模型，需要 X.Y 或更新的 `librknnrt`。我们发布的模型是用 2.3.2 转换的。

自己用 2.5.0 转换模型时要注意：带 YOLO 注意力模块的网络（YOLO26、YOLOE）会在它的融合规则（`..._to_sdpa`）里停下，
报 `IndexError: list index out of range`。给 `rknn.config` 传入
`disable_rules=["fuse_exmatmul_add_mul_exsoftmax13_exmatmul_to_sdpa"]` 就能跳过这条规则。

<a id="permissions"></a>
### 权限

这些设备节点通常属于 `video` 组，NPU 的 render 节点属于 `render` 组：

```bash
sudo usermod -aG video,render $USER      # 然后退出登录，再重新登录
ls -l /dev/dma_heap/ /dev/rga /dev/mpp_service /dev/dri/renderD*
```

如果镜像把 `/dev/dma_heap/*` 建成 `root:root`，就加一条 udev 规则：

```bash
echo 'SUBSYSTEM=="dma_heap", GROUP="video", MODE="0660"' | sudo tee /etc/udev/rules.d/99-dma-heap.rules
sudo udevadm control --reload && sudo udevadm trigger
```

这条规则管所有的 dma-heap。请全部开放，不要只开放 `system`：

| `/dev/dma_heap/` 下的节点 | 谁使用 | 没有它时 |
|---|---|---|
| `system` | RCDL：解码出的帧、`Image`、`DmaBuf`、RGA 用的缓冲 | `open dma-heap failed` |
| `system-uncached` | 编解码库（MPP），用于它自己的缓冲，例如编码器的输出 | MPP 改用带缓存的 `system`，而且不作提示；这条路径测得较少，不要依赖它 |
| `system-dma32` | RCDL，只在你指定时使用（`VideoDecoder(pool_heap="system-dma32")`、`DmaBuf`），用来在内存超过 4 GB 的 RK3588 上让 RGA2 够得着 | 解码器改用 `system`，只有 RGA2 能做的操作改由 CPU 做或被拒绝；`DmaBuf.alloc()` 失败 |

不是每个内核都有这些节点。

<a id="in-a-docker-container"></a>
### 在 Docker 容器里

模型和 RGA 需要这些设备节点和两个组，组要用板子上的编号。请传入整个 `/dev/dma_heap` 目录，不要只传 `system`：

```bash
docker run --rm --user 1000:1000 \
  --group-add $(getent group video | cut -d: -f3) --group-add $(getent group render | cut -d: -f3) \
  --device /dev/dri --device /dev/rga --device /dev/dma_heap --device /dev/mpp_service IMAGE
```

视频和 JPEG 还需要更多。编解码库要从 `/proc/device-tree` 读芯片型号，而 Docker 隐藏了它，AppArmor 配置也禁止访问；
读不到时，`VideoDecoder`、`VideoEncoder` 和 JPEG 的类都会报 `mpp_init failed`。把设备树挂载进容器没有用。
请在 `IMAGE` 之前加上下面全部选项：

```bash
  --security-opt systempaths=unconfined --security-opt apparmor=unconfined \
  --cap-drop ALL --security-opt no-new-privileges
```

前两个选项也会放开 `/proc` 和 `/sys` 里 Docker 平时隐藏的其他部分，所以不用视频时不要加。
在 RK3576 上测过：Docker 29.10，容器里是 Ubuntu 24.04。

<a id="conda-recommended"></a>
## 用 conda 安装（推荐）

板子上还没有 conda，就先装一次 [Miniforge](https://github.com/conda-forge/miniforge)：

```bash
curl -LO https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash Miniforge3-Linux-aarch64.sh -b -p ~/miniforge3 && ~/miniforge3/bin/conda init && exec "$SHELL"
```

然后新建一个环境（也可以用同样的源，`conda install` 到已有的环境里）：

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge rcdl
conda activate rcdl
python -c "import rcdl; print(rcdl.__version__); print(rcdl.rga_version())"
```

| 包 | 内容 |
|---|---|
| `rcdl` | Python 绑定（3.10–3.14），依赖 `librcdl` |
| `librcdl` | `librcdl.so`、头文件、`find_package(rcdl)` 用的 CMake 配置，以及不用 Python 就能和语言模型对话的 [`rcdl-cli`](LLM.zh.md#rcdl-cli不用-python) |
| `librga` · `rockchip-mpp` | 瑞芯微的 2D 加速库和编解码库及头文件，自动装上 |
| `ffmpeg-rcdl` | 可选：`ffmpeg-rcdl` / `ffprobe-rcdl` 两个程序，即带板上编解码、RGA 和 NPU 检测的 FFmpeg（[说明](../ffmpeg/README.md)） |

接着下载一个模型。编译好的模型在 Hugging Face 上（见 [`model_zoo/README.md`](../model_zoo/README.md)）：

```bash
curl -LO https://huggingface.co/ruisv/rcdl-yolo/resolve/main/yolov8n_rk3588.rknn
```

连不上 huggingface.co 时，可以把网址里的主机名换成 `hf-mirror.com`（第三方镜像，`-L` 不能省）。

想让某个环境一直使用这个源：

```bash
conda config --env --add channels conda-forge
conda config --env --add channels https://mirrors.ruis.ai/conda
```

<a id="updating"></a>
### 升级

请写明想要的版本：

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge "rcdl>=0.13.1"     # 只用 C++：librcdl>=0.13.1
python -c "import rcdl; print(rcdl.__version__)"
```

装了 `ffmpeg-rcdl` 时，`conda update rcdl` 可能不报错，却停在旧版本：`ffmpeg-rcdl` 要求同一版本的 `librcdl`。
上面的命令会把它们一起升级。
如果当初安装时写了确切的版本（例如 `ffmpeg-rcdl=0.12.1`），conda 会报
`package ffmpeg-rcdl-0.12.1-... requires librcdl ...`，什么也不改。这时把两个包都写上：

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge "rcdl>=0.13.1" "ffmpeg-rcdl>=0.13.1"
```

C++ 程序在升级后要不要重新编译，看 [CHANGELOG](../CHANGELOG.md)。

<a id="using-the-c-library"></a>
### 使用 C++ 库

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

RCDL 的头文件都是自己的（无论用哪个运行时，模型的张量都用 `rcdl::TensorInfo` 描述），
所以编译应用程序不需要瑞芯微的任何头文件。

<a id="building-from-source"></a>
## 从源码编译

在板子上：

```bash
git clone https://github.com/ruisv/rcdl.git && cd rcdl
conda env create -f env/environment.yml && conda activate rcdl   # cmake、ninja、nanobind、numpy、OpenCV
scripts/fetch_sdk.sh      # 可选：rknn_api.h，用于 .rknn 模型（多数板子镜像只有 librknnrt.so，没有这个头文件）
scripts/build.sh          # --no-python、--no-examples、--install PREFIX、--pip
```

瑞芯微的 `rknn_api.h` 只有 `.rknn` 这条路需要（用 rknn-toolkit2 转换的模型，由 `librknnrt` 运行，RCDL 在第一次打开时加载它）。
没有它时，配置日志里会显示 `RCDL_WITH_RKNN: OFF`，RCDL 照样能完整编译，能运行 `.rnpu` 模型（由自带的编译器 `scripts/rnpu` 生成），
但会拒绝 `.rknn` 模型。编译时，`librga` / `librockchip_mpp` 优先用 conda 环境里的，没有就用板子镜像里的
（`/usr/lib`、`/usr/include/rga`、`/usr/include/rockchip`）。RGA 和 MPP 在配置时都是可选的：请在配置日志里确认有
`RGA hardware preproc: enabled` 和 `MPP video/JPEG codecs: enabled`。缺了它们 RCDL 也能编译，
但没有 RGA 时，图像处理会不作提示地改由 CPU 做；没有 MPP 时，不能编解码视频和 JPEG。

读容器文件和网络流（`MediaReader`、`MediaWriter`），以及用 CPU 解码 VPU 解不了的码流，都需要 FFmpeg 的库。
配置日志里显示 `FFmpeg containers / network streams: disabled` 时，在环境里装上 `ffmpeg` 和 `pkg-config`，再重新配置。

然后：

```bash
./build/model_info  model.rknn            # 输入输出、运行时和驱动版本、延迟
./build/npu_bench   model.rknn 5 0,1,2    # 三个 NPU 核上的吞吐量（RK3576 有两个核：0,1）
./build/dma_buf_probe                     # 当前用户能不能从每个 dma-heap 分配？
./build/rga_probe                         # 在这块板子和内核上，每个 RGA 核能访问什么
PYTHONPATH=build:python python -m pytest tests/ --model model.rknn
```

`scripts/fetch_models.sh` 把发布的所有模型下载到 `models/`，测试、示例和基准测试都先在那里找。
需要模型或视频码流的测试，在缺少文件时会跳过。

<a id="troubleshooting"></a>
## 常见问题

**`open dma-heap failed: Permission denied`**：当前用户打不开报错里写的那个 heap。请开放 `/dev/dma_heap/` 下的所有节点，
不要只开放这一个，因为编解码库打不开某个节点时不会报告。见[权限](#permissions)。

**`dmesg` 里有 `RGA_MMU unsupported memory larger than 4G`**：有程序让 RGA2 核访问 4 GB 以上的内存，而它的 32 位 MMU 做不到。
RCDL 自己的路径会避开（每个操作都指定给够得着缓冲的核）。在 RK3588 上，如果你对自己的缓冲使用 RGA 填色或 GRAY8 输出，
请从 `system-dma32` heap 分配（`DmaBuf::Heap::SystemDma32`）。细节和实测数据见 [`RGA.md`](RGA.md) 第 3 节。

**模型能加载，但结果有点偏**：`.rknn` 文件里没有记录两件事，一是输入通道的顺序（`rgb` / `bgr`），
二是 sigmoid / softmax 在不在图里。[`MODELS.md`](MODELS.md) 写明了每个验证过的模型的这两项。

**`rknn_init` 失败，或者模型被拒绝**：一个 `.rknn` 只为一种芯片编译，而且转换它的 rknn-toolkit2 不能比板子上的运行时新。
`model_info` 会显示运行时和驱动的版本。

**CPU 上的步骤比基准测试表慢几倍**：在 `schedutil` 调速器下，流水线等 NPU 时 CPU 会降频，后处理就从低频率开始。
要公平地测速：

```bash
for p in /sys/devices/system/cpu/cpufreq/policy*; do echo performance | sudo tee $p/scaling_governor; done
```

**某一帧意外地慢**：看预处理实际用了哪个后端：Python 里是 `det.backend`，C++ 里是 `DetectionPipeline::lastBackend()`。
`"cpu"` 表示 RGA 做不了这个请求，`rcdl::rgaCanHandle(dst, src, &why)` 会说明原因。

**解码出的画面是斜的，或者有条纹**：VPU 会在每一行末尾补齐。读取时请按 `width_stride`，不要按 `width`；
或者用 `frame.to_numpy()`，它会去掉补齐的部分。
