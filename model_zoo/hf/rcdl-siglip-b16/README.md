---
license: apache-2.0
library_name: rcdl
base_model:
- google/siglip-base-patch16-224
pipeline_tag: zero-shot-image-classification
tags:
- rknn
- rnpu
- rockchip
- rk3588
- npu
- edge
- siglip
- image-embedding
---

# SigLIP base/16 for RK3588: image embeddings and zero-shot classification

A compiled model for the **Rockchip RK3588 / RK3588S** NPU, ready to load: no
ONNX export, no rknn-toolkit2. It is the **image** tower of SigLIP, fp16, in two
builds: an `.rknn` built with rknn-toolkit2 2.3.2 for Rockchip's runtime,
librknnrt, and an `.rnpu` of the same model compiled by RCDL's own compiler for
[RCDL's own NPU runtime](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.md),
which needs no librknnrt, only the board image's rknpu kernel driver. It comes
with a text-embedding table for the 80 COCO labels, so zero-shot classification
works out of the box. Decoded and measured with
[**RCDL**](https://github.com/ruisv/rcdl). RCDL is a C++17 / Python library that
drives the NPU, RGA and VPU on these boards as one zero-copy pipeline.

Upstream: [google/siglip-base-patch16-224](https://huggingface.co/google/siglip-base-patch16-224).

> [!TIP]
> **Redistributable, including commercially.** Google releases SigLIP under
> Apache-2.0, and the text table is that same model's output. See
> [Licence](#licence).

## Files

| file | what it is | size |
|---|---|---|
| `siglip_b16_224_fp16_rk3588.rknn` | image encoder: 224×224 RGB → 768-d unit vector | 182.9 MB |
| `siglip_b16_224_fp16_rk3588.rnpu` | the same encoder, fp16, for RCDL's own runtime | 198.4 MB |
| `siglip_b16_224_text_coco80.npy` | text embeddings of the 80 COCO labels, `[80, 768]` | 240 KB |
| `siglip_b16_224_labels.txt` | the 80 labels, one per line, in the table's row order | 1 KB |

Only the image tower runs on the board. Once a label set is chosen, the text side
is a fixed table: it was computed on the conversion host with SigLIP's own prompt
form, `a photo of a {label}.`, which scores measurably better than a bare noun.
Zero-shot classification is then one dot product per label.

## Measured on RK3588S

| frame | top three labels (cosine) |
|---|---|
| `bus.jpg` | **bus +0.092**, car +0.040, train +0.031 |
| `bird.jpg` | **bird +0.080**, kite +0.016, elephant +0.010 |
| `space_shuttle_224.jpg` | **airplane +0.055**, boat +0.034, car +0.021 |

One frame to one embedding takes 96 ms (librknnrt 2.3.2, NPU driver 0.9.8, one
NPU core). The raw cosines are small for this model family. What matters is
the margin over the runner-up.

## On RCDL's own NPU runtime

The `.rnpu` loads like the `.rknn` and gives the same task API, and the same
text table and labels go with it. It needs RCDL 0.3.0 or newer and no
librknnrt:

```bash
curl -LO https://huggingface.co/ruisv/rcdl-siglip-b16/resolve/main/siglip_b16_224_fp16_rk3588.rnpu
```

In the code below, open `siglip_b16_224_fp16_rk3588.rnpu` where it opens the
`.rknn` (the `hf download` line fetches both). A program written for the `.rknn`
can also switch without a change: keep both builds side by side and set
`RCDL_OPEN_NPU=1`. Every `.rknn` path given to `Engine` then loads the `.rnpu`
beside it (the same name, extension changed), when there is one. `Engine.path`
says which file was loaded.

The encoder has no row in RCDL's benchmark table. On RCDL's runtime its
LayerNorms, GELUs and attention run on the NPU. RCDL's changelog records one
image in 90.9 ms on one NPU core of an RK3588S at fixed clocks, with the
embedding at cosine 0.999951 against the float model.

## Use it

On the board (linux-aarch64):

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge rcdl
conda activate rcdl
pip install -U huggingface_hub   # provides the hf command
hf download ruisv/rcdl-siglip-b16 --local-dir siglip    # or curl each file from resolve/main/
```

```python
import cv2, numpy as np, rcdl

emb = rcdl.Engine("siglip/siglip_b16_224_fp16_rk3588.rknn").embedder()
table = np.load("siglip/siglip_b16_224_text_coco80.npy")                  # [80, 768]
labels = [l.strip() for l in open("siglip/siglip_b16_224_labels.txt") if l.strip()]

v = np.asarray(rcdl.embed(emb, cv2.imread("bus.jpg")), np.float32).reshape(-1)
v /= np.linalg.norm(v)
sims = table @ v
for i in np.argsort(-sims)[:3]:
    print(labels[i], f"{sims[i]:+.3f}")
```

`rcdl.embed(emb, img, box=...)` embeds a crop instead of the whole frame.

## What to know before deploying

**Both builds are fp16 because int8 destroys this model.** An int8 `.rknn`
build compiles, runs and returns well-formed unit vectors. Every label then lands within noise
of every other: `bus.jpg` comes back as `skateboard +0.005`, with `suitcase` and
`handbag` a thousandth behind. Nothing errors, and the embedding space has
collapsed. This is how a ViT typically behaves under post-training quantization.

**Another vocabulary needs no reconversion.** Swap the table, not the model:
run the text tower of the same checkpoint on any machine over your labels, with
the same prompt form, and save the embeddings in your label file's row order.

## Licence

Apache-2.0, as Google releases SigLIP. The text table and labels are derived
from that same model and carry the same terms.

**RCDL itself is Apache-2.0 and is unrelated to these terms.** It is a
general-purpose runtime that loads any `.rknn`, and any `.rnpu` its own compiler
makes. The licence above applies to *these weights and these compiled files*
only.

How the `.rknn` build was made, and the input contract for every model, are
documented in RCDL's
[`docs/MODELS.md`](https://github.com/ruisv/rcdl/blob/main/docs/MODELS.md); the
compiler that makes the `.rnpu` build, in
[`docs/NPU_COMPILER.md`](https://github.com/ruisv/rcdl/blob/main/docs/NPU_COMPILER.md).
The licence status of every model RCDL has verified is in
[`model_zoo/`](https://github.com/ruisv/rcdl/tree/main/model_zoo).

## 中文说明

**SigLIP base/16（RK3588）：图像嵌入与零样本分类**

这是为 **Rockchip RK3588 / RK3588S** NPU 编译好的模型，下载即可加载，不需要导出 ONNX，
也不需要 rknn-toolkit2。它是 SigLIP 的**图像**塔，fp16，有两种构建：

- `.rknn`：rknn-toolkit2 2.3.2 编译，跑在瑞芯微官方运行时 librknnrt 上；
- `.rnpu`：同一个模型由 RCDL 自研编译器编译，跑在
  [RCDL 自研 NPU 运行时](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.zh.md)上，
  不需要 librknnrt，只需要板子镜像自带的 rknpu 内核驱动。

仓库里还附带 COCO 80 个标签的文本嵌入表，零样本分类开箱即用。两种构建都用
[RCDL](https://github.com/ruisv/rcdl) 解码和实测。RCDL 是一个 C++17 / Python 库，把这类
板子上的 NPU、RGA 和 VPU 串成一条零拷贝流水线。上游是
[google/siglip-base-patch16-224](https://huggingface.co/google/siglip-base-patch16-224)。
**可以再分发，包括商用**：Google 以 Apache-2.0 发布 SigLIP，文本表也是同一模型的输出。

### 文件

| 文件 | 内容 | 大小 |
|---|---|---|
| `siglip_b16_224_fp16_rk3588.rknn` | 图像编码器：224×224 RGB → 768 维单位向量 | 182.9 MB |
| `siglip_b16_224_fp16_rk3588.rnpu` | 同一个编码器，fp16，给自研运行时用 | 198.4 MB |
| `siglip_b16_224_text_coco80.npy` | COCO 80 个标签的文本嵌入，`[80, 768]` | 240 KB |
| `siglip_b16_224_labels.txt` | 这 80 个标签，每行一个，顺序与表的行一致 | 1 KB |

板上只跑图像塔。标签集一旦选定，文本侧就是一张固定的表：它是在转换主机上用 SigLIP 自己的
提示句式 `a photo of a {label}.` 算出来的，实测比单个名词效果好。零样本分类于是只是每个标签
一次点积。

### 实测

**`.rknn`，官方运行时**（RK3588S，librknnrt 2.3.2，NPU 驱动 0.9.8，单个 NPU 核），每张图
得分最高的三个标签（余弦）：`bus.jpg` 为 **bus +0.092**、car +0.040、train +0.031；
`bird.jpg` 为 **bird +0.080**、kite +0.016、elephant +0.010；`space_shuttle_224.jpg` 为
**airplane +0.055**、boat +0.034、car +0.021。一帧得到一个嵌入用时 96 ms。这类模型的原始
余弦本来就小，要看的是领先第二名的差距。

**`.rnpu`，自研运行时：** 这个编码器不在 RCDL 的基准测试表里。在自研运行时上，它的
LayerNorm、GELU 和注意力都在 NPU 上运行。据 RCDL 的变更日志，在 RK3588S 的单个 NPU 核上、
固定频率下，一张图 90.9 ms，嵌入与浮点模型的余弦为 0.999951。

### 用法

用法见上面的代码，把其中的 `.rknn` 路径换成 `siglip_b16_224_fp16_rk3588.rnpu` 即可
（`hf download` 会把两种构建都下载下来），文本表和标签文件照用。需要 RCDL 0.3.0 或更新版本。已经
按 `.rknn` 写好的程序也可以不改：把两种构建放在同一目录，设置 `RCDL_OPEN_NPU=1`，传给
`Engine` 的 `.rknn` 路径就会改为加载旁边同名的 `.rnpu`；`Engine.path` 会告诉你实际加载的是
哪个文件。

### 部署前要知道的

- **两种构建都是 fp16，因为 int8 会毁掉这个模型。** int8 的 `.rknn` 构建能编译、能运行，
  也返回格式正确的单位向量，但所有标签的得分都挤在噪声范围内：`bus.jpg` 返回
  `skateboard +0.005`，`suitcase` 和 `handbag` 只差千分之一。不报任何错，嵌入空间却已经
  塌缩了。ViT 做训练后量化时通常就是这样。
- **换词表不用重新转换模型。** 换表，不换模型：在任意机器上用同一个检查点的文本塔、同样的
  提示句式算出你的标签的嵌入，按标签文件的行序保存即可。

### 许可证

Apache-2.0，与 Google 发布 SigLIP 的许可相同；文本表和标签来自同一模型，条款相同。
**RCDL 本身是 Apache-2.0，与这些条款无关**：它是通用运行时，能加载任何 `.rknn`，以及它自己的
编译器生成的任何 `.rnpu`。上面的许可证只适用于这些权重和这些编译好的文件。`.rknn` 构建的
制作方式和输入约定见 [`docs/MODELS.md`](https://github.com/ruisv/rcdl/blob/main/docs/MODELS.md)，
生成 `.rnpu` 的编译器见 [`docs/NPU_COMPILER.zh.md`](https://github.com/ruisv/rcdl/blob/main/docs/NPU_COMPILER.zh.md)。
