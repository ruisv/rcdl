---
license: apache-2.0
library_name: rcdl
base_model:
- PaddlePaddle/PaddleOCR-VL-1.8
pipeline_tag: image-text-to-text
language:
- zh
- en
tags:
- rnpu
- rockchip
- rk3588
- npu
- edge
- ocr
- document-parsing
- table-recognition
- formula-recognition
- paddleocr-vl
---

# PaddleOCR-VL-1.8 for RK3588: document recognition on the NPU

The 0.9B recognizer of **PaddleOCR-VL-1.8**, converted for the **Rockchip RK3588 / RK3588S** NPU
and ready to load: no PaddlePaddle, no transformers, no conversion, no compiler run on your side.
It runs on the own NPU stack of [**RCDL**](https://github.com/ruisv/rcdl), a C++17 / Python
library for vision, speech and language models on these boards. RCDL's engine drives the board's
rknpu kernel driver directly, so librknnrt, rkllm and rknn-toolkit2 are not needed
([how the stack works](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.md),
[the guide](https://github.com/ruisv/rcdl/blob/main/docs/LLM.md#document-recognition-paddleocr-vl)).
It needs RCDL 0.11.0 or newer, on an RK3576 0.12.0.

The model reads one element of a page at a time, given as an image crop: a block of text, a
table, a formula, a chart or a seal, with the task as the prompt. Tables come back in OTSL, a tag
per cell, which RCDL turns into HTML; formulas come back in LaTeX. RCDL also reads whole pages:
it finds their elements with a layout model, reads them in reading order and joins them as
Markdown. Both halves of the model run on the NPU:

- **The vision encoder** (a SigLIP-400M tower and its projector) runs in float16.
- **The ERNIE-4.5-0.3B decoder** runs its linear layers in int8: weights per output channel, and
  activations quantized per token as they come, after a Hadamard rotation. Its attention and norms
  run on the CPU in float32.

Images keep their aspect ratio. They are resized the way the model's own image processor resizes
them, to at most 200,704 pixels.

Upstream: [PaddlePaddle/PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8)
(revision `7ce6ff8e`), Apache-2.0 as its model card states.

## Files

Everything is in `paddleocr-vl-1.8-w8/` (1.40 GB), which loads on its own.

| file | what it is | size |
|---|---|---:|
| `model.json` | the architecture, sizes, quantization, chat dialect, the vision encoder's settings and every file's SHA-256 | < 0.1 MB |
| `weights.safetensors` | the decoder's weights in the engine's layout: int8 with a scale per output channel (the embedding and the output head too); norms and the rotation's signs in float32 | 468.4 MB |
| `tokenizer.json`, `tokenizer_config.json` | the checkpoint's tokenizer, unchanged | 11.4 MB |
| `pocr_vision_1024.rnpu` | the vision encoder: its 27 layers and the projector, float16, for up to 1,024 patches of 14 × 14 pixels | 920.9 MB |
| `pocr_vision_tables.npz` | its learned position table and rotary frequencies, resampled for each image size on the CPU | 3.4 MB |

The files are made from the checkpoint by `python -m rcdl.llm.convert ... --precision w8` and
`python -m rcdl.llm.vision` (export-pocr, then compile with `--ksplit-linear 2048` and attach).
Every machine makes the same files.

## Measured on RK3588S and RK3588

**Accuracy.** The test set is 145 layout elements cut from OmniDocBench pages (80 text blocks, 40
formulas and 25 tables) and 76 more tables. Replies are greedy. The reference is Hugging Face
transformers' model in float32, at the same 200,704-pixel budget.

| | this build (`w8`) | float32 |
|---|---:|---:|
| text: NED against the ground truth (lower is better) | 0.0524 | 0.0536 |
| formulas: NED against the ground truth | 0.1758 | 0.1784 |
| tables (101): TEDS against the ground truth (1 is a perfect table) | 0.9750 | 0.9769 |
| replies identical to float32's | 96.3% of the text, 95.0% of the formulas, 86.1% of the tables | |

- **NED** is the edit distance divided by the longer text's length. The whitespace is normalised
  first, and a formula's `$` or `\[ \]` wrapper is removed.
- **TEDS** compares the two tables' HTML as trees: their cells and the cells' text.
- **The budget:** float32 at the processor's own 1,003,520 pixels scores 0.0537, 0.1813 and 0.9754.
  The smaller budget loses nothing measurable.
- **The vision encoder:** its rows have a mean cosine of 0.9998 with float32's over the 145 crops.
  Its widest layers run in slices whose partial sums are rounded to float16, which makes it 1.6
  times as fast. The replies are as accurate as without (0.0537, 0.1785 and 0.9758), and a few
  more differ from float32's.

**Whole pages.** On 50 pages of OmniDocBench v1.6, five from each of its ten sources, scored with
OmniDocBench's own end-to-end evaluation: text edit distance 0.071, formulas 0.053, tables TEDS
0.864, reading order 0.191 (lower is better except for TEDS). The layout model and the reading
order are RCDL's (PP-DocLayout_plus-L and an XY cut), not PaddleOCR-VL-1.8's own pipeline's.

**Speed.** RCDL against llama.cpp on the same board's CPU (4 big cores):

| | RCDL, this build | llama.cpp |
|---|---:|---:|
| encoding an image | 2.0 s | 23 to 44 s (at the crop's own size) |
| first token of a reply | 2.2 to 2.3 s | about 24 to 45 s |
| generating | 49 to 54 tokens/s | 60 tokens/s (Q8_0) |
| a whole page (OmniDocBench, 16 elements on average) | 60 s | |

- **The encoder takes the same time for every image:** it always runs at its 1,024 patches,
  padding included. A line of text takes about 2.4 s from the image to the end of the reply, and a
  1,000-token table about 21 s.
- **llama.cpp generates a little faster** on this small decoder, with four CPU cores busy. RCDL
  leaves the CPU nearly idle and encodes the image 11 to 22 times as fast.

**Conditions.** The speeds were measured on an RK3588S (BSP kernel 6.1.118, NPU driver 0.9.8) with
the NPU at 1 GHz, the memory at its top clock and the CPU governor `performance`. The default
governors give the same speeds: the NPU sets the pace. An RK3588 board (kernel 6.1.141) gives the
same 221 replies, byte for byte.

## Use it

You need:

- an RK3588 or RK3588S board with a Rockchip BSP kernel's NPU driver (RKNPU 0.9.x);
- your user in the `video` and `render` groups;
- about 2.5 GB of free memory.

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge "rcdl>=0.11" tokenizers huggingface_hub pillow
conda activate rcdl
hf download ruisv/rcdl-paddleocr-vl --include "paddleocr-vl-1.8-w8/*" --local-dir .
```

One element per call, the task as the prompt:

```python
import rcdl.llm
from rcdl.llm import ocr

m = rcdl.llm.load("paddleocr-vl-1.8-w8")   # about 1 s once cached (rcdl 0.12); the first image also loads the encoder (about 6 s)

def read(image, task):
    return m.chat([{"role": "user", "content": [{"type": "image", "image": image},
                                                {"type": "text", "text": ocr.PROMPTS[task]}]}],
                  max_new_tokens=ocr.MAX_NEW_TOKENS[task])

print(read("paragraph.png", "ocr"))                    # the text
print(ocr.otsl_to_html(read("table.png", "table")))    # the table, as HTML
print(read("formula.png", "formula"))                  # LaTeX
```

- **The tasks** (`ocr.PROMPTS`): `ocr` (`OCR:`), `table`, `formula`, `chart`, `seal`, and
  `spotting` (text with its position on the image).
- **An image** can be a path, a PIL image or an RGB array.
- **Tables** come back in OTSL. `<fcel>` opens a cell with text and `<ecel>` an empty one.
  `<lcel>`, `<ucel>` and `<xcel>` continue the cell to the left, above, or both. `<nl>` ends a
  row. `ocr.otsl_to_html` turns that into an HTML table with `colspan` and `rowspan`.

**Whole pages**, with the layout model from
[`ruisv/rcdl-pp-doc`](https://huggingface.co/ruisv/rcdl-pp-doc):

```bash
hf download ruisv/rcdl-pp-doc pp_doclayout_plus_l_800_fp16.rnpu --local-dir .
```

```python
parser = ocr.DocParser(m, "pp_doclayout_plus_l_800_fp16.rnpu")
page = parser.parse("page.png")
print(page.markdown)       # titles, paragraphs, formulas between $$, tables as HTML
for b in page.blocks:      # every element in reading order: class, score, box, text
    print(b.label, b.box, b.text[:40])
```

**An OpenAI-compatible server.** It takes images as data: URLs:

```bash
python -m rcdl.llm.serve paddleocr-vl-1.8-w8 --host 0.0.0.0 --port 8000 --api-key change-me
```

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://BOARD_IP:8000/v1", api_key="change-me")
url = "data:image/png;base64," + base64.b64encode(open("table.png", "rb").read()).decode()
r = client.chat.completions.create(model="paddleocr-vl-1.8-w8", max_tokens=2048, messages=[
    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                 {"type": "text", "text": "Table Recognition:"}]}])
print(r.choices[0].message.content)
```

Everything else is in
[the guide](https://github.com/ruisv/rcdl/blob/main/docs/LLM.md#document-recognition-paddleocr-vl):
how the model is made, a larger pixel budget, and the measurements in full.

## What to know before deploying

**Whole pages.** `ocr.DocParser` finds the elements with PP-DocLayout_plus-L and orders them with
an XY cut: columns of text left to right, then bands top to bottom, vertical writing right to left.
PaddleOCR-VL-1.8's own pipeline has a layout model of its own (PP-DocLayoutV4) that learns the
reading order and straightens photographed pages; RCDL does not run it, and its reading order is
better on complex layouts such as magazines. Charts and seals are kept as boxes and not read unless
you ask (`parse(page, unread=())`), as in that pipeline.

**The pixel budget.** It is 200,704 pixels: 1,024 patches, which come to 144 to 256 tokens of the
context. A larger crop is scaled down. On the evaluation above, this budget costs nothing against
the ground truth. A larger budget takes an encoder of its own: 5.3 s an image at 2,048 patches.
The guide shows how to make one.

**Pillow.** The resize is the image processor's, so with the same Pillow version the pixels are the
processor's, bit for bit. Pillow 13 resizes a few crops slightly differently from Pillow 12.3: 31
of our 744 resizes differ, by up to 29 levels at a few pixels. The replies to our 145 elements are
the same with either version.

**Memory.** Loading takes about 0.6 GB. The vision encoder takes about 1.5 GB more when the first
image loads it.

## Licence

**Apache-2.0**, as PaddleOCR-VL-1.8's model card states. Its repository has no LICENSE file of its
own.

- These are its weights, converted by RCDL: int8, rearranged for the engine.
- The vision encoder is its vision tower and projector, compiled.
- The tokenizer files are the checkpoint's.

**RCDL itself is Apache-2.0** and loads any converted model. How these files were made is in its
[`docs/LLM.md`](https://github.com/ruisv/rcdl/blob/main/docs/LLM.md#document-recognition-paddleocr-vl).

## 中文说明

这是 **PaddleOCR-VL-1.8** 的 0.9B 识别模型，已为**瑞芯微 RK3588 / RK3588S** 的 NPU 转换好，下载即可加载：不需要
PaddlePaddle、transformers，不用自己转换，也不用跑编译器。它运行在 [RCDL](https://github.com/ruisv/rcdl)
的自研 NPU 栈上。RCDL 的引擎直接驱动板子上的 rknpu 内核驱动，所以不需要 librknnrt、rkllm，也不需要
rknn-toolkit2（[自研栈介绍](https://github.com/ruisv/rcdl/blob/main/docs/OPEN_NPU.zh.md)、
[说明文档](https://github.com/ruisv/rcdl/blob/main/docs/LLM.zh.md#文档识别paddleocr-vl)）。需要 RCDL 0.11.0 或更新版本，在 RK3576 上需要 0.12.0。

模型一次读页面上的一个元素，输入是这个元素的切图：一段文字、一张表、一个公式、一张图表或一个印章，任务就是 prompt。表格以 OTSL
（每个单元格一个标签）返回，RCDL 可以把它转成 HTML；公式以 LaTeX 返回。RCDL 也能读整页：用版面模型找出页面上的元素，按阅读
顺序逐个读，再拼成 Markdown。模型的两部分都在 NPU 上运行：

- **视觉编码器**（SigLIP-400M 视觉塔与投影层）以 float16 运行。
- **ERNIE-4.5-0.3B 解码器**的线性层以 int8 运行：权重按输出通道量化，激活经 Hadamard 旋转后按 token 动态量化。注意力和
  norm 在 CPU 上以 float32 运行。

图像保持宽高比，按模型自己的图像处理器的方式缩放，最多 200,704 像素。

上游是 [PaddlePaddle/PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8)（revision `7ce6ff8e`），
按其模型卡的声明为 Apache-2.0。

### 文件

所有文件都在 `paddleocr-vl-1.8-w8/`（1.40 GB），这个目录可以单独加载。

| 文件 | 内容 | 大小 |
|---|---|---:|
| `model.json` | 结构、尺寸、量化方式、对话格式、视觉编码器的设置，以及每个文件的 SHA-256 | < 0.1 MB |
| `weights.safetensors` | 引擎布局的解码器权重：int8，每个输出通道一个 scale（嵌入和输出头也是）；norm 和旋转的符号为 float32 | 468.4 MB |
| `tokenizer.json`、`tokenizer_config.json` | checkpoint 的分词器，未改动 | 11.4 MB |
| `pocr_vision_1024.rnpu` | 视觉编码器：27 层加投影层，float16，最多 1,024 个 14 × 14 像素的 patch | 920.9 MB |
| `pocr_vision_tables.npz` | 它的位置表与旋转频率，在 CPU 上按每张图的尺寸重采样 | 3.4 MB |

这些文件由 `python -m rcdl.llm.convert ... --precision w8` 和 `python -m rcdl.llm.vision`（export-pocr，再加
`--ksplit-linear 2048` 编译、attach）从 checkpoint 生成。在任何机器上生成的文件都相同。

### 实测

**精度**。测试集是从 OmniDocBench 页面切出的 145 个版面元素（80 段文字、40 个公式、25 张表），另加 76 张表。回复用 greedy。参照是
Hugging Face transformers 的 float32 模型，像素上限同为 200,704。

| | 本构建（`w8`） | float32 |
|---|---:|---:|
| 文字：对真值的 NED（越低越好） | 0.0524 | 0.0536 |
| 公式：对真值的 NED | 0.1758 | 0.1784 |
| 表格（101 张）：对真值的 TEDS（1 为全对） | 0.9750 | 0.9769 |
| 回复与 float32 完全相同 | 文字 96.3%、公式 95.0%、表格 86.1% | |

- **NED** 是编辑距离除以较长文本的长度。先规整空白，公式还去掉 `$` 或 `\[ \]` 外壳。
- **TEDS** 把两张表的 HTML 当作树来比较：比单元格，也比单元格里的文字。
- **像素上限**：float32 在处理器自己的 1,003,520 像素上限下为 0.0537、0.1813、0.9754。较小的上限没有可测的损失。
- **视觉编码器**：在这 145 张切图上，它的输出行与 float32 的平均余弦相似度为 0.9998。它最宽的几层分段计算、部分和舍入到
  float16，因此快了 1.6 倍。回复的精度与不分段时一样（0.0537、0.1785、0.9758），只是与 float32 完全相同的回复少了几个。

**整页**。OmniDocBench v1.6 十种来源各 5 页、共 50 页，用 OmniDocBench 自己的端到端评测：文字编辑距离 0.071、公式 0.053、
表格 TEDS 0.864、阅读顺序 0.191（除 TEDS 外越低越好）。版面模型与阅读顺序是 RCDL 的（PP-DocLayout_plus-L 和 XY cut），不是
PaddleOCR-VL-1.8 自己流水线里的。

**速度**。与同板 CPU 上的 llama.cpp（4 个大核）对比：

| | RCDL，本构建 | llama.cpp |
|---|---:|---:|
| 编码一张图 | 2.0 s | 23–44 s（按切图本身的尺寸） |
| 回复的第一个 token | 2.2–2.3 s | 约 24–45 s |
| 生成 | 每秒 49–54 个 token | 每秒 60 个 token（Q8_0） |
| 一整页（OmniDocBench，平均 16 个元素） | 60 s | |

- **编码器每张图用时都一样**：它总是按 1,024 个 patch 运行，补齐的部分也要算。一行文字从输入图像到回复结束约 2.4 s，一千个
  token 的表约 21 s。
- **llama.cpp 在这个小解码器上生成得略快**，但要占满四个 CPU 核。RCDL 几乎不占 CPU，编码图像快 11–22 倍。

**测量条件**。速度在 RK3588S（BSP 内核 6.1.118，NPU 驱动 0.9.8）上测得：NPU 固定 1 GHz，内存最高频率，CPU 调频
`performance`。默认调频下速度相同，因为节奏由 NPU 决定。RK3588 板（内核 6.1.141）给出的 221 个回复逐字节相同。

### 用法

你需要：

- 一块 RK3588 或 RK3588S 板子，带瑞芯微 BSP 内核的 NPU 驱动（RKNPU 0.9.x）；
- 当前用户在 `video` 和 `render` 组里；
- 约 2.5 GB 空闲内存。

```bash
conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge "rcdl>=0.11" tokenizers huggingface_hub pillow
conda activate rcdl
export HF_ENDPOINT=https://hf-mirror.com      # 国内网络
hf download ruisv/rcdl-paddleocr-vl --include "paddleocr-vl-1.8-w8/*" --local-dir .
```

每次调用读一个元素，任务就是 prompt：

```python
import rcdl.llm
from rcdl.llm import ocr

m = rcdl.llm.load("paddleocr-vl-1.8-w8")   # 文件已缓存时约 1 秒（rcdl 0.12）；第一张图还要加载编码器（约 6 秒）

def read(image, task):
    return m.chat([{"role": "user", "content": [{"type": "image", "image": image},
                                                {"type": "text", "text": ocr.PROMPTS[task]}]}],
                  max_new_tokens=ocr.MAX_NEW_TOKENS[task])

print(read("paragraph.png", "ocr"))                    # 文字
print(ocr.otsl_to_html(read("table.png", "table")))    # 表格，转成 HTML
print(read("formula.png", "formula"))                  # LaTeX
```

- **任务**（`ocr.PROMPTS`）：`ocr`（`OCR:`）、`table`、`formula`、`chart`、`seal`，以及 `spotting`（文字及其在图上的位置）。
- **图像**可以是路径、PIL 图像或 RGB 数组。
- **表格**以 OTSL 返回。`<fcel>` 开始一个有文字的单元格，`<ecel>` 是空单元格；`<lcel>`、`<ucel>`、`<xcel>` 表示延续左边、上面
  或左上的单元格；`<nl>` 结束一行。`ocr.otsl_to_html` 把它转成带 `colspan` / `rowspan` 的 HTML 表格。

**整页**，版面模型来自 [`ruisv/rcdl-pp-doc`](https://huggingface.co/ruisv/rcdl-pp-doc)：

```bash
hf download ruisv/rcdl-pp-doc pp_doclayout_plus_l_800_fp16.rnpu --local-dir .
```

```python
parser = ocr.DocParser(m, "pp_doclayout_plus_l_800_fp16.rnpu")
page = parser.parse("page.png")
print(page.markdown)       # 标题、段落、$$ 之间的公式、HTML 表格
for b in page.blocks:      # 每个元素，按阅读顺序：类别、分数、框、文字
    print(b.label, b.box, b.text[:40])
```

**OpenAI 兼容服务**。图像以 data: URL 传入：

```bash
python -m rcdl.llm.serve paddleocr-vl-1.8-w8 --host 0.0.0.0 --port 8000 --api-key change-me
```

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://板子的IP:8000/v1", api_key="change-me")
url = "data:image/png;base64," + base64.b64encode(open("table.png", "rb").read()).decode()
r = client.chat.completions.create(model="paddleocr-vl-1.8-w8", max_tokens=2048, messages=[
    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                 {"type": "text", "text": "Table Recognition:"}]}])
print(r.choices[0].message.content)
```

完整内容见[说明文档](https://github.com/ruisv/rcdl/blob/main/docs/LLM.zh.md#文档识别paddleocr-vl)：模型怎么做出来、更大的像素上限、完整的测量结果。

### 部署前须知

- **整页**。`ocr.DocParser` 用 PP-DocLayout_plus-L 找元素，用 XY cut 排顺序：文字栏从左到右，再按横带从上到下，竖排从右往左。
  PaddleOCR-VL-1.8 自己的流水线有它自己的版面模型（PP-DocLayoutV4），能学出阅读顺序、把拍歪的页面拉正；RCDL 不运行它，它在
  杂志这类复杂版面上的阅读顺序更好。图表与印章只留框、不读，除非你要（`parse(page, unread=())`），与那条流水线一样。
- **像素上限**。上限是 200,704 像素，即 1,024 个 patch，占上下文的 144 到 256 个 token。更大的切图会被缩小。在上面的评测里，
  这个上限对真值没有损失。更大的上限要另编一个编码器：2,048 个 patch 时每张图 5.3 s。做法见说明文档。
- **Pillow**。缩放用的是图像处理器的做法，所以 Pillow 版本相同时像素与处理器逐位相同。Pillow 13 缩放少数切图的结果与 Pillow 12.3
  略有不同：我们的 744 次缩放里有 31 次不同，个别像素最多差 29 级。我们的 145 个元素的回复在两个版本下相同。
- **内存**。加载约占 0.6 GB。第一张图加载视觉编码器时，再多约 1.5 GB。

### 许可

**Apache-2.0**，依据 PaddleOCR-VL-1.8 模型卡的声明。它的仓库里没有单独的 LICENSE 文件。

- 这是它的权重，由 RCDL 转换：int8，按引擎重排。
- 视觉编码器是它的视觉塔和投影层编译而成。
- 分词器文件是 checkpoint 原样的。

RCDL 本身也是 Apache-2.0。
