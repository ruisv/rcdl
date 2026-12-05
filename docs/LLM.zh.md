# 在 NPU 上运行大语言模型

[English](LLM.md)

RCDL 用自研 NPU 栈在 RK3588 的 NPU 上运行大语言模型，不需要 librknnrt，也不需要 rkllm。
第一个模型族是 **Qwen3.5**（文本），由 Gated DeltaNet 层和门控注意力层混合组成；已验证的是 Qwen3.5-0.8B。

- [各部分在哪里运行](#各部分在哪里运行)
- [投机解码](#投机解码)
- [转换模型](#转换模型)
- [Python](#python)
- [C++ 与命令行工具](#c-与命令行工具)
- [精度](#精度)
- [速度](#速度)
- [限制](#限制)

## 各部分在哪里运行

所有线性层都在 NPU 上运行，三个核一起用：每个 Gated DeltaNet 层和注意力层的输入、输出投影，MLP，以及词表输出头。
其余部分由 CPU 的四个大核以 float32 完成：各个 norm 和残差流、Gated DeltaNet 的因果卷积和它的递推状态、
在 float16 键值缓存上的注意力，以及 SwiGLU 的乘积。prompt 按块喂入（默认每块 64 个 token），
所以 NPU 每块只读一次各层权重；生成时每个 token 读一遍全部权重。

两种精度：

| | 权重 | 进入 NPU 的激活 | 每 token 读的权重 |
|---|---|---|---:|
| `fp16` | float16 | float16 | 1.50 GB |
| `w8` | int8，每个输出通道一个 scale | int8，每个 token 一个 scale，在 CPU 上计算 | 0.75 GB |

`w8` 还用 Hadamard 变换旋转残差流，并在 CPU 上用 Hadamard 变换旋转三个层的输入（Gated DeltaNet 和注意力的输出投影、MLP 的 down 投影）：
能折进权重的旋转都折进了权重，不增加权重字节，并且消除了 int8 激活本来会带来的大部分损失（见[精度](#精度)）。
NPU 精确地计算 int8 乘积，以 float32 交回整数和；CPU 再乘上该 token 和该通道的 scale。

## 投机解码

Qwen3.5 带一个多 token 预测（MTP）层：根据某个位置的隐藏状态和它后面的 token，给出再下一个 token 的草稿。RCDL 默认用它解码。
每一步先出一个草稿，再把当前 token 和草稿一起送进模型（两行：权重只读一遍），模型自己在该位置的选择就是草稿时接受它；每步得到一个或两个 token。
输出与逐 token 解码完全相同：greedy 时 token 相同（测试中逐 token 检查）；采样时分布相同——每个 token 都从模型自己的 logits 中抽取，草稿只决定一步出几个。
草稿被拒绝时不需要拷贝就能撤销：Gated DeltaNet 保存两份状态，这一步把第一个 token 之后的状态写进备用的那份。

草稿的 logits 来自词表输出头，否则每次草稿都要把它整个读一遍（`w8` 下 254 MB）。草稿词表——模型实际会用到的 token——让这部分只剩一小部分：

```bash
python -m rcdl.llm.draft_vocab qwen3.5-0.8b-w8      # 在板子上约 20 分钟
```

它统计模型对内置提示词（中英文；可用 `--text FILE` 加入你自己的文本）的回复中出现的 token，保留最常见的 65536 个，不足时用最小的 id 补齐，
写入 `draft_vocab.txt`（在 `model.json` 中登记）。不在其中的 token 永远不会被当作草稿；无论哪种情况输出都不变。`load(..., speculative=False)` 则逐 token 解码。

## 转换模型

模型是由 Hugging Face 上发布的原始 checkpoint（`config.json`、`*.safetensors`、`tokenizer.json`、`tokenizer_config.json`）生成的一个目录：

```bash
python -m rcdl.llm.convert Qwen3.5-0.8B qwen3.5-0.8b-w8 --precision w8
python -m rcdl.llm.convert Qwen3.5-0.8B qwen3.5-0.8b-fp16 --precision fp16
```

转换工具只依赖 numpy，所以也能在没有安装 RCDL 的机器上运行：`python path/to/rcdl/llm/convert.py SRC DST --precision w8`。
在板子上转换 `w8` 约 3 分钟（`fp16` 约 1 分钟）。生成的目录里有 `model.json`（架构、尺寸、精度、各文件的 SHA-256）、
`weights.safetensors`（引擎布局的权重，加载时就地读取）和两个分词器文件。

`--no-rotate` 生成不带旋转的 `w8` 模型（用于对比：损失更大，见下文）；`--seed` 选择旋转所用的随机符号。

## Python

分词需要 Hugging Face 的 `tokenizers` 包（`conda install -c conda-forge tokenizers` 或 `pip install tokenizers`）。

```python
import rcdl.llm

m = rcdl.llm.load("qwen3.5-0.8b-w8")

print(m.chat([{"role": "user", "content": "用两句话介绍一下长江。"}]))

for piece in m.stream_chat([{"role": "user", "content": "Write a haiku about autumn."}],
                           temperature=0.7, top_p=0.8, top_k=20, max_new_tokens=128):
    print(piece, end="", flush=True)
```

- `load(path, max_context=4096, prefill_chunk=64, threads=4, pin_threads=True, all_logits=False, speculative=True)`。
  `max_context` 决定键值缓存的大小（每个 token 12 KiB）。CPU 工作线程绑定在大核上；调用线程在运行模型期间绑定到其中一个大核，结束后恢复它原来的亲和性。
- `chat(messages, enable_thinking=False, **sampling)` 返回回复的文本；`chat_message(...)` 返回 OpenAI 格式的消息
  （`content`，开启思考时还有 `reasoning_content`）；`stream_chat(...)` 边生成边返回文本。
  对话模板是模型自带的那一个，在 Python 中渲染（测试里与 checkpoint 的 Jinja 模板逐字节比对）。
  只有 `enable_thinking=True` 时 Qwen3.5 才会思考。
- `generate(prompt, ...)` / `stream(prompt, ...)` 接受原始 prompt（不套对话模板）；`generate_ids(ids, ...)` 直接处理 token id。
- 采样参数：`max_new_tokens`、`temperature`（0 为 greedy，默认）、`top_k`、`top_p`、`min_p`、`repetition_penalty`、`seed`、`stop_ids`。
- 上下文会延续：如果新的 prompt 是在模型已经见过的内容后面接着写（同一段对话的下一轮，重新渲染过），就只喂入新增的 token；
  否则从空上下文开始。`reset()` 清空上下文。
- `perplexity(ids)` 对一段 token 序列打分（加载时设 `all_logits=True`）。
- `m.native` 是底层的扩展对象：`feed(ids)` 返回最后一个 token 之后的 logits，`feed_all(ids)` 返回每个 token 之后的，`timing()` 给出时间都花在了哪里。

## C++ 与命令行工具

`include/rcdl/llm/model.h`：`rcdl::llm::Model::load(dir, options)`，之后 `feed(ids, n)` 返回最后一个 token 之后的 logits
（`feedAll` 写出每个 token 之后的），还有 `reset()`、`position()`、`timing()`。`include/rcdl/llm/sampler.h` 负责选出下一个 token
（temperature、top-k、top-p、min-p、typical-p、重复 / 频率 / 存在惩罚、logit bias）。模型只处理 token id，分词由调用方负责。

`llm_run`（随示例程序一起构建）在 token id 上运行转换好的模型：

```bash
llm_run qwen3.5-0.8b-w8 bench --prompt 512 --tokens 64      # prefill 与生成速度
llm_run qwen3.5-0.8b-w8 greedy 248045,846,198,... --tokens 64
llm_run qwen3.5-0.8b-w8 ppl windows.npy --out nll.npy      # 在 int32 [n, L] 窗口上算困惑度
llm_run qwen3.5-0.8b-w8 mc tasks.txt                        # 按选项的 logits 做选择题
```

## 精度

与 Hugging Face transformers 的 Qwen3.5-0.8B（float32）在相同 token id 上对比。WikiText-2（test 划分），32 个 512 token 的窗口，
位置 256–510 的 logits 给其后的 token 打分（共 8160 个目标）；「top-1」是最可能的下一个 token 与 float32 模型一致的比例。

| | 困惑度 | 相对 float32 | top-1 |
|---|---:|---:|---:|
| Hugging Face，float32 | 15.2279 | | |
| RCDL `fp16` | 15.2276 | −0.002% | 99.8% |
| RCDL `w8` | 15.2480 | +0.13% | 97.7% |
| RCDL `w8 --no-rotate` | 15.5085 | +1.84% | 93.6% |
| rkllm 1.3.1 W8A8（其主体，配 float32 输出头）¹ | 15.6756 | +2.94% | |

¹ rkllm 只返回最后一个位置的 logits，因此它的困惑度用的是它能对每个位置返回的最后隐藏状态，再经过 checkpoint 的 float32 输出头算出。
带它自己的 int8 输出头的完整数字只会更高，不会更低。

在近无损区，困惑度会因为一些并不让模型变好或变坏的细节（旋转的随机符号、求和的顺序）而变动零点几个百分点，top-1 一致率更稳定。
在 4 个 4096 token 的窗口上：`fp16` 相对 float32 +0.004%，`w8` +0.08%，两者都不随位置漂移。
在 8 个对话 prompt、各 128 个 token 上，`fp16` 的 greedy 输出只在几乎打平的位置（float32 前两个候选相差不到 0.007）与 float32 分开。
`w8` 的回复通顺，算术正确；它在几个到几十个 token 之后与 float32 分开，多数也在几乎打平的位置。

选择题（0-shot，取 logit 最大的选项字母），MMLU（test）和 C-Eval（validation）各 500 题：

| | MMLU | C-Eval |
|---|---:|---:|
| Hugging Face，float32 | 43.4% | 51.6% |
| RCDL `fp16` | 43.0% | 52.0% |
| RCDL `w8` | 45.0% | 51.2% |
| rkllm 1.3.1 W8A8（其主体，配 float32 输出头）¹ | 39.0% | 47.6% |

500 题时，一个标准误约为 2.2 个百分点。

按块喂入 prompt 与逐 token 喂入给出逐位相同的结果（`fp16` 和 `w8` 都是），测试用的两块板（RK3588S 和 RK3588）上困惑度的每个目标也逐位相同。

## 速度

RK3588S，每秒 token 数；在 64、512 或 2048 token 的 prompt 之后生成 64 个 token。
「固定频率」：NPU 1 GHz、DDR 最高频率（2112 MHz）、CPU performance 调频；「默认」：板子自己的调频。

| | 生成，64 / 512 / 2048 | prompt，64 / 512 / 2048 |
|---|---|---|
| RCDL `w8` + 投机解码，固定频率³ | **38.2 / 42.7 / 34.1** | |
| RCDL `w8` + 投机解码，默认³ | 35.6 / — / — | |
| RCDL `w8`，固定频率 | 28.9 / 28.0 / 26.0 | 195 / 196 / 151 |
| RCDL `w8`，默认 | 28.3 / 26.7 / 23.2 | 175 / 148 / 118 |
| RCDL `fp16`，固定频率 | 17.6 / 17.3 / 16.5 | 236 / 211 / 160 |
| rkllm 1.3.1 W8A8，固定频率² | 23.4 / 23.3 / 22.2 | 137 / 178 / 200 |
| rkllm 1.3.1 W8A8，默认² | 12.4 / 12.9 / 13.2 | 105 / 150 / 168 |

² rkllm 自己的计时，prompt 长度为 39、266 和 746 个 token。
³ 使用 `rcdl.llm.draft_vocab` 生成的草稿词表。「64」一列是 8 条 24–323 token 的对话 prompt 的平均（32.0–42.4 tok/s；0.68 的草稿被接受）；
512 和 2048 是续写 WikiText 文本，草稿更常命中（0.94 和 0.83）。不带草稿词表时，对话 prompt 上为 34.3。

生成时每个 token 把全部权重读一遍，所以速度就是 DDR 带宽除以权重字节数：`w8` 每个 token 读 752 MB，约 29 GB/s，已接近 DDR 能提供的带宽；投机解码让一次读取得到不止一个 token，越过了这个限制。
在板子的默认调频下，rkllm 的生成速度约为固定频率时的一半，而 RCDL 几乎不变：它的负载让 DDR 调频保持在最高频率。
文件在页缓存中时，加载约需 5 s（`fp16`）或 7 s（`w8`）；内存占用是权重（0.75 或 1.5 GB）加上键值缓存。

## 限制

- Gated DeltaNet 的 key 头数与 value 头数相同的 Qwen3.5 文本模型（0.8B 和 2B；2B 尚未验证）。4B、图像和视频暂不支持。
- 长 prompt 受 CPU 限制（每个 token 都要做注意力和 Gated DeltaNet 的递推）：对话长度的 prompt 没问题，几千个 token 时较慢。
- 一次只处理一个序列。
