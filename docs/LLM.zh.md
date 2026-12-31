# 在 NPU 上运行大语言模型

[English](LLM.md)

RCDL 用自研 NPU 栈在 RK3588 的 NPU 上运行大语言模型，不需要 librknnrt，也不需要 rkllm。模型是 **Qwen3.5-0.8B** 和
**Qwen3.5-2B**，都提供下载即用的 `w8`（在 NPU 上以 int8 运行）。它们能用中文、英文等语言对话，能调用**工具**，也能先思考再回答；
0.8B 还能看**图像**。两者都用自带的多 token 预测层起草 token。[0.14.0 对话测试](#速度-2)中，RK3588S 固定频率下，
0.8B 平均每秒生成 39.2 个 token，2B 为 20.4 个。
工具调用和 agent 用 2B（[选哪个模型](#选哪个模型)）。RCDL 还能运行 LiquidAI 的 LFM3-1.7B、LFM3-VL-2B 和决策模型 d1-2B，
它们有自己的许可证（[见下文](#liquidai-的-lfm3-模型与-d1)）；还有读文档的 PaddleOCR-VL-1.8（[文档识别](#文档识别paddleocr-vl)），
以及在图像里定位和计数物体的腾讯 WeVisOne-VL（[视觉任务](#视觉任务wevisone-vl)）。

- [快速上手](#快速上手) · [不用 Python 的命令行对话](#rcdl-cli不用-python)
- [选哪个模型](#选哪个模型)
- [Python](#python)：[多轮对话](#多轮对话)、[流式输出](#流式输出)、[采样](#采样)、[思考模式](#思考模式)、[工具调用](#工具调用)、
  [图像](#图像)、[上下文](#上下文)、[参考](#参考)
- [OpenAI 兼容服务](#openai-兼容服务)
- [接入语音助手](#接入语音助手)
- [C++ 与命令行工具](#c-与命令行工具)
- [与视觉模型共用 NPU](#与视觉模型共用-npu)
- [LiquidAI 的 LFM3 模型与 d1](#liquidai-的-lfm3-模型与-d1)：[制作模型](#制作模型)、[LFM3](#lfm3-17b-与-lfm3-vl-2b)、
  [用 d1 做决策](#用-d1-做决策)
- [文档识别：PaddleOCR-VL](#文档识别paddleocr-vl)
- [视觉任务：WeVisOne-VL](#视觉任务wevisone-vl)
- [常见问题](#常见问题)
- [工作原理](#工作原理)
- [自己制作模型](#自己制作模型)
- [精度](#精度)
- [速度](#速度-2)
- [限制](#限制)

标注 **0.14.0** 的速度和耗时来自 0.14.0 源码构建的实测结果。其余时间数据取自早期测试，包括模型加载、工具调用、语音助手和多板服务。

## 快速上手

**需要准备：**

- 一块运行 aarch64 Linux 的 RK3588 或 RK3588S 板子；
- 瑞芯微 BSP 内核里的 NPU 驱动（RKNPU 0.9.x，会提供一个 `/dev/dri/renderD*` 设备节点）；
- 当前用户在 `video` 和 `render` 组里；
- 约 2.5 GB 空闲内存、1 GB 磁盘空间（2B：约 5 GB 和 2 GB）。

详见 [INSTALL.zh.md](INSTALL.zh.md)。

1. 安装 RCDL，以及语言模型要用到的包：`tokenizers` 用于文本，`pillow` 用于图像，`huggingface_hub` 用于下载。

   ```bash
   conda create -n rcdl -c https://mirrors.ruis.ai/conda -c conda-forge rcdl tokenizers pillow huggingface_hub
   conda activate rcdl
   ```

2. 下载模型：0.8B（950 MB），或者 2B（1.96 GB，只有文字）。国内网络可以先 `export HF_ENDPOINT=https://hf-mirror.com`。

   ```bash
   hf download ruisv/rcdl-qwen3.5 --include "qwen3.5-0.8b-w8/*" --local-dir .
   hf download ruisv/rcdl-qwen3.5 --include "qwen3.5-2b-w8/*" --local-dir .
   ```

   在本仓库的源码目录里，`scripts/fetch_models.sh qwen3.5-0.8b-w8`（或 `qwen3.5-2b-w8`）会把它下载到 `models/`，并逐个校验文件的 SHA-256。

3. 和它对话：

   ```python
   import rcdl.llm

   m = rcdl.llm.load("qwen3.5-0.8b-w8")        # 文件已缓存时约 1 秒
   print(m.chat([{"role": "user", "content": "用两句话介绍一下长江。"}]))
   ```

4. 或者以 OpenAI 的接口提供给其他程序：

   ```bash
   python -m rcdl.llm.serve qwen3.5-0.8b-w8 --port 8000
   ```

   ```bash
   curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
        -d '{"messages": [{"role": "user", "content": "你好，你是谁？"}]}'
   ```

## 选哪个模型

两个都是 Qwen3.5：同样的 24 层 Gated DeltaNet 与门控注意力，同样的分词器和对话格式；2B 宽一倍（隐藏维度 2048，0.8B 是 1024）。

| RK3588S | `qwen3.5-0.8b-w8` | `qwen3.5-2b-w8` |
|---|---:|---:|
| 0.14.0 对话，投机解码，固定频率 | 39.2 token/s | 20.4 token/s |
| 0.14.0 预填 512 个 token，固定频率 | 625 token/s | 435 token/s |
| 工具调用，BFCL v3（1240 题） | 63.8% | 75.0% |
| 100 个工具里调对 | 100 次中 63 次 | 100 次中 71 次 |
| MMLU / C-Eval，0-shot | 43.2% / 51.4% | 57.6% / 61.0% |
| 看图 | 能（576 patch 编码器） | 挂上 2048 patch 编码器后能 |
| 下载、空闲内存 | 0.95 GB、2.5 GB | 1.96 GB、5 GB |

- **选 0.8B**：要回答得快的对话、语音助手、看图，或者板子上还要跑视觉模型。
- **选 2B**：工具调用和 agent，以及需要知识或推理的问题：它调对函数、填对参数的次数更多，工具表很长时也是这样，懂得也更多。
  生成速度约为 0.8B 的一半；挂上视觉编码器后也能看图。

**工具调用**。用 BFCL v3（伯克利函数调用榜里离线可跑的几类，Apache-2.0），按它自己的判分器打分：函数名对、必填参数都在、
没有不认识的参数、每个值都在答案接受的范围里。思考关，greedy。float32 是 Hugging Face transformers 的模型，用同样的 prompt、
同样的解析器。

| | 0.8B `w8` | 0.8B float32 | 2B `w8` | 2B float32 |
|---|---:|---:|---:|---:|
| simple（400） | 68.0% | 72.5% | 78.0% | 76.5% |
| multiple（200）：几个函数里选一个 | 69.0% | 70.0% | 85.5% | 86.5% |
| parallel（200）：一个函数调用几次 | 38.0% | 41.5% | 52.5% | 52.0% |
| parallel multiple（200）：几个函数各调用几次 | 56.5% | 55.5% | 75.5% | 74.5% |
| irrelevance（240）：没有合适的函数，不该调用 | 80.0% | 74.2% | 79.6% | 78.8% |
| **全部 1240 题** | **63.8%** | 64.7% | **75.0%** | 74.3% |

2B 没答对的一半、0.8B 没答对的六成，是该调用函数时用文字回答了。0.8B 的 `w8` 比它的 float32 模型更常用文字回答（simple、parallel），所以在没有合适函数时也更少乱调用（irrelevance）；2B 的 `w8` 与它的 float32 模型得分相当。

**agent 的工具表**。早期测试从 simple 里取 100 道题，每道题都带着这 100 道题全部的函数一起问：工具定义共 14,858 个 token，和 agent 的请求
差不多。经 `rcdl.llm.serve`（`--max-context 16384`，板子默认调频）发送，2B 调对 71 次，0.8B 63 次（float32：75 和 58）；同样这些题只给它自己那个
函数时，两者答对 82 和 70 次。服务在工具定义的末尾保存上下文，所以只有第一个请求要喂入工具定义：2B 上约 49 秒（0.8B 37 秒），之后每个请求
平均 6.8 秒（3.2 秒）。每份保存的上下文都存着到它为止的键值，每个 token 14 KiB：这份工具表之后每份约 230 MB，服务保留最近 8 份
（`--prefix-cache`）。这次测试中 2B 的服务进程内存峰值 7.1 GB，0.8B 4.6 GB；用 `--prefix-cache 2` 时 2B 照样复用工具定义处的上下文（第一个之后每个请求 5–10 秒），峰值 5.7 GB。

**2B 的长 prompt**。RCDL 0.14.0，RK3588S，默认调频。每次读入整段 prompt，再生成 64 个 token。
每个长度分别启动三个进程，预填时间和生成速度取中位数，计时不含模型加载。进程驻留内存（RSS）取三次峰值中的最大值。

| prompt | 预填时间 | 逐 token 生成 | 峰值 RSS |
|---|---:|---:|---:|
| 4,096 个 token | 10.1 秒 | 11.7 token/s | 4.1 GB |
| 8,192 个 token | 21.6 秒 | 11.0 token/s | 4.2 GB |
| 16,384 个 token | 48.6 秒 | 10.0 token/s | 4.5 GB |
| 32,768 个 token | 120.3 秒 | 8.5 token/s | 5.0 GB |

与 0.8B 一样，只有 6 个注意力层和 MTP 层保存键值。每个 token 需要 14 KiB，容量为 32,768 个 token 时占用 448 MiB。

**2B 的视觉编码器**。它的视觉塔比 0.8B 的深一倍（24 层），输出 2048 维的行（与文本隐藏维度一致）。NPU 以 float16 运行它，
看图的准确度与 float32 差不多：TextVQA 76.3（float32 为 76.9），DocVQA 87.9（87.7），ChartQA 79.7（80.1）。
每项 1,000 题，NPU 的运算在电脑上模拟，两边的语言模型都用 float32。
预转换的 2B 下载包只有文字：按[自己制作模型](#自己制作模型)一节挂上 2048 patch 编码器（最多 524,288 像素）后，
`--image` 就能像 0.8B 一样使用。

## Python

### 多轮对话

`chat_message` 以 OpenAI 格式的消息返回回复。要接着对话，把回复追加到消息列表里，再追加下一个问题：

```python
import rcdl.llm

m = rcdl.llm.load("qwen3.5-0.8b-w8")
messages = [{"role": "system", "content": "你是一个乐于助人的助手，回答要简短。"}]
while True:
    messages.append({"role": "user", "content": input("> ")})
    reply = m.chat_message(messages)       # {"role": "assistant", "content": "..."}
    messages.append(reply)
    print(reply["content"])
```

模型在两次调用之间保留上下文，所以每一轮只喂入新增的那条消息（见[上下文](#上下文)）。`chat(messages)` 只返回回复的文本。

### 流式输出

`stream_chat` 在模型写出回复的同时逐段返回文本：

```python
for piece in m.stream_chat(messages, max_new_tokens=512):
    print(piece, end="", flush=True)
```

回复在模型输出轮次结束的 token 时结束，或在写满 `max_new_tokens` 个 token 后结束（默认 256）。回答较长时调大 `max_new_tokens`。
开启思考或提供了工具时，流式输出的是原始文本，思考内容和工具调用以模型自己的标记出现；`chat_message` 会把它们拆开。

### 采样

默认是 greedy：每一步都取模型认为最可能的 token，所以同一个问题每次得到相同的回复。采样能让文字更多样、更自然。下面是 Qwen 对这个模型建议的参数：

| | `temperature` | `top_p` | `top_k` | `presence_penalty` |
|---|---:|---:|---:|---:|
| 文字，不思考 | 1.0 | 1.0 | 20 | 2.0 |
| 图像，不思考 | 0.7 | 0.8 | 20 | 1.5 |
| 思考 | 1.0 | 0.95 | 20 | 1.5 |

```python
TEXT = dict(temperature=1.0, top_p=1.0, top_k=20, presence_penalty=2.0)
print(m.chat(messages, max_new_tokens=512, **TEXT))
```

`chat`、`chat_message`、`stream_chat`、`generate` 和 `stream` 都接受这些参数：

| 参数 | 默认值 | 作用 |
|---|---|---|
| `max_new_tokens` | 256 | 回复最多多少个 token |
| `temperature` | 0 | 0 为 greedy；越大回复越多样 |
| `top_k` | 0（关闭） | 只在最可能的 k 个 token 里采样 |
| `top_p` | 1.0（关闭） | 只在概率累计到 p 的那些最可能的 token 里采样 |
| `min_p` | 0（关闭） | 去掉概率低于「min_p × 最可能 token 的概率」的 token |
| `presence_penalty` | 0 | 回复中已出现过的 token，其 logit 减去这个值一次（与 OpenAI 的定义相同） |
| `frequency_penalty` | 0 | 回复中的 token 每出现一次，其 logit 就减去一次这个值（与 OpenAI 的定义相同） |
| `repetition_penalty` | 1.0 | 回复中已出现过的 token，正的 logit 除以它，负的乘以它 |
| `penalty_last_n` | −1 | 惩罚项只统计回复的最后 n 个 token；−1 统计全部 |
| `logit_bias` | 无 | `{token id: 值}`，加到这些 token 的 logit 上：−100 禁止该 token，100 强制它 |
| `seed` | 每次随机 | 相同的 seed 得到相同的采样结果 |
| `stop_ids` | 模型的结束 token | 遇到这些 token id 时结束回复 |

惩罚项统计的是正在生成的这段回复里的 token，不包括 prompt。要查看 token id，用 `m.encode("文本")`；`m.decode(ids)` 把 id 转回文本。

### 思考模式

`enable_thinking=True` 时模型先推理再回答。`chat_message` 把推理过程和答案分开返回：

```python
m = rcdl.llm.load("qwen3.5-0.8b-w8", max_context=16384)
reply = m.chat_message([{"role": "user", "content": "91 是质数吗？"}],
                       enable_thinking=True, max_new_tokens=12000,
                       temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5)
print(reply["reasoning_content"])     # 推理过程
print(reply["content"])               # 答案
```

早期测试用 Qwen 建议的参数，每题采样一次。下表计入推理和答案的总长度与时间。

| 问题 | token 数 | 耗时 |
|---|---:|---:|
| 「Is 91 a prime number?」 | 1,056 | 30 秒 |
| 「What is 17 * 23?」 | 1,438 | 40 秒 |
| 同样两个问题用中文问 | 2,961 和 3,756 | 1.5 和 2 分钟 |
| 两道中文应用题 | 约 6,200 | 3.5 分钟 |
| 「Write a haiku about autumn.」 | 9,545 | 6 分钟 |

所以思考模式的回复要给 8,000 到 12,000 个 token 的 `max_new_tokens`，上下文也要大到能装下它，比如上面的 `max_context=16384`
（见[上下文](#上下文)）。如果回复在模型还在推理时就被截断，
它的 `content` 为空。请像上面那样用 Qwen 建议的思考参数采样：greedy 的思考容易绕圈子，上面这个问题用 greedy 问，想了 3,000 个 token 还没想完。
思考模式默认关闭。

### 工具调用

以 OpenAI 格式的工具把函数提供给模型。模型决定调用某个函数时，`chat_message` 在 `tool_calls` 里返回这些调用。执行它们，把每个结果作为
`tool` 消息追加进去，再让模型给出回答：

```python
import json

tools = [{"type": "function", "function": {
    "name": "get_weather",
    "description": "查询一个城市当前的天气",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string", "description": "城市，例如北京"}},
                   "required": ["city"]}}}]

def get_weather(city):                       # 换成你自己的实现；这里只是示意
    return {"city": city, "weather": "晴", "temperature_c": 23}

functions = {"get_weather": get_weather}
messages = [{"role": "user", "content": "北京现在天气怎么样？"}]
reply = m.chat_message(messages, tools=tools)
for _ in range(5):                           # 最多五轮调用
    if not reply.get("tool_calls"):
        break
    messages.append(reply)
    for call in reply["tool_calls"]:
        args = json.loads(call["function"]["arguments"])        # {"city": "北京"}
        result = functions[call["function"]["name"]](**args)
        messages.append({"role": "tool", "content": json.dumps(result, ensure_ascii=False)})
    reply = m.chat_message(messages, tools=tools)
print(reply["content"])
```

这么小的模型很容易调用工具：只提供天气工具时让它讲个笑话，它也调用了 `get_weather`。用系统提示说明什么时候该用工具会有帮助。
加上下面这条后，模型就直接讲了笑话：

```python
{"role": "system", "content": "只在用户的请求需要工具提供的信息时才调用工具，否则直接回答。"}
```

即便如此，执行之前也要检查调用的函数名和参数。

### 图像

图像作为内容部分放进消息里。这个部分可以是文件路径、PIL 图像，或 HxWx3 的 uint8 RGB 数组：

```python
IMAGE = dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5)
print(m.chat([{"role": "user", "content": [
    {"type": "image", "image": "photo.jpg"},
    {"type": "text", "text": "描述这张图片。"}]}], max_new_tokens=256, **IMAGE))
```

- **多张图像**：放在同一条消息里，或者分几条消息给出。
- **也支持 OpenAI 的写法**：`{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}`。用 http(s) URL 给出的图像不会去下载：
  请自己打开文件，或者发送 data: URL。
- **尺寸**：图像保持宽高比，缩放到视觉编码器 `max_pixels` 以内（0.8B 的 576 patch 为 147,456 像素；2048 patch 为 524,288 像素），
  小图会放大到 65,536 像素。576 patch 时一张图在上下文里占 130 到 144 个 token；2048 patch 时为 64 到 512 个。
- **耗时**：一张图约 0.3 秒。之后关于同一张图的对话不会再编码它。

### 上下文

上下文是模型同时装着的全部内容：系统提示、到目前为止的对话（含图像），以及正在写的回复。它的大小在加载模型时设定，单位是 token：
`load(..., max_context=8192)`。粗略地说，一个汉字约半个 token，一个英文单词约 1.3 个 token。

- **装满时**：prompt 加上它的 `max_new_tokens` 必须装得下。装不下时，`chat` 抛出
  `ValueError: prompt (…) + max_new_tokens (…) exceed the context (8192)`。请从 `messages` 里删掉早先的轮次，或者用更大的上下文加载模型。
- **只喂新增的 token**：一段对话的下一轮只读入上一轮的回复和新消息，不重读整段对话：模型在每次回复开始之前保存一次上下文，下一轮的 prompt 从那里接着算。
  （对话模板把之前的回复写进下一轮 prompt 时不带思考块，所以回复结束后的上下文并不是下一轮 prompt 接着的地方。）
  接着模型已有内容往下写的裸 prompt（`generate`）同样只喂入新增的 token。
- **保存的上下文**：模型保留最近 `prefix_cache`（4）个保存的上下文：对话的各轮、系统提示结束处、裸生成结束处。系统提示相同的另一段对话，
  或轮流进行的几段对话之一，会从其中某个接着算。
- **其他情况从头开始**：比如修改了之前的某条消息，就要重新喂入整段对话。`m.reset()` 清空上下文。

**Qwen3.5-0.8B W8 在 RCDL 0.14.0 上的表现**。下表采用 RK3588S 默认调频，一次性读入整段 prompt 后生成 64 个 token。
64 个 token 的短输入预热后测三次，长输入用三个独立进程各测一次。两项计时均取中位数，不含模型加载。
详见[速度](#速度-2)，2B 数据见[选哪个模型](#选哪个模型)。

| prompt | 预填时间 | 逐 token 生成 | 对应容量的键值缓存 |
|---|---:|---:|---:|
| 64 个 token | 0.11 秒 | 29.3 token/s | — |
| 4,096 个 token | 7.3 秒 | 26.6 token/s | 56 MiB |
| 8,192 个 token | 16.1 秒 | 24.8 token/s | 112 MiB |
| 16,384 个 token | 37.4 秒 | 21.4 token/s | 224 MiB |
| 32,768 个 token | 98.4 秒 | 16.8 token/s | 448 MiB |

最后一列按 `max_context` 取表中长度计算，实际测速时另给回复预留了空间。键值缓存加载时分配。
当 `max_context` 大于 1,024 且开启 `npu_attention` 时，长 prompt 的注意力矩阵乘还会使用 NPU 内存中的一份缓存副本，
大小与已使用的部分相同（见[工作原理](#工作原理)）。

**该用多大：**

- **默认的 8192** 装得下一段长对话、几页文字，或者大多数思考模式的回复（[思考模式](#思考模式)里七个问题中的六个）。
- **更大的上下文精度一样**（见[精度](#精度)），但需要更多预填时间。上面的测试中，预填 16,384 个 token 约需 37 秒。
  用思考模式时调大（`max_context=16384`），或者用于可以慢慢等的任务。
- **想省内存就调小**。语音助手用 2048。

保存的上下文也占内存：每个 token 14 KiB，每份另加 19 MB。一段对话最多保留自己的两份，系统提示处的那份另算。

### 参考

`rcdl.llm.load(path, ...)` 的关键字参数：

| 参数 | 默认值 | |
|---|---|---|
| `max_context` | 8192 | 上下文大小，单位 token（见[上下文](#上下文)） |
| `speculative` | True | 用模型的多 token 预测层解码：token 相同，更快 |
| `npu_core` | −1 | −1 使用全部 NPU 核；0、1 或 2（RK3576 为 0 或 1）只用那一个核（见[与视觉模型共用 NPU](#与视觉模型共用-npu)） |
| `vision_core` | −1 | 视觉编码器的 NPU 核：−1 使用全部核；0、1 或 2 只用那一个核（与 `npu_core` 独立；WeVisOne-VL 上实测分核反而更慢，见[视觉任务](#视觉任务wevisone-vl)） |
| `overlap` | True | 多于一块的 prompt 同时算两块、相差一层（见[工作原理](#工作原理)）：结果相同，更快；False 一次一块 |
| `npu_attention` | True | 上下文达到 1024 个 token 后，prompt 的注意力里的矩阵乘在 NPU 上以 float16 计算（见[工作原理](#工作原理)）；False 全部留在 CPU 上，也省下缓存副本占用的 NPU 内存 |
| `prefix_cache` | 4 | 保存多少个可以接着算的上下文（0 不保存）。每个都占内存；服务要应付多段对话，它的 `--prefix-cache` 默认是 8 |
| `front` | `""` | `"主机:端口"`：模型的前几层在另一块板上运行（见[一个模型跑在两块板上](#一个模型跑在两块板上)） |
| `threads` | 4 | CPU 工作线程数，绑定在大核上（`pin_threads=True`） |
| `prefill_chunk` | 64 | prompt 一次送进 NPU 的 token 数 |
| `all_logits` | False | 保留 prompt 每个位置的 logits（`perplexity` 要用） |
| `load_head` | True | 设 False 不加载整个词表的输出层，省约 260 MB NPU 内存，给不生成文本的程序用（d1 的 `Decider`）；这时生成会报错并说明原因 |

模型的方法：

- `chat(messages, enable_thinking=False, tools=None, **sampling)` 返回回复的文本。
- `chat_message(...)` 以消息的形式返回回复：`content`，回复里有时还带 `reasoning_content` 和 `tool_calls`。
- `stream_chat(...)` 在生成时逐段返回回复的原始文本。
- `reply(...)` 同样逐段返回，但思考和正文分开，并支持停止文本：迭代得到 `("reasoning" | "content", 文本)`，结束后可读
  `message`（含工具调用）、`finish_reason`、`prompt_tokens`、`cached_tokens`、`new_tokens` 和 `thinking_tokens`。
  可从任意线程调用 `cancel()`，读提示时在当前块结束处停下（`prefill_chunk` 默认 64 个 token），生成时在下一个 token 处停下。
  使用 `rcdl.llm.client.reply()` 时，取消会立即结束客户端迭代。若仍在连接，则等连接建立或失败。
- `generate(prompt, ...)` 和 `stream(prompt, ...)` 接受原始 prompt，不套对话模板。
- `generate_ids(ids, ...)` 直接处理 token id。它和流式接口可传入 `cancelled=event.is_set`，
  由另一个线程设置这个 `threading.Event`。
- `encode(text)` 和 `decode(ids)` 在文本和 token id 之间转换。`chat_prompt(messages)` 返回对话模板渲染出的 prompt。
- `reset()` 清空上下文。`position` 是上下文里现有的 token 数。
- `perplexity(ids)` 给一段 token 序列打分。要用它，加载模型时设 `all_logits=True`。
- `m.native` 是底层的扩展对象：
  - `feed(ids)` 返回最后一个 token 之后的 logits，`feed_all(ids)` 返回每个 token 之后的；
  - `save()` 和 `restore(state)` 保存、恢复上下文；
  - `timing()` 给出时间都花在了哪里。

**取消正在读入的提示。** 单板上，调用回复的 `cancel()`、批处理任务的 `close()` 或让 `cancelled` 返回真后，
预填最多再完成当前一块。引擎丢弃并行计算的下一块，清空当前序列。其他序列和已保存的完整前缀仍可使用。
图片对应的输入行和启用推测解码的模型也按块停止。若正在做图片编码，则先处理完当前图片。
用 `front` 拆分到两块板时，正在执行的整次 `feed` 仍会先完成。

C++ 用 `Model::feedCancellable` 或 `feedMixedCancellable`，可用 `[&] { return stop.load(); }` 读取原子标志。
Python 底层的 `feed`、`feed_sample`、`feed_mixed` 可传入 `cancelled`。这些底层取消接口仅支持单板。
检查函数在调用模型的线程上运行，应尽快返回，不能在里面调用模型。取消时 C++ 返回 `nullptr`，Python 返回 `None`，跳过采样。

对话模板是模型自带的那一个，在 Python 中渲染。测试里会把它与 checkpoint 的 Jinja 模板逐字节比对。

## OpenAI 兼容服务

服务端从预填起就检查客户端是否断开，无需等到第一次写回复。两个补全接口都支持，流式、非流式和批处理均适用。
收到回复前请保持连接的发送端打开，服务端将输入结束视为取消。

服务端向客户端单次写入响应超过 30 秒就会关闭该连接并释放生成任务。
可用 `--write-timeout 秒数` 调整。每次写入单独计时，包括流式回复的每个事件。
等待模型生成内容和处理长提示词的时间不计入这个限制。

```bash
python -m rcdl.llm.serve qwen3.5-0.8b-w8 --host 0.0.0.0 --port 8000 --api-key change-me
```

| 选项 | 默认值 | |
|---|---|---|
| `--host` | `127.0.0.1` | 监听的地址：`127.0.0.1` 只接受本机的请求，`0.0.0.0` 接受网络上的请求 |
| `--port` | 8000 | |
| `--api-key` | 无（或环境变量 `$RCDL_LLM_API_KEY`） | 除 `/health` 外，每个请求都必须带 `Authorization: Bearer KEY` |
| `--max-context` | 8192 | 上下文大小，单位 token（见[上下文](#上下文)） |
| `--prefix-cache` | 8 | 保存多少个可以接着算的上下文 |
| `--name` | 目录名 | `/v1/models` 报告的模型 id |
| `--front` | 无 | `主机:端口`：模型的前几层在另一块板上运行（见[一个模型跑在两块板上](#一个模型跑在两块板上)） |
| `--temperature`、`--top-p`、`--top-k`、`--min-p`、`--presence-penalty`、`--frequency-penalty`、`--repetition-penalty` | 无：greedy，不惩罚 | 请求自己没给这些字段时用的采样参数 |

**客户端不传采样参数时**（有些 agent 框架做不到）走的是 greedy，这对工具调用最好。但较长的 greedy 回复可能陷入复读，同一段话一再重复，
Qwen 建议的几组参数（见[采样](#采样)）都带 `presence_penalty` 来避免它。这个惩罚会让工具调用变差：第二次调用要重复的那些标记也被压低了。
在 BFCL v3 的 1240 题上，2B 用 greedy 加 `presence_penalty` 2.0 调对 71.8%，只用 greedy 是 75.0%；一个函数要调用几次的那些题 46.0% 对
52.5%（RK3588，`w8`）。在服务端设的默认值对所有没给这些字段的请求生效：

```bash
python -m rcdl.llm.serve qwen3.5-2b-w8 --host 0.0.0.0 --presence-penalty 2.0
```

除了模型本身要用的包（`tokenizers`，看图还要 `pillow`），服务只用 Python 标准库。它的接口：

- `POST /v1/chat/completions`：对话；
- `POST /v1/completions`：原始 prompt，不套对话模板；
- `GET /v1/models`；
- `GET /health`。

**用 curl：**

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -H "Authorization: Bearer change-me" -d '{
    "messages": [{"role": "system", "content": "回答要简短。"},
                 {"role": "user", "content": "法国的首都是哪里？"}],
    "max_tokens": 128, "temperature": 1.0, "top_p": 1.0, "top_k": 20, "presence_penalty": 2.0}'
```

加上 `"stream": true` 时，回复以 server-sent events 返回：每行一个 `data: {...}`，最后是 `data: [DONE]`。用 `curl -N` 可以在数据到达时就看到。

**用 OpenAI 的 Python 包**（`pip install openai`，或 conda-forge 的 `openai`），在任何能访问板子的机器上：

```python
from openai import OpenAI

client = OpenAI(base_url="http://板子的IP:8000/v1", api_key="change-me")
r = client.chat.completions.create(
    model="qwen3.5-0.8b-w8",
    messages=[{"role": "user", "content": "写一首关于秋天的短诗。"}],
    max_tokens=256, temperature=1.0, top_p=1.0, presence_penalty=2.0,
    extra_body={"top_k": 20})
print(r.choices[0].message.content)

stream = client.chat.completions.create(
    model="qwen3.5-0.8b-w8", stream=True,
    messages=[{"role": "user", "content": "从一数到五。"}])
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

- **API key**：启动服务时没有给 `--api-key`，任何 key 都可以。
- **模型名**：服务只提供一个模型，所以任何名字都可以。
- **额外的字段**：OpenAI 没有定义的字段（比如 `top_k`）放在 `extra_body` 里。

**图像**以 data: URL 放在 `image_url` 部分里：

```python
import base64

with open("photo.jpg", "rb") as f:
    url = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()
r = client.chat.completions.create(model="qwen3.5-0.8b-w8", max_tokens=256, messages=[
    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                 {"type": "text", "text": "描述这张图片。"}]}])
```

**思考模式**：用 `extra_body={"enable_thinking": True}` 开启，或像 vLLM 那样用 `{"chat_template_kwargs": {"enable_thinking": True}}`。

- 推理过程在 `r.choices[0].message.reasoning_content` 里返回；流式时在 `delta.reasoning_content` 里。
- 要给几千个 token 的 `max_tokens`，服务启动时的上下文也要相应调大。
- 请求里带上 Qwen 建议的思考参数：greedy 的思考容易绕圈子。

**工具调用**：按 OpenAI 的格式传入 `tools`。

- 调用在 `message.tool_calls` 里返回，`finish_reason` 为 `"tool_calls"`。
- 把这条消息追加到对话里，再把每个结果作为 `tool` 消息追加进去，然后再请求一次。
- 不支持 `tool_choice`，由模型自己决定。

**结构化输出**：要求 JSON 或任意语法，回复就按它逐个 token 约束：只从能让回复仍可能匹配的 token 里采样，所以回复一定能解析。

```python
schema = {"type": "object", "properties": {"city": {"type": "string"}, "temp_c": {"type": "number"}},
          "required": ["city", "temp_c"]}
r = client.chat.completions.create(model="qwen3.5-0.8b-w8", messages=messages,
    response_format={"type": "json_schema", "json_schema": {"name": "weather", "schema": schema}})
json.loads(r.choices[0].message.content)        # {"city": "...", "temp_c": ...}
```

- `{"type": "json_object"}`：任意 JSON 对象。
- `{"type": "json_schema", ...}`：schema 规定的结构。schema 里可以用 `type`、`enum`、`const`、`properties` 与 `required`、`items`、`anyOf` / `oneOf`、指向 `$defs` 的 `$ref`；其余关键字不起约束作用。
- 两处收窄：属性按 schema 里的顺序出现，schema 以外的属性不会出现。
- `grammar`（llama.cpp 的字段）直接给 GBNF 语法，用于其他格式。
- 开启思考时，思考部分不受约束，语法只约束思考之后的回复。
- `max_tokens` 不够写完整个文档时会被截断（`finish_reason` 为 `"length"`）。
- RK3588S 默认调频下的早期测试中，有约束时生成速度为 36–38 token/s，无约束时为 43 token/s。
- Python 里：`m.chat(messages, grammar=rcdl.llm.json_grammar(schema))`，或 `rcdl.llm.json_object_grammar()`。

**对数概率**：`"logprobs": true` 加 `"top_logprobs": N`（0–20；`/v1/completions` 上是 `"logprobs": N`，0–5），按 OpenAI 的格式给出回复里每个 token 的对数概率、字节，以及这一步最可能的 N 个 token。

- 这是模型自己的概率：在温度、惩罚、`logit_bias` 和语法之前。采样出来的 token 不一定是最可能的那个。
- 请求对数概率时逐个 token 解码。RK3588S 默认调频下的早期测试中，逐个解码为 26 token/s，投机解码为 43 token/s。其他请求不受影响。

**请求的字段：**

| 字段 | |
|---|---|
| `messages` | system（或 developer，当作 system）、user、assistant 和 tool 消息；消息的 content 是字符串，或 `text` 与 `image_url` 部分组成的列表 |
| `max_tokens` 或 `max_completion_tokens` | 回复最多多少个 token；不给时最多 512 个，或上下文剩下的长度 |
| `temperature`、`top_p`、`presence_penalty`、`frequency_penalty`、`logit_bias`、`seed`、`stop` | 与 OpenAI 的定义相同 |
| `top_k`、`min_p`、`repetition_penalty` | 见[采样](#采样) |
| `stream`、`stream_options: {"include_usage": true}` | server-sent events；`include_usage` 在最后一个分块里给出 token 数 |
| `tools` | OpenAI 格式的函数工具 |
| `response_format`、`grammar` | 结构化输出，见上 |
| `logprobs`、`top_logprobs` | 对数概率，见上 |
| `enable_thinking`，或 `chat_template_kwargs: {"enable_thinking": true}` | 开启思考 |

请求没给的采样字段（`temperature`、`top_p`、`top_k`、`min_p` 和三种惩罚）用服务端的默认值，即同名的选项。

**返回的内容：**

- 每个回复都带 `usage`，即 prompt 和回复各自的 token 数。
- `finish_reason` 是以下之一：
  - `stop`：模型结束了回复，或遇到了 `stop` 字符串；
  - `length`：回复写满了 `max_tokens`；
  - `tool_calls`：回复调用了工具。

**错误：**

- 下面这些请求在回复开始之前就得到 400：
  - `n` 大于 1；
  - 没有 `logprobs` 却给了 `top_logprobs`，或它大于 20；
  - `response_format` 不是 text、`json_object` 或带 schema 的 `json_schema`；
  - 解析不了的 `grammar`，或它和 `response_format` 一起给；
  - 语法和 `tools` 一起给；
  - prompt 和 `max_tokens` 装不进上下文；
  - `logit_bias` 里有词表以外的 token id；
  - 采样字段不是数字；
  - 不是 data: URL 的图像（http(s) URL、路径或 `image` 部件），或 data: URL 里没有可读的图像。
- 错误按 OpenAI 的格式返回：`{"error": {"message": "...", "type": "invalid_request_error"}}`。
- API key 不对时返回 401。

**一次一个请求，或几个一起**：默认其他请求排队等候。加 `--sequences N`（2 到 4）后，最多 N 个请求一起生成：新请求的 prompt 单独读入，之后每一步把各个请求的一个 token 一起送进模型，权重只读一遍。生成受内存带宽限制时，共用这次读取可以提高总吞吐量。只剩一个请求时仍走投机解码。

| 早期测试，RK3588S，默认调频，Qwen3.5-0.8B W8 | token/s |
|---|---:|
| 一个请求，投机解码 | 36 |
| 一个请求，每步一个 token | 28 |
| 2 / 3 / 4 个一起，合计 | 45 / 66 / 76 |
| 同时发出四个对话请求（含 prompt、一个要对数概率、一个带 JSON schema） | 57，逐个请求是 24 |

- 每个请求得到的回复与它单独请求时相同：greedy 时 token 完全一样。
- 每多一个序列多占一份上下文的内存：默认 8192 时约 180 MB。
- 不能与 `--front`（一个模型跨两块板）一起用。
- Python 里：`rcdl.llm.load(path, sequences=4)`，再 `rcdl.llm.batch.Batcher(model)`；它的 `submit(prompt_ids, **generate_ids 的参数)` 返回一个任务，`tokens()` 逐个给出回复的 token。
  `chat_ids` 给出的 id 自带图像，所以 prompt 可以提前很久做好再提交。

同一段对话的下一轮从上一轮回复之前保存的上下文接着算：只读入那次回复和新消息，不重读整段对话。几段对话轮流进行，或者共用同一个系统提示时，各自从保存的上下文接着算（`--prefix-cache`）。更多人同时使用见[多块板](#多块板)。

**作为开机启动的服务**，写入 `/etc/systemd/system/rcdl-llm.service`：

```ini
[Unit]
Description=RCDL language model server
After=network-online.target

[Service]
User=你的用户名
Environment=RCDL_LLM_API_KEY=change-me
ExecStart=/path/to/conda/envs/rcdl/bin/python -m rcdl.llm.serve /path/to/qwen3.5-0.8b-w8 --host 0.0.0.0 --port 8000
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

然后：

1. 运行 `sudo systemctl daemon-reload && sudo systemctl enable --now rcdl-llm`。
2. 用 `journalctl -u rcdl-llm` 查看它的输出。

这个用户必须在 `video` 和 `render` 组里。`ExecStart` 直接用环境里的 Python，不需要先激活环境。

## 接入语音助手

运行 `examples/voice_assistant.py --llm models/qwen3.5-0.8b-w8`。

- **模型回答什么**：不匹配任何指令的话。模型用一两句话回答，再由语音合成说出来。
- **对话历史**：在会话内保留。
- **其余照旧**：唤醒词、端点检测、识别和合成，全部在 NPU 上。
- **尽早开口**：系统提示在启动时喂一次。回复按句说出，模型写完一句就合成一句。

早期测试中，从一句 1.1 秒的请求说完到第一段音频，默认调频下耗时 1.84 秒，固定频率下为 1.42 秒。下表分解默认调频下的耗时。

| 环节 | 耗时 |
|---|---:|
| 端点检测确认说完 | 0.21 s |
| 识别 | 639 ms |
| 回复的第一句 | 719 ms |
| 合成 | 271 ms |

这次测试里，生成第一句话用时最长。即使请求很短，识别器也要读满 24 秒的窗口，这一步用了 639 ms。

## C++ 与命令行工具

**模型**（`include/rcdl/llm/model.h`）：

- `rcdl::llm::Model::load(dir, options)` 加载模型。
- `feed(ids, n)` 返回最后一个 token 之后的 logits；`feedAll` 写出每个 token 之后的。
- `reset()`、`position()`、`save()` 和 `restore()` 管理上下文；`timing()` 给出时间都花在了哪里。

**采样器**（`include/rcdl/llm/sampler.h`）负责选出下一个 token，支持 temperature、top-k、top-p、min-p、typical-p，重复、频率和存在惩罚，以及 logit bias。

**分词与对话模板**（不需要 Python）：

- `include/rcdl/llm/tokenizer.h`：`rcdl::llm::Tokenizer::load(path)` 读一个 Hugging Face
  `tokenizer.json`，`loadModel(dir)` 读模型目录里 `model.json` 指定的那个。`encode(text)`（与
  Python 的 `Model.encode` 相同，不加特殊 token）、`decode(ids)`。支持 RCDL 转换出的各模型族用到的
  管线：ByteLevel BPE（Qwen3.5、Qwen3、LFM3、MiniCPM5、Spark 的 GPT 式 Split 正则、MiniCPM5 的
  数字 / Digits 切分、Spark 的中日韩文字 / 标点切分、LFM3 的 `ignore_merges`）、Metaspace 与
  byte-fallback BPE（PaddleOCR-VL 的 ERNIE、Nanbeige）、NFC 归一化、added tokens（特殊与非特殊）。
- `include/rcdl/llm/chat_format.h`：`rcdl::llm::ChatFormat::loadModel(dir)` 按 `model.json` 的
  `tokenizer.chat_dialect` 渲染对话（qwen3.5、qwen3、qwen2.5、qwen3-instruct、lfm3、paddleocr_vl、
  minicpm、nanbeige、spark，空为 ChatML），支持 system/developer/user/assistant/tool 消息、思考模式
  与工具（渲染结果与 `_chatfmt.py` 逐字节一致）。
- `include/rcdl/llm/vision.h`：`rcdl::llm::VisionEncoder::load(model_dir)` 读 `model.json` 的
  `vision` 块，准备图像并用 `rcdl::Engine` 跑 `.rnpu` 视觉编码器，返回 `Model::feedMixed` 与
  `Model::encode` 所需的图像行与旋转位置（支持 Qwen3.5 与 StartLux-Decision 的 ViT）。Qwen3-VL 可用 `embedWithDeepStack` 和
  `feedMixedDeepStack` 按层传入额外的图像特征。

模型本身只处理 token id；构建自己的程序时用上面这两个类做文本接口即可。CMake 用
`find_package(rcdl)` 找到这个库（见 [INSTALL.zh.md](INSTALL.zh.md)）。

### rcdl-cli：不用 Python

`rcdl-cli` 在命令行里和模型对话，类似 llama.cpp 的 `llama-cli`。它随 C++ 包安装，不需要 Python；从源码构建时
`cmake --install` 也会装上（`-DRCDL_BUILD_CLI=OFF` 则不构建）。

```bash
conda install -c https://mirrors.ruis.ai/conda -c conda-forge librcdl
rcdl-cli --version
rcdl-cli -m qwen3.5-0.8b-w8                       # 多轮对话；加 -p "……" 只问一个问题
```

`-m` 后面是模型目录，也就是有 `model.json` 的那个（[下载现成的](#快速上手)或自己转换）。目录不是模型、选项超出范围、
没有权限打开 NPU 时，它会说明原因，并以 1 退出（选项写错时是 2）。更多用法：

```bash
rcdl-cli -m qwen3.5-0.8b-w8 -p "用两句话介绍一下长江。"        # 单轮对话（流式输出）
rcdl-cli -m qwen3.5-0.8b-w8 -i                                # 交互式多轮（/exit 退出，/reset 清空）
rcdl-cli -m qwen3.5-0.8b-w8 -s "You are a poet." -p "写一首诗" -n 128 --temp 0.7 --top-p 0.9
rcdl-cli -m qwen3.5-0.8b-w8 --raw -p "The capital of France is"   # 纯补全，不加对话模板
rcdl-cli -m qwen3.5-0.8b-w8 -p "你好" --show-prompt --tokenize      # 只看渲染出的 prompt / token id（不加载模型）
rcdl-cli -m qwen3.5-0.8b-w8 --image data/images/bus.jpg -p "描述这张图片。"  # 看图（Qwen3.5 的视觉编码器）
```

`--image PATH`（可重复，放在 `-p` 之前）给视觉模型喂图：图像经 `VisionEncoder`
（`include/rcdl/llm/vision.h`：smart_resize、PIL 同样的 bicubic 缩放、补丁/位置/旋转表、NPU 视觉编码器
`.rnpu`，返回语言模型的图像行），再由 `Model::feedMixed` 与文本一起喂入。JPEG 用板子的硬件解码器
（`rcdl::JpegDecoder`，只支持 baseline，需要构建时启用 MPP）；PNG（非隔行；8 位 RGB / 灰度+alpha / RGBA，
以及 1、2、4、8 位灰度或调色板）需要构建时有 zlib，PPM P6 始终可读；一张图最多 6400 万像素
（`include/rcdl/llm/image.h`）。`VisionEncoder`
支持 Qwen3.5、StartLux-Decision 和 Qwen3-VL 的视觉编码器。LFM3-VL 与 PaddleOCR-VL 的多段编码器暂时仍只能用
Python 的 `rcdl.llm.vision`。仓库的 `data/images/` 有测试图（`bus.jpg`、`bird.jpg`、`zidane.jpg`、
`doc_page.jpg` 等）。

默认贪心（`--temp 0`）、关思考（`--think` 打开）；`-n/--predict -1` 生成到 EOS 或上下文满；
`--top-k`、`--min-p`、`--repeat-penalty`、`--repeat-last-n`、`--presence-penalty`、
`--frequency-penalty`、`--seed` 是采样参数；`-c/--ctx-size`、`-t/--threads`、`--chunk`、`--core`、
`--no-spec`、`--no-overlap`、`--cpu-attention`、`--front HOST:PORT` 对应 `LoadOptions`；回复写到
stdout，加载信息、耗时统计（`--no-stats` 关闭）和 `-v` 的 prompt 预览写到 stderr。`rcdl-cli --help`
列出全部选项。

### StartLux-Decision v1.1

[下载纯文本决策模型](https://huggingface.co/ruisv/rcdl-startlux-decision)（CC BY-NC 4.0，仅限非商业用途）。
0.8B 和 2B 是 Instant 版，4B 是 AutoThink 版。预转换目录只接收文本和 JSON，下面的图像示例需要另行挂载视觉编码器。
从源码仓库运行下载脚本时要写出模型名。

```bash
hf download ruisv/rcdl-startlux-decision --include "startlux-decision-v1.1-0.8b-instant-w8/*" --local-dir .
```

**StartLux-Decision 模型**（`include/rcdl/llm/startlux.h`）：`rcdl::llm::StartLuxDecider::load(dir, options)`
加载转换好的 StartLux 目录，`decide(request_json)` 回答一个 `/v1/systemone` 请求 —— 一段 state、若干个有名字
的 `choice` / `noul`（是/否）/ `score` 问题，以及 `allow_none`、`none_check`、`think_mode`、`gate`、`mix`、
`think_budget` 等控制项 —— 提示格式、字母读出、超过 26 个选项的淘汰赛和回答 JSON 都与 StartLuxLabs 的
参考实现一致。答案取自提示后面选项字母的 logits（`Model::encode` + `Model::tokenLogits`），不是生成出来的
文本。Instant 目录（0.8B、2B）的全局注意力层以双向注意力读 prompt（`Model::encode` 的 state `-2`；线性
注意力与短卷积层仍保持因果）；AutoThink 目录（4B）因果读取，第一次读出不确信时先写一段思考、再读一次字母，
并把两次读出混合。自我重复的思考会在参考实现截断的地方截断。`convert.py` 会把 `decision_config.json` 复制到转换目录，并在 `model.json` 的 `decision`
块里记录 prompt 注意力方式。转换目录也可以附带视觉编码器（Qwen3.5 的 ViT，用 `python -m rcdl.llm.vision attach`
挂接）；此时请求可以带图片，见下文。

**许可证：CC BY-NC 4.0，不是 Apache-2.0。** StartLux-Decision 模型属于 StartLux Labs，只能用于非商业用途，并须署名；
商用要向 StartLux Labs 另取许可。权重由 RCDL 转换并量化，StartLux Labs 没有参与制作或审核。RCDL 本身是 Apache-2.0。

### Sage-Decision-1.5

**Sage-Decision-1.5 模型**（`include/rcdl/llm/sage.h`）：`rcdl::llm::SageDecider::load(dir, options)` 加载转换好的
Sage-Decision-1.5 目录，`decide(request_json)` 回答一个请求（`state`、有名字的 `choice` / `noul` / `score` 问题、
可选的 `images`），提示格式、答案符号词表（A-Z、a-z、0-9 及单 token 的中文字符，共 1,203 个）、温度校准和
回答 JSON 都与上海人工智能实验室参考实现 `inference.py` 一致。所有字段在同一个提示里读出：state、决策 schema
和一段每字段一个 `<decision>` 标记的 assistant JSON 骨架；全注意力层以非因果方式读提示（`Model::encode` 的
state `-2`；Gated DeltaNet 层保持因果），每个字段的概率是各字段标记前一位的隐藏状态在各候选符号 logits 上的
softmax。`convert.py` 读取 checkpoint 的 `config.json`（`sage_decision_attention`）和 `inference.py`（模型名、
拟合温度、提示词、标记），并记录在 `model.json` 的 `decision` 块里。目录也可以附带视觉编码器（Qwen3.5 的
ViT，用 `python -m rcdl.llm.vision attach` 挂接）。转换目录保留原模型的 Apache-2.0 `LICENSE`，若有 `LICENSE-QWEN` 也会一并复制。

### Qwen-Audio-3.1-Jev-Tiny

**Qwen-Audio-3.1-Jev-Tiny 模型**（`include/rcdl/llm/jev.h`）：`rcdl::llm::JevDecider::load(dir, options)` 加载转换好的
Qwen-Audio-Jev-Tiny 目录，`decide(request_json)` 回答一个音频决策请求：可以是 SDK 的简单请求（`task`、`question`、
`criteria`、一段或两段 `audio` 路径，以及可选的 `question_id`、`audio_roles`、`score_values`），也可以是
Transformers 决策 pipeline 的请求（`state`、`assets`、`questions`）。Whisper log-mel 前端（16 kHz、400 点 FFT、
跳长 160、128 mel）、音频编码器与适配器（5 层 Qwen3 注意力/MLP 和 4 倍线性下采样）以及决策头都在 CPU 上以 float32
运行；Qwen3.5 文本主干在 NPU 上运行，音频行替代 `<|audio_start|>..<|audio_end|>` 之间的占位 token，在 `<decide>`
位置读取决策头（`Model::encode`，`load_head=false`）。答案概率取决策头前 N 个 logits 的 softmax，`noul` 取单 logit
的 sigmoid，与 `protocol.py` 一致。音频文件用 FFmpeg 解码（请求文件里的相对路径相对于请求文件目录解析）；pipeline
请求还接受内联 base64 音频。暂不支持流式（`streaming: true`）。`convert.py` 把音频编码器、适配器、决策头（w8
时转到旋转后的残差基）与 mel 滤波器写入 `audio.safetensors`，配置写入 `model.json` 的 `audio` 块；转换目录沿用
checkpoint 的 [CC BY-NC-SA 4.0 许可证](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/blob/7337ca43a6a2337867b87cf7c4c772e35d00a4bc/LICENSE)。

### 用命令行做决策

`rcdl-cli --decide` 按目录选用：StartLux 用 `StartLuxDecider`，Sage-Decision-1.5 用 `SageDecider`，
Qwen-Audio-3.1-Jev-Tiny 用 `JevDecider`。

```bash
rcdl-cli -m sage-decision-1.5-0.8b-w8 --decide request.json
```

```bash
rcdl-cli -m qwen-audio-3.1-jev-tiny-w8 --decide audio_request.json
```

```bash
rcdl-cli -m startlux-decision-v1.1-0.8b-instant-w8 --decide request.json
rcdl-cli -m startlux-decision-v1.1-4b-autothink-w8 --space-split 12 --decide request.json
```

`--decide FILE` 读入请求 JSON（`FILE`，或 `-` 表示 stdin），输出回答 JSON（`answers`、`usage`、`model`）；
不能与 `-p` / `-i` / `--image` / `--raw` / `--show-prompt` 同时使用（图片放在请求 JSON 里）。`--space-split L`
把第 L 层及之后的层放到第二个 NPU 地址空间，用于权重放不进一个地址空间的模型：加载 4B 时如果报内存分配失败，
先试层数的一半。请求示例：

```json
{
  "state": {"ticket": "I was charged twice for order #4411 and the app still shows it as unpaid."},
  "questions": {
    "team": {"type": "choice", "instructions": "Which team should handle this ticket?",
             "criteria": {"billing": "Payments and refunds", "shipping": "Delivery", "technical": "App and login"}},
    "urgent": {"type": "noul", "instructions": "Should this ticket be answered today?"},
    "severity": {"type": "score", "instructions": "How severe is the impact?",
                 "criteria": ["cosmetic", "annoying", "blocks the customer"]}
  }
}
```

**图片**。带视觉编码器的目录，请求可在 `"images"` 里带最多 8 张图片：base64 字符串或 data URI，格式支持
JPEG（baseline；MPP 构建下由 VPU 解码）、PNG（非隔行：8 位 RGB / 灰度+alpha / RGBA，以及 1、2、4、8 位
灰度或调色板）或 PPM P6。state 里的 `<image>` 标记按顺序放置图片（JSON state 的字符串里也可以有标记）；
没有标记时图片放在最前面（多张时写成 `Image 1: ...` 各行），空一行后接 state。每个问题都会读全部图片，
每张图每个请求只编码一次；`usage.input_tokens` 计入图片行。每张图保持宽高比缩放到 65,536 到编码器的
`max_pixels` 之间（2048 patch 编码器为 524,288，最多 512 行）。没有视觉编码器的目录会拒绝带图的请求
（`this model folder has no vision tower: it reads text only`）：

```bash
rcdl-cli -m startlux-decision-v1.1-0.8b-instant-w8 --decide request-with-images.json
```

### Unlimited-SVG

**Unlimited-SVG**（`include/rcdl/llm/unlimited_svg.h`）：`rcdl::llm::UnlimitedSvgGenerator::load(dir, threads)` 加载转换好的
`baidu/Unlimited-SVG` 目录，`generate(image_path, prompt, max_new_tokens, max_context, on_text)` 把一张图片转成 SVG 文本。
它是 NPU/CPU 混合运行时：
- **NPU 视觉**（`vision_npu/`，49 个图、约 790 MB、float16）：目录有资源且板端有 RK3588 NPU 时（默认），每个 SAM 块的
  LayerNorm1 + qkv 投影（`pre`）与投影 + 残差 + LayerNorm2 + MLP（`post`）、全部 24 层 CLIP ViT-L/14（含注意力）以及
  projector 都在 NPU 上运行。
- **NPU 文本 prefill**（`text_npu/`，36 个图、约 350 MB、float16）：注意力的 qkv 与 o 投影（12 层）、11 层 shared experts
  的 MLP、第 0 层 dense MLP 按固定 276 token 分块在 NPU 上运行（更短 prompt 零填充，更长 prompt 分块）；这些图放在 NPU
  地址空间 1，因为视觉图已占用地址空间 0 的大部分。
- **CPU：** 图像 patch 提取、带相对位置偏置的 SAM window/global 注意力、SAM neck、分词、文本 RMSNorm/RoPE/注意力/KV cache、
  MoE router/top-6 与路由专家、decode 的 int8 点积 GEMV 以及 `lm_head`。动态 top-6 MoE 路由和逐 token int8 GEMV decode
  留在 CPU，因为静态 `.rnpu` 图执行方式不覆盖这些数据相关形状。没有 `vision_npu`/`text_npu` 资源、机器没有 RK NPU，或
  设置 `RCDL_UNLIMITED_SVG_CPU=1` 时，回退到完整的 float32 CPU 视觉 + CPU 文本路径；`RCDL_UNLIMITED_SVG_TEXT_CPU=1`
  保留 NPU 视觉图但让文本 prefill 在 CPU 上运行。`usingNpuVision()` / `usingNpuText()` 可查询当前模式，`rcdl-cli` 在
  stderr 分别显示视觉和文本预填使用的后端，指定 `--no-stats` 可关闭这行输出。

视觉预处理把图片 pad 到 1024x1024（双三次缩放、灰底 127）。SAM ViT-B 12 层（除第 2/5/8/11 层为全局注意力外均为 window 14
注意力，带相对位置偏置）、CLIP ViT-L/14 24 层、线性 projector 得到 273 行图像 embedding（16x16 个 token，每行末尾加
`image_newline`，最后加 `view_separator`）。12 层 DeepSeek-V2 风格文本模型（标准 MHA 10 头×128、RoPE theta 10000、第 0 层
dense MLP 隐层 6848，其余 11 层为 64 路由专家 top-6 隐层 896 + 2 共享专家隐层 1792）在 `<image>`（token id 128815）位置
读入图像行，并贪心解码到 eos id 1。文本线性层权重按输出通道 int8 量化：prefill 有 NPU fp16 图时用 NPU 图（否则用反量化
float32 权重的 `sgemm`），decode 用 int8 点积 GEMV（每 token int8 激活）；embedding 与 MoE router gate 保持 bfloat16。
`convert.py` 写出 `text.safetensors`（int8/float32/BF16）、`vision.safetensors`（BF16）以及 `model.json` 的
`unlimited_svg` 块，并复制 tokenizer（方言 `deepseek`；`tokenizer.cc` 支持 DeepSeek 的 Split 正则）和
[MIT 许可证](https://huggingface.co/baidu/Unlimited-SVG/blob/63a509cb38ff64917dbc76662bf2fdf4856e47b2/LICENSE)。prompt 中 `<image>` 之后的文本原样分词，`-p "SVG:"` 与 `-p "<image> SVG:"` 都对应模型的 ` SVG:`。
`rcdl-cli` 默认预留 4096 个输出 token。提示与输出合计不能超过 `--ctx-size`（最大 32768）。可以用 `-n` 指定较小的值，或用 `-n -1` 生成到结束标记或上下文上限。

以下数据来自[贡献者](https://github.com/ruisv/rcdl/pull/17)在 RK3588 上使用 4 线程和 1024×1024 输入的测量。
启用两组 NPU 图后的加载约 4.2 s（视觉约 3.5 s 打开 49 个图，文本约 0.7 s 在地址空间 1
打开 36 个图），视觉约 6.7 s（NPU SAM pre/post 1.2 s、NPU CLIP 0.27 s、CPU SAM 注意力 5.0 s、neck 0.12 s），prefill
约 4.2 s（CPU prefill 时约 5.2 s），decode 约 40-44 ms/token。`shapes.ppm` 示例（276 token prompt，生成 200 token）CLI
总耗时约 25.1 s（生成阶段约 18.9 s）；1024x1024 房子/太阳/文字场景（生成 342 token）总耗时约 32.0 s（生成约 25.8 s）。
纯 CPU 路径在 `shapes.ppm` 上总耗时约 31.6 s。NPU float16 视觉/prefill 的数值与 CPU 路径略有差异（仍是包含相同元素的
有效 SVG）。其他尺寸图片按参考处理器缩放/pad；离 1024x1024 较远的输入会丢细节，可能生成不准确的图形。

```bash
# 转换 checkpoint（这里源目录为 models/baidu/Unlimited-SVG）
python python/rcdl/llm/convert.py models/baidu/Unlimited-SVG rcdl-unlimited-svg-w8 --precision w8 --source baidu/Unlimited-SVG

# 生成 NPU 图（需要 torch、onnx、onnxruntime、safetensors；不依赖板子；PC 上约 2 分钟）
python python/rcdl/llm/unlimited_svg_npu.py export-vision rcdl-unlimited-svg-w8 --image sample.png --jobs 4
python python/rcdl/llm/unlimited_svg_npu.py export-text rcdl-unlimited-svg-w8 --jobs 4
# （--samples-dir DIR 可提供有代表性的 prefill 激活 xnorm_XX.bin/mix_XX.bin/postnorm_XX.bin；
#   否则用确定性正态样本设定 fp16 范围）

# 板端把图片转成 SVG（PNG/JPEG/PPM P6；PNG 需要带 zlib 的构建，PPM 一定可用）
rcdl-cli -m rcdl-unlimited-svg-w8 --image shapes.png -p "SVG:" -n 300 --ctx-size 1024 > shapes.svg

# 仅关闭文本 prefill NPU 图，或关闭全部 NPU 图
RCDL_UNLIMITED_SVG_TEXT_CPU=1 rcdl-cli -m rcdl-unlimited-svg-w8 --image shapes.png -p "SVG:" -n 300 --ctx-size 1024
RCDL_UNLIMITED_SVG_CPU=1 rcdl-cli -m rcdl-unlimited-svg-w8 --image shapes.png -p "SVG:" -n 300 --ctx-size 1024

# C++ API: auto gen = rcdl::llm::UnlimitedSvgGenerator::load(dir, 4);
#          bool npu_vision = gen.usingNpuVision(), npu_text = gen.usingNpuText();
#          std::string svg = gen.generate("shapes.png", "SVG:", 300, 1024, [](const std::string& piece) { ... });
```

### MiniCPM5-2B W8

[下载 MiniCPM5-2B 的 W8 模型](https://huggingface.co/ruisv/rcdl-minicpm5)（约 2.53 GB），可在 RK3588 或 RK3588S 上用 RCDL 0.14.0 或更新版本运行。按[快速上手](#快速上手)安装依赖后，在同一目录运行下面的命令。

```bash
hf download ruisv/rcdl-minicpm5 --include "minicpm5-2b-w8/*" --local-dir .
rcdl-cli -m minicpm5-2b-w8 --space-split 21 -i
```

输入 `/exit` 退出对话。接入本机的 OpenAI 兼容客户端时，在终端运行下方服务，将客户端地址设为 `http://127.0.0.1:8000/v1`，模型名设为 `minicpm5-2b-w8`。工具调用在 `message.tool_calls` 中返回，由应用检查参数并执行。

```bash
python -m rcdl.llm.serve minicpm5-2b-w8 --host 127.0.0.1 --port 8000 --max-context 8192 --space-split 21
```

长输入请保留 `--space-split 21`（Python 用 `address_space_split=21`）。在 RK3588S 上一次输入 8,192 个 token 时，单个 NPU 地址空间分配失败，拆成两个地址空间后通过。实际使用时还要给回复留出空间。

### 转换其他文本模型

**其他 dense 模型族**（用同一个 `convert.py` 转换，目前均为纯文本）：

- **MiniCPM5-2B**（`LlamaForCausalLM`，方言 `minicpm`）：Llama 式 dense 模型（42 层、GQA、
  130,560 词表的字节级 BPE），使用 MiniCPM5 的 ChatML 式模板：BOS、空的闭合 think 块和
  `<function name=...><param ...>` 形式的工具调用。
- **Nanbeige4.3-3B**（`NanbeigeForCausalLM`，方言 `nanbeige`）：dense 模型，22 个物理层循环执行
  `num_loops = 2` 次，每轮之间做最终 RMSNorm。转换后的 `model.json` 记录 `"layers": 22,
  "loops": 2`；引擎共享物理层权重，为每个逻辑层保留独立的 KV cache（共 44 份），并在两轮之间
  应用最终 norm。模板带有默认的南北阁 system prompt 和始终出现的 `<think>` 块。
  这个模型我们不提供转换好的目录，需要自己转换：我们的 W8 版本没有达到精度要求（下一个 token
  与 fp32 模型相同的比例为 94.5%，要求 95.8%）。
- **Spark-X2.6-4B**（`Spark2_5ForCausalLM`，方言 `spark`）：512 token 滑动窗口注意力与全注意力
  混合的 dense 模型，按层类型使用不同的 RoPE（全注意力层 25% 部分旋转），每头一个 sigmoid 输出门，
  MLP 使用 GELU。模板用 `<｜start▁of▁sentence｜>` 包裹对话轮次，角色标记为 `<|System|>`、
  `<|User|>`、`<|Bot|>` 和 `<|Tool|>`。

**仅 0.14.0 版**：Spark 的滑动窗口在超过 512 个 token 后可能给出错误结果。之后的版本已修复，已转换的模型文件夹可以继续使用。

```bash
# 这两个写明是 Apache-2.0，但没有带 LICENSE 文件：要给出许可证全文（https://www.apache.org/licenses/LICENSE-2.0.txt）
python python/rcdl/llm/convert.py MiniCPM5-2B minicpm5-2b-w8 --precision w8 --license LICENSE-2.0.txt
python python/rcdl/llm/convert.py Nanbeige4.3-3B nanbeige4.3-3b-w8 --precision w8 --license LICENSE-2.0.txt
python python/rcdl/llm/convert.py Spark-X2.6-4B spark-x2.6-4b-w8 --precision w8
rcdl-cli -m minicpm5-2b-w8 -p "用两句话介绍一下长江。"
rcdl-cli -m nanbeige4.3-3b-w8 -p "用两句话介绍一下长江。"
rcdl-cli -m spark-x2.6-4b-w8 -p "用两句话介绍一下长江。"
```

Nanbeige4.3-3B 与 Spark-X2.6-4B 的权重超过 4 GB，大于一个 NPU 地址空间：加载时如果报内存分配失败，把后面的层放进
第二个地址空间，这里和 `rcdl.llm.serve` 用 `--space-split L`，Python 里用 `address_space_split=L`。先试层数的一半，
两边都要放得进各自的地址空间。这些模型都由原始 Hugging Face checkpoint 直接转换；Qwen3.5 与 StartLux-Decision 带 C++ 视觉编码器
（[`VisionEncoder`](#c-与命令行工具)），上面的其他模型族只支持文本。

`llm_run`（随示例程序一起构建）在 token id 上运行转换好的模型，用于评测：

```bash
llm_run qwen3.5-0.8b-w8 bench --prompt 512 --tokens 64      # prompt 与生成速度
llm_run qwen3.5-0.8b-w8 greedy 248045,846,198,... --tokens 64
llm_run qwen3.5-0.8b-w8 ppl windows.npy --out nll.npy      # 在 int32 [n, L] 窗口上算困惑度
llm_run qwen3.5-0.8b-w8 mc tasks.txt                        # 按选项的 logits 做选择题
```

## 与视觉模型共用 NPU

语言模型的每一步是一百来个很短的 NPU 作业，三个核一起跑。旁边如果有视觉模型在任意一个核上连续推理，这些作业每个都要排在视觉模型的作业后面。
早期测试中，yolo11n 占一个核时，`w8` 的生成速度从 28.6 降到 8.0 token/s（固定频率）。

应当给它们各自的核。`load(..., npu_core=0)` 让语言模型只在核 0 上运行（C++ 中为 `LoadOptions::npu_core`，`llm_run` 中为 `--core 0`）。

| 情形 | 语言模型 | yolo11n |
|---|---|---|
| 各自单独运行（语言模型在核 0） | 12.8 token/s，投机解码 21.9 | 132 帧/s |
| 一起运行：语言模型在核 0，yolo11n 在核 1、2 | 9.4–11.2 token/s | 124 帧/s |

单核与三核生成的 token 相同。

## 多块板

同一个网络里的几块板可以用三种方式分担工作。前两种不改变模型本身，第三种把一个模型放在两块板上跑。

| 场景 | 做法 | 效果 |
|---|---|---|
| 几个人同时和模型对话 | 每块板各跑一个完整的模型，前面放一个[分发服务](#几块板前面的分发服务) | 每块板独立回答一个用户 |
| 语言模型旁边还有语音或视觉模型 | [语言模型单独放一块板](#语言模型单独放一块板) | 两边不再互相等对方的 NPU 作业 |
| 一个人的长 prompt | [一个模型跑在两块板上](#一个模型跑在两块板上) | 两块板可同时处理长 prompt 的不同分块 |

这组早期测试通过千兆以太网交换机连接 RK3588S 和 RK3588，运行 Qwen3.5-0.8B `w8`。除另有说明外，两块板均使用固定频率。
命令里的 `board-a`、`board-b` 代表板子的主机名或地址。

### 几块板前面的分发服务

每块板都提供模型服务，前面放一个统一的地址：

```bash
# 每块板上
python -m rcdl.llm.serve models/qwen3.5-0.8b-w8 --host 0.0.0.0 --port 8000

# 其中一块板上。（分发服务只用 Python 标准库：在没有安装 RCDL 的机器上，把包里的 rcdl/llm/router.py
# 拷过去，用同样的参数运行 `python router.py`。）
python -m rcdl.llm.router --backend http://board-a:8000 --backend http://board-b:8000 \
    --host 0.0.0.0 --port 8080
```

客户端像访问一块板那样访问 `http://分发服务:8080/v1`：端点相同，`Authorization` 头相同（分发服务原样转给板子）。

- **一段对话留在同一块板上**。它的下一轮会回到回答上一轮的那块板，那里还保存着它的上下文，只需读入新消息。
- **新对话交给手头请求最少的板子**，所以两块板可以同时回答两个人。
- **连不上的板子会被跳过** `--retry-after` 秒（默认 10），它的请求改发给别的板子；它上面的对话在别处从头开始。已经开始回传的回复不会重来。
  `GET /health` 报告每块板的状态。

| | 总 token/s |
|---|---:|
| 一块板，一段对话 | 32.9 |
| 一块板，两段对话同时来（第二段排队） | 32.1 |
| 两块板经分发服务，两段对话同时来 | 65.3 |

得到的文本与直接访问板子时相同。一段 950 个 token 的对话，下一轮在 0.25 s 后开始回答，经分发服务与直连一样。

### 语言模型单独放一块板

语音、视觉模型与语言模型在同一块板上运行时，语言模型的 NPU 作业要排队（见[与视觉模型共用 NPU](#与视觉模型共用-npu)）。
有第二块板时，把语言模型放到那块板上提供服务，通过网络访问：

```bash
# 语言模型所在的板子
python -m rcdl.llm.serve models/qwen3.5-0.8b-w8 --host 0.0.0.0 --port 8000

# 接麦克风的板子
python examples/voice_assistant.py --llm http://board-a:8000
```

在自己的代码里，`rcdl.llm.client` 是访问这种服务的小客户端（只用标准库）：

```python
from rcdl.llm import client

for piece in client.stream_chat("http://board-a:8000", messages, max_tokens=80):
    print(piece, end="", flush=True)
text = client.chat("http://board-a:8000", messages)
```

请求的其他字段直接作为关键字传入（`temperature`、`stop`、`enable_thinking` 等）；`api_key=` 发送密钥。
服务拒绝请求或连不上时抛出 `client.ServerError`。

同一块板上不停地合成语音时，生成速度从 29.7 降到 18.3 token/s（默认调频）；语言模型单独一块板时速度不受影响。

### 一个模型跑在两块板上

一块板（前段板）运行模型的前几层，另一块板运行其余各层和其他一切：prompt 交给它，文本从它出来。两块板都要有同一个模型目录。

```bash
# 前段板
python -m rcdl.llm.front models/qwen3.5-0.8b-w8 --port 8001

# 另一块板：任选其一
python -m rcdl.llm.serve models/qwen3.5-0.8b-w8 --front board-a:8001 --host 0.0.0.0
python -c 'import rcdl.llm; m = rcdl.llm.load("models/qwen3.5-0.8b-w8", front="board-a:8001"); print(m.chat([{"role": "user", "content": "你好！"}]))'
llm_run models/qwen3.5-0.8b-w8 bench --prompt 8000 --front board-a:8001
```

（C++：前段板用 `LoadOptions::front_layers` 和 `Model::serveFront()`，另一块板用 `LoadOptions::front`；
`llm_run MODEL_DIR front --front-layers 12` 是不需要 Python 的前段板。）

**结果与一块板逐位相同**：logits 相同，投机解码的 token 相同，同一个随机种子的文本相同。测试会检查这一点。

**它的用处是长 prompt**。prompt 的各块同时在两块板上运行，每一块先过前段板的各层，再过另一块板的各层：

| | 一块板 | 两块板 |
|---|---:|---:|
| 2048 个 token 的 prompt | 3.9 s | 2.1 s |
| 8000 个 token 的 prompt | 17.3 s | 8.9 s |
| 逐 token 生成 | 29.3 token/s | 28.7 token/s |
| 投机解码生成 | 40.9 token/s | 40.9 token/s |

**它不能让生成变快**。生成的每个 token 先过一块板的各层，再过另一块板的各层，用时与一块板相同，另加网络上的约 0.25 ms。
几个人同时用时，两块板各跑完整模型、前面放分发服务效果更好：生成也翻倍。

**默认调频下，两块板上的生成比一块板慢**，除非把时钟保持住：见[下一节](#一个模型跑在两块板上时的时钟)。

需要知道的事：

- **每块板只把自己那几层的权重放进 NPU 内存**。前段板的 `--layers N` 决定它运行几层（默认一半），另一块板连接时得知。
- **先启动前段板**；另一块板在加载模型时连接它。前段板的 `--max-context` 不能小于另一块板的。
- **一块前段板同一时间只为一块板服务**，第二块板来连接会立即被拒绝。
- **前段板断开时**，正在进行的请求失败，错误信息里写明是前段板（front board），服务会把这个错误返回给客户端。
  下一个请求会重新连接，并从空的上下文开始（保存的上下文有一部分在前段板上）。如果它仍然连不上，那个请求同样失败。
- **连接**是单独一个端口上的普通 TCP，没有认证也没有加密。只在可信的网络里使用，不要把这个端口暴露出去。
- **网络**在千兆以太网上不是瓶颈：一个 token 4 KB，prompt 的一块 256 KB，两种情况下都不到用时的 2%。Wi-Fi 也能用，但每个 token 都要加上它的延迟。

### 一个模型跑在两块板上时的时钟

板子在默认调频下，空闲时会降低 CPU、内存和 NPU 的时钟。一个模型在两块板上生成时，每块板都有大约一半时间在等对方处理这个 token，
调频策略把这段时间当作空闲，于是生成比一块板慢——一块板生成时一直在忙，时钟自己就保持在高位。读 prompt 不受影响：两块板都一直在忙。

| 生成速度（token/s） | 逐 token | 投机解码 |
|---|---:|---:|
| 一块板，默认调频 | 29.2 | 36.1 |
| 两块板，默认调频 | 19.1 | 26.8 |
| 两块板，都把 CPU 调频策略设为 `performance` | 26.4 | 34.9 |
| 两块板，都保持 CPU、内存和 NPU 的时钟 | 28.7 | 40.9 |

RCDL 不会自己去改板子的调频策略：保持时钟意味着板子空闲时也多耗电、多发热，这应当由你决定。要保持时钟，在**两块板**上都执行：

```bash
# CPU：performance 策略（影响最大的一项）
for p in /sys/devices/system/cpu/cpufreq/policy*; do
  echo performance | sudo tee $p/scaling_governor
done
# 内存（DDR）和 NPU：把它们可选的最低频率提到最高
cat /sys/class/devfreq/dmc/max_freq | sudo tee /sys/class/devfreq/dmc/min_freq
NPU=$(ls -d /sys/class/devfreq/*.npu)
cat $NPU/max_freq | sudo tee $NPU/min_freq
```

查看现在的设置，以及板子此刻的状态：

```bash
cat /sys/devices/system/cpu/cpufreq/policy*/scaling_governor
cat /sys/class/devfreq/dmc/min_freq /sys/class/devfreq/dmc/cur_freq
```

恢复默认时，把原来的值写回去（重启也会恢复）：

```bash
for p in /sys/devices/system/cpu/cpufreq/policy*; do
  echo schedutil | sudo tee $p/scaling_governor     # 或者第一条命令之前显示的那个策略
done
cat /sys/class/devfreq/dmc/available_frequencies     # 第一个是最低的
echo 528000000 | sudo tee /sys/class/devfreq/dmc/min_freq
echo 300000000 | sudo tee $NPU/min_freq
```

不同内核里这些名字会有出入：没有 `/sys/class/devfreq/dmc` 说明内核不调节内存时钟，不需要处理；
板子支持哪些调频策略写在 `scaling_available_governors` 里。

如果只想在服务运行期间保持时钟，可以让它的 systemd 单元负责设置和恢复（下面是前段板的；另一块板的相同，换成自己的 `ExecStart`）：

```ini
[Unit]
Description=RCDL language model, front board
After=network-online.target

[Service]
User=rcdl
# "+"：这几行以 root 身份执行
ExecStartPre=+/bin/sh -c 'for p in /sys/devices/system/cpu/cpufreq/policy*; do echo performance > $p/scaling_governor; done'
ExecStartPre=+/bin/sh -c 'cat /sys/class/devfreq/dmc/max_freq > /sys/class/devfreq/dmc/min_freq'
ExecStart=/opt/conda/envs/rcdl/bin/python -m rcdl.llm.front /opt/models/qwen3.5-0.8b-w8 --port 8001
ExecStopPost=+/bin/sh -c 'for p in /sys/devices/system/cpu/cpufreq/policy*; do echo schedutil > $p/scaling_governor; done'
ExecStopPost=+/bin/sh -c 'echo 528000000 > /sys/class/devfreq/dmc/min_freq'
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

如果更在意功耗，可以保留默认调频。在这组早期测试中，分两块板运行仍能缩短长 prompt 的预填时间。
多人使用时，也可以让每块板各跑完整模型，前面放分发服务。

## LiquidAI 的 LFM3 模型与 d1

除了 Qwen3.5，RCDL 还能运行 LiquidAI 的三个模型，作为可选：

| 模型 | 能做什么 | `w8` 的大小 |
|---|---|---:|
| **LFM3-1.7B** | 对话、思考、调用工具 | 1.7 GB |
| **LFM3-VL-2B** | 同上，还能看图 | 1.7 GB，另有 0.4 GB 的视觉编码器 |
| **d1-2B** | 一次前向回答关于一个状态（文本、JSON 或图片）的具名问题：概率、从状态里读出的值、框 | 1.7 GB，另有 0.4 GB 的视觉编码器 |

> **许可证**。这些模型用的是 **LFM Open License v1.0**，不是 Apache-2.0。它只允许年收入不超过 1000 万美元的公司（连同它控制的、
> 控制它的、与它同受控制的公司一起算）商用；超过这个门槛，商用要找 Liquid AI 另取许可。非营利组织可以把它们用于研究和其它
> 非商业用途。转换后的模型是这些权重的衍生作品，沿用它们的许可证：转换器会把 `LICENSE` 拷进模型目录，并写一份 `NOTICE.md`
> 说明改动了什么。RCDL 自己的代码仍是 Apache-2.0。

**现成的 `w8` 模型**在 Hugging Face 上：`ruisv/rcdl-lfm3`（LFM3-1.7B 与 LFM3-VL-2B）和 `ruisv/rcdl-d1`。需要 RCDL 0.10.1 或更新版本
（0.10.0 用它们时，长为 66、194、322……个 token 的 prompt 会算错），约 3.5 GB 空闲内存。

```bash
hf download ruisv/rcdl-lfm3 --include "lfm3-vl-2b-w8/*" --local-dir .   # 2.15 GB（lfm3-1.7b-w8：1.75 GB）
hf download ruisv/rcdl-d1 --include "d1-2b-w8/*" --local-dir .           # 2.15 GB
```

在本仓库的 checkout 里，`scripts/fetch_models.sh lfm3-1.7b-w8`（或 `lfm3-vl-2b-w8`、`d1-2b-w8`）把它放进 `models/` 并核对每个文件的
SHA-256。

### 制作模型

和 Qwen3.5 一样，从 Hugging Face 的 checkpoint 转换（`LiquidAI/LFM3-1.7B`、`LiquidAI/LFM3-VL-2B`、`LiquidAI/d1-2B`）：

```bash
python -m rcdl.llm.convert LFM3-1.7B lfm3-1.7b-w8 --precision w8 --source LiquidAI/LFM3-1.7B   # 在板上约 8 分钟
python -m rcdl.llm.convert d1-2B d1-2b-w8 --precision w8 --source LiquidAI/d1-2B
```

- **内存**：转成 `w8` 约需 5.5 GB。
- **随模型一起的文件**：对话模板和 `LICENSE`；d1 还有它的 `calibration.json`（概率要经过的校准表），它的提示设置记在
  `model.json` 里。
- **`NOTICE.md`**：转换改动了什么（许可证要求改过的副本注明）。`--source` 把 checkpoint 的名字写进它和 `model.json`；checkpoint 的
  目录若是 `hf download --local-dir` 下载的，revision 会从里面读出来。
- **`fp16`**：它的权重（3.5 GB）放不进一个 NPU 地址空间。加载时传 `address_space_split=12`，从第 12 层起放进第二个地址空间。

**视觉编码器**（LFM3-VL-2B 与 d1-2B 各有一个：d1 的经过了进一步训练）在装有 torch 的 PC 上导出（不需要 transformers），用本仓库的
NPU 编译器编译，再挂到模型上：

```bash
python -m rcdl.llm.vision export-lfm3 LFM3-VL-2B out/ --image photo.jpg --patches 576
for f in out/vision_576_p?.onnx; do
  PYTHONPATH=scripts python -m rnpu $f ${f%.onnx}.rnpu --precision fp16 --sample ${f%.onnx}_sample.npz
done
python -m rcdl.llm.vision attach lfm3-vl-2b-w8 out/vision_576_p0.rnpu
```

- **为什么是九个文件**：编码器里有在图像 patch 网格上做的 3 × 3 卷积，网格的形状随图片变。编码器分成九段在 NPU 上跑，
  段与段之间的卷积在 CPU 上做，所以一份编译件能处理 patch 数以内任何形状的图。
- **`--image`**：一张照片。编译器按这张照片在编码器里产生的数值设定 float16 的范围。
- **d1 的**：导出时用 `--patches 640`，挂接时加 `--max-pixels 147456`。d1 先把图片缩到 147,456 像素以内，再把边长取整到
  32 的倍数，可能超过 576 个 patch（3:2 的照片是 600 个）。
- **更大的预算**：`--patches 2304`（d1 用 `--patches 2560`，挂接时 `--max-pixels 589824`）能读最多 589,824 像素的图。
  早期测试中，大预算每张图约 2.1 s，小预算约 0.4 s。

### LFM3-1.7B 与 LFM3-VL-2B

用法与 Qwen3.5 相同：`rcdl.llm.load`、`chat`、流式输出、工具、图像和服务：

```python
m = rcdl.llm.load("lfm3-vl-2b-w8")
print(m.chat([{"role": "user", "content": [
    {"type": "image", "image": "photo.jpg"},
    {"type": "text", "text": "描述这张图片。"}]}], max_new_tokens=128))
```

- **思考默认关闭**，传 `enable_thinking=True` 才打开，与 RCDL 的其它模型一样。（模型自带的对话模板默认是打开的。）
- **采样**：RCDL 默认 greedy。LiquidAI 建议 temperature 0.1、top_k 50、repetition_penalty 1.1，`model.json` 的 `generation`
  里有记录。
- **工具**用与 Qwen3.5 相同的 XML 格式。
- **图像**：最多 147,456 像素，一张图占 64 到 144 个 token。LiquidAI 的模型卡不建议用 LFM3-VL-2B 做长的多轮对话。
- **没有草稿模型**：LFM3 没有多 token 预测层，回复逐个 token 生成。

### 用 d1 做决策

d1 一次前向就回答关于一个状态的具名问题，不生成文字：

```python
from rcdl.llm import load
from rcdl.llm.d1 import Decider

d1 = Decider(load("d1-2b-w8", max_context=8192, load_head=False))   # 不生成文本
out = d1.decide("I was charged twice and my parcel never arrived. Please refund one charge.", {
    "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
    "team": {"type": "choice", "instructions": "Which team should handle this?",
             "criteria": {"billing": "Charges, refunds, invoices", "shipping": "Delivery and parcels"}},
    "urgency": {"type": "score", "instructions": "How urgent is this ticket?",
                "criteria": ["low", "medium", "high"]},
})
a = out["answers"]
print(a["refund"]["noul"], a["team"]["choice"], a["urgency"]["score"])   # 0.997 billing 1.0
```

| `type` | 问题 | 答案 |
|---|---|---|
| `noul` | 是或否 | `noul`：P(是) |
| `choice` | `criteria` 列出的选项之一（`{名字: 描述}`） | `choice`、`confidence`、`probabilities` |
| `choice` 加 `"multiple": true` | 任意几个选项 | `choices`、`probabilities`（每个选项各自的 P(是)） |
| `score` | 2 到 10 个有序等级之一，从低到高 | `score`（中位数等级）、`confidence`、`probabilities`、`legend` |
| `text`、`number`、`date` | 从状态里读出的值 | 值（数字带 `unit`，日期是 ISO 8601）、`span`、`found` |
| `number` 加 `range`（和 `step`） | 一个估计值 | `number`（中位数）、`interval`（第 10 与第 90 百分位） |
| `box`、`boxes`（`max`） | 图片里的一个物体，或所有同类物体（最多 16 个） | `box`（`top`、`bottom`、`left`、`right`，图片的比例）、`found`、`confidence`；或 `boxes` 与 `count` |

- **状态**：字符串、任意 JSON 值，或只有图片时传 `None`。
- **图片**：`media=["photo.jpg"]`（路径、PIL 图像或 RGB 数组），放在状态的开头。`box` 与 `boxes` 问题要求正好一张图片。
- **一遍最多 16 个问题**：问题放在状态之后一起读；更多的问题要再过一遍状态。`Decider(model, set_size=...)` 可改组的大小。
- **答案**的形式与 LiquidAI 自己的 `system_one` 相同，概率经过模型的 `calibration.json` 校准。`decide(..., score_readout="mean")`
  给出 score 的期望等级，而不是中位数。
- **问题写错**时抛出 `rcdl.llm.d1.DecisionError`，指出是哪个问题、要改什么。

### 精度

同样的输入，对照 Hugging Face 的 float32 模型：

- **LFM3-1.7B `w8`**：困惑度（WikiText-2，32 × 512）比 float32 低 0.02%，top-1 一致 97.8%。MMLU 52.4%、C-Eval 44.0%（各 500 题；
  float32 是 52.6% 与 44.6%）。20 次工具调用都能解析，调用的函数与参数都与 float32 相同。
- **LFM3-VL-2B**：五张照片上，视觉编码器输出的行与 float32 的余弦为 0.9996 到 0.9998。同一张图，`fp16` 模型在两档像素预算下
  写出的 64 个 token 都与 float32 相同，只有一张照片在 589,824 像素时例外：那里 float32 自己的前两名几乎打平。`w8` 的描述
  同样准确，只是写一段之后措辞与 float32 不同。
- **d1-2B**，在 51 个请求、177 个各种类型的问题上（我们自己写的中英文内容，12 个带图）：`fp16` 对每个问题的答案都与 float32
  相同，概率相差不超过 0.01，片段与数量相同，框与 float32 的 IoU 在 0.99 以上。`w8` 的答案也相同，只有一个 score 例外：float32 的分布正落在两个等级的
  分界上；概率相差不超过 0.03。

### 速度

**LFM3-1.7B**。RCDL 0.14.0 的 `w8` 模型在 RK3588S 固定频率下预填 512 个 token 的速度为 **500 token/s**。
上下文容量为 1,024 个 token，按 18 次预填时间的中位数换算。每次预填后生成 128 个 token。

下表是同款芯片固定频率下的早期对照。RCDL 使用 `w8`，llama.cpp 使用 4 个 CPU 大核。
早期 llama.cpp Q8_0 测试中，LFM3-1.7B 预填 512 个 token 的速度为 85 token/s。

| 早期测试 | RCDL | llama.cpp |
|---|---:|---:|
| LFM3-1.7B 生成，上下文 64 / 2,048 / 8,192 个 token（token/s） | 15.3 / 15.0 / 13.8 | Q8_0 13.2 / 11.3 / 6.5 |
| LFM3-VL-2B 编码一张图（147,456 像素） | 0.38 s | 约 2.3 s（Q8_0 的投影） |
| LFM3-VL-2B 回答「描述这张图片」的首个 token | 1.4 s | Q8_0 3.9 到 4.3 s |

早期还在默认调频下用 LFM3-1.7B 连续生成了 10 分钟。RCDL 的速度为 13.1 token/s，板温 69 °C。
使用 llama.cpp 时，板温升到 90 °C，生成速度从 12.8 降到 9.5 token/s。

**d1-2B 决策**。RCDL 0.14.0，`w8`，RK3588S 固定频率。每次调用 `decide` 都把状态和所有问题一起送入模型，
计时包括分词、图像处理（如有）、编码和读出答案。每格预热一次后测三次，取中位数。早期测试取最快一次。

| 状态 token 数 | 1 个问题 | 4 个问题 | 16 个问题 | 1 / 4 / 16 题时的总输入 token 数 |
|---:|---:|---:|---:|---:|
| 183 | 0.409 s | 0.641 s | 1.553 s | 211 / 326 / 810 |
| 963 | 2.104 s | 2.441 s | 3.692 s | 991 / 1,106 / 1,590 |
| 3,849 | 13.308 s | 13.996 s | 16.634 s | 3,877 / 3,992 / 4,476 |

计入问题后，183 个 token 的状态处理速度为 508–522 token/s，3,849 个 token 的状态为 269–291 token/s。
每个状态 token 都要关注所有其他状态 token，这部分计算量随状态长度的平方增长，在 CPU 上以 float32 计算。

一张图配 3 个问题，像素预算 147,456，总输入 237 个 token，整次决策耗时 **0.831 s**。
早期测试中，像素预算为 589,824 时用时 4.8 s。0.14.0 未复测大图。

### 限制

- 不支持视频，也不支持 LiquidAI 的音频模型。
- 只能一块板：这些模型不能拆到两块板上。
- 只有 `w8` 与 `fp16`。

## 文档识别：PaddleOCR-VL

RCDL 能运行 **PaddleOCR-VL-1.8** 的 0.9B 识别模型，它是 PaddleOCR 文档解析的核心。它一次读页面上的一个元素：一段文字、一张表、
一个公式、一张图表或一个印章，以图像切片给它，任务就是 prompt。两部分都在 NPU 上：视觉编码器（SigLIP-400M，float16）与
ERNIE-4.5-0.3B 解码器（`w8` 或 `fp16`）。`ocr.DocParser` 能读[整页](#整页)：用版面模型找出页面上的元素，按阅读顺序逐个读，
再拼成 Markdown。

```python
import rcdl.llm
from rcdl.llm import ocr

m = rcdl.llm.load("paddleocr-vl-1.8-w8")

def read(image, task):
    return m.chat([{"role": "user", "content": [{"type": "image", "image": image},
                                                {"type": "text", "text": ocr.PROMPTS[task]}]}],
                  max_new_tokens=ocr.MAX_NEW_TOKENS[task])

print(read("paragraph.png", "ocr"))
print(ocr.otsl_to_html(read("table.png", "table")))
print(read("equation.png", "formula"))   # LaTeX
```

- **任务**（`ocr.PROMPTS`）：`OCR:`（文字）、`Table Recognition:`、`Formula Recognition:`、`Chart Recognition:`、`Spotting:`（文字及其在图上的
  位置）、`Seal Recognition:`。
- **一次一个元素**。整页见[整页](#整页)。每次 `chat` 都是一段独立的对话。
- **表格**以 OTSL 返回，每个格子一个标签：`<fcel>` 开始一个有文字的格，`<ecel>` 是空格，`<lcel>` / `<ucel>` / `<xcel>` 延续左边 / 上面 /
  两边的格，`<nl>` 结束一行。`ocr.otsl_to_html` 把它转成带 `colspan`、`rowspan` 的 HTML 表格。
- **公式**以 LaTeX 返回，通常包在 `\[ ... \]` 里。
- **图像保持宽高比**。缩放方式与模型自己的图像处理器相同：边长取 28 的倍数，用 Pillow 的 bicubic。Pillow 版本相同时像素与处理器
  逐位相同。Pillow 13 与 12.3 对部分切片的缩放不同，多是缩放约 1% 的（我们 744 次缩放中有 31 次：个别像素差到 29 级，平均 0.1–0.4
  级）；我们 145 个元素的回复两个版本下完全一样。
- **最多 200,704 像素**（1,024 个 14 × 14 的 patch；处理器自己的上限是 1,003,520）。更大的切片会缩小。在我们的评测里，这个上限对
  真值没有可测的损失（见下面的精度）。一张图占 144 到 256 个 token 的上下文。
- **加载**：文件已缓存时 `load` 约 1 s，占 0.6 GB 内存。第一张图还要加载视觉编码器：再多约 6 s 和 1.5 GB。
- **服务**（`python -m rcdl.llm.serve paddleocr-vl-1.8-w8`）和其它模型一样以 data: URL 接收图像。没有工具调用，也没有思考模式。

**转换好的 `w8` 模型**在 Hugging Face 的 `ruisv/rcdl-paddleocr-vl` 里，带 1,024 patch 一档的编码器（1.40 GB）。需要 RCDL 0.11.0
或更新版本，以及约 2.5 GB 空闲内存。

```bash
hf download ruisv/rcdl-paddleocr-vl --include "paddleocr-vl-1.8-w8/*" --local-dir .
```

在本仓库的检出里，`scripts/fetch_models.sh paddleocr-vl-1.8-w8` 把它放到 `models/` 并核对每个文件的 SHA-256。

### 制作模型

从 checkpoint（`PaddlePaddle/PaddleOCR-VL-1.8`）转换解码器，再导出视觉编码器、编译并挂到模型上：

```bash
python -m rcdl.llm.convert PaddleOCR-VL-1.8 paddleocr-vl-1.8-w8 --precision w8 \
    --source PaddlePaddle/PaddleOCR-VL-1.8
python -m rcdl.llm.vision export-pocr PaddleOCR-VL-1.8 out/ --image crop.png --patches 1024
PYTHONPATH=scripts python -m rnpu out/pocr_vision_1024.onnx out/pocr_vision_1024.rnpu \
    --precision fp16 --ksplit-linear 2048 --sample out/pocr_vision_1024_sample.npz
python -m rcdl.llm.vision attach paddleocr-vl-1.8-w8 out/pocr_vision_1024.rnpu
```

- **转换器**只转解码器（`w8` 0.47 GB，`fp16` 0.93 GB），只需要 numpy。
- **`export-pocr`** 需要 torch，不需要 transformers：它是我们自己写的视觉塔与投影，直接读 checkpoint 的权重；在 float32 下输出的行与原
  模型的余弦为 0.99999997。
- **`--image`**：一张文档切片，比如一段文字或一张表。编译器按它在编码器里产生的数值设定 float16 的范围。
- **`--ksplit-linear 2048`**：编码器里最宽的几层（每层 MLP 的 4,304 → 1,152，以及投影里两层从 4,608 出发的）按输入切成几段计算，
  后一段加上前一段的结果，编码器每张图从 3.2 s 降到 2.0 s。各段之间的部分和舍入到 float16：回复的精度不变（见下面的表），只是与
  float32 完全相同的回复少了几个。2048 是默认值；设为 `0` 时编码器就是较慢的那个。说明见
  [NPU_COMPILER.zh.md](NPU_COMPILER.zh.md#fp16-选项)。
- **更大的预算**：再导出并挂上 `--patches 2048`（401,408 像素）。一张图用放得下它的最小一档，`attach --max-pixels` 设定预算。每档
  编码器 0.92 GB，第一次有图用到时才加载；2048 档每张图 5.3 s。4096 档能编译但加载不了：它要的 NPU 任务超过一个作业能放的 4,095
  个。

### 精度

在 OmniDocBench 页面上切出的 145 个版面元素（80 段文字、40 个公式、25 张表）与另外 76 张表上，greedy，对 Hugging Face 的 float32
模型，同样 200,704 像素的预算：

| | `w8` | `fp16` | float32 |
|---|---:|---:|---:|
| 文字：对真值的 NED（越低越好） | 0.0524 | 0.0536 | 0.0536 |
| 公式：对真值的 NED | 0.1758 | 0.1784 | 0.1784 |
| 表格（101 张）：对真值的 TEDS（1 为完全正确） | 0.9750 | 0.9769 | 0.9769 |
| 回复与 float32 完全相同（文字 / 公式 / 表格） | 96.3% / 95.0% / 86.1% | 97.5% / 100% / 91.1% | |

- **指标**：NED 是编辑距离除以较长文本的长度，先规整空白（公式还去掉 `$` 或 `\[ \]` 外壳）。TEDS 把两张表的 HTML 当作树比较，包括
  格子和格子里的文字。
- **预算**：float32 用处理器自己的 1,003,520 像素时是 0.0537、0.1813 和 0.9754。在这些元素上，较小的预算没有可测的损失，尽管有 43%
  的表格输出不同。
- **视觉编码器**：145 张切片上，它的行与 float32 的平均余弦为 0.9998。最差的一张是 0.993，来自细节很少的 patch，GPU 上的 float16
  读它们也差不多一样差。
- **编码器的分段**（`--ksplit-linear`）：不分段（`--ksplit-linear 0`）编译时，`w8` 是 0.0537、0.1785、0.9758（完全相同 98.8% / 95.0% / 89.1%），`fp16` 是
  0.0535、0.1784、0.9767（98.8% / 100% / 90.1%）。对真值来说一样；只是与 float32 不同的回复多了几个。

### 速度

下表是早期在 RK3588S 固定频率下测得的图像编码和解码时间。

| | RCDL | llama.cpp（4 个大核） |
|---|---:|---:|
| 编码一张图 | 2.0 s（1,024 个 patch） | 23 到 44 s（按切片自己的大小，f16 投影） |
| 回复的首 token | 2.2 到 2.3 s | 约 24 到 45 s（编码，再加 prompt） |
| 生成，token/s | `w8`：49 到 54；`fp16`：30 到 34 | Q8_0：60 |

- **每张图的编码时间都一样**：编码器总是按 1,024 个 patch 算，补齐的也算在内。短回复的时间大多花在这里：一行文字约 2.4 s，
  1,000 个 token 的表格约 21 s。
- **编码器的时间花在哪里**：NPU 上 float16 的矩阵乘（2.0 s 中的 1.6 s）；CPU 的部分（旋转位置编码、交接）约占五分之一。
- **在这个小解码器上 llama.cpp 生成得略快**，但要占满四个 CPU 大核；RCDL 的 CPU 几乎空闲，看图快 11 到 22 倍。

### 整页

`ocr.DocParser` 读整页。RCDL 同样在 NPU 上运行的 PP-DocLayout_plus-L（[API.md](API.md)）找出页面上的元素，XY cut 排出阅读
顺序，每个元素用它的类别对应的 prompt 读，结果拼成 Markdown。

```python
from rcdl.llm import ocr

parser = ocr.DocParser(m, "models/pp_doclayout_plus_l_800_fp16.rnpu")
page = parser.parse("page.png")
print(page.markdown)
for b in page.blocks:          # 每个元素，按阅读顺序
    print(b.label, b.score, b.box, b.text[:40])
```

- **版面模型**在 `ruisv/rcdl-pp-doc` 里（`scripts/fetch_models.sh pp_doclayout_plus_l_800_fp16.rnpu`），每页约 0.6 s。它的 20 个
  类别在 `ocr.LAYOUT_LABELS`。每个类别有自己的分数门限（`ocr.LAYOUT_THRESHOLDS`，即 PP-StructureV3 的取值）。两个框重叠时留下
  较好的那个；落在更大元素里面的元素随大元素一起读。
- **阅读顺序**（`ocr.xy_cut`）：文字栏从左到右，再按横带从上到下。两栏的空隙碰巧对齐时仍按栏读，图片与说明排成的网格按行读。
  竖排的页面（古籍）从右往左读，两页并排时一页一页读。页眉排最前，页脚与页码排最后。
- **用什么 prompt 读**（`ocr.task_of`）：表格用 `Table Recognition:`，公式用 `Formula Recognition:`，其余用 `OCR:`。图片只留框。
  图表与印章也一样，除非传 `parse(page, unread=())`：PaddleOCR-VL 自己的流水线默认也不读它们。页面附属的内容（页眉、页脚、页码、
  页边的注释）只在 `read_furniture=True` 时才读，也不进 Markdown。
- **Markdown**：文档标题用 `#`，章节标题用 `##`。公式放在 `$$` 之间，公式旁边的编号成为它的 `\tag`。表格是 HTML。
- **早期整页测试**。每个元素的编码和 prompt 处理约 2.3 s，另加回复时间。下面 OmniDocBench 的 50 页上，
  平均每页 16 个元素、60 s（中位数 49 s；一整版报纸最多 4 分钟）。

**精度**：OmniDocBench v1.6 的 50 页，十种来源（书、论文、幻灯片、试卷、报纸、杂志、笔记、研报、教材、古籍）各 5 页，用 OmniDocBench
自己的端到端评测（`quick_match`；除 TEDS 外越低越好）：

| | `w8` |
|---|---:|
| 文字：编辑距离 | 0.071 |
| 公式：编辑距离 | 0.053 |
| 表格：TEDS | 0.864 |
| 阅读顺序：编辑距离 | 0.191 |

文字在杂志（0.26）和古籍（0.20）上最差；阅读顺序在杂志（0.39）、古籍（0.33）和研报（0.31）上最差；书、论文和试卷上两项都在
0.02 到 0.12 之间。这些页是用固定随机种子抽的小样本：数字说明这条流水线做得怎样，不代表它在完整基准上的排名。

### 限制

- 整页走的是 PP-DocLayout_plus-L 和 XY cut，不是 PaddleOCR-VL-1.8 自己的版面模型 PP-DocLayoutV4（它学出阅读顺序，给出四个角的框，
  还能把拍歪的页面拉正）。RCDL 不运行那个模型。它在复杂版面上的阅读顺序更好，它的 OmniDocBench 分数也不是我们的。
- `w8` 与 `fp16`（Hugging Face 上是 `w8`）；视觉编码器只有 float16。
- 许可证：Apache-2.0，依据 PaddleOCR-VL-1.8 模型卡的声明（它的仓库里没有单独的 LICENSE 文件）。

## 视觉任务：WeVisOne-VL

RCDL 能运行腾讯微信视觉（Tencent WeChat Vision）的 **WeVisOne-VL**（2B 或 4B，Apache-2.0；本页实测均为 2B，4B 未验证），它是 Qwen3-VL 的检查点，
解码器针对一族固定的任务提示，用紧凑、可解析的格式回答关于一张图的问题。两半都在 NPU 上运行：视觉塔用 float16，
Qwen3-VL 解码器用 `w8` 或 `fp16`（`w4` 是实验档，见[限制](#限制)）；`segmentation` / `matting` 还可以再挂一个 NPU coarse mask 解码器
（`mask_coarse.rnpu`），为每个框输出像素级概率 mask。`rcdl.llm.wevisone` 负责生成提示、跑一项任务，并把回复变成
目标级的结果。

```python
import rcdl.llm
from rcdl.llm import wevisone

m = rcdl.llm.load("wevisone-vl-2b-w8")

r = wevisone.run(m, "street.jpg", task="detection", query=["person", "car"])
for obj in r.objects:
    print(obj.label, obj.coords)          # 像素坐标 [x1, y1, x2, y2]
print(wevisone.run(m, "street.jpg", task="count_point", query="person").count())
```

- **任务**（`wevisone.TASKS`）：提示就是检查点自己的提示，一字不差（由 `wevisone.build_prompt` 生成）。
  - `detection`：一个或多个类别（列表，或每行一个）→ 每个实例一个框。
  - `referring`：一个短语 → 它指到的实例，各给一个框。
  - `point`：类别 → 每个实例一个点。`count_box` / `count_point`：一个类别 → 每个实例一个框或一个点。
  - `ocr`：所有文字各给一个框。`ocr_grounding`：一段文字 → 包含它的框。
  - `visual_prompt`：像素坐标的参考框 `reference_boxes` → 相似物体的框；提示把它们写成
    `<ref>object 1</ref><box>...</box>`，坐标在 0..1000 的格子上。
  - `segmentation` / `matting`（`wevisone.PIXEL_TASKS`）：请求 alpha 分支的提示。回复里带框和一个 `<OBJ>` 标记；
    模型目录挂了 mask 解码器时，`result.masks` 里还有每个框对应的 `[H, W]` float32 概率 mask（否则只有框和 `<OBJ>`）。
  - `freeform`：原样使用输入文字；回复照常解析，也始终保存在 `result.response` 里。
- **对话**。`run` 发送系统消息 `"You are a helpful assistant."`、图像、再是任务提示，贪心解码（温度 0），
  沿用参考引擎的默认值：重复惩罚 1.05、top-k 50、top-p 0.95。关键字参数可以覆盖它们。
- **回复**。每条标注是 `<ref>label</ref>` 后跟 `<box>`、`<point>` 或 `<polygon>`，里面是模型的坐标 token
  `<0>`..`<1000>`。`wevisone.parse_result(text, task, width=..., height=...)` 返回 `VisualTaskResult`：
  - `.objects`：`VisualObject`，有 `label`、`kind`、`normalized`（0..1）和 `coords`（已知图像尺寸时为像素坐标；
    点是 `[x, y]`，多边形是平铺的成对坐标）、`has_obj`（后面是否有 `<OBJ>` 标记）和 `raw`（整数 token）；
  - `.obj_boxes` 与 `.raw_boxes`：紧挨 `<OBJ>` 的框，读法与参考实现 `parse_seg_boxes` 相同：每个 `<box>` 内容按
    `<OBJ>` 切开，每个标记前最后四个坐标 token 给出一个 xyxy 框；
  - `.rejected`：回复是 `None` 或为空（检查点表示「没有」的方式）；`.warnings`：读不出来的部分（例如 `<OBJ>` 前没有
    合法的框）；`.count()`：目标数，点逐个计数。
- **会丢弃的情况**：框要满足 x2 > x1 且 y2 > y1；点与多边形要有偶数个且在范围内的坐标 token（多边形至少 6 个）。
  其余跳过。回复再畸形，解析也不抛异常。`point` 与 `count_point` 允许没有 `<ref>` 块的形状（`allow_bare=True`），
  检查点在那里有时会省掉标签。
- **图像尺寸**。`run` 从图像读取宽高（PIL 图像、路径或 numpy 数组）；其他对象请传 `width=`/`height=`。
  像素坐标按原图宽高换算。
- **像素 mask**（`segmentation` / `matting`，模型目录的 `model.json` 带 `mask` 块时）。`run` 把图像缩放成
  解码器要求的 `grid × patch`（默认 28 × 16 = 448）方形图送进语言模型，生成时抓取每个 `<OBJ>` token 位置在
  **最后一个 decoder 层输出（final norm 之前）**的隐状态（`generate_ids(..., capture_hidden=[<OBJ>])`，
  经 `capture_layers` / `layer_outputs()` 取得）；转换后的 `w8` 模型默认对残差流做 Hadamard 旋转，因此还会按
  `model.json` 的 `config.quant`（`rotation`、`residual_blocks`、`seed`）做 FWHT 逆旋转还原到检查点基，
  再作为 `t_seg` 送进 mask 解码器。视觉塔为该图缓存的前合并特征 `[4, 1024, 28, 28]` 一并取出，
  跑 `mask_coarse.rnpu`（7 个输入：448² 图重采样到 1024² 的 RGB、4 层前合并特征、
  `t_seg`、归一化 xyxy 框，各按 `queries=8` 补零；输出 coarse logits `[8, 512, 512]`）→ sigmoid → 双线性
  上采样回原图尺寸。每个 `obj_boxes` 条目对应 `result.masks` 里一张 `[H, W]` float32 概率图（0..1）；
  没有挂解码器、`decode_masks=False` 或抓不到 `<OBJ>` 隐状态时 `masks` 为空，其余结果照旧（缺 premerge
  特征或网格不匹配时在 `.warnings` 里说明）。`wevisone.MaskDecoder.decode(...)` 与 `wevisone.attach_mask(...)`
  也可以单独使用。RCDL 只集成 coarse 分支（512×512），没有移植检查点的 highres_refine 精修分支；
  官方参考里 coarse 与 s1 精修的 IoU 只差 0.005（0.914 vs 0.909），不需要精修即可对齐官方精度。
  进一步用主机官方引擎在同一批 8 图 COCO 子集（11 个 GT）、同一批板端框上分别解码 coarse 与 s1：
  s1 为 0.818 / 0.715、coarse 为 0.818 / 0.719（recall@0.5 / mean best IoU），逐 GT 的 s1−coarse
  均值 −0.004，同一 query 两分支掩码的 IoU@0.5 平均 0.973、平均概率差 0.0015；s1 没有收益，
  因此不移植 highres_refine。
- **同图多任务前缀复用**。`run` 把上下文保存点设在图像行结束处（`save_at` = 系统文本 + 图像行），
  因此同一张图换任务/换查询时只重新 prefill 任务文字，不重算 247 行图像 token；
  `_prefill` 允许保存点落在图像行之后。
- **命令行**：`python -m rcdl.llm.wevisone --model wevisone-vl-2b-w8 --image street.jpg --task detection
  --query "person"` 输出一个 JSON 对象（task、objects、count、obj_boxes、masks（各 mask 的形状）、warnings、
  rejected、response）。像素任务加 `--masks DIR` 把每张概率图写成 8-bit PNG（概率 × 255），`--no-masks`
  跳过 mask 解码。`visual_prompt` 用   `--reference-boxes '[[10,20,100,200]]'`；`--max-new-tokens`、
  `--address-space-split`、`--npu-core`、`--vision-core` 与其他模型相同。
  多图请用 `--batch DIR`（与 `--image` 二选一）：在同一个进程里按文件名顺序处理目录下所有图片，
  每行一个 JSON 对象（多一个 `image` 字段），复用已加载的 NPU 引擎；`--masks DIR` 时每张图的概率图
  写到 `DIR/<文件名>/`。逐图重启进程会每次重付视觉塔/mask 引擎的首次初始化开销，批量模式第 2 张起
  换图只需 5.93–6.04 s（首图 11.03 s，见[限制](#限制)）。
  `python -m rcdl.llm.wevisone attach-mask <model_dir> <rnpu>` 把编译好的 mask 解码器挂到模型目录
  （写 `model.json` 的 `mask` 块与 `files` 中的 sha256）。

### 制作模型

WeVisOne-VL 就是普通的 `Qwen3VLForConditionalGeneration` 检查点，带自己的 `lm_head`，词表扩展了形状与坐标 token
（`<0>`..`<1000>`、`<ref>`、`<box>`、`<point>`、`<polygon>`、`<OBJ>`）。转换和挂接视觉塔与
[Qwen3-VL](#qwen3-vl) 相同：

```bash
hf download tencent/WeVisOne-VL-2B --local-dir WeVisOne-VL-2B
python -m rcdl.llm.convert WeVisOne-VL-2B wevisone-vl-2b-w8 --precision w8 \
    --source tencent/WeVisOne-VL-2B
python -m rcdl.llm.vision export WeVisOne-VL-2B out/ --patches 1024 --premerge
PYTHONPATH=scripts python -m rnpu out/vision_1024.onnx out/vision_1024.rnpu --precision fp16 \
    --sample out/vision_1024_sample.npz
python -m rcdl.llm.vision attach wevisone-vl-2b-w8 out/vision_1024.rnpu

# 可选：coarse mask 解码器（像素任务出 mask 才需要）
python scripts/wevisone_mask_export.py WeVisOne-VL-2B/upstream/src WeVisOne-VL-2B/mask_decoder.pt \
    out/mask_coarse.onnx
PYTHONPATH=scripts python -m rnpu out/mask_coarse.onnx out/mask_coarse.rnpu --precision fp16 \
    --plain-inputs --sample out/mask_sample.npz
python -m rcdl.llm.wevisone attach-mask wevisone-vl-2b-w8 out/mask_coarse.rnpu
```

- **解码器**（`w8` 或 `fp16`）写成模型格式 3，`tie_embeddings: false`。分词器把新增的任务 token 保持为单个 token，
  并选用 `qwen3-instruct` 对话模板，渲染结果与检查点的 `chat_template.jinja` 逐字节一致。
- **视觉塔**是 24 层（宽 1,024，投影到 2,048），在第 5、11、17 层有三处 DeepStack。`export` 写出 `embeds` 和
  `deepstack_0..2`；`.rnpu` 与 `.npz` 要放在一起。与 Qwen3-VL 一样，`--patches` 决定预算（1,024 个 patch 是
  262,144 像素的方形上限，`vision_1024.rnpu` 约 848 MB）；更大的预算要另行导出和编译。加 `--premerge` 时还写出
  `premerge_0..3`：第 5、11、17 层（DeepStack 层）与最后一层（第 23 层）在 merger 之前的隐藏状态，每层
  `[gh*gw, 1024]`，RCDL 运行时还原成 `[4, 1024, gh, gw]` 的前合并网格（`gh = gw = side / 16`）；`.npz` 里同时记
  `premerge_layers=[5, 11, 17, 23]`，`attach` 把 `premerge` 与 `premerge_layers` 写进 `model.json` 的 `vision` 块。
  不加 `--premerge` 也能跑，只是没有 mask。
- **mask 解码器**（检查点里的 `mask_decoder.pt`，9.6M 参数，38 MB）`convert` 与 `vision export` 都不读它。
  `scripts/wevisone_mask_export.py` 只用它的 coarse 分支（`visual_encoder`、`query_builder`、`transformer`、
  `pixel_fusion`、`mask_predictor`，把 kernel/bias 写成矩阵乘），导出 7 个输入（`image [1,3,1024,1024]`、
  `f0..f3 [1,1024,28,28]`、`t_seg [8,2048]`、`boxes [8,4]`）、1 个输出 `[8,512,512]` coarse logits 的 ONNX。
  编译必须带 `--plain-inputs`：`f0..f3` 是 NCHW，而 `rnpu` 默认把 4-D 输入当 NHWC 解释；`--sample` 的 npz 用
  `in0..in6` 七个键按上面顺序与原始形状给出输入（图与真实前合并特征、`t_seg`/`boxes` 置零即可）。`attach-mask`
  把 `.rnpu` 复制进模型目录、在 `files` 里记 sha256，并写 `mask` 块（`grid=28`、`queries=8`、`image_size=1024`、
  `layers=4`、`patch=16`、`obj_token`、`premerge_layers`）。板端 coarse logits 相对 CPU float32 参考的
  IoU@0.5 为 0.988–0.998（8 个 query 全非空时），单次调用约 0.61 s（RK3588，全部 NPU 核）。

### W4 权重档（实验）

`w8` 仍是默认档。W4 只量化语言模型的 body 线性层（q/k/v/o/gate/up/down，int4 ±7、每输出行一个 scale），
embedding 与 lm_head 仍是 int8，视觉塔和 mask 解码器与 w8 共用。W4 权重不在仓库里，在主机上对 HF 检查点做
旋转基 GPTQ 校准后由 `convert` 打包（需要 torch / transformers，GPU 约 22 s）：

```bash
python -m rcdl.llm.w4_export --checkpoint WeVisOne-VL-2B --images calib_images \
    --out w4.safetensors --hess-cache hess.npz
python -m rcdl.llm.convert WeVisOne-VL-2B wevisone-vl-2b-w4 --precision w4 \
    --w4-weights w4.safetensors --source tencent/WeVisOne-VL-2B
python -m rcdl.llm.vision attach wevisone-vl-2b-w4 out/vision_1024.rnpu
python -m rcdl.llm.wevisone attach-mask wevisone-vl-2b-w4 out/mask_coarse.rnpu
```

`w4_export` 的校准是 12 张图 ×（detection / point / ocr）共 36 个样本，回复为合成的 `<ref>/<box>`（不含
`<point>`、`<polygon>`、`<OBJ>` 与真实回复）。`.3` 板（8 GB RK3588）实测，与 w8 同一视觉塔、同一批 130 项：
decode 870→550 ms/10 tok（−36%），130 项总耗时 383.3→283.9 s（1.35×），同图第二次查询约 0.64 s。
**精度不是逐任务持平**：按任务重算同一批回复，`person` detection F1@0.5 0.830→0.798、`car`+`bus` F1
0.727→0.609、`count_point` 完全正确 18/30→15/30、`point` 实例召回 0.781→0.762、`count_box` 18/30→19/30；
130 条回复只有 6 条与 w8 逐字相同，可比坐标 token 的 87.4% 在 1% 内、最坏 43.6%。W4 只在上述 5 个任务上
验收过，OCR、referring、ocr_grounding、visual_prompt、segmentation、matting、freeform 与 mask 未在 w4 下
验收；`w4_export` 只覆盖 2 的幂 hidden（WeVisOne-VL-2B）的旋转，4B 未验证。**默认用 `w8`，不要把 w4 当作与
w8 精度持平的档位。** 这 130 项基准的脚本、`gt.json` 与逐任务对照脚本在 `benchmarks/wevisone/`。

### 限制

- **mask 只有 coarse 分支。** `segmentation` 与 `matting` 输出的 `[H, W]` 概率图来自 512×512 的 coarse logits
  放大到原图，没有检查点的 highres_refine（1,024×1,024 的 s1/s2 精修）。COCO val2017 8 张单人/双人图（11 个 GT
  实例）上实测：预测 9 个 mask，IoU≥0.5 匹配 9 个（mask recall@0.5 = **0.818**），mean best IoU = **0.696**；
  与主机官方引擎在同一子集的结果（0.818 / 0.719）持平。`coco_785` 单图与官方 mask 的 IoU 为 0.998–0.999、
  对 GT 的 IoU 为 0.917（官方 0.914）。剩余 2 个漏检发生在双人图，是框没有检出，不是 mask 解码误差。
  早期版本（0.273 / 0.398）的原因是 `capture_hidden` 取了 final norm 之后的输出、且没有还原 `w8` 的残差
  旋转基；改为取最后一层 residual（final norm 前）+ FWHT 逆旋转后与官方一致。
  参考：旧 rkllm 栈的 coarse 掩码对 fp32 宏平均 IoU@0.5 记为 0.33（8 实例）/ 0.71（单实例），子集与口径不同，
  不能直接横比。
- **精度基准只到「能对上标签」这一层。** 板端 `w8` 实测（COCO val2017 子集，同一版视觉塔，框坐标按原图归一化映射，
  IoU 0.5 贪心匹配）：`person` 30 张 P=0.940 / R=0.743 / F1=0.830 / meanIoU=0.855；`car`+`bus` 10 张
  P=0.800 / R=0.667 / F1=0.727；`count_box` 30 张 18 张完全正确（MAE 0.600，系统偏少 0.600）；`count_point`
  18/30 完全正确（MAE 0.700）；`point` 84 个点中 82 个落在 GT 框内（点精度 0.976），实例召回 0.781（82/105）。
  同一批图若按「缩成方形再映射回原图」（expand2square）解释坐标，`person` F1 掉到 0.574、`car`+`bus` 掉到 0.364；
  RCDL 的原图归一化映射（`smart_resize` 语义）就是模型要的坐标基准。130 条回复没有解析警告或拒绝。
- **板端速度与内存（`w8` + 1,024-patch 视觉塔）。** 两板 11 项任务矩阵实测：热态 `detection` 约 3.3 s（首次处理
  一张图另加 10–13 s），`point` 2.3–2.6 s、`segmentation` 1.9–2.2 s、`matting` 3.4–3.8 s、`count_point`
  3.0–3.2 s、`ocr` 13.8–14.6 s、`freeform` 7.0–7.3 s。130 次 COCO 子集调用（每张图 4 个任务）平均：
  `person` detection 5.52 s（含每张图首次视觉编码）、`point` 1.44 s、`count_point` 2.03 s、`count_box` 2.66 s；
  前缀复用后后三项比优化前（1.96 / 2.50 / 3.11 s）快 14–27%，精度在单实例波动内（`person` F1 0.830、
  `vehicle` F1 0.727、`point` 精度 0.976）。
  单进程分阶段剖析（`.4`，`coco_785`）：首图视觉编码 12.62 s、prefill 1.18 s（281 token）、decode 0.89 s；
  同一张图换任务时 prefill 只需 91–214 ms（3–19 token），总耗时 0.91–1.72 s（优化前同一位置 prefill 2.44 s、
  `count_box` 2.37 s）。像素任务切到 448² 方形图时视觉编码 2.45 s、prefill 0.85 s、mask 解码 0.64–1.49 s，
  整图 5.85 s；再次同图 segmentation/matting 只需 1.72 s。
  换图（多图批量）实测（`.14`，`address_space_split=2`，同一进程连续 3 张不同 COCO 图做
  `segmentation` person）：首图 11.03 s（视觉编码 6.68 s、prefill 1.22 s、decode 0.98 s、
  mask 1.48 s），第 2/3 张 5.93 / 6.04 s（视觉编码 2.74 / 2.95 s、prefill 1.09 / 1.07 s、
  decode 0.95 s、mask 1.07 / 1.00 s），换图耗时下降 45%。首图视觉编码比稳态多出的约 3.9 s 是
  视觉塔首次 NPU 初始化，所以多图要用 `--batch DIR` 或长驻 `Model`，不要逐图重启进程。
  分核并行实测否决：视觉塔单核 4.05–4.36 s（全部核 2.72 s，慢 49–60%）；LLM 单核 decode
  1680 ms（全部核 900 ms，慢 87%）；`vision_core=0` / `npu_core=1` 的 detection 总耗时 8.04 s
  （全部核 6.02 s，慢 34%）。  `vision_core` 保留给多模型共核场景，WeVisOne 单图流水线不建议分核。
  **与 RKNN2（RKLLM + `vision.rknn`）同板对照**（同为 WeVisOne-VL-2B W8A8、`detection` person、
  稳态、3 张 COCO 图均值）：RCDL 4.315 s（视觉 2.476 s、prefill 0.856 s、decode 0.860 s），
  RKNN2 3.455 s（ViT 2.420 s、prefill 0.109 s、gen 0.926 s），RKNN2 快 0.86 s / 19.9%；
  crowd5（2 人、15 decode token）RCDL 4.721 s vs RKNN2 3.905 s。差距全部来自 prefill：
  RKNN2 的 448² 输入只有 196 个图像 token、RKLLM 热态 prefill 约 0.11 s，RCDL 的 1,024-patch
  视觉塔产生 226–281 个图像 token、prefill 0.77–0.95 s（换取原图归一化坐标精度，COCO `person` F1
  0.830 vs 方形映射 0.564）；视觉编码基本持平，decode RCDL 反而略快（10 token 0.86 vs 0.93 s，
  15 token 1.29 vs 1.42 s）。首次可用 RCDL 约 33 s（`llm.load` 17.8 s + 首图视觉初始化 12.5 s），
  RKNN2 约 16.6 s（视觉 3.9 s + RKLLM 8.1 s + 首轮 4.6 s）。但同图第二次查询 RCDL 只需 1.01 s
  （KV 前缀复用），RKNN2 无前缀缓存需 3.44 s；像素级 mask 也是 RCDL 独有。结论：单图单次检测
  RKNN2 快约 20%，同图多任务 / 像素级任务 RCDL 更合适，常驻服务下两者的冷启动差异被摊薄。
  **等分辨率复测（两边都是 448×448 / 196 图像 token，框已验证）**：把 RCDL 的输入精确对齐到 RKNN2 的
  预处理（`expand2square` + cv2 缩到 448²；448 是视觉 factor 的倍数，`smart_resize` 原样保留：grid
  28×28、196 图像 token、`prefill_tokens` 230），两套栈输出同样的框（互检 IoU 0.95–0.997，三张 COCO
  图的 GT IoU 0.95–0.99），稳态差距仍是 0.66 s / 17.8%（RCDL 4.371 s：视觉 2.460、prefill 0.791、
  decode 1.011；RKNN2 3.710 s：2.448、0.125、1.137）。**prefill 差距与 token 数无关**：同样 230 token，
  RCDL 仍要 0.79 s，RKLLM 只要 0.125 s——动态输入的 226–281 token（0.77–0.95 s）与 448² 的 196 token
  （0.79 s）prefill 几乎相同。**prefill 根因（M1 诊断修正）**：块卷积本来就走 int8 权重 + int8 激活 +
  float32 累加（`linearDesc` 的 `w8` 路径），差距不是 fp16 计算档；C++ micro-bench 显示权重流送已达
  20 GB/s 的 DDR 极限（M≤16 无固定提交开销、M=64 达 1.7–2.0 TOPS），M=230 流送崩到 3.9 GB/s；
  `Timing` 细分实测 230-token prefill 0.79 s ≈ conv ~210 ms + attention ~180 ms + io ~360 ms，io 的
  91% 是 CPU 侧 NEON 计算（量化/反量化与融合的 norm/SiLU/旋转，get→put 在 w8 快路径早已单遍融合），
  cache 维护（新字段 `io_sync_ms`）只占 9%；最大段是 FFN 的 SwiGLU（NPU int32 累加器 `[c/4][M][4]`
  布局的 gather 访存主导），新增 `io_in_ms` / `io_out_ms` / `io_ffn_ms` / `io_down_ms` 与 FFN 子项
  可复测；`vsiluq` / `vsigmoidq` 的 exp 降阶（4 阶 `vexpq16`，相对误差 4e-5）实测否决——误差经约
  50 层累积翻转坐标 token 的 argmax，130 项 COCO 基准 89 项响应漂移（point 最大 5.1%），已回退
  保持输出与基线一致。对加载参数做了 14 组扫描（`prefill_chunk`
  32/64/76/115/128/230/256 × `overlap` × `npu_attention` × `threads`）：**默认值已是最优**——
  `prefill_chunk=64` 加 `overlap` 得 0.79 s；更大的 chunk 只减少 NPU 时间、CPU 串行份额反增；
  `overlap` 关掉慢 7%，`npu_attention` 关掉更慢，加线程无效。要消掉这段 prefill 差距，方向是
  NPU 内 rescale 直连（conv 输出窄格式、链式 int8）与大 M 卷积编排对齐 vendor，不是改配置或降
  分辨率能解决的。
  加载 `w8` 约 17.5 s；峰值内存 VmHWM 5.09 GB、VmRSS 4.0 GB。8 GB 的 RK3588 板（另有常驻 rtsp/webserver
  等占用 ~1.3 GB）上加载后只剩约 3.2 GB 可用，单图推理期间会掉到 ~1.0 GB；**跑之前先 `echo 3 >
  /proc/sys/vm/drop_caches`**，否则加载后仅剩 ~1.2 GB、第一张图就会触发 OOM killer。`--address-space-split`
  在 `.4` 不需要。`.14`（kernel 6.1）上三引擎共存时 NPU 连续 DMA 分配 32–64 MB 会失败
  （`rknpu_gem_get_pages: dma map ... fail`），加 `address_space_split=2` 即可跑通；板端测试 fixture 支持
  `RCDL_LLM_ADDRESS_SPACE_SPLIT=2`。`tests/test_llm_wevisone_board.py`（5 项，含 2 项 mask 解码）与
  `tests/test_llm_wevisone.py` 在 `.4` 上通过（27 passed / 1 skipped），在 `.14` 上用
  `address_space_split=2` 通过（26 passed / 2 skipped）；`RCDL_LLM_WEVISONE`、`RCDL_WEVISONE_TOKENIZER`
  指向转换后的目录。上文的 11 任务矩阵是两块 RK3588 板（`.4`、`.14`）的结果，基准、mask 与 fp16 在 `.4`
  上实测；`.14` 已同步带 premerge 的视觉塔与 mask 解码器，并跑通完整板端测试（含 mask 解码）。
- **`fp16` 在 8 GB 的 RK3588 板上跑不起来。** `fp16` 解码器权重 `weights.safetensors` 4.07 GB：默认加载
  （27 s）成功后第一层卷积就报 `RCDL npu: allocate 6291456 bytes of NPU memory (4083 MB in 502 buffers held
  already): Bad address (errno 14)`——NPU 单地址空间是 4 GB；改用 `--address-space-split 8` 加载
  （35 s）后，推理时进程被内核 OOM killer 杀死（`shmem-rss 4.5 GB`，8 GB 内存装不下两套地址空间）。
  这次只在 `.4`（8 GB V15B）上实测；`w8` 是这些板子的可用档位。
- **`w8` 是默认档**；`fp16` 在 8 GB 板上跑不起来（见上）；`w4` 是实验档（decode −36%、130 项 1.35×，但多个
  任务精度低于 w8，只验收了 5 个任务、mask 未验收，只覆盖 2 的幂 hidden 的 2B、4B 未验证）。Qwen3-VL 的
  w4 权重需要主机上 `rcdl.llm.w4_export` 自行校准导出，转换器本身不执行 GPTQ 校准。
- **一次一张图**，不支持视频。
- **许可证**：Apache-2.0，见检查点仓库的 `LICENSE`。

## 常见问题

**`ImportError: rcdl.llm needs the tokenizers package`**：运行 `conda install -c conda-forge tokenizers`（或 `pip install tokenizers`）。
看图还需要 `pillow`。

**`RCDL npu: no rknpu DRM node found under /dev/dri`**：有两种可能。

- NPU 驱动没有加载：`ls /dev/dri` 里没有 `renderD*`。
- 当前用户打不开这个节点。用 `ls -l /dev/dri/renderD*` 查看它属于哪个组，然后把用户加进去：
  `sudo usermod -aG video,render $USER`，再重新登录。见 [INSTALL.zh.md](INSTALL.zh.md#permissions)。

**`ValueError: prompt (…) + max_new_tokens (…) exceed the context (…)`**：对话已经超出了上下文。请删掉早先的轮次、调小
`max_new_tokens`，或者用更大的 `max_context` 加载模型（见[上下文](#上下文)）。服务对这样的请求返回 400。

**回复在句子中间断掉**：它写满了 `max_new_tokens`（Python 默认 256；服务端不给 `max_tokens` 时是 512）。请调大这个限制。

**思考模式的回复 `content` 为空**：模型还在推理时就到了长度限制。见[思考模式](#思考模式)。

**回复不停重复**：小模型的 greedy 回复可能陷入循环。请用 Qwen 建议的参数采样，其中包括 `presence_penalty`（见[采样](#采样)）。

**比这里的数字慢**：

- 可能有别的程序在用 NPU：见[与视觉模型共用 NPU](#与视觉模型共用-npu)。
- 第一次加载要从磁盘读 950 MB；之后加载约 1 秒。
- 请核对表中所用的板子、模型、调频设置和 prompt 长度。

**模型说错了事实**：这些都是小模型，0.8B 尤其如此。它们说话通顺，但在事实、人名和数字上可能自信地说错。重要的内容请核对，或者把事实写进
prompt 里给它；2B 懂得更多（[选哪个模型](#选哪个模型)）。

## 工作原理

所有线性层都在 NPU 上运行，三个核一起用：

- 每个 Gated DeltaNet 层和注意力层的输入、输出投影；
- MLP；
- 词表输出头。

其余部分由 CPU 的四个大核以 float32 完成：

- 各个 norm 和残差流；
- Gated DeltaNet 的因果卷积和它的递推状态；
- 在 float16 键值缓存上的注意力；
- SwiGLU 的乘积。

prompt 按块喂入（默认每块 64 个 token），所以 NPU 每块只读一遍各层权重；生成时每个 token 读一遍全部权重。

**长上下文的注意力**。prompt 的一块所在的上下文达到 1024 个 token 后，它的注意力里的两个矩阵乘移到 NPU 上以 float16 计算：分数（查询乘键），
以及按 softmax 分子加权的值。CPU 仍负责给分数加掩码、算 softmax、把各部分加起来。NPU 从它自己布局的一份缓存副本里读键和值，
这份副本在某一块需要时才补齐。生成时仍在 CPU 上算，因为一个 token 的注意力很小。

**两块同时在算**。多于一块的 prompt 同时算两块、相差一层：NPU 算一块的线性层时，CPU 算另一块的递推、注意力和 norm。块 b 的第 l 层要等块 b−1 的第 l 层算完
（它写了要读的递推状态和缓存），所以每一块算出的与单独算时完全一样：逐位相同。`overlap=False` 一次只算一块。在 32K token 的窗口上，这使 `fp16` 的困惑度变化 0.001%
（见[精度](#精度)）；`npu_attention=False` 全部留在 CPU 上。

两种精度：

| | 权重 | 进入 NPU 的激活 | 每 token 读的权重 |
|---|---|---|---:|
| `fp16` | float16 | float16 | 1.50 GB |
| `w8` | int8，每个输出通道一个 scale | int8，每个 token 一个 scale，在 CPU 上计算 | 0.75 GB |

`w8` 还用 Hadamard 变换做旋转：旋转残差流，并在 CPU 上旋转三个层的输入（Gated DeltaNet 和注意力的输出投影、MLP 的 down 投影）。

- 能折进权重的旋转都折进了权重。
- 它们不增加权重的字节数。
- 它们消除了 int8 激活本来会带来的大部分损失（见[精度](#精度)）。

NPU 精确地计算 int8 乘积，以 float32 交回整数和；CPU 再乘上该 token 和该通道的 scale。

**投机解码**。Qwen3.5 带一个多 token 预测（MTP）层：根据某个位置的隐藏状态和它后面的 token，起草再下一个 token。RCDL 默认用它解码。每一步：

1. 起草一个 token；
2. 把当前 token 和草稿一起送进模型（两行和一行一样，只读一遍权重）；
3. 如果模型自己在该位置的选择就是草稿，就接受它。

所以每步得到一个或两个 token，并且与逐 token 解码得到的 token 完全相同：

- **greedy**：token 相同，测试中逐 token 检查。
- **采样**：分布相同。每个 token 都从模型自己的 logits 中抽取，草稿只决定一步出几个 token。

草稿被拒绝时不需要拷贝就能撤销：Gated DeltaNet 保存两份状态，这一步把第一个 token 之后的状态写进备用的那份。

草稿的 logits 来自词表输出头，否则每次起草都要把它整个读一遍（`w8` 下 254 MB）。草稿词表把起草限制在模型实际会用到的 65536 个 token 上
（`draft_vocab.txt`，记在 `model.json` 里），这部分开销就只剩一小部分。草稿词表以外的 token 不会被起草，两种情况下输出都相同。
`load(..., speculative=False)` 逐 token 解码。

## 自己制作模型

只有自己制作模型目录时才需要这一节。下载得到的文件与此相同。

**转换**。模型是一个目录，由 Hugging Face 发布的 checkpoint 原样生成（`config.json`、`*.safetensors`、`tokenizer.json`、`tokenizer_config.json`）：

```bash
python -m rcdl.llm.convert Qwen3.5-0.8B qwen3.5-0.8b-w8 --precision w8
python -m rcdl.llm.convert Qwen3.5-0.8B qwen3.5-0.8b-fp16 --precision fp16
```

- **在哪里运行**：转换器只需要 numpy，所以也能在没有安装 RCDL 的机器上运行：`python path/to/rcdl/llm/convert.py SRC DST --precision w8`。
- **耗时**：在板子上 `w8` 约 3 分钟，`fp16` 约 1 分钟。2B 约 6 分钟，内存峰值 6.6 GB（`python -m rcdl.llm.convert Qwen3.5-2B
  qwen3.5-2b-w8 --precision w8`）；在板子上和电脑上转出的文件相同。
- **生成的文件：**
  - `model.json`：结构、尺寸、精度和各文件的 SHA-256；
  - `weights.safetensors`：引擎布局的权重，加载时原地读取；
  - 两个分词器文件。
- **选项**：`--no-rotate` 生成不带旋转的 `w8` 模型，用于对比（损失更大，见[精度](#精度)）；`--seed` 选择旋转的随机符号。
- **架构**：转换器读取 Hugging Face `config.json` 里的 architecture，支持 Qwen3.5（hybrid 与 dense Qwen3）、
  LFM3 / LFM3-VL、d1、PaddleOCR-VL 的 ERNIE-4.5、`LlamaForCausalLM`（MiniCPM5）、
  `NanbeigeForCausalLM`（循环层，`num_loops`）、`Spark2_5ForCausalLM`（滑窗/全注意力、部分 RoPE、头门控、GELU）
  以及 `JevForAudioDecision`（Qwen-Audio-3.1-Jev-Tiny：Qwen3.5 文本模型加音频编码器、适配器与决策头，后三者写入
  `audio.safetensors`）。

**草稿词表：**

```bash
python -m rcdl.llm.draft_vocab qwen3.5-0.8b-w8      # 在板子上约 20 分钟（2B 约 50 分钟）
```

它统计模型对内置中英文 prompt 的回复里出现的 token（用 `--text FILE` 可以加入自己的文本），保留最常见的 65536 个，不足时用最小的 id 补齐。

**视觉编码器**。Qwen3.5-0.8B 的视觉塔是 12 层视觉 Transformer（宽 768）；Qwen3.5-2B 的是 24 层（宽 1,024，
投影到 2,048）。StartLux-Decision 的 0.8B / 2B / 4B 目录各自带同架构的视觉塔（2B 的与 Qwen3.5-2B 的完全一致；
0.8B 的在位置表和 merger 上不同；4B 的投影到 2,560）。它们在 NPU 上以 float16 运行。

- **图像怎样变成输入**：图像按 Hugging Face 为这个模型做的图像预处理器的方式缩放：边长变成 32 的倍数，保持宽高比。每张图切成 16 × 16 的 patch，
  每 2 × 2 个 patch 变成语言模型输入的一行：576 patch 时，方图或 16:9 的照片 144 行，4:3 的 130 行。
- **编译尺寸**：一个编码器只按一种 patch 预算编译：0.8B 的是 576 个 patch（最多 144 行、147,456 像素）；2B 与
  StartLux-Decision 目录的是 2,048 个 patch（最多 512 行、524,288 像素）。小一些的图会补齐，补齐的部分在注意力里被屏蔽，
  不影响结果。`model.json` 的 `vision` 块记录预算（`patches`、`min_pixels`、`max_pixels`）；更大的图会缩小到预算内。
- **制作需要**：一台装有 torch 和带 Qwen3.5 类（5.8）的 transformers 的电脑做导出（只读取视觉塔的 `model.visual.*`
  权重，2B 与 4B 约需 6 GB 内存），再用本仓库的 NPU 编译器。

```bash
python -m rcdl.llm.vision export Qwen3.5-0.8B out/                 # vision_576.onnx、.npz、_sample.npz
python -m rcdl.llm.vision export Qwen3.5-2B out2/ --patches 2048   # vision_2048.*（StartLux 的 checkpoint 同样做法）
PYTHONPATH=scripts python -m rnpu out/vision_576.onnx out/vision_576.rnpu --precision fp16 \
    --sample out/vision_576_sample.npz
PYTHONPATH=scripts python -m rnpu out2/vision_2048.onnx out2/vision_2048.rnpu --precision fp16 \
    --sample out2/vision_2048_sample.npz
python -m rcdl.llm.vision attach qwen3.5-0.8b-w8 out/vision_576.rnpu
python -m rcdl.llm.vision attach qwen3.5-2b-w8 out2/vision_2048.rnpu
python -m rcdl.llm.vision attach startlux-decision-v1.1-0.8b-instant-w8 out3/vision_2048.rnpu  # 由它自己的 checkpoint 导出
```

- **`--sample`**：编译器按它设定 float16 的范围。不给它，编码器输出的精度会下降：与 float32 的余弦从 0.9995 降到 0.993。
- **`attach`**：把编码器和它的表（`.npz`：位置表与旋转频率）复制进模型目录，并记在 `model.json` 里。模型须由这个版本转换：它的 `model.json`
  里有多模态旋转位置的描述。
- **每张图的耗时**：NPU 上 277 ms（固定频率），另加 CPU 约 25 ms。CPU 负责缩放图像，以及为没见过的尺寸计算位置表。
- **不提供 int8 编码器：**
  - 按常规方式编译出来，输出是错的：余弦只有 0.1–0.4。
  - 它最多只省五分之一的时间。编码器的时间大头花在 CPU 与 NPU 之间的交接上，不在矩阵乘法上。

### Qwen3-VL

语言模型和视觉编码器需要来自同一份 `Qwen3VLForConditionalGeneration` 权重。
用 `rcdl.llm.convert` 转换文字权重，然后按照上面的步骤导出、编译和挂接视觉编码器。
使用 576 个图像块导出时，第一个输出为 `embeds`，后面依次是各个 DeepStack 层的输出。
请将 `.rnpu` 与 `.npz` 配套使用。更换视觉编码器或调整图像块数量时，两份文件都要重新生成。

转换后的目录使用模型格式 3，Python 包和原生库均需支持 Qwen3-VL。准备好模型后可以运行
`rcdl-cli -m MODEL_DIR --image data/images/bird.jpg --image data/images/bus.jpg -p "请按顺序说出两张图片中的主要物体。"`

实验性 W4 路径在 RK3588 上运行，需另外准备经过校准的 GPTQ 权重，旋转方式和缩放系数要与转换器匹配。
转换器本身不执行 GPTQ 校准。RK3576 请用 W8。

腾讯的 WeVisOne-VL 转换和挂接方式相同；`rcdl.llm.wevisone` 提供它的任务提示与回复解析
（[视觉任务：WeVisOne-VL](#视觉任务wevisone-vl)）。

## 精度

与 Hugging Face transformers 的 Qwen3.5-0.8B（float32）在相同的 token id 上对比。测试文本是 WikiText-2 的 test 划分，分成 32 个 512 token 的窗口。
每个窗口里，位置 256–510 的 logits 给其后的 token 打分，共 8160 个目标。「top-1」是模型最可能的下一个 token 与 float32 模型一致的比例。

| | 困惑度 | 相对 float32 | top-1 |
|---|---:|---:|---:|
| Hugging Face，float32 | 15.2279 | | |
| RCDL `fp16` | 15.2280 | +0.001% | 99.8% |
| RCDL `w8` | 15.2626 | +0.23% | 97.6% |
| RCDL `w8 --no-rotate` | 15.5085 | +1.84% | 93.6% |
| rkllm 1.3.1 W8A8（其主体，配 float32 输出头）¹ | 15.6756 | +2.94% | |

¹ rkllm 只返回最后一个位置的 logits。因此它的困惑度用的是它能对每个位置返回的最后隐藏状态，再经过 checkpoint 的 float32 输出头算出。
带它自己的 int8 输出头的完整数字只会更高，不会更低。

在这个近无损的区间里，困惑度会因为一些既不让模型变好也不让它变坏的细节（比如旋转的随机符号、求和的顺序）而变动零点几个百分点。
top-1 一致率是更稳定的指标。RCDL 0.4.0 测得 `w8` 为 15.2480（+0.13%）：CPU 上更快的指数函数和调整过顺序的求和，让它在这里变动了千分之一，
在下面的长窗口上则往另一个方向变（+0.11% 到 +0.07%）；没有 int8 激活要舍入的 `fp16` 变化不到 0.001%。

在长文本上，两种精度都与 float32 保持接近，也不随位置漂移：

- 2 个 32,768 token 的窗口：`w8` 相对 float32 +0.07%，top-1 一致率 97.7%。按每 4,096 个 token 一段看，在 −0.07% 到 +0.24% 之间，
  不随位置变差。
- 其中第一个窗口用 `fp16`：相对 float32 +0.001%。

在 8 个对话 prompt、各 128 个 token 上：

- **`fp16`**：greedy 输出只在几乎打平的位置与 float32 分开，那里 float32 前两个候选相差不到 0.007。
- **`w8`**：回复通顺，算术正确。它在几个到几十个 token 之后与 float32 分开，多数也在几乎打平的位置。

选择题（0-shot，取 logit 最大的选项字母作为答案），MMLU（test）和 C-Eval（validation）各 500 题：

| | MMLU | C-Eval |
|---|---:|---:|
| Hugging Face，float32 | 43.4% | 51.6% |
| RCDL `fp16` | 43.2% | 51.8% |
| RCDL `w8` | 43.2% | 51.4% |
| rkllm 1.3.1 W8A8（其主体，配 float32 输出头）¹ | 39.0% | 47.6% |

500 题时，一个标准误约为 2.2 个百分点。RCDL 0.4.0 测得 `w8` 为 45.0% / 51.2%，`fp16` 为 43.0% / 52.0%：同上的运算顺序变化，在一个标准误以内。
这一页以前写的是 `w8` 43.2% / 50.6%、`fp16` 43.8% / 51.6%：打分用的命令行工具把其中 16 个 prompt（长 66、194 或 322 个 token）算错了，这个 bug 已经修复。

**图像**。在五张照片上，与拿到同样像素的 Hugging Face float32 模型对比。照片分别是方图、16:9、3:4、5:4，以及一张放大的小图。

- prompt 的 token id 与旋转位置完全相同。
- 编码器输出的行与 float32 的平均余弦相似度为 0.9995–0.9997。
- `fp16` 的 greedy 描述在其中三张上 64 个 token 逐个相同；另两张在 float32 前两名 logit 相差 0.006 和 0.021 处分开。

**Qwen3.5-2B**（`w8`），同样对它自己的 float32 模型：

- 困惑度 10.6652 对 10.6327（+0.31%），top-1 一致率 97.8%；
- 2 个 32,768 token 的窗口：+0.26%，top-1 一致率 98.0%；每 4,096 个 token 一段在 +0.04% 到 +0.71% 之间，最大的在窗口开头，不随位置变差；
- MMLU 57.6%、C-Eval 61.0%（float32 为 57.8% 与 61.0%），97.0% 与 95.4% 的题与 float32 选的相同；
- 8 个对话 prompt 上，投机解码与普通 greedy 的 token 相同；
- 工具调用见[选哪个模型](#选哪个模型)。

**两种喂入方式与两块板**：上下文在 1024 个 token 以内时，按块喂入 prompt 与逐 token 喂入给出逐位相同的结果，`fp16` 和 `w8` 都是。超过之后，
块的注意力在 NPU 上以 float16 计算，逐 token 仍在 CPU 上：两者在 float16 舍入的范围内一致（测试里 1500 个 token 的 prompt 之后，下一个 token
相同，logits 相差不到 0.5）。两块同时算与一次一块逐位相同。测试用的两块板（RK3588S 和 RK3588）上，困惑度的每个目标也逐位相同。

## 速度

**Qwen3.5 W8，RCDL 0.14.0**。在一块 RK3588S 上用全部 3 个 NPU 核、4 个工作线程，每块预填 64 个 token。
速度单位为 token/s，计时不含模型加载。

- **固定频率**下，NPU 为 1 GHz，DDR 为 2,112 MHz，CPU 使用 `performance` 调频。
- **默认调频**沿用板子原有设置，CPU 使用 `schedutil`。

**固定长度输入**。`llm_run bench` 读入固定的 token ID 序列，再逐个生成 64 个 token。每轮开始时清空上下文。
每种长度预热一次后测三次。生成速度取中位数，预填速度按输入长度除以预填时间的中位数计算。
前两种长度的上下文容量为 1,024 个 token，最长一组为 2,304 个。

| 模型 | 调频 | 生成，输入 64 / 512 / 2,048 个 token | 预填 64 / 512 / 2,048 个 token |
|---|---|---:|---:|
| 0.8B | 固定频率 | 29.4 / 28.9 / 28.0 | 563 / 625 / 597 |
| 0.8B | 默认调频 | 29.3 / 28.9 / 28.3 | 572 / 629 / 597 |
| 2B | 固定频率 | 14.1 / 14.0 / 13.8 | 379 / 435 / 420 |
| 2B | 默认调频 | 12.5 / 12.3 / 12.2 | 352 / 432 / 425 |

更长的 prompt 见 [0.8B 的上下文](#上下文)与 [2B 的长 prompt](#选哪个模型)。

**对话**。8 条对话 prompt 长度为 24–323 个 token。每条在每种模式下各跑一次，贪心生成 128 个 token（`--suppress 248044`），首个 token 来自预填。
表中速度与草稿接受率分别取 8 条结果的算术平均。投机解码使用草稿词表，本次测试中每条回复都和逐 token 生成的结果完全相同。

| 模型 | 调频 | 逐 token 生成 | 投机解码 | 草稿接受率 |
|---|---|---:|---:|---:|
| 0.8B | 固定频率 | 29.0 | **39.2** | 65.6% |
| 0.8B | 默认调频 | 28.9 | **37.0** | 65.6% |
| 2B | 固定频率 | 14.0 | **20.4** | 70.2% |
| 2B | 默认调频 | 12.4 | **17.4** | 70.2% |

**读取权重**。固定频率下，输入 512 个 token 后逐个生成时，0.8B 每步读取 751.9 MB 权重，2B 为 1,881.3 MB。
乘以生成速度，得到读取权重的有效带宽，分别为 21.7 和 26.3 GB/s。投机解码命中时，一次读取可以生成两个 token。

**预填时间分解**。默认调频下，0.8B 预填 8,192 个 token，关闭块间重叠（`--no-overlap`）耗时 17.54 秒，
默认开启重叠时耗时 16.14 秒。两项均取三个独立进程的中位数。下表来自关闭重叠、只做预填的测试，各项分别取中位数。

| 环节 | 耗时 |
|---|---:|
| NPU 上的线性层和长上下文注意力矩阵乘 | 5.37 s |
| CPU 上的 Gated DeltaNet 递推 | 5.33 s |
| CPU 准备 NPU 输入和处理输出 | 4.18 s |
| CPU 上其余的注意力计算，包括掩码和 softmax | 2.65 s |

**早期对照**。以下测试使用不同的输入或模型格式，0.14.0 未复测。RCDL 各行均使用 Qwen3.5-0.8B。

| 早期测试 | prompt 长度 | 生成（token/s） | 预填（token/s） |
|---|---:|---:|---:|
| RCDL `fp16`，固定频率 | 64 / 512 / 2,048 | 17.4 / 16.8 / 16.9 | 415 / 466 / 446 |
| RCDL `w8`，投机解码续写 WikiText，固定频率 | 512 / 2,048 | 42.7 / 34.1 | — |
| rkllm 1.3.1 W8A8，固定频率 | 39 / 266 / 746 | 23.4 / 23.3 / 22.2 | 137 / 178 / 200 |
| rkllm 1.3.1 W8A8，默认调频 | 39 / 266 / 746 | 12.4 / 12.9 / 13.2 | 105 / 150 / 168 |

rkllm 各行采用它自己的计时。两组 WikiText 续写的草稿接受率分别为 94% 和 83%。早期不用草稿词表的对话测试为 34.3 token/s。

**加载与内存**。早期测试中，文件在页缓存时，加载 0.8B `w8` 约需 1 秒，0.8B `fp16` 和 2B `w8` 各约 2 秒。
上述三种配置的权重分别约占 0.75、1.5 和 1.9 GB，键值缓存和工作缓冲另占内存。
在 RK3576 上，两款 `w8` 模型的早期加载时间分别为 1.5 秒和 3.3 秒。

### 在 RK3576 上

同一份模型目录可以直接在 RK3576 上加载，用两个 NPU 核或其中一个。下表是一块板子（内核 6.1.141，16 GB）上每秒的 token 数：512 个 token
的 prompt 之后生成 64 个，NPU 950 MHz，DDR 2736 MHz，CPU 用 `performance` 调频。用 RCDL 0.14.0 的 W8 模型预热一次，取之后三次的中位数。

| `w8` | 生成 | prompt |
|---|---:|---:|
| Qwen3.5-0.8B + 投机解码，使用草稿词表 | **26.2** | 243 |
| Qwen3.5-0.8B | 17.6 | 251 |
| Qwen3.5-2B | 8.3 | 192 |
| LFM3-1.7B | 9.2 | 243 |
| PaddleOCR-VL-1.8 的解码器 | 35.2 | 455 |

- **结果与 RK3588 相同**：在 100 和 1500 个 token 的 prompt 之后，Qwen3.5-0.8B 与 2B、LFM3-1.7B、LFM3-VL-2B、d1-2B、PaddleOCR-VL-1.8 的 logits
  逐位相同。关于图像的回答措辞可能不同：视觉编码器的 float16 结果在两种芯片上不是逐位相同。
- **生成**约为 RK3588S 的 60%：内存带宽较低。
- **读 prompt** 约为它的 40%。NPU 部分的耗时是 1.7 倍，但大部分时间花在 CPU 上：A72 核上的 Gated DeltaNet 递推，以及 NPU 输入输出的搬运。

## 限制

- **芯片**：RK3588 / RK3588S 和 [RK3576](#在-rk3576-上)。
- **模型**：Qwen3.5-0.8B 与 Qwen3.5-2B，以及 LiquidAI 的模型（[见上文](#liquidai-的-lfm3-模型与-d1)）。预转换的 2B
  下载包只有文字；可以自己挂上视觉编码器（[见上文](#自己制作模型)）。
- **图像**：最多到视觉编码器的 patch 预算：0.8B 的 576 patch 为 147,456 像素，2048 patch 编码器（2B 与
  StartLux-Decision）为 524,288 像素；更大的会缩小。不支持视频。
- **长 prompt**：受 CPU 限制：每个 token 的 Gated DeltaNet 递推和注意力的 softmax 都在 CPU 上算（见[上下文](#上下文)）。
- **请求**：最多四个一起生成（`--sequences`）。
