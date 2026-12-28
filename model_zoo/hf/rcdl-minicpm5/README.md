---
license: apache-2.0
library_name: rcdl
base_model: openbmb/MiniCPM5-2B
base_model_relation: quantized
pipeline_tag: text-generation
language: [en, zh]
tags: [rockchip, rk3588, npu, edge, llm, minicpm, chat, tool-calling]
---

# MiniCPM5-2B W8 for RCDL

Run [OpenBMB’s MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B/tree/d51d4c66ed6602a87bb6db31e61f0517e04cac22) on an RK3588 or RK3588S NPU. This **2.53 GB text model** supports multi-turn chat, thinking and structured tool calls with [RCDL 0.14.0](https://github.com/ruisv/rcdl/releases/tag/v0.14.0) or later. The model runs locally, including prompt processing and generation. The tool caller decides which functions to execute.

## Install and chat

On an aarch64 Linux board with an RKNPU 0.9.x driver, check access to the NPU using the [installation guide](https://docs.rcdl.org/en/install/). Run the commands from the same directory.

```bash
conda create -n minicpm -c https://mirrors.ruis.ai/conda -c conda-forge "rcdl>=0.14.0" tokenizers huggingface_hub
conda activate minicpm
hf download ruisv/rcdl-minicpm5 --include "minicpm5-2b-w8/*" --local-dir .
rcdl-cli -m minicpm5-2b-w8 --space-split 21 -i
```

For an OpenAI-compatible client, start a local server and use `http://127.0.0.1:8000/v1` as its base URL. Set the model ID to `minicpm5-2b-w8`. The server parses the model’s tool calls and returns them in `message.tool_calls`.

```bash
python -m rcdl.llm.serve minicpm5-2b-w8 --host 127.0.0.1 --port 8000 --max-context 8192 --space-split 21
```

```python
import rcdl.llm

m = rcdl.llm.load("minicpm5-2b-w8", max_context=8192, address_space_split=21)
messages = [{"role": "user", "content": "Explain how a robot detects an obstacle."}]
print(m.chat(messages, max_new_tokens=128))
```

The Python example loads another model instance. Stop the server first on memory-constrained boards. RCDL defaults to greedy decoding with thinking off. For thinking, pass `enable_thinking=True` to `m.chat` and reserve more output tokens. See the [language model guide](https://docs.rcdl.org/en/llm/).

## Measurements

| Test | Original FP32 | RCDL W8 on RK3588S |
|---|---:|---:|
| WikiText-2 perplexity, 32 windows of 512 tokens | 13.573 | 13.632 |
| Next token equal to FP32, 8,160 positions | — | 96.83% |
| MMLU, 500 questions | 56.4% | 55.4% |
| C-Eval, 500 questions | 59.4% | 59.8% |

| Input length | Generation speed |
|---:|---:|
| 64 tokens | 11.68 tokens/s |
| 2,048 tokens | 10.47 tokens/s |
| 8,192 tokens | 7.67 tokens/s |

These RK3588S timings use RCDL 0.14.0, a 1 GHz NPU, memory at 2,112 MHz and the CPU performance governor. We used two NPU address spaces, split at layer 21. Each speed is the mean of three runs requesting 128 new tokens, with space reserved for the reply. A 512-token prompt took 1.89 seconds on average, about 271 tokens/s. Model loading is excluded.

**Long prompts.** Use `--space-split 21` on the CLI or server, or `address_space_split=21` in Python. This places the second half of the 42 layers in a second NPU address space. On a 16 GB RK3588S with RKNPU 0.9.8, a single 8,192-token input failed to map a new NPU buffer in one address space. It succeeded with the split. Available system memory fell by up to 4.25 GB. Peak process RSS, including mapped files, was 5.78 GB. Allow at least 5 GiB of free memory and reserve context space for the reply.

**Tool calls.** On 20 synthetic requests, 17 produced relevant calls and three produced none. The ordered names and arguments matched our host W8 reference on 19 of 20 requests, including three where both returned no calls. In a separate set of 19 BFCL tool tasks with nonempty reference calls, 18 passed the argument checks. The extra thinking-mode request produced both requested calls. Treat these small checks as examples of behavior. Accuracy on your own tool schema may differ.

## Conversion and license

RCDL converted the original checkpoint at revision `d51d4c66` to int8 weights with per-output-channel scales and Hadamard rotations. The files in `minicpm5-2b-w8/` are intended for RCDL. `model.json` records the architecture and file digests. The folder includes the original tokenizer, template and licensing information. OpenBMB did not produce or review this conversion. See [LICENSE](minicpm5-2b-w8/LICENSE) and [NOTICE.md](minicpm5-2b-w8/NOTICE.md).

## 中文

这是 OpenBMB MiniCPM5-2B 的 RCDL W8 文本模型，约 **2.53 GB**，支持对话、思考与工具调用。需要 RCDL 0.14.0 或更新版本，参考上面的命令在 RK3588 或 RK3588S 上下载安装。模型由 RCDL 转换，原模型采用 Apache-2.0 许可，转换说明见目录内的 NOTICE.md。

```bash
rcdl-cli -m minicpm5-2b-w8 --space-split 21 -p "用两句话说明机器人如何识别障碍物。"
```

在 Python 中用 `rcdl.llm.load("minicpm5-2b-w8", address_space_split=21)` 加载。默认关闭思考，使用贪心解码。需要工具调用时，向 `chat_message` 传入 `tools`，从返回值读取 `tool_calls`。接入本机服务时使用上方的启动命令和 `/v1/chat/completions` 接口，由应用检查并执行工具请求。[完整指南](https://docs.rcdl.org/llm/)

RK3588S 固定频率，按第 21 层拆分 NPU 地址空间。预填 512 个 token 平均用时 1.89 秒。输入 64、2,048 和 8,192 个 token 后，生成速度分别为 11.68、10.47 和 7.67 token/s。每种长度预留 128 个新 token 的空间，各测 3 次取平均。

长输入建议使用 `--space-split 21`。在 16 GB RK3588S 上，单个 NPU 地址空间无法为一次 8,192 个输入 token 分配所需缓冲。将后 21 层放入第二个地址空间后，同一输入通过，系统可用内存最多减少 4.25 GB，进程峰值 RSS 为 5.78 GB（含文件映射）。建议预留至少 5 GiB 空闲内存，并在上下文里给回复留出空间。

20 个合成工具请求中，17 个返回了相关调用，3 个未调用。按函数名、参数和顺序比较，有 19 个请求与主机 W8 参考完全相同，其中 3 个双方都没有发起调用。另测 19 个参考调用非空的 BFCL 任务，18 个通过参数检查。一个开启思考的双工具请求正确返回了两项调用。
