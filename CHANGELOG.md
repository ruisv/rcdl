# 版本记录

[English](CHANGELOG.en.md)

RCDL 的所有重要变更都记录在这里。格式遵循 [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)，版本号遵循 [Semantic Versioning](https://semver.org/spec/v2.0.0.html)。

## [Unreleased]

### 新增

- **Chinese-CLIP ViT-B/16 中文以文搜图（导出与查询表脚本）。** `scripts/chinese_clip_export.py` 把 OFA-Sys/chinese-clip-vit-base-patch16（Apache-2.0）导出为两个 ONNX：图像塔（squash 到 224×224 的 RGB，ImageNet 风格 mean/std 折进图里，输出 `[1,512]`）和文本塔的 12 层 transformer（输入是已查好的词向量 `[1,52,768]`，词嵌入 `Gather` 留在分词器一侧，embedding 模块的位置/token-type 表与其 LayerNorm 折在图内，取 `[CLS]` 位置后投影；cn_clip 的编码器不带 attention mask，填充行是参考输出的一部分，不要去掉）。fp16 编译后分别为 184 MB 与 176 MB（attention 逐头融合、softmax 走 token 轴，无需合法化改写；图像塔是 ViT，与 SigLIP 一样不做 int8）。`scripts/chinese_clip_queries.py` 在主机端把中文查询列表编成 `[N,512]` 单位长度查询表（`.npy` + 标签 sidecar），板端用已有的 `engine.embedder()` + `EmbeddingBank` 检索，不新增任务类。RK3588 实测（RCDL 0.13.0 bindings）：图像塔对 f32 ONNX 参考的 cosine 为 1.0000（4 张图，102–129 ms/帧），文本塔为 0.999–1.000（10 条查询），端到端 `bus.jpg`→「一辆公交车」、`bird.jpg`→「一只鸟」。板端还没有分词器（cn_clip 的 BERT 分词依赖 torch），查询表仍在主机端生成；文本塔 W8（约 100 MB）与板端分词器是后续步骤。导出脚本内置与 transformers 参考输出的逐项对比（交叉模态相似度矩阵误差 2.7e-5）；transformers 4.57 的 `get_text_features` 对该 checkpoint 读 `pooler_output`（构造时无 pooler，为 None），脚本自行按 cn_clip 的 argmax/`[CLS]` 语义取参考。**板端分词器已落地**：`scripts/chinese_clip_tokenizer.py` 用纯 Python 重写 BERT BasicTokenizer + WordPiece（零依赖，读同一份 vocab.txt），与 transformers 4.57 在 15 组查询（中文、中英混排、全角、标点、数字）上 token ids 完全一致；RK3588 板端实测 ids 零差异，板端分词→词向量查表→fp16 文本塔全程 ~40 ms/查询，与宿主查询表 cos 0.9988–0.9993，检索 top-1 不变。`scripts/chinese_clip_queries.py` 增 `--vocab-txt`/`--emb-table`/`--text-onnx` 零 torch 路径（塔前向走 onnxruntime），与 torch 路径生成的查询表 cos=1.000000。**文本塔 W8 评估结论为不可用**：92 MB int8（`--precision int8 --int8-linear`，58 条领域查询校准）对 f32 参考的 cosine 只有 0.63–0.70（minmax）/0.65–0.71（mse），`--bias-correct` 无改善——12 层 transformer 的舍入累积进单位长度向量，与 SigLIP 的 int8 塌缩同类；核心检索存活但 4 图中 2 图 top-1 重排，快照检索不能接受，文本塔维持 fp16（176 MB）。步骤与实测数字见 `docs/MODELS.md` 的 "Chinese-CLIP: the text side is a query, not a table"。
- **EmbeddingGemma 2 升级评估（以文搜图暂不替换 Chinese-CLIP）。** 评估了 `google/embeddinggemma-2`（Apache-2.0，740M 全模态嵌入：文本塔 270M + 视觉 170M + 音频 300M，768 维）：新增 `scripts/embeddinggemma2_export.py` 把文本塔导出为 ONNX（`inputs_embeds [1,128,512]` + `attention_mask [1,128]` → 对有效 token 做 mean pool 的 `[1,768]`；548 MB f32，ORT 与 torch 余弦 1.00000000；需带 `embedding_gemma2` 实现的 transformers 5.20+）。RK3588（RCDL 0.13.0 bindings）实测：fp16 `.rnpu` 264 MB，与 f32 参考余弦 0.999999（10 条短查询）/0.999997–0.999998（6 条填满 128 token 的长查询），无 NaN，132.8 ms/查询；int8（`--precision int8 --int8-linear`，64 条查询校准）135 MB、余弦 0.9596–0.9858（均值 0.9758）、136.9 ms/查询且 top-1 分差约减半，不采用；模型卡警告 fp16 激活越界，编译器提示 17/48 个激活表余量不足 6×，但已测输入（≤128 token）未溢出。图像嵌入不是单塔：需 Gemma 4 视觉塔（170M）+ 同一文本塔再跑约 270 个 token 的图像 soft tokens，是新管线，未移植。主机 fp32 对比（18 条中文查询 × 8 图，与 Chinese-CLIP 同一套基线）：EG2 query→image top-1 7/9 vs Chinese-CLIP 8/9（两例分差 0.005–0.007），image→query 严格标签 8/8 vs 6/8（语义上两者都 8/8）。结论：以文搜图维持 Chinese-CLIP fp16；EG2 文本塔可作纯文本语义检索候选（纯 Python 分词器与文本编码脚本见下条）。数据与步骤见 `docs/MODELS.md` 的 "EmbeddingGemma 2: a text tower that runs, and an image side that is another model"。
- **EmbeddingGemma 2 文本塔接入（板端纯文本语义检索，RK3588）。** 新增 `scripts/embeddinggemma2_tokenizer.py`：零依赖纯 Python 实现 Gemma 分词器（读 tokenizer.json：24 个 added tokens 先切分、空格→▁、514,906 条 BPE 合并、`<0xXX>` 字节回退、`<bos>+ids+<eos>`；截断保留特殊 token，右对齐 padding mask），与 transformers 5.20.2 在 664 条文本（中英混排、标点、数字、全角、emoji、空白、特殊 token、长文本）上 ids/截断/pad/mask 零差异；板端 18 条查询 0 差异、0.19 ms/条，tokenizer.json 启动载入 1.8 s。新增 `scripts/embeddinggemma2_text.py`：文本列表 → 纯 Python 分词 → bf16 位词表 uint16 查表（×sqrt(512)，或已缩放 f32 表）→ 文本塔（主机 onnxruntime / 板端 `rcdl.Engine`）→ 有效 token mean-pool → L2 归一化 [N,768] `.npy` + labels，`--kind query|document|plain` 套用模型卡的指令前缀。板端 .3 实测（fp16 264 MB `.rnpu` + 268 MB 词表，RCDL 0.13.0）：8 条中文查询 + 24 条候选文档（含近义干扰项），含分词与查表 142.4 ms/查询、137.1 ms/文档；与主机 f32 参考余弦 0.999996–0.999999；`rcdl.EmbeddingBank` 检索 top-1 8/8 命中（主机 f32 同样 8/8），top-3 集合一致，最大分差 6.8e-4，最小 top-1 分差 0.0637（主机）/0.0636（板端）。限制：导出固定 128 token（更长文本在窗口处截断）；测试集为手工小集，只证明链路可用。**已用板上 RCDL 0.15.0 运行时（`/home/linaro/mm-gd-src`，0.15.0 源码构建）复验**：同样 8 查询×24 文档编码 138.7 ms/查询、135.1 ms/文档，分词 0 差异，检索仍 8/8 top-1；向量与 0.13.0 运行时逐位相同（max|Δ|=0.0）；同一负载窗口 A/B（18 查询×3 次）文本塔 0.15.0 140.3 ms/查询 vs 0.13.0 149.0 ms/查询，余弦均 0.999998–0.999999（另会话 `cmake --build -j8` 占用 8 核时曾读到 320 ms，上述为空载 load 2.6 的数据）；Chinese-CLIP 板端 E2E 在 0.15.0 复现 0.13.0 结果（10 查询 405 ms≈40 ms/条、cos 0.9988–0.9993、图像塔 100.9–103.3 ms、top-1 标签不变）；`.rnpu` 格式 3/4 两个运行时都能读，无需重编译。用法与数据见 `docs/MODELS.md` 的 "EmbeddingGemma 2's text tower on the board: a text-only semantic index"。
- **`TextEmbedder` 文本塔任务类与 Python 绑定（库内集成）。** `include/rcdl/tasks/embedding.h` / `src/tasks/embedding.cc` 新增 `rcdl::TextEmbedder`：构造时校验引擎恰有两个 float32 输入（`[1,seq,hidden]` 词向量 + `[1,seq]` attention mask）并解析 `dim/seq/hidden`，`embed()` 运行引擎、按 `outputAsFloat`+`decodeEmbedding` 解码 mean-pool 输出并可选 L2 归一化；词嵌入 Gather 与分词器留在调用方，C++ 侧不持有任何 tokenizer 格式或 262144 词表。`src/python/rcdl_py.cc` 绑定 `TextEmbedder`（`engineFrom`/`keep_alive`，`floatData`/`elemCount`，`gil_scoped_release`）；`python/rcdl` 导出并新增 `Engine.text_embedder()` 与 `rcdl.embed_text()`（把已查好并 `×sqrt(hidden)` 缩放的词向量 `[1,seq,hidden]` + mask 送进塔，返回单位长度 `[dim]`）。入库测试：`tests/test_embeddinggemma2.py`（合成 tokenizer.json 测 BPE 每步只合并最优一对/字节回退/added tokens/保留特殊 token 的截断/右对齐 pad/mask、真实 tokenizer.json 对比 transformers 5.20.2 参考 ids、bf16 表解码与前缀管线；本机 Windows 需 `--noconftest`，仓库 conftest 用了 POSIX `pthread_sigmask`）与 `tests/test_embeddinggemma2_board_py.py`（分词 ids→查表→TextEmbedder→EmbeddingBank top-1 vs 主机 f32 参考），配套 `tests/fixtures/embeddinggemma2_text_ref.npz` 与 `embeddinggemma2_tokenizer.json`。板端 0.15.0 源码独立构建（`/dev/shm/eg2-src` 从本仓库 tar 解包、0.15.0 runtimes 的 nanobind 头）rcdl_py 含 TextEmbedder 0 错误，`pytest` 16 passed。`scripts/fetch_models.sh` 登记 `embeddinggemma2/*`（convert 行），`model_zoo/README.md` 增“Text embedding models (converted by script, not published here)”。
- **EmbeddingGemma 2 图像侧（视觉塔 + 长序列文本塔 over soft tokens）已导出并在板端验证（以文搜图维持 Chinese-CLIP）。** 新增 `scripts/embeddinggemma2_image_export.py`：导出 Gemma 4 视觉塔 `eg2_vision_280.onnx`（`pixel_values [1,2520,768]` + `image_position_ids [1,2520,2]` → soft `[1,280,512]` + soft_mask `[1,280]`，671.7 MB；前向按 transformers 5.20.2 `modeling_gemma4` 的 `pixel_position_ids`/`masked_fill`/`one_hot` 权重池化推导）与长序列文本塔 `eg2_text_284.onnx`（`inputs_embeds [1,284,512]` + `attention_mask [1,284]` → `[1,768]`，`position_ids=cumsum(mask)-1`，mean-pool，548.6 MB）。`scripts/embeddinggemma2_image.py` 用两图运行（`--inputs` 用 processor 张量，`--images` 用 PIL 近似预处理），soft tokens 注入 `[<bos>,<|image|>,…,<image|>,<eos>]`（BOS=2/BOI=255999/EOI=258882/EOS=1，padding mask 0）。主机 ORT 两图 vs 完整模型 cos=1.00000000（bus.jpg 及 8 张 eval 图全部 1.0）；板端 fp16 编译（视觉塔 358 MB、3,492 NpuConv / 文本塔 264 MB、3,620 NpuConv）后 8 图 cos min 0.999981 / mean 0.99999、norm=1、无 NaN。但板端每图 13.5–17.4 s（358 MB 视觉塔 + 284-token 文本塔在板 CPU/PL 上），比 Chinese-CLIP 图像塔 ~110 ms 高出两个数量级——以文搜图维持 Chinese-CLIP fp16，EG2 仍是文本语义索引。编译警告若干激活表 headroom <6×，输入范围须取最宽样本防 NaN。步骤与实测见 `docs/MODELS.md` 的 "EmbeddingGemma 2's image side: a vision tower plus the text tower over soft tokens"。
- **GroundingDINO 短语检测（提示词在导出时固化）。** `GroundingDinoDetector`（`include/rcdl/tasks/grounding_dino.h`）和 Python 的 `engine.grounding_dino_detector()` 运行 GroundingDINO tiny 的图像部分：文本塔（BERT）在主机端导出时运行一次，prompt 的文字特征、token 掩码、位置编码等折进图里，板端模型只有一个图像输入和 `logits[1,900,256]`、`boxes[1,900,4]` 两个输出；换 prompt 就是重新导出。每个短语占用的 token 区间由导出脚本写在模型旁的 `<名称>.prompt.txt`（`<begin> <end> <label>`）里，检测器校验区间不超过模型的 token 数；短语分数取区间内最大的 token 概率，同时达到 `text_thresh`（0.25）和 `box_thresh`（0.35）才算检测，无 NMS。纯函数 `decodeGroundingDino` / `rcdl.decode_grounding_dino`，导出脚本 `model_zoo/grounding_dino/export_onnx.py`（`F.grid_sample` 的网格转 float32、填充 token 用有限下限、常量掩码的缩放写成常量而不是 `Resize` 节点），步骤见 `model_zoo/grounding_dino/README.md`。导出时把融合注意力和可变形注意力两处前向改为数学等价的写法（去掉 softmax 前的全局最大值平移和恒为空的掩码、可变形注意力逐层加权累加），图节点由 5,817 变为 6,238（`Concat` 204→138、`ReduceMax` 13→1）。RK3588 上 800×800 fp16 模型单核每帧约 4.45 秒（改写前 6.8 秒；编译器的 `unroll_batch` 只展开模型输入的 batch、导出把可变形注意力采样点轴放到查询前面、`buildGridSample` 把偏移和权重提到通道循环外，分别降到 5.34 / 5.0 / 4.45 秒；v7 编译后 5,362 个节点，NPU 部分约 1.25 秒）；`bus.jpg` 上 5 个检测（4 person、1 bus）与浮点模型一致（框 IoU 0.9928–0.9970，分数差 ≤0.0621），15 张标准与极限图中 14 张全部一致（`bird.jpg` 有一个 fp16 边界多检 `person 0.398`）。

## [0.15.0] - 2026-12-30

### 新增

- **Qwen3-VL 支持**（RK3588，W4）。`convert.py` 转换 `Qwen3VLForConditionalGeneration`，视觉编码器导出 DeepStack 的多路特征，C++、Python 和 `rcdl-cli --image` 都能用，一次可以看多张图。我们用 Qwen3-VL-4B-Instruct 在 8 GB 的 RK3588 上测过；不提供转换好的权重，请[自己转换](docs/LLM.zh.md#qwen3-vl)。W4 是实验性的，要另外准备校准过的 GPTQ 权重；RK3576 不支持 W4，请用 W8。来自 [#16](https://github.com/ruisv/rcdl/pull/16)（感谢 crouchggj）。
- **Sage-Decision-1.5 支持**。`SageDecider`（`include/rcdl/llm/sage.h`）加载转换后的 Sage-Decision-1.5 目录，按参考 `inference.py` 的提示、答案符号词表、温度校准和回答 JSON 回答带名字的 `choice` / `noul` / `score` 问题，请求可带图片；`convert.py` 转换 Qwen3.5 主干并把提示注意力与决策常量记录在 `model.json` 的 `decision` 块，`rcdl-cli --decide` 自动选用它。
- **Qwen-Audio-3.1-Jev-Tiny 支持**。`JevDecider`（`include/rcdl/llm/jev.h`）在 CPU 上运行 Whisper log-mel 前端、音频编码器/适配器和决策头，Qwen3.5 文本主干在 NPU 上运行；`convert.py` 把音频权重写入 `audio.safetensors` 并在 `model.json` 记录 `audio` 块；支持 SDK 简单请求与 Transformers 决策 pipeline 请求，`rcdl-cli --decide` 自动选用它。
- **Unlimited-SVG 支持**。`UnlimitedSvgGenerator`（`include/rcdl/llm/unlimited_svg.h`）把一张图片贪心解码为 SVG 文本：视觉塔（SAM ViT-B、CLIP ViT-L/14、projector）和文本 prefill 的线性层可用 `vision_npu/`、`text_npu/` 图在 NPU 上以 float16 运行，也可回退到纯 CPU；`convert.py` 转换 DeepSeek-V2 风格 MoE 文本模型与视觉塔，`python -m rcdl.llm.unlimited_svg_npu` 导出 NPU 图；分词器新增 DeepSeek 的 Split 切分，权重读取支持 BF16；`rcdl-cli --image ... -p "SVG:"` 默认最多生成 4096 token。本条与 Sage-Decision-1.5、Qwen-Audio-3.1-Jev-Tiny 两条来自 [#17](https://github.com/ruisv/rcdl/pull/17)（感谢 Smaug175）。
- **轨迹、短时预测、越线和区域计数，不需要额外的模型（C++ 与 Python）。** `TrackHistory` 记录每个目标走过的路径，长度按点数和时间限制，长时间运行内存不增长。`LineCounter` 按方向和类别统计越线，`ZoneCounter` 报告谁进入、离开多边形区域、谁在里面、停留多久；框的抖动不会重复计数，两帧之间越过去的目标也能数到。`ByteTracker.predict(ahead_s)` 按当前速度给出之后某一时刻的框：固定摄像头大约一秒以内有用，移动的摄像头大约三分之一秒。`Overlay` 把路径、线、区域和计数画到解码帧（`frame.draw_overlay()`）或 numpy 图像（`rcdl.draw_overlay()`）上，同一个目标颜色不变。用法见 `docs/API.md`，完整程序见 `examples/track_count.py`。
- **跟踪可以使用每帧的时间。** `tracker.process_frame(frame, time_us=frame.pts_us)`（C++：`TrackingPipeline::processAt()`、`ByteTracker::updateAt()`）让目标按实际经过的时间移动。摄像头、网络流或者会丢帧的程序应该传入时间，丢帧后位置更准。不传时结果和以前完全一样。没有时间的帧按一帧计算。
- **大模型：`Model.reply()` 和 `rcdl.llm.client.reply()`。** 边写边返回，思考和正文分开；支持停止文本；结束后给出完整消息（含工具调用）、结束原因和 token 数（包括命中缓存的和用于思考的）；可以从任意线程取消。
- **大模型：读长提示时也能取消。** `reply.cancel()`、批处理任务的 `close()`，以及 `generate_ids()` 和各个流式方法新增的 `cancelled=` 参数，都会让提示最多读完当前这一块（默认 64 个 token）就停下。以前要等整个提示读完。其他对话和已保存的完整前缀不受影响。C++ 对应 `Model::feedCancellable()` 和 `feedMixedCancellable()`。模型用 `front` 拆到两块板子上时，要等正在进行的这次读入结束。
- **大模型服务器：客户端断开后，生成立即结束**，读提示时也是，不论是否流式、是否用 `--sequences`。以前只有流式请求在写下一段时才会发现。
- `rcdl.llm.serve --write-timeout 秒数`（默认 30）：客户端长时间不接收数据时关闭连接。以前这样的客户端会一直占着模型，其他请求都得等。
- **ROS 2：越线与区域计数节点 `track_counter`。** 从 `tracks` 收轨迹（`tracker` 节点的，或任何带编号的 `Detection2DArray`），在 `track_events` 上逐条发布事件，在 `track_counts` 上发布按类别的计数（新消息 `rcdl_msgs/TrackEvent`、`TrackCounts`），服务 `~/reset` 清零。节点被耽搁而丢失轨迹消息时，日志里有警告，`track_counts` 的 `messages_lost` 给出条数。不用 NPU，也不收帧。`vision.launch.py` 新增 `line:=`、`zone:=` 和 `paths:=`。原有的消息、action 和话题都没有变。
- **ROS 2：`tracker` 可以使用帧的时间戳，也可以发布预测。** `use_stamps:=true` 适合相机、网络流和会丢帧的场合，默认关闭；`predict_ahead` 大于 0 时在 `predicted_tracks` 上发布之后若干秒的位置。`overlay` 可以画路径（`draw_paths`）和计数（`draw_counts`），默认都关闭。
- `rcdl.Error`：RCDL 自己的异常类，是 `RuntimeError` 的子类，已有的 `except RuntimeError` 照样有效。`.code` 是底层返回的错误码（`RKNN_ERR_*`、`MPP_ERR_*` 等），RCDL 自己的检查是 -1。
- 像素格式、视频编码和码率控制方式的名字不再区分大小写，`MediaReader.info["codec"]` 的值可以直接交给 `VideoDecoder`。ROS 的 `format` 和 `model_input` 参数也一样。
- Python 的 `studio_range` 除了 `True`、`False`、`None`，也接受 `"studio"`、`"full"`、`"auto"`，即 `frame.yuv_range` 的值，可以直接转交。
- Python：`VideoFrame.reset()`，与 `release()` 相同，名字与 C++ 一致。`JpegEncoder.encode()` 不写 `fmt` 时用构造时的格式；以前总是当作 `nv12`，编码器是别的格式时会报错。C++ 增加 `JpegEncoder::format()`。
- 文档和头文件写明了哪些类同一时刻只能由一个线程使用，哪些操作可以同时进行。
- **`MediaWriter` 可以限制等待网络的时间**：`timeout_ms`（C++ 是 `MediaWriterConfig::timeout_ms`）规定打开、一次 `write()` 或 `close()` 最多等多久，到时报错，之后这个 writer 不能再用。以前对方接了连接却不读数据时会一直等下去。默认 0，与以前相同；写文件不受影响。
- **`.rnpu` 文件里记录了生成它的编译器版本**（`compiler` 字段）。格式号不变，0.14.0 能读新文件，新版也能读以前的文件。遇到更新的格式时，错误信息会说明要升级 RCDL；遇到过旧的格式，会说明要用 `scripts/rnpu` 重新编译。文件还可以列出它适用的芯片（`chips`），在别的芯片上拒绝加载；编译器目前不写这一项。
- `.rnpu` 编译器：`fp16` 下，样本的取值接近激活函数查找表的上限时会提示；运行时会因芯片限制拒绝加载的文件，编译时就会警告。

### 变更

- **W4 语言模型加载快约十倍，读长输入也更快，结果逐位不变**。权重打包改用 NEON 和多线程，并省掉一份约 3.6 GB 的临时拷贝：同一块 8 GB 的 RK3588 上，文件已在缓存里时，加载 Qwen3-VL-4B 从 33–35 秒降到 3.2–3.3 秒。来自 [#16](https://github.com/ruisv/rcdl/pull/16)（感谢 crouchggj）。
- **RK3588 上，用全部三个 NPU 核运行的 `.rnpu` Transformer 模型更快**。现有的模型文件不用重新转换。已发布的模型逐个比较过，输出都相同，只有 Depth Anything V2 metric indoor（ViT-S）输入随机噪声时有最多 0.005 的差别：现在用三个核与只用一个核的结果一致。token 序列上的线性层改用另一种方式读同一块内存，权重不用反复读那么多遍。RK3588 上（厂商内核 6.1，CPU 频率固定在最高）Qwen3.5-0.8B 和 LFM3-VL 的图像编码器、Depth Anything V2（518）耗时都少 16%，SigLIP 少 9%；测过的 27 个模型没有变慢的，有几个没有变化。只用一个核时，以及在 RK3576 上，这一项不起作用。`RCDL_NPU_FOLD_ROWS=0` 关闭。
- **注意力在 NPU 上算的语言模型，读长输入稍快，结果逐位相同**。RK3588S 上 MiniCPM5-2B（W8）读输入的时间少 2.4%，生成速度不变。
- **RCDL 自带的 NPU 运行时遇到不认识的 Rockchip 芯片会明确报错**。以前当作 RK3588 处理，任务会超时，NPU 会被驱动复位。RK3582、RK3583 按 RK3588 处理；第三个核没有启用的 RK3583 只用两个核（这些型号没有实测）。
- `.rnpu` 模型：不能运行的核组合（例如核 0 加核 2）现在会报错，以前会不声不响地在核 0 上运行。
- **没有权限使用 VPU，或者没有这个设备时，错误信息会直接说明**：给出设备节点、需要加入的组，以及容器里要把设备传进去。以前只有 `mpp_init failed: MPP_NOK`。`VideoDecoder`、`VideoEncoder`、`JpegEncoder` 和 `JpegDecoder` 都是这样。
- **RK3588 上，高 64 行的 VP9 改用软件解码**，原因见“修复”。软件解码只输出 `nv12`；如果要求别的格式、关掉了 `software_fallback`，或者这个构建不带 FFmpeg，这样的码流现在会报错。
- **`rcdl.llm.serve` 把客户端的输入结束当作断开。** 发完请求就关闭发送方向的客户端（`shutdown(SHUT_WR)`，例如 `nc -N`）以前能收到回答，现在请求会被取消。请在收到回答之前保持发送方向打开；常见的 HTTP 客户端（`curl`、`requests`、`openai`）本来就是这样。
- **ROS 2 `overlay` 画轨迹时的颜色变了**，现在与 `rcdl.track_color` 一致，相邻编号更容易区分。检测框的颜色不变。
- `python -m rcdl.llm.front` 监听网络时，会在标准错误输出上提醒：这个连接没有密码，也不加密。
- **C++ 程序更新后都要重新编译。** `EnginePool`、`VideoAsyncConfig`、`MediaWriterConfig`、`Conv2dDesc` 和 `npu::Device` 多了成员。用到它们的旧程序（包括 `AsyncVideoDetectionPipeline` 和 `MediaWriter`，不传配置也算）不重新编译就换上新的库，会读写到对象之外的内存。Python 程序不受影响。
- **RK3576：视频流水线处理 `.rnpu` 模型更快**。YOLOv8n（int8）处理 1080p H.264 从 163 帧/秒到 171，处理 4K H.265 从 130 到 143；YOLO11n 是 146 到 152 和 120 到 123（厂商内核，CPU 固定在最高频率）。有两处改动：画面由两个线程同时准备，对应芯片的两个 RGA 核；默认的上下文从 3 个改为 2 个，每个 NPU 核一个，也少占一份模型内存。`.rknn` 模型和其他芯片仍是 3 个，因为 `.rknn` 用 2 个反而更慢。`AsyncVideoDetectionPipeline` 和 `engine.video_detector()` 新增 `letterbox_threads`：0（默认）在 RK3576 上是两个线程（RK3588 见下一条），其他情况是一个，和以前一样；每多一个线程，多占用一张解码画面。结果仍按显示顺序给出。要用以前的设置，写 `workers=3, letterbox_threads=1`。来自 [#19](https://github.com/ruisv/rcdl/pull/19)（感谢 crouchggj）。
- **RK3588：视频流水线用 `.rnpu` 模型处理 4K 更快**。画面默认由两个线程同时准备：4K H.265 上 YOLOv8n（int8）从 149 帧/秒到 195，YOLO11n 从 141 到 174；1080p 不变。代价是每帧的 CPU 时间变多，4K 时 YOLOv8n 多 32 %，YOLO11n 多 79 %；想省 CPU 就写 `letterbox_threads=1`。`.rknn` 模型用两个线程没有好处，仍是一个。由 [#19](https://github.com/ruisv/rcdl/pull/19) 促成（感谢 crouchggj）。
- **RK3576：`.rknn` 模型也能在推理期间准备下一张画面**。YOLOv8n（int8）处理 1080p H.264 从 100 帧/秒到 103。`swap_input()`（C++：`Engine::swapInput()`）以前在 RK3576 上对 `.rknn` 总是返回 `False`，因为曾经有结果出错；原因在 0.13.0 里已经修好，这次重新验证过。视频流水线自动使用；不想多占一份输入缓冲，用 `prepared=0`。来自 [#19](https://github.com/ruisv/rcdl/pull/19)（感谢 crouchggj）。
- **异步流水线和 `EnginePool` 的个数可以写 0**，这也是新的默认值：3 个上下文，RK3576 上的 `.rnpu` 模型是 2 个。上下文比核多时，下一个取的是最闲的核上的。来自 [#19](https://github.com/ruisv/rcdl/pull/19)（感谢 crouchggj）。
- **RK3576：含 `Softmax` 的 `.rnpu` 模型用两个核运行时略快，结果逐位不变**。`Softmax` 的求最大值现在分到两个核上；量过 12 个模型，11 个快 0.5 % 到 2.8 %，1 个持平，例如 Depth Anything V2（室内，518）从 480.8 ms 到 467.1 ms，SigLIP 从 65.9 ms 到 64.9 ms。现有的模型文件不用重新转换。来自 [#20](https://github.com/ruisv/rcdl/pull/20)（感谢 crouchggj）。
- **自己编译 `.rnpu`（`fp16`）：残差加法并入前面的卷积或线性层**，少读写一次内存。用全部的核，EdgeSAM 的图像编码器在 RK3588 上从 70.3 ms 到 64.3 ms，在 RK3576 上从 101.4 ms 到 93.3 ms；PP-OCRv6 识别是 10.5 到 10.0 ms 和 15.5 到 14.7 ms；Depth Anything V2 和 RF-DETR 快 1 % 到 2 %；D-FINE、YOLO11n 和 YOLO26n 基本不变。输出会有舍入量级的变化，精度平均不变。已发布的模型不变；要用到这一项，请更新 `scripts/rnpu` 并重新编译。来自 [#18](https://github.com/ruisv/rcdl/pull/18)（感谢 crouchggj）。
- **自己编译 `.rnpu`（`fp16`）：输入通道超过 2048 的线性层默认分段计算**。`--ksplit-linear` 的默认值从关闭改为 2048。4304 → 1152、1024 个 token 的一层用全部的核，在 RK3588 上从 52.5 ms 到 7.4 ms，在 RK3576 上从 30.4 ms 到 9.2 ms。各段的和要舍入到 `fp16`，这样一层的误差从 4.4e-4 变为 5.4e-4，与普通卷积层同一量级。不足 64 个 token 的层不拆。`--ksplit-linear 0` 恢复以前的做法。已发布的模型不变；重新编译 Qwen3.5、LFM3-VL 的图像编码器时，输出会有这样的微小变化。由 [#18](https://github.com/ruisv/rcdl/pull/18) 促成（感谢 crouchggj）。
- **自己编译 `.rnpu`（`fp16`）：大卷积更快**。量过 5×5 到 11×11 的 10 种卷积，用全部的核，RK3576 上耗时少 38 % 到 55 %，RK3588 上少 8 % 到 86 %。权重放不进 NPU 卷积缓冲的卷积本来就按输入通道切片计算，现在切得更小，例如 512 个输入通道的 7×7 每片 96 个，原来是 128 个。7×7、512 → 512、16×16 的一层用全部的核，在 RK3588 上从 5.0 ms 到 2.6 ms，在 RK3576 上从 10.8 ms 到 5.8 ms；这一层的误差从 5.7e-4 变为 6.1e-4。来自 [#18](https://github.com/ruisv/rcdl/pull/18)（感谢 crouchggj）。

### 修复

- **0.14.0 写明的已知限制：Spark-X2.6-4B 的输入超过 512 个 token 后结果可能是错的，现在修好了**。滑动窗口注意力的临时缓冲少算了窗口两端不满一组的部分，相邻的行互相覆盖，没有报错。只影响窗口为 512 的模型；LFM3、LFM3-VL 和 d1 的窗口是 256，不受影响。已经转换好的模型文件夹可以继续使用。
- **用过 NPU 之后再 `fork()` 的程序，子进程可能卡住不动，或者崩溃**。子进程里没有父进程的 CPU 工作线程，运行时却还在等它们，退出时也会卡住。Python 的 `multiprocessing` 用 `fork` 方式启动时就会碰到。现在子进程会建立自己的工作线程，`fork()` 发生在第一次推理期间也没有问题。注意：NPU 设备和模型仍然不能跨进程共用，子进程要自己加载模型。以前的版本都有这个问题。
- **损坏的 `.rnpu` 文件现在在加载时被拒绝**。以前很多数值不互相核对，例如 `Concat` 的几个输入加起来比输出还大，加载或运行时就会读写到缓冲之外：程序崩溃，或者内存被悄悄改坏。现在加载时检查每个算子的形状、轴、属性和常量是否与它的输出和缓冲相符，不符就报错并写明是哪个算子；需要的内存超过本机内存的文件也报错。模型自己算出来的下标（`GatherElements`、`ReverseSequence`）只能在运行时检查，越界时报错。已发布的模型文件都照常加载，不用重新转换。
- **`fp16`：激活值远超转换时样本的范围，结果可能变成 `nan`**。查找表的输出最多 65504 步，超过的部分 NPU 写成无穷大，到了 CPU 上的下一个算子就成了 `nan`。现在 CPU 读到时保持表的最后一个值，已经转换好的文件也一样。其余结果逐位不变。
- **int8 模型里，一维常量减去或除以卷积的输出时，结果可能是错的，而且不报错**。即 `c - x` 和 `c / x`，`c` 的形状是 `[C]`，`x` 是 `[1, C, H, W]` 且宽度碰巧等于通道数：按 ONNX 的规则 `c` 沿宽度，运行时却当成每个通道一个值。已发布的模型里没有这种情况。更新 RCDL 即可；用新的编译器重新转换，旧版运行时也能算对。
- **视频和 JPEG 编解码：程序收到信号时，可能拿到没有解完或编完的画面，也可能一张都没有**。瑞芯微的内核驱动在等待硬件时遇到信号就提前返回，并且报告成功；定时器、性能分析工具或子进程结束的信号，如果落在 MPP 自己的线程上，就会这样。现在这些线程不再接收信号，由程序自己的线程处理；程序自己的信号设置不变，崩溃类信号照常送达。0.13.1 的已知限制里建议的做法（创建前屏蔽信号）不再需要，留着也没有害处。
- **`ffmpeg-rcdl`：`rkmpp` 解码器和编码器有同样的问题**，也已修好，需要更新 `ffmpeg-rcdl` 包。
- **C++：一个线程送数据时，另一个线程调用 `VideoDecoder::reset()`，H.265 可能卡住很久，`feed()` 也可能误报 `decode_put_packet failed: MPP_NOK`**（0.13.1 的已知限制）。现在两者可以同时进行：`reset()` 开始时 `feed()` 手里的数据算旧的，它的画面不会在 `reset()` 之后出现；`feed()` 返回 false 就是没有收下。
- **4:1:1 的 JPEG，宽度除以 32 余 1 到 16 时，前 16 列的亮度是错的**（0.13.1 的已知限制）。现在是对的。
- **RK3576：只有几百字节的 JPEG，偶尔有一张好的文件被拒**（0.13.1 的已知限制）。现在不会了；没有写完的文件照样被拒。
- **RK3588 上高 64 行的 VP9，画面可能不对，也不报错**。VPU 在这个高度做帧间预测时会出错，错不错取决于它刚解过什么。更矮的 VP9 以前就用软件解码，现在 64 行的也是；RK3576 不受影响。
- **视频编码：一张画面编码失败后，下一张现在总是关键帧**。以前有的失败之后没有关键帧，后面的画面参考了不存在的画面，要到下一个定期的关键帧才恢复。
- **编码中有一张画面失败时，`VideoEncoder.flush()` 以前就此结束，后面已经编好的画面会丢掉**。现在跳过失败的那张，继续取完。ROS 2 的编码节点结束时报告的张数也不再包含失败的画面。
- **损坏的 H.264 码流需要的帧缓冲可能超过原来的上限，那时解码会停住**。上限现在是解码器最多能占用的个数：H.264 40 个，其他格式 30 个，`extra_buffers` 另加（原来都是 26 个）。只有不加就会停住的码流才会用到；开始时的个数和完好码流用的内存不变。加到上限或内存不够时，`receive()` 给出明确的错误。
- **Python：`MediaWriter.close()`（以及 `with` 结束时、对象被回收时）和 `VideoDecoder.reset()` 期间，其他线程可以继续运行**；以前网络慢时整个程序会停住。`MediaWriter` 的 `write()` 和 `close()` 可以来自不同的线程，C++ 也一样。
- MJPEG：两张图片之间有不属于任何图片的字节时，后一张图片拿到的是这些字节的时间。现在是它自己第一个字节的时间。
- 宽度是奇数的 JPEG 解成 `yuv420p` 时，`to_numpy()` 的数组末尾每行色度有一个字节没有赋值。现在是 128。
- **错误信息会直接说明原因。** 没有权限使用 NPU 时，给出是哪个设备节点、需要加入哪些组、容器里要加什么参数；`.rnpu` 模型的路径写错时，直接说打不开这个文件，以前在没有 NPU 的机器上会报成没有 NPU。
- **`rcdl.llm.serve --sequences`：同时要求停止文本和对数概率时，回答可能多带几个 token 的对数概率。** 它们属于停止文本之后已经生成、但没有交出的 token。文本一直是对的；不用 `--sequences` 时没有这个问题。

以下几条只影响**自己用 `scripts/rnpu` 编译的模型**，0.14.0 及更早的版本都有。我们发布的模型不受影响。如果你的模型有所说的结构，请更新仓库里的 `scripts/rnpu` 并重新编译。

- **某些常量被放到错误的维上，结果错误而且不报错**。ONNX 把常量与张量的最后几维对齐：在 `[1, C, H, W]` 的特征图上，`[C]` 沿宽度，`[C, 1]` 沿高度。编译器把它们当成每个通道一个值，只要宽度或高度碰巧等于通道数，就会出错：卷积后面的加、减、乘、除，以及 `PRelu`、`Max`、`Min` 和 `LayerNormalization` 的缩放与偏置；`fp16` 下，还有 token 序列上线性层后面的加法和乘法（行数碰巧等于特征数时）。PyTorch 导出的模型通常写成 `[C, 1, 1]`，不受影响。形状比归一化的维更小的 `LayerNormalization` 缩放（ONNX 允许）以前不能加载，现在可以。
- **`fp16`：查表激活函数的输出经过 `Transpose`、`Split` 或 `Concat` 后，结果可能错误而且不报错**。`Sigmoid`、`Tanh`、`HardSwish`、GELU 等在 NPU 上的输出以查找表的步长为单位；在以下情况编译器把它当成了实际数值，结果会差几千倍或变成 `nan`：转置之后做乘法、加法或 `Softmax`；激活函数的输出直接作为注意力的 Q；`Split` 出的一段与其他张量 `Concat`。0.13.1 和 0.14.0 能发现其中一部分并停止编译（`a fault of this compiler`），其余的照样写出错误的文件。现在每个算子都声明它对输入的要求（单位、数值格式、排列方式），这些模型都能正确编译；写文件前还会对照成品文件检查一遍，不符就停止并报错。
- **线性层与卷积类算子直接相邻时，结果可能错误而且不报错**。NPU 上，线性层把张量的最后一维当作通道，卷积、池化、`Resize` 等把第二维当作通道；两者读写同一个张量时，编译器没有转换。涉及 `fp16`（以及带 `--int8-linear` 的 `int8`），`[1, C, H, W]` 或 `[1, C, L]` 张量上的 `MatMul` 与这类算子相邻的模型。各维大小不同时，通常编译或加载时就报错；大小相等时结果是错的。现在编译器为每个张量记录排列方式，在需要时转换。
- **`fp16`：`LayerNormalization` 的输入很小（最大值约 0.03 以下）时，输出全是 `nan`**。现在改用数值范围更大的 bf16 求和。
- **opset 13 以下、`axis` 不是最后一维的 `Softmax` 在 `fp16` 下可能算错**（这些版本里它对从 `axis` 开始的所有维一起计算）。整数张量的 `MatMul` 也不再放到只能精确表示 2048 以内整数的 `fp16` 上。
- **`fp16`，batch 为 2 到 8 时，有两种写法会算错而不报错**。一种是每个元素各有一份的常量通过 `Concat` 接到 batch 上：所有元素都用了第一份。另一种是运行时的操作数维数较少、第一维又恰好与 batch 一样长：它被当成 batch 拆开了。
- **`fp16`：编译器自己生成的一些张量丢失了范围信息**，影响计算精度的选择。0.13.1 修好了 batch 拆分的情况；现在 `LayerNorm` 的最小方差、大卷积核的 patch 嵌入、大窗口平均池化、按通道归一化的中间张量和模型的输入也都有了范围。
- **一些模型以前不能编译或编译出的文件不能运行，现在可以**：`int8` 下批次大于 1 的卷积和转置卷积（转置卷积在 `fp16` 下批次大于 8 时也一样）、长度 2 到 8 的一维向量乘以常量矩阵、对转置后的张量做 `Split`、对 `Split` 出的一段做 `Softmax` 或 `Concat`、没有写 `kernel_shape` 而后面跟着 `BatchNormalization` 或按通道乘法的卷积（`cpu` 精度）、含一维卷积的模型使用 `--equalize`。
- **大模型：`npu_core=` 现在对图像编码器也有效**。以前只有语言部分用指定的核，编码器总是用全部的核。来自 [#20](https://github.com/ruisv/rcdl/pull/20)（感谢 crouchggj）。
- `.rnpu` 编译器：模型里两个以上没有名字的节点要拆开时（例如两个宽 `MatMul`），编译失败，报 `two nodes with same node name`。
- C++：RK3576 上直接使用 `npu::Conv2d` 并带 `add` 的程序，换绑加数的缓冲后，不相干的一个寄存器也被改写。`.rnpu` 模型不受影响。来自 [#20](https://github.com/ruisv/rcdl/pull/20)（感谢 crouchggj）。

### 已知限制

- **`VideoEncoder` 编不了的画面没有数据，也没有异常**：`receive()` 返回 `None`（C++ 返回 false），下一张是关键帧。已知只有一种情况：H.264，码率 2 Mbit/s 起，画面的亮度和颜色全是满幅随机数。之后的画面都完整。以前的版本也一样。需要给每个包配上原画面的时间时，请送一张、取一个，不要靠数包。
- **RK3588 解不了没有颜色的 H.265**（只有亮度的 4:0:0 格式）：芯片对每一帧都报错，`VideoDecoder` 会抛出异常，说明一张画面也没有解出来。请改用普通的 4:2:0，黑白画面也可以这样编码。RK3576 可以解。以前的版本也一样。
- **`VideoEncoder` 编 MJPEG 时不按 `bitrate_kbps` 控制码率**。用随包安装的 MPP，RK3588 上 CBR（默认）和 AVBR 每一张的质量都是 49；RK3576 上 CBR 从第二张起是 49，码率设得高时夹着 99，AVBR 从第二张起是 1，画面基本不能用；VBR 每一张都是起始质量（默认 80）。CBR 和 AVBR 的原因是 MPP 1.1.0 把 MJPEG 的质量上下限用反了。需要确定的画质时，请用 `rc="fixqp"` 并用 `qp` 指定质量（1 到 99），每一张都会照做。H.264、H.265 和单张 JPEG 不受影响。以前的版本也一样。
- 0.14.0 的三条（FIXQP、RK3576 的 AV1 `aq-mode`、HDR AV1 的颗粒）和 0.13.1 的“隔行视频”仍然适用。
- 0.13.1 写过的两条 `fp16` 限制仍适用：激活函数后面紧跟平均池化，结果整体偏大或偏小；两个张量的乘积本身超过 65504，结果里出现无穷大。绕开的办法见 0.13.1 的说明。

## [0.14.0] - 2026-12-28

### 新增
- **不依赖 Python 的 `rcdl-cli`，以及 C++ 分词器与对话模板**。`rcdl::llm::Tokenizer`（`include/rcdl/llm/tokenizer.h`）读 Hugging Face `tokenizer.json`：ByteLevel BPE、Metaspace 与 byte-fallback BPE、NFC 归一化（Unicode 16 表）、added tokens，覆盖 RCDL 转换的各模型族；`rcdl::llm::ChatFormat`（`include/rcdl/llm/chat_format.h`）按 `model.json` 指定的 dialect（qwen3.5、qwen3、qwen2.5、qwen3-instruct、lfm3、paddleocr_vl、minicpm、nanbeige、spark）渲染对话，支持思考模式与工具调用，与 `_chatfmt.py` 逐字节一致。`rcdl-cli` 随 C++ 包 `librcdl` 安装，支持单轮、交互式多轮、纯补全、流式输出、采样参数、投机解码，以及不加载模型的 `--show-prompt` / `--tokenize`。见 `docs/LLM.md`。
- **`rcdl-cli --image` 与 C++ `VisionEncoder`**。`rcdl::llm::VisionEncoder`（`include/rcdl/llm/vision.h`）按模型处理器的方式准备图像（smart_resize、与 Pillow 一致的 bicubic 缩放、补丁、位置表与旋转位置表），通过 NPU 运行模型目录里的 `.rnpu` 视觉编码器，返回 `Model::feedMixed` 所需的行；实现 Qwen3.5 与 StartLux-Decision 的视觉塔。`--image` 可传一张或多张图：JPEG 用 VPU 解码（MPP 构建），PNG 需要构建时有 zlib，PPM 始终可读。视觉编码器导出支持 2,048 patch（Qwen3.5-2B 与 StartLux-Decision 0.8B / 2B / 4B，最多 524,288 像素），导出时只读取视觉塔的权重。
- **StartLux-Decision 支持**。`convert.py` 转换 StartLux-Decision 目录、复制 `decision_config.json` 并在 `model.json` 记录 prompt 注意力；`StartLuxDecider::decide`（`include/rcdl/llm/startlux.h`）按 `/v1/systemone` 请求返回回答 JSON（一段 state，`choice` / `noul` / `score` 问题，字母读出，超过 26 个选项的淘汰赛）。Instant 目录（0.8B、2B）的全局注意力层以双向注意力读 prompt（`Model::encode` 的 state `-2`），AutoThink 目录（4B）在不确信时先写一段思考并混合两次读出。请求可带最多 8 张图片。用 `rcdl-cli --decide` 运行。`rcdl-cli` 与 `python -m rcdl.llm.serve` 的 `--space-split L` 把第 L 层及之后的层放进第二个 NPU 地址空间，用于权重放不进一个地址空间的模型。
- **MiniCPM5-2B、Nanbeige4.3-3B 与 Spark-X2.6-4B 支持**。`convert.py` 识别 `LlamaForCausalLM`（MiniCPM5）、`NanbeigeForCausalLM`（循环层共享权重，每遍独立的 KV cache）与 `Spark2_5ForCausalLM`（滑窗 / 全注意力混合、部分 RoPE、head gate、GELU）；引擎新增循环层、非 2 的幂宽度的分块 Hadamard 在线旋转、GELU MLP 及所需配置；分词器新增 Spark 的 CJK / 标点 / Digits 切分，Python 与 C++ 的对话模板新增 minicpm、nanbeige、spark 三种 dialect。转换出的目录会带上 checkpoint 的许可证、声明与来源；checkpoint 没有附带许可证时用 `--license FILE` 补上。带循环层或 GELU MLP 的目录格式版本为 2，更早版本的 RCDL 会拒绝加载；其他目录仍是版本 1。本条与上面三条的最初实现来自 [#12](https://github.com/ruisv/rcdl/pull/12)（感谢 Smaug175）。

### 变更
- **W8 语言模型读写 NPU 张量时更省内存访问，结果逐位不变**。每次处理四行，正好一条缓存行；归一化、旋转与残差相加并入同一遍。`Timing::io_ms` 因此也包含这几步。来自 [#15](https://github.com/ruisv/rcdl/pull/15)（感谢 crouchggj）。
- **`Model::encode`（d1）的 CPU 计算更少，结果逐位不变**。注意力按组处理各行，并跳过所需位置用不到的计算。来自 [#13](https://github.com/ruisv/rcdl/pull/13)（感谢 crouchggj）。

### 修复
- **Android 10+ SELinux 下识别 SoC**。devicetree 的 `compatible` 节点不可读时，改从 `ro.board.platform` / `ro.soc.model` / `ro.product.board` 判断芯片。来自 [#12](https://github.com/ruisv/rcdl/pull/12) 的贡献；**我们没有在 Android 上测试过 RCDL**，只在 Linux 上检查了它能识别的芯片名。
- **Python 读大模型的分词器时，漏掉了只写在 `tokenizer_config.json` 里的 token**。Qwen3.5 有 7 个这样的 token，都是语音用的（如 `<|audio_start|>`），文本里直接写出它们时会被拆成几段；普通文本不受影响。现在与 Hugging Face transformers 和 C++ 分词器一致。
- **没有权限打开 NPU 时，报错会说明原因**。自研 NPU 运行时原来说找不到设备，现在给出是哪个设备，以及要把用户加进哪些组。
- **自编译的 `.rnpu` 模型**。在部分 fp16 模型里，激活结果经拆分或池化后再加常量，0.13.1 可能拒绝这样的计算图。现在编译器会把需要恢复数值尺度的加法交给 CPU。遇到这一问题请更新 `scripts/rnpu` 并重新编译模型。
- **JPEG 和 MJPEG 编码**。RK3588 的 `nv21`、`gray8`、`rgb888`、`bgr888` 和 RK3576 的 RGB 输入可能产生损坏的图片，RK3576 直接编码 `gray8` 还可能超时。现在先用 RGA 或 CPU 把这些格式转为全范围 BT.601 的 NV12。
- MPP 给极小的 JPEG 分配的输出缓冲区可能放不下文件头或图像数据。现在创建编码器时拒绝只占一到两个 16×16 块的 JPEG 和 MJPEG，例如 16×16、16×32、32×16。
- **视频编码码率**。以前目标码率高于约 98.7 Mbit/s，或 VBR、AVBR 目标不超过 16 kbit/s 时，MPP 会悄悄改用 2 Mbit/s。现在 CBR、VBR 和 AVBR 支持 2 到 104857 kbit/s，超出范围会在创建编码器时报错。FIXQP 忽略目标码率。
- 从源码构建时，`rcdl-cli` 和示例程序会优先加载同目录的新库。以前环境中已有的旧版 `librcdl` 可能导致程序无法启动。

### 已知限制

- **H.264 和 H.265 的固定量化参数（FIXQP）**。在本版和 0.13.1 中，编码器提交给驱动的关键帧 QP 可能与设置不同。用随包提供的 MPP 请求 26 时，H.264 提交 24，H.265 提交 22。请避免给 H.264 设置 1，或给 H.265 设置 1 至 3，这些值会使提交的 QP 超出 0 至 51 的范围。以上来自对驱动请求的检查，尚未核对硬件最终写入码流的 QP。JPEG 和 MJPEG 不使用这条路径。
- **RK3576 的 AV1 解码**。用 libaom 的 good 模式并手动指定 `aq-mode=1` 或 `2` 编码的部分视频，解码后可能出现杂点、色块或亮度错误，解码器不会报错。编码时可保留默认设置。已有文件可用带 libdav1d 的 FFmpeg 在 CPU 上解码转为 H.264。
- 在 RK3576 上，带胶片颗粒的 HDR AV1 视频可能丢失颗粒效果。普通 SDR 视频不受这一项影响。
- [0.13.1 的其他已知限制](#0131---2026-12-27)仍适用。

## [0.13.1] - 2026-12-27

### 修复

- **运行自己编译的 `.rnpu` 模型时，有几种卷积和池化会算错而不报错，或者让 NPU 超时**。以前的版本都有这个问题。**自己用 0.13.0 或更早的版本编译过 `.rnpu` 的，请更新 RCDL 和仓库里的 `scripts/rnpu`，然后重新编译**。这样最稳妥，不必拿自己的模型逐条对照下面的内容。我们发布的模型不受影响，不用重新下载。下面的卷积和池化问题，只更新 RCDL 就能修好；必须重新编译的，是下面 `Concat`、“两个激活函数相乘”、“激活函数的结果相减或比较”和“互相抵消的 `Transpose`”这四条。
  - **输出通道数是奇数的卷积**（RK3588，`int8` 和 `fp16`，用一个核或多个核都一样）：卷积核大于 1×1、输入通道多于 32 且除以 32 余 1 到 16 时，最后一组（`int8` 最多 32 个，`fp16` 最多 16 个）输出通道是错的。例如 48 个通道输入、55 个通道输出的 3×3 卷积；`fp16` 时只有 1 个输出通道也会错。
  - **卷积后面紧跟 `MaxPool`**（`int8`，在一个 NPU 核上运行，这是默认方式）：运行时会把池化并进卷积的任务里。深度可分离卷积（depthwise）后面，RK3588 上结果是错的，RK3576 上结果错或者 NPU 停住、推理报 `Connection timed out`；卷积后面先做加法、再经过 ReLU 以外的激活函数（例如 LeakyReLU、HardSwish、Sigmoid）时，RK3588 上结果是错的，RK3576 上结果错或者 NPU 停住；RK3576 上，输出通道按 16 个一组数、组数是奇数时（例如 16、48、80 个通道）NPU 停住。现在这些情况下池化单独运行。
  - **RK3576 上卷积核很大、通道很多的卷积**（`int8` 和 `fp16`，用一个核或两个核都一样）：NPU 停住，推理报 `Connection timed out`。NPU 一次取 32 个（`int8`）或 16 个（`fp16`）卷积核，它们的权重一段一段地经过一块 192 KB 的缓冲区；一组权重大于 128 KB 时，后面的某一组可能永远凑不齐，例如 `int8` 下 640 通道输入、64 通道输出的 3×3 卷积，或 192 通道输入、208 通道输出的 5×5 卷积。卷积核与步长一样大的转置卷积也会这样，例如 1344 通道输入、64 通道输出的 2×2 转置卷积。现在把这样的卷积分成几个任务，会慢一些；一组正好是 144、160 或 192 KB 的没有这个问题，运行方式不变。
  - **步长大于窗口的 `MaxPool`**（RK3588 和 RK3576，`int8` 和 `fp16`，用一个核或多个核都一样），例如 2×2、步长 3：NPU 停住、推理报 `Connection timed out`，或者结果是错的而不报错，后面的池化也可能跟着算错。现在这样的池化在 CPU 上算，结果和 ONNX 定义的一致。
  - **窗口大于 8 的 `MaxPool`**（RK3588 和 RK3576，`int8` 和 `fp16`）：NPU 停住，或者结果是错的而不报错。现在在 CPU 上算。步长为 1、大小不变的池化（例如 YOLOv3-SPP 和 YOLOv4 里窗口为 9 和 13 的）不受影响：编译器把它们写成几个 5×5 的池化，一直在 NPU 上运行。四周填充大于 7 的 `MaxPool` 以前加载时报错，现在也在 CPU 上算。
  - **RK3576 上权重总量在 64 KB 整数倍附近的卷积**（128 KB 起，`int8` 和 `fp16`，用一个核或两个核都一样）：最后一组卷积核不满（`int8` 不满 32 个，`fp16` 不满 16 个）时，它在 NPU 缓冲区里占的地方比权重本身大，超出的部分会盖掉正在用的权重。部分输出通道可能是错的，每次运行错得还不一样，也不报错。例如 `fp16` 下 104 通道输入、63 通道输出的 3×5 卷积，104 通道输入、210 通道输出的 3×3 卷积，或者用两个核时 48 通道输入、325 通道输出的 5×5 卷积。现在把最后一组单独计算。只有一组、又不能再分的情况（例如 `int8` 下 784 通道输入、10 通道输出的 5×5 卷积）以前结果是错的，现在加载时报错，请把这一层按输入通道拆成两个卷积再相加。
  - **RK3588 用多个核运行时，输出通道数是奇数的卷积**（`int8` 和 `fp16`，与输入通道数无关）：NPU 存放的卷积核总是偶数个。权重留在缓冲区里供图像后面的行继续使用时，最后一个卷积核可能比算好的多占一块 32 KB。于是从某一行开始，一部分输出通道是错的，不报错，例如 `fp16` 下 192 通道输入、109 通道输出、用三个核的 3×5 卷积。用一个核（默认方式）时，只会出现第一条所说的问题。
  - **RK3588 上卷积核非常大的卷积**（`int8` 和 `fp16`，用一个核或多个核都一样）：一组 32 个（`int8`）或 16 个（`fp16`）卷积核的权重超过约 320 KB 时，NPU 可能停住，原因和上面 RK3576 的一样，例如 `int8` 下 1552 通道输入、66 通道输出的 7×1 卷积。现在分成几个任务计算。
  - **RK3576 上 `int8` 卷积后面的 `PReLU`**（用一个核或两个核都一样）：卷积的正累加和超过约 52 万（2^19，以输入和权重的量化步长为单位）时结果是错的，不报错，偏差从百分之几到最大值的九成以上。卷积核大、输入通道多、权重多为正数时容易出现；最小的例子是 16 个输入通道的 5×5 卷积。负的累加和不受影响。
  - **RK3576 上很大的 `int8` 深度可分离卷积（depthwise），包括 `GlobalAveragePool`**（用一个核或两个核都一样）：核高 × 核宽 × 通道数超过 98304 时，NPU 停住，推理报 `Connection timed out`，例如 14×14 特征图上 512 个或更多通道的全局平均池化。224×224 输入的 EfficientNet-B0、GhostNet 和 MobileNetV3-Large 编译成 `int8` 后都会这样，因为它们的 squeeze-and-excite 模块里有 672 个通道的这种池化。略低于这个界限、通道数又不是 64 的倍数时，例如 2000 个通道的 7×7 卷积，结果是错的而不报错。原因是每个权重在缓冲区里占两个字节，一个任务的全部权重必须同时放得下。现在按通道分成几个任务计算。`fp16` 和 RK3588 没有这个问题。这三个网络仍然建议编译成 `fp16`：8 位对它们不够用，我们的测试里 `int8` 的误差最大到输出最大值的 19%（GhostNet）至 58%（EfficientNet-B0）。
  - **RK3576 用两个核运行时，卷积核很大、输出通道很少、特征图很宽的卷积**：一组权重超过 192 KB、输出通道为 17 到 31 个（`int8`）或 9 到 15 个（`fp16`）时，NPU 停住，或者结果是错的而不报错，例如 `int8` 下 688 通道输入、31 通道输出的 9×1 卷积。用一个核没有问题。
  - **`Concat` 的结果错误，不报错**（两种芯片，`fp16` 居多，`int8` 少见）。`Concat` 的各部分共用一块缓冲区，编译器或 NPU 可能把其中一部分写错位置、互相覆盖，或者根本没有写进去。误差有时只有最大值的 2% 到 3%，不容易看出来。
    - **哪些模型要重新编译**：ONNX 里有 `Concat`，它的某个输入经过了 `Reshape`、`Transpose`、`Slice`、`Split` 或 `LayerNormalization`，或者它的输入用在不止一个 `Concat` 里。例如 `Transpose`、`LayerNormalization`、`Transpose` 之后进入 `Concat`，随机尺寸的 40 个 `fp16` 模型里有 25 个结果错误。
    - **旧文件会怎样**：认得出问题的，现在加载时报错，提示重新编译（`compile this model again`），其中也有少数结果碰巧正确的文件。还有少数文件仍然给出错误的结果而没有提示，因为文件里看不出问题：两组测试里分别是 697 个中的 33 个和 301 个中的 2 个，这些都是新旧编译器结果不同的随机模型。
    - **更新 RCDL 就能修好的**：RK3588 上，某一部分的通道数填不满 NPU 一次写入的一组（例如 `fp16` 下比 16 的倍数多 1 到 8 个），又比它后面的部分写得晚，后面那部分开头的通道就错了；`int8` 只在这一部分来自深度可分离卷积，或来自卷积后面的 `MaxPool` 时才这样；`fp16` 下激活函数的输出以错误的单位进入 `Concat`，差几千倍；图像大小是奇数时，CPU 和 NPU 算出的两部分交界处，偶尔有几个值是上一次推理的。加载时 RCDL 会改正这些，有时要多拷贝一次。
  - **两个激活函数的结果在 NPU 上相乘，超出 `fp16` 的范围**（两种芯片都会，只有 `fp16`，很少见），例如一个 SiLU 的输出经过 `Split` 或 `Slice` 后又直接进入另一个 SiLU，中间没有卷积：结果里出现无穷大，不报错。这样的乘法现在在 CPU 上算。这种模型必须重新编译，加载时认不出旧文件。
  - **激活函数的结果和别的结果相减，或取两者中较大、较小的（`Sub`、`Max`、`Min`）**（两种芯片都会，只有 `fp16`）：如果激活函数不是紧跟在卷积后面（例如中间有残差加法或 `Slice`），它的结果又先经过 `Split`、`Slice`、`MaxPool`、`Resize` 或 `Concat`，再和一个卷积的结果相减或比较，结果可能差几千倍，不报错。这样的运算现在在 CPU 上算。
  - **`int8` 下，一对互相抵消的 `Transpose` 后面接 `MaxPool` 或 `Resize`，结果再进入 `Concat`**（两种芯片都会）：这一部分的数值整体按错误的比例读出，不报错。`Concat` 各部分的数值范围差得越多，错得越多：在我们的测试里，范围相近时误差为输出最大值的 2% 到 11%，相差 10 倍时在 90% 以上。
  - **C++ 接口里的 `int4` 卷积**（`Conv2dDesc::int4`，RK3588，用一个核或多个核都一样）：输入通道多于 32、输出通道数除以 4 余 1 或 2 时（例如 1、2、17、66），最后一组（最多 64 个）输出通道是错的。`.rnpu` 模型不使用 `int4`。
- **自己编译 `.rnpu` 时，有几种模型能编译，但文件加载时报错**，以前的版本也一样：`int8` 下不计入填充的 `AveragePool`（`count_include_pad=0`，这是 ONNX 的默认值）后面直接接 ReLU 以外的激活函数；`int8` 下数值很小的卷积输出和数值很大的张量相加；`fp16` 下激活函数的输出超过约 900；`fp16` 下对 4 维张量按最后一维做 `LayerNormalization`，再按第 1 维切片、卷积或池化。例如 Swin 和 MobileViT 的 `fp16` 模型。如果张量的各个维度恰好相等，最后一种情况以前不报错，但结果是错的。这些算子现在在 CPU 上算或单独运行。编译器写文件之前还会检查一遍形状、单位和格式；发现运行时不能加载的文件时，编译会报错，不会写出文件。更新仓库里的 `scripts/rnpu` 即可。MobileViTv2 现在 `int8` 也能加载，但请编译成 `fp16`：8 位对它不够用，我们测试 0.5 版时误差最大到输出最大值的 26%，onnxruntime 量化的 `int8` 版误差更大。
- **RK3588 上，带框解码一起导出的 YOLOv8 和 YOLO11，编译成 `int8` 的 `.rnpu` 后无法加载**，报 `does not fit register field` 或 `a single input row does not fit the convolution buffer`。框解码的特征图宽度等于候选位置数（640×640 输入时是 8400），超过 NPU 一次能处理的 2047，而输出通道不超过 16 个的 `int8` 卷积没有按列分段。现在会分段，文件不必重新编译。RK3576 和 `fp16` 没有这个问题。`int8` 仍然建议导出不带框解码的模型，在 CPU 上解码：带框解码时，我们在 640×640 的四张图片上测得个别框的分数偏差达 0.44（RK3588 为 0.41），框的位置偏差在 8 个像素以内（只统计分数高于 0.25 的框）。
- **`ffmpeg-rcdl` 解码可能少掉画面，或中途退出**。硬件超过 0.1 秒没有给出画面时，例如同时有别的程序在用，它在码流末尾会当成已经结束，少掉最后几张，而且没有报错；在中途会以 `Internal bug, should not have happened` 退出。`-stream_loop` 循环播放文件时，只出来第一遍。现在会一直等到硬件给完；硬件 5 秒没有任何动静才报错结束，程序手里还拿着画面时是 60 秒。以前的版本都有这个问题，只影响 `ffmpeg-rcdl` 的 `*_rkmpp` 解码器。
- **`ffmpeg-rcdl` 解不了用到 16 张参考帧的 H.264**，例如 x264 `veryslow` 预设的 1080p：解到一半就退出。滤镜同时留住十几张画面时（例如 `reverse`）也一样。解码器最多只用 16 个画面缓冲，现在不够用时会增加，内存只在真正需要时才占用。
- `scripts/fetch_models.sh 文件名` 时常误报 `not in the registry`，不下载清单里明明有的文件。不带参数或写目录名（例如 `qwen3.5`）时没有这个问题。
- **自己编译 `.rnpu`（fp16）时，batch 大于 1 的模型可能算错，而且没有提示**。模型里有很大的数值（超过 32768）时，例如视觉 Transformer 的注意力分数，编译器在把 batch 拆成单张后忘了这些张量的数值范围，于是把本该留在 CPU 上的算子放到了 NPU 上。现在拆开后的张量保留原来的范围。batch 为 1 的模型不受影响；已发布的模型不用重新下载。更新仓库里的 `scripts/rnpu` 后重新编译即可。感谢 @SuperSivan（[#14](https://github.com/ruisv/rcdl/pull/14)）。
- **灰度 JPEG 解出来带有别的颜色，没有提示**。硬件解灰度 JPEG 时只写亮度，RCDL 却把画面当成完整的 NV12 交出来，颜色部分是缓冲里原有的内容：上一张图的颜色，或者偏绿。读灰度 JPEG 文件，或灰度的 MJPEG 视频和相机，就会碰到，`JpegDecoder`、`VideoDecoder("mjpeg")` 和 `MediaReader` 都一样；亮度一直是对的，彩色 JPEG 和 `gray8` 输出不受影响。现在颜色部分填成中性值。以前的版本都有这个问题。
- **JPEG 解码输出 `yuv420p` 时颜色全错**。MPP 不做这个转换，只把画面标成 `yuv420p`。只影响自己指定了 `format="yuv420p"` 的程序（`JpegDecoder`、`VideoDecoder("mjpeg")`、读 MJPEG 的 `MediaReader`），默认的 NV12 不受影响。现在由 CPU 转换。另外，宽度不是 16 的倍数时，`VideoFrame.to_numpy()` 对 `yuv420p` 画面的颜色部分排错了位置，也已修好。以前的版本都有这个问题。
- **隔行 H.264 解码到结尾时少交一张画面，没有提示**。去隔行会把每一帧变成两张画面；用 `VideoDecoder` 解码、送完数据后马上结束时，解码器已经做好的最后一张没有交出来。现在会交出来。中间的画面不受影响，逐行视频也不受影响。
- **磁盘写满时，`MediaWriter` 可能让程序崩溃，或者一声不响地丢数据**。MP4 或 MOV 的文件头写不进去时，第一次 `write()` 报错，下一次就崩溃（段错误）。配额或网络文件系统要到关闭文件时才报告的错误，`close()` 以前不说。现在本地文件只要没有完整写下来，`close()` 就报错，哪怕之前某次 `write()` 已经报过；网络流的行为不变。析构（Python 里对象被回收）仍然不报错，所以请自己调用 `close()` 或使用 `with`。文件所在的目录不存在时，`close()` 现在也会报错，以前没有提示。

### 已知限制

- **自己用 `fp16` 编译 `.rnpu` 时，激活函数后面紧跟平均池化，结果会整体偏大或偏小，没有提示**。`GlobalAveragePool`、对宽和高取平均的 `ReduceMean` 和 `AveragePool` 都一样。偏差是一个固定的比例，由特征图或窗口的大小决定：Sigmoid、HardSigmoid 和 Tanh 后面，14×14 时约 4 %，15×15 时可达 10 %；如果激活函数的输出绝对值都小于约 0.46，最多可达 19 %。SiLU、HardSwish、GELU 和 Softplus 后面最多约 2.5 %。宽和高都是 2 的幂（例如 8×8、16×16）时没有这个问题。以前的版本也一样，会在以后的版本修复。对整张特征图取平均、而且宽和高都是偶数时，请在激活函数和平均池化之间加一个 2×2、步长 2 的 `AveragePool`，平均值不变，偏差就没有了；否则请编译成 `int8`。我们发布的模型里，这样的平均值最多只差 0.25 %，不用重新下载。
- **自己用 `fp16` 编译 `.rnpu` 时，两个张量相乘，乘积本身超过 65504（例如 816 × 270），结果里出现无穷大，没有提示**。65504 是 `fp16` 能表示的最大值。以前的版本也一样，会在以后的版本修复。上面“两个激活函数的结果相乘”是另一个问题，已经修好：那里乘积本身并不大，是 NPU 内部的整数超出了范围；这里是乘积本身太大，重新编译没有用。请把这种模型编译成 `int8`，或者把其中一个因数缩小（例如除以 16），再在乘法后面的卷积权重里或模型外面乘回来。
- **4:1:1 的 JPEG，宽度除以 32 余 1 到 16 时，前 16 列的亮度是错的**，例如宽 333、641、1000，没有报错。4:1:1 很少见，多来自老式摄像机；常见的 4:2:0、4:2:2 和 4:4:4 不受影响。这一版没有绕开的办法，这类文件请用别的库解码，例如 OpenCV。以前的版本也一样，下一版会修好。
- **RK3576：只有几百字节的 JPEG，偶尔有一张好的文件被拒**，`decode()` 报告失败，约千分之一；同一个文件再解一次通常就成功。在文件后面补 64 个零字节再交给 `decode()`，测了一万六千次没有再出现。以前的版本也一样。
- **隔行视频**，以前的版本也一样：
  - 去隔行时，码流最后一帧的内容出不来：最后交出的画面是倒数第二帧的。
  - 同一个 `VideoDecoder` 解完隔行码流，`reset()` 后再解逐行码流，会少两张画面；只有一帧的码流会报错。请为新的码流新建一个解码器。
- **视频库的线程收到信号时，编码可能给出错误的或空的数据包，而且不报错；解码可能一张画面也没有**。Rockchip 的内核驱动会因为信号提前结束等待，却报告成功，于是没做完的画面被当成做完的。只有信号送到 MPP 自己的线程上才会这样，例如性能分析工具逐个线程发信号，或者主线程屏蔽了某个信号，发给整个进程的这个信号就落到别的线程上；一般的程序由主线程接收信号，不受影响。以前的版本都有这个问题，1.0.0 会修好。在这之前可以这样避开：创建 `VideoEncoder`、`VideoDecoder`、`JpegDecoder` 或 `MediaReader` 之前，在创建它的线程里屏蔽这些信号，创建之后恢复；MPP 的线程会沿用创建时的屏蔽设置。Python 用 `signal.pthread_sigmask()`，C++ 用 `pthread_sigmask()`。
- **C++：一个线程在 `feed()` 时，另一个线程调用 `VideoDecoder::reset()`，H.265 可能卡住很久（测到过 20 秒以上），`feed()` 也可能误报 `decode_put_packet failed: MPP_NOK`**。0.13.0 也一样，1.0.0 会修好。在这之前请在同一个线程里调用这两个函数；自己加一把互斥锁不够，`reset()` 照样可能一直等不到锁。Python 的测试里没有出现过。

## [0.13.0] - 2026-12-25

**主要是修复**：解码器不再停住、丢帧或打乱顺序，几种会悄悄给出错误结果的情况也修好了。视频库 `rockchip-mpp` 随之更新到第 2 次重编。

**C++ 程序需要重新编译**：`VideoDecConfig`、`AsyncConfig` 和 `ImageView` 增加了字段。Python 程序不用改。

### 新增
- **VPU 解不了的码流改由 CPU 解码**。RK3588 上宽或高小于 64 的 VP9、宽或高不超过 64 的 AV1（以前这样的小画面会解错而不报错）、宽超过 1920 或超过 8160 个 16×16 块的 VP8，RK3576 上的全部 VP8，以及两种芯片上的单色 AV1（8 / 10 bit），`VideoDecoder` 和 `MediaReader` 现在用 FFmpeg 的 libavcodec 解。得到的仍是 dma-buf 里的 NV12（10 bit 时是 VPU 的打包格式），RGA、NPU、编码器照常直接用；顺序、时间戳、`reset()`、`flush()` 和丢帧计数都一样。在第一个关键帧时决定，stderr 上提示一行并说明原因，`uses_software`（C++：`usesSoftware()`）可查；`software_fallback=False` 禁止，这时明确报错，没有 FFmpeg 的构建也报错。占一个 CPU 核：RK3588 上 3840×2160 的 VP8 每秒约 43 帧，1080p 单色 AV1 约 100 帧（10 bit 为 77 帧）。VPU 能解的码流走原来的路径。
- **读得到有多少帧因为损坏没有交出来**。`VideoDecoder.frames_dropped`（C++：`framesDropped()`）和 `MediaReader.dropped`（`dropped()`）：数据损坏或缺了参考帧、被解码器标错的画面，一直是悄悄丢掉的，现在有计数，默认行为不变。计数跨 `reset()`、重连和循环累加，结束或出错后仍可读，别的线程也可以读。大于 0 说明丢过数据，不说明有多少画面受影响；等于 0 也不证明每一帧都对：硬件不是每种损坏都看得出来（H.265 尤其如此），引用了坏帧的后续帧常常照样交出来，直到下一个关键帧；AV1 和 VP9 用新的 `rockchip-mpp` 时，这些后续帧也会标错、计入。
- **安装说明有中文版了**：[`docs/INSTALL.zh.md`](docs/INSTALL.zh.md)，并新增升级方法。

### 变更
- **conda 包不再提供 Python 3.9 版**，支持 3.10 到 3.14：conda-forge 已没有与现在的 OpenCV、FFmpeg 配套的 3.9 版 OpenCV，0.12.1 的 3.9 包同样装不上。
- **`VideoDecoder` 现在按显示顺序输出**。以前带 B 帧的 H.264 / H.265 码流是按解码顺序出来的，文档却说是显示顺序：125 帧里有 20 帧（H.264）到 62 帧（H.265）比前一帧更早，影响跟踪、录像和按帧号对齐的程序；`MediaReader`、`decode_video`、检测流水线和 ROS 2 的解码节点也一样。现在要等显示在它前面的帧，所以带 B 帧的码流会晚一点：每帧间隔 20 ms 时最多晚 68 ms（H.264）和 85 ms（H.265），最后一两帧在 `feed_end_of_stream()` 之后由 `flush()` 给出，只调用 `receive()` 而不收尾的程序会少拿到它们。没有 B 帧的码流（多数摄像头）顺序和延迟都不变。RK3576 上还会少帧：一条 90 帧的 H.265 测试码流，0.12.1 少了 17 帧，现在一帧不少。要恢复以前的行为：`VideoDecoder(immediate_out=True)`（C++：`VideoDecConfig::immediate_out`，默认值由 true 改为 false），自己按 `pts_us` 排序。
- **视频检测流水线更快：NPU 不再等图片缩放**。每个 NPU 上下文有两个输入缓冲；所有上下文都忙时，先把下一帧缩放好，放进预计最早空出来的那个上下文。RK3588S 上（CPU 固定在最高频率，3 个 worker）YOLOv8n 处理 1080p H.264 文件从每秒约 196 帧提高到约 233 帧。检测结果不变。摄像头等实时源，只要 NPU 跟得上，延迟就不变，因为有空闲的上下文时不提前缩放；NPU 跟不上、画面开始排队时，结果会晚一点：来的帧比能处理的多 20% 时，延迟的中位数从 143 ms 变为 147 ms（3 个 worker）、从 349 ms 变为 355 ms（1 个）。每个上下文多用一个输入缓冲（640×640 时 1.2 MB）；`prepared=0`（C++：`AsyncConfig::prepared`）可以关掉。内存不够时，以及 RK3576 上的 `.rknn` 模型，不提前缩放，照常运行。自己写循环时可以用新的 `Engine::swapInput()`（Python：`swap_input()`）。
- **新选项 `fast_first_frame`（C++ 与 Python）**。H.264 的关键帧是否不等后面的帧就输出。`VideoDecoder` 对 H.264 默认打开；`MediaReader` 读文件时关闭，读直播源时打开。H.265 默认关闭，不增加延迟。

### 修复
- **`rcdl.llm.serve`：客户端中途断开流式回答后，之后某个以同样文字开头的请求可能得到错误的回答**。断开的那次生成在让出模型之后才保存自己的上下文，这时下一个请求可能已经在用模型，保存下来的可能是另一个请求的状态。主要是 `/v1/completions` 的流式请求；对话请求通常在回答之前就已保存。使用 `--sequences` 时不受影响。保存与下一个请求同时进行已用测试证实；错误的回答是从代码推断的，我们没有见过。现在先结束这次生成，再让出模型。
- **`rcdl.llm.router`：对话的下一轮偶尔会被分到另一块板**。分发服务把回答完整转给客户端之后，才记下这段对话在哪块板上；客户端读完回答马上发下一轮时，可能赶在记录之前。那块板没有这段对话的上下文，要重新处理整段提示词，所以开头会慢；回答是对的。现在在转发回答之前就记下。
- **RCDL 自带的 NPU 运行时：`wrap` 模式的 Pad，如果同时在一端裁剪（负的填充量）、在另一端填充，结果是错的，而且不报错**。填充的部分取自整个输入，而不是裁剪后剩下的部分。其他模式不受影响。
- **RCDL 自带的 NPU 运行时：两个线程同时第一次运行 `.rnpu` 模型时，程序可能崩溃，或者一直变慢**。两个 `Engine` 各在自己的线程里开始各自的第一次推理，刚好碰在一起时，CPU 算子的工作线程会被启动两遍。只可能在进程的第一次推理时出现；用一个小程序专门让两者同时开始，400 次里崩溃了 17 次。没有崩溃时，多出来的线程会一直占用 CPU，直到程序退出；CPU 算子多的小模型因此变慢，silero_vad 用三个上下文同时开始时，8 次里有 3 次慢约 40 %。在 silero_vad 和 resnet18 上核对过，输出不受影响。现在只启动一遍。
- **`/dev/rga` 不存在或没有权限时，程序直接崩溃（段错误）**。例如用户不在 `video` 组里，或在没有映射这个设备的容器里：第一次查询 RGA 就崩溃，`rcdl.rga_version()`、`rcdl.rga_available()`、默认设置的 `letterbox()`、`cvt_color()` 和检测流水线都会碰到。崩溃发生在 librga（1.10.6）内部。现在 RCDL 先自己确认能打开这个设备：不能时 `rga_available()` 返回 `False`，默认设置改由 CPU 处理，指定 `backend="rga"` 时报错并写明原因。
- **在 Docker 容器里认不出芯片，RK3576 被当成 RK3588**。Docker 默认隐藏 `/proc/device-tree`，RCDL 读不到芯片型号，就按 RK3588 处理。在 RK3576 上，`.rnpu` 模型会用错寄存器布局，造成 NPU 超时和复位；`.rknn` 模型少了本版本对输出缓存的修复；`npu_core_count()` 返回 3 而不是 2。现在设备树里没有答案时，改从 NPU 设备在 `/sys` 里的条目读取，ROS 2 的启动文件也一样。不在容器里运行时没有变化。容器里的视频和 JPEG 还需要另外的 Docker 参数，因为 MPP 自己也要读设备树，见[安装说明](docs/INSTALL.zh.md#in-a-docker-container)。
- **大模型的一次调用出错后，调用它的线程一直只能用一个 CPU 核**。例如双板运行时另一块板断线：`feed()`、`decode_batch()`、`token_logits()` 和推测解码运行时把线程固定在一个大核上，出错时没有恢复，这个线程以及它后来启动的线程和程序都只用这一个核，会变慢。现在出错后也恢复原来的 CPU 核。0.4.0 到 0.12.1 都有这个问题，只在 8 核芯片（RK3588、RK3576）上出现；用 `pin_threads=False` 加载的模型不受影响。
- **加载 `.rknn` 模型后，调用线程一直保持几乎最高的优先级（nice -19）**。`Engine` 加载或 `dup()` 一个 `.rknn` 模型时，Rockchip 的运行时会把调用它的线程调到 nice -19，加载失败时也一样，之后不恢复；这个线程后来启动的线程和程序也都是这个优先级，会抢走其他程序的 CPU 时间。现在加载后恢复成原来的值，自己设过的值也保留。需要高优先级的程序请自己设置。`.rnpu` 模型不受影响。
- **`.rknn` 模型在 RK3576 上偶尔返回一部分上一次推理的结果**。librknnrt 用 CPU 写出一部分输出，运行结束时又直接丢弃这些缓存，还没写进内存的部分就没了，那里留下上一次的数据，不报任何错；只用官方接口、不经过 RCDL 也会出现，我们测到 YOLOv8n 每千次 0.5 到 6 次。现在 `Engine` 关掉它的这一步，自己先写回、再丢弃缓存。用 `Engine::handle()` 自己调用 `rknn_run` 的程序需要照做，见 `engine.h`。`dup()` 在这颗芯片上因此要再读一次模型文件：文件在加载后被改过时报错，改名或删除没有影响；模型以字节传入时，RCDL 留一份副本，直到最后一个 `Engine` 销毁。代价取决于程序怎样用输入和输出，YOLOv8n 在 librknnrt 2.5.0 上测得：用 `Engine`、RGA 写输入、CPU 不读输出、时钟固定时（每秒约 69 次），少约 1 %，每次多约 0.13 ms；自己写的程序直接调用 rknn API、CPU 写输入并读出全部输出、时钟不固定时（每秒约 45 次），两次测量分别少 3.0 % ± 1.1 和 5.6 % ± 2.1。YOLOv8n 的一次 `dup()` 从约 25 ms 变为 45 ms（以字节传入时 29 ms）；按路径加载时内存几乎不变，以字节传入时多占约 7 MB，不随 `Engine` 的个数增加。只改 RK3576：RK3588S 上同样的测试没有出现这个问题。`.rnpu` 模型不受影响。选哪种文件、怎么切换，见[文档](docs/OPEN_NPU.zh.md#which-model-file)。
- **`.rknn` 模型：别的硬件直接写进 float 输入时，推理可能用到旧数据**。把 `input_fd()`（C++：`inputFd()`）交给 RGA 或其他硬件写 float 输入时，librknnrt 可能用 CPU 读这个输入，而 CPU 缓存里还是以前的内容，不报任何错。上一次的内容还在缓存里时，silero_vad 在 RK3576 上 300 次推理错约 280 次，在 RK3588S 上 100 次错 96 次。现在取过 fd 的输入在每次推理前都会同步，uint8 图像除外。用 `set_input()` 写的输入不受影响；uint8 图像输入也不受影响：我们在两种芯片上测过的模型都没有出过错，这部分没有改动，速度不变。
- **CPU 写过模型输入、中间没有推理，RGA 或其他硬件再写下一张图时，两张图会混在一起**。CPU 写的那一张还有一部分在缓存里，之后落到新图上面，不报任何错。CPU 的 `letterbox()`、`resize()`、`cvtColor()` 直接写模型输入时，`.rknn` 和 `.rnpu` 都会这样，RGA 填不了色、`rgaFill()` 改由 CPU 填时也一样；`set_input()` 只有 `.rknn` 会。专门按这个顺序测试，在 RK3588S 和 RK3576 上几乎每次都错。现在 CPU 写完就写回内存。自己的代码通过 C++ 的 `inputData()` 写输入、不推理就让硬件再写时，RCDL 看不到这次写入：请改用 `setInput()`，或中间推理一次。
- **C++：`.rknn` 模型的 `inferAsync()` 从来不能用，程序随后退出还可能让 NPU 卡死**。librknnrt 没有真正的异步推理：它的接口文档写明 `rknn_wait()` 在所有芯片上都不支持。`wait()` 因此每次都抛异常，而任务可能还在运行；我们有一次在这样的程序退出后，NPU 上的任务全部超时，直到重启开发板。现在 `inferAsync()` 等同于 `infer()`：输出就绪后才返回，出错时由它抛出异常，`wait()` 立即返回。所以 `.rknn` 的推理不是异步的（`.rnpu` 一直是这样）；推理期间要做别的事，请在单独的线程里调用 `infer()`，要同时跑多个，请用 `dup()` 或检测流水线。
- **`.rknn` 模型：一个线程在推理时，另一个线程可以对同一个 `Engine` 调用 `dup()` 了**。以前两者之间没有任何保护，而 librknnrt 的文档没有说可以同时进行；我们没有见过它因此出错。现在会互相等待，不同 `Engine` 的推理照常并行。复制总是从第一个 `Engine` 进行，它在内部一直保留到最后一个复制品销毁之后，所以先销毁它、再继续使用或复制它的复制品是安全的。Python 的 `dup()` 期间，其他 Python 线程照常运行。
- **CPU 和 RGA 先后处理同一块 dma-buf 时，CPU 可能用到缓存里的旧像素**。三种情况：用 `Auto` 而 RGA 做不了、改由 CPU 缩放时，源图如果是硬件刚写好的，CPU 直接就读（分类和特征的裁剪也一样）；提示式分割的图片改由 CPU 缩放时，刚写好的像素可能又被丢掉；letterbox 的灰边不能由 RGA 画、改由 CPU 补时，灰边与画面共用的缓存行没有先更新。现在 CPU 读之前先把缓存写回、再丢弃，自己写过而没有调用 `syncEnd()` 的内容不会丢；NPU 的输入缓冲没有办法从外部同步，这时整张图都由 CPU 做。普通内存里的图不受影响，还没有 CPU 地址的解码帧（直接交给检测、分类等调用的）也一直是对的；受影响的是同时带着 fd 和 CPU 地址的图，例如 `Image::view()`，或读过像素的解码帧。默认设置下会直接碰到的只有 `rgaFill()` 的边缘（RGA 不能填色时由 CPU 填，这在 `system` 堆的缓冲上很常见）；其余几种只在 RGA 做不了、出错，或你指定用 CPU 时才会出现。Python 的 `DmaBuf.write()` 和 `read()` 以前要自己调用 `sync_start()` / `sync_end()`，文档没有写，现在它们自己做。
- **C++ 的人脸识别、活体检测、全身关键点和 ReID 裁剪，可能读到旧像素，结果错误而没有任何提示**。`FaceRecognizer`、`FaceLiveness`、`WholeBodyEstimator` 和 `reidPreprocess(ImageView)` 用 CPU 裁剪，但读图之前没有同步缓存。把 RGA 或其他硬件刚写好的 dma-buf 图（例如 `Image::view()`）直接交给它们、自己又没有调用 `syncStart()` 的 C++ 程序会受影响。在 RK3588S 上反复改写同一块缓冲时，单个框的结果出错的比例是：ReID 裁剪 200 次中 115 次，人脸识别 20 次中 10 次，活体检测 20 次中 20 次，全身关键点 20 次中 15 次。0.1.0 到 0.12.1 都有这个问题（`FaceLiveness` 从 0.3.0 开始才有）。普通内存里的图（`cv::Mat`、Python 的数组）不受影响，也没有额外开销。现在每次调用都先同步缓存，1080p 的 BGR 图约需 0.4 ms。同步总是针对整块缓冲，所以从一张图裁很多框时，请在循环外放一个新的 `CpuReads`，这样只同步一次，用法见 [C++ API](docs/CPP_API.md#cache-discipline-in-one-rule)；`TrackingPipeline` 和 ROS 的人脸节点已经这样做。
- **双板运行：前端板的 `serve_front()` 因出错退出后，端口没有关闭**。在同一进程里再次启动会报端口被占用。现在退出时关闭端口，调用线程也恢复原来的 CPU 核。
- **视频检测流水线：某一帧在 NPU 上出错后，后面每一帧的 `pts_us` 和 `frame_index` 都错位一帧**。`next()` / `try_next()` 抛出异常时没有取走这一帧的时间戳和帧号，接着往下读的程序会把检测框对到前一帧上。现在一并取走，抛出异常后 `frame_index` 就是出错的那一帧。
- **Python 的 `Engine` 没有文档里写的 `input_fd()` 和 `output_fd()`**。现在有了。
- **RCDL 自带的 NPU 运行时：销毁 `Engine` 时，它的输入缓冲可能在 RGA 还留着旧地址翻译时就被释放**。0.9.0 的修复只在关闭文件描述符时避开 RGA，缓冲其实要到模型销毁才释放，已经晚了一步；同一进程里别的流水线正在用 RGA 时，它的下一个任务就可能访问已释放的内存。现在模型也在避开 RGA 的期间销毁。librknnrt 不受影响。
- **H.265：数据块刚好在起始码里或其后两个字节内断开时，会丢掉整整一帧**。按固定大小读文件再 `feed()` 就会碰到；这是 MPP 切分码流的错误（MPP 1.1.0）。现在 `feed()` 把末尾这几个字节（最多 6 个）留到下一块一起送，不增加延迟；流结束时照常送出。
- **AV1、VP9 和其他需要较多缓冲的码流，解码器会永远停住**。缓冲池的大小取自 MPP “已用”的缓冲数，而不是码流需要的数目。用默认设置时，我们试过的 AV1（libaom、SVT-AV1、rav1e）和 VP9 码流解出 1 到 5 帧后就不再输出，`feed()` 也不再接受数据，`VideoDecoder` 和 `MediaReader` 都这样；16 个参考帧的 H.264（小分辨率、x264 的慢速预设很常见），以及同时持有 `extra_buffers` 允许的帧数时的普通 B 帧码流，也会；按场编码、有 5 个参考帧的隔行 H.264 也一样，解出一帧就停住。现在 MPP 没有空闲缓冲又解不出新帧时，池子会按码流的需要加大，除 `extra_buffers` 之外最多 26 个；内存不够或到了上限仍解不出时，`receive()` 给出明确的错误，不再一直等；流结束时如果还缺缓冲，`flush()` 会等到最后几帧出来，不会提前说“没有了”，手里留着多少帧都一样（以前最后几帧会悄悄丢掉）。`buffer_count` 只是起始数目。没有 B 帧的普通逐行码流，内存占用不变；隔行 H.264 解码跟不上输入时通常会多用 2 到 6 个缓冲（1080i 每个约 4 MB；码流声明的参考帧多时更多，16 个时到 21 个），换来更高的速度。带 B 帧的码流，如果只是因为缺缓冲而变慢，池子也会加到码流自己声明要保留的帧数（8K 时最多按 H.264 的 5 帧、H.265 的 6 帧算），再加正在解的一个和 `extra_buffers`：通常从 5 个到 9 个（1080p 约 20 MB → 36 MB，4K 约 79 MB → 142 MB），16 个参考帧时 21 个（1080p 约 90 MB，4K 约 340 MB）。在 RK3588S 上尽快解码一个带 B 帧的 1080p 文件（CPU 和内存时钟固定），H.264 从每秒 166 帧提高到 773 帧，H.265 从 57 帧提高到 934 帧；4K 带 B 帧的检测流水线从每秒约 107 帧提高到约 147 帧。VP9、AV1 不说明要保留多少帧，喂得比解码快时可能用到 13 到 14 个缓冲（4K 约 220 MB）；H.264、H.265 中途改变尺寸后可能更多，最多到 21 个。检测流水线只在 NPU 要等解码器时才为速度加缓冲；自己的程序取帧比 VPU 慢时，可以用新的 `VideoDecoder.grow_for_speed(False)`（C++：`growForSpeed`）省下这些内存。
- **画面尺寸反复变化的码流，内存和文件描述符会一直增加**。每次尺寸变化，旧的一组帧缓冲都留到解码器销毁；带空间分层的 VP9 每帧换三次尺寸，60 多帧就会用尽 1024 个文件描述符。现在旧尺寸的缓冲在你和解码器都不再使用后很快释放（`external_buffers=False` 时由 MPP 分配，不在此列）。
- **ROS 2 解码节点在停用或码流格式改变时，会丢掉还没输出的最后几帧**。现在先取完再停，通常几毫秒，VPU 被别的程序占住时等它们约 2 秒；这时解码出错也不会让节点再也不出图。
- **解不了的码流现在会明确报错**。芯片没有的编码格式在创建解码器时报错并写明芯片（以前只说 `mpp_init failed: MPP_NOK (-1)`）；不是 4:2:0、或是 12 bit 的 AV1 和 VP9 在第一次 `feed()` 时报错并写明格式，中途才变成这种格式的，在最后一帧好的画面之后报错；其他码流如果送进了关键帧，到结束一张图也没有，也报错（MJPEG 除外：解不了的图只计入 `frames_dropped`）。以前这些 AV1 和 VP9 流以及这种情况都像正常结束一样，什么也不说；8 bit 4:2:2 的 AV1 还会给出错的画面。空输入，或在第一个关键帧之前就结束，仍是正常结束；H.265 在这种情况下以前永远等不到结束，`MediaReader` 会一直不返回，现在 2 秒后结束。
- **`decode_video` 按整帧读取 `.ivf` 里的 VP8、VP9、AV1 和 `.obu` 里的 AV1**。以前把这类文件切成 64 KB 的块，而解码器在这里需要完整的一帧；而且 `.ivf` 一律当作 AV1。文件逐帧读取，不再整个读进内存（`.obu` 除外）；文件末尾不完整时，前面的画面照常给出，并发出警告。没有封装的 VP8、VP9 文件里看不出一帧在哪里结束，现在报错。
- **VPU 正忙时，`flush()` 会提前说“没有了”，丢掉最后几帧**。它只等 300 ms，而别的程序有一个任务卡住时，VPU 会被占用半秒；短的码流可能一帧也拿不到，没有报错也没有计数。现在一直等到解码器报告结束，或者 VPU 连续 5 秒没有为它完成任何工作；分配缓冲较慢（8K、内存紧张）时也不会在第一帧之前就说“没有了”。
- **有些码流的结束 MPP 不报告，`MediaReader` 会一直不返回**。现在送完之后 VPU 连续 5 秒没有为它做任何事就算结束，已经出过画面的会在 stderr 上说明一行。
- **在 conda 环境里从源码编译时，运行时可能加载系统自带的 MPP**。编译时链接的是环境里的 `rockchip-mpp`、`librga` 包，运行时却先找 librknnrt 所在的 `/usr/lib`；有些系统镜像把 MPP 也放在那里。现在先找这两个库链接时所在的目录，再找 conda 的 `lib`，最后才是 librknnrt 的目录；环境里没有这两个包时，照旧用系统的。
- **同时持有的帧超过 `extra_buffers`、解码因此停住 2 秒时，会在 stderr 上提示一次**，写明持有多少帧、`extra_buffers` 是多少。这不是错误，释放帧后照常继续。

### 已知限制
- **灰度 JPEG 解码后带有别的颜色，没有提示**；**JPEG 解码输出 `yuv420p` 时颜色全错**。以前的版本也一样，0.13.1 已修复。在那之前，灰度文件请用 `JpegDecoder("gray8")`，其他情况用默认的 NV12。
- **`ffmpeg-rcdl` 解某些完好的 H.264 会中途退出**，报 `Internal bug, should not have happened`：码流用到 16 张参考帧时，例如 x264 `veryslow` 预设的 1080p。FFmpeg 的 `rkmpp` 解码器最多只用 16 个画面缓冲，不够用。`VideoDecoder` 和 `MediaReader` 没有这个问题。0.13.1 已修好。
- **极小的 `.rknn` 模型单路推理慢约 1 微秒**。RK3588S 上 silero_vad 每次约 185 µs，比 0.12.1 慢 0.6 %（366 组对比，95 % 区间 0.34 % 到 0.84 %）。其中一小部分来自这一版的修复（加锁、检查输入缓存），其余原因没有找到。同一次测速的其他项目都持平或更快，或差别不到 0.5 %。
- **厂商内核的 NPU 驱动在任务超时、复位 NPU 时可能让整块板重启**。这是内核驱动的问题，RCDL 挡不住；正常的推理不会超时。
- **自己用 fp16 编译、一次处理 2 到 8 张图的 `.rnpu` 模型，有两种情况结果会错或程序会崩溃**：图里把每张图各自的常量（例如各自的类别 token）用 Concat 拼进来；或者一个维数较少的输入，第一维恰好等于批量。编译时没有提示，以前的版本也一样。请先按批量 1 编译。我们发布的模型都不在此列。修复会进 `scripts/rnpu`，更新仓库即可，不需要新的安装包。
- **自己编译 `.rnpu` 时，卷积之后的加、减、乘、除如果带一个形状为 `[C]`、`[C,1]` 或 `[1,C,1]` 的常量，而画面的宽或高恰好等于通道数 C，结果会错，没有提示**。编译器把它当成每个通道一个值，而 ONNX 是按宽或高对齐的。用 fp16 编译时，线性层之后的加法和乘法在行数等于特征数时也一样；int8 模型里两个卷积之间的 `c - x`、`c / x`（c 的形状为 `[C]`，宽等于通道数）同样会错。写成 `[C,1,1]` 或 `[1,C,1,1]` 的常量（PyTorch 通常这样导出）和单个数值都没有问题。以前的版本也一样，修复同样会进 `scripts/rnpu`。
- 自己用 fp16 编译 `.rnpu` 时，如果 4 维张量上的线性层（乘以常量的 MatMul）紧挨着卷积、池化、Resize、Pad、Slice 或沿第 1 维的 Softmax 等按通道在前排列的算子，结果可能错。多数这样的模型加载时会报错，但形状恰好相同（例如 C = H = W）时没有提示（以前的版本也一样）。自己转换的模型请先与 onnxruntime 比较输出。
- 自己用 fp16 编译 `.rnpu` 时，Sigmoid、Tanh 或 HardSwish 的输出经过 Transpose 再参与乘法（常见于序列模型的门控），结果会错，可能差上千倍，没有提示；MatMul 之后换成加法时也会错（以前的版本也一样）。修复会进 `scripts/rnpu`。
- 自己用 fp16 编译 `.rnpu` 时，如果 LayerNorm 的输入数值都很小（约 0.03 以下），输出会全是 NaN（以前的版本也一样）。修复会进 `scripts/rnpu`。
- **自己用 `fp16` 编译 `.rnpu` 时，激活函数后面紧跟平均池化，结果会整体偏大或偏小，没有提示**。`GlobalAveragePool`、对宽和高取平均的 `ReduceMean` 和 `AveragePool` 都一样。偏差是一个固定的比例，由特征图或窗口的大小决定：Sigmoid、HardSigmoid 和 Tanh 后面，14×14 时约 4 %，15×15 时可达 10 %；如果激活函数的输出绝对值都小于约 0.46，最多可达 19 %。SiLU、HardSwish、GELU 和 Softplus 后面最多约 2.5 %。宽和高都是 2 的幂（例如 8×8、16×16）时没有这个问题。以前的版本也一样，0.13.1 还没有修复。对整张特征图取平均、而且宽和高都是偶数时，请在激活函数和平均池化之间加一个 2×2、步长 2 的 `AveragePool`，平均值不变，偏差就没有了；否则请编译成 `int8`。我们发布的模型里，这样的平均值最多只差 0.25 %，不用重新下载。
- **自己编译的 `.rnpu` 模型，有些结构会算错而不报错，或者让 NPU 超时**（`Connection timed out`）。以前的版本也一样，0.13.1 修复。请更新 RCDL 和仓库里的 `scripts/rnpu`，然后重新编译自己的模型；我们发布的模型不受影响，不用重新下载。在更新之前，请先用几个真实输入与 onnxruntime 比较结果。容易出问题的结构：
  - `Concat` 的某个输入经过了 `Reshape`、`Transpose`、`Slice`、`Split` 或 `LayerNormalization`，直接来自深度可分离卷积（depthwise）或激活函数，或者用在不止一个 `Concat` 里；把张量和它自己的激活拼在一起，例如 `Concat(Sigmoid(x), x)`，也是这样。
  - `fp16` 下两个激活函数的结果相乘，中间没有卷积；或者激活函数的结果经过 `Split`、`Slice`、`MaxPool`、`Resize` 或 `Concat` 后，再和卷积的结果做 `Sub`、`Max` 或 `Min`。
  - `int8` 下，一对互相抵消的 `Transpose` 后面接 `MaxPool` 或 `Resize`，结果再进入 `Concat`。
  - `MaxPool` 的步长大于窗口、窗口大于 8，或者紧跟在 `int8` 的卷积后面。
  - 卷积的输出通道数是奇数，或者不是 32（`fp16` 为 16）的倍数；或者卷积核大、输入通道又很多。
  - RK3576 上的 `int8`：卷积后面接 `PReLU`；很大的深度可分离卷积或全局平均池化（核高 × 核宽 × 通道数接近或超过 98304，例如 14×14 特征图上 512 个通道）。
- 没有关键帧的码流，如果第一帧在 VPU 上卡住 2 秒以上，可能一张画面也没有就结束，也不报错。
- 损坏的视频码流见下面 `rockchip-mpp` 的已知限制。

### `rockchip-mpp` 1.1.0，第 2 次重编

conda 包 `rockchip-mpp` 仍是 1.1.0，加了 147 个补丁，修复画面错误、丢画面、停住，以及损坏码流引起的崩溃。随 rcdl 0.13.0 自动装上，编译号以 `_2` 结尾（`conda list rockchip-mpp`）。直接使用 MPP 的程序在这个环境里也用到它；系统自带的 MPP 不变。

解码没有变慢：H.264、H.265、VP9、AV1（1080p、4K、四路 1080p）都没有量到比原版慢。例外是 RK3588 上按场编码的隔行 H.264，见“行为变化”。

#### 修复：完好的码流

以下大多没有报错，画面就是错的或少的。

- **VP9，RK3588**：分成 2 行以上、4 列以上瓦片的码流画面全错，720p 到 8K 都有，高分辨率编码时常用这种分法。
- **VP9**：抗错模式的画面（WebRTC 常用）在尺寸变化后解错；“仅帧内”画面之后的画面解错或解不出，中途加入的流会遇到；空间分层的流丢画面；流末尾偶尔少几张。
- **VP9，RK3576**：很窄或很扁的画面解错；另一个程序在解有错误的码流时，这边完好的 VP9 也会解坏。
- **AV1**：带超分辨率、或尺寸在流中变化的画面全错；在显示顺序上等得太久的画面丢失；先隐藏、后来才显示的关键帧（forward key frame）之后，画面可能解错，没有标记。常用编码器默认不产生这种关键帧。
- **AV1，RK3588**：奇数宽或高时最后一行、一列不对；解过压缩输出（AFBC）之后，约 2 秒内的普通输出解错并超时，别的程序也受影响。
- **AV1，RK3576**：没有加胶片颗粒；使用环路滤波增量等少见设置的码流解错。
- **H.264**：参考帧编号从头数起（MMCO5）之后不再出画面；编号有空缺的码流画面错。
- **H.264，RK3588**：隔行码流偶尔有错误像素，旁边有别的解码时更常见；隔行解码偶尔一直停住。
- **H.265，RK3588**：宽超过 8192 的画面解错。**RK3576**：每张有多个切片、参考列表各不相同时丢画面。两种芯片都会多给出码流要求不显示的画面。
- **数据分块送入时**，H.265、AVS、AVS2、MPEG-2、H.263 的起始码跨在两块之间会丢画面。MP4 形式的 H.264（长度前缀），最后一包带结束标志时丢最后一张，也不报告结束。
- **AVS、AVS2**：普通 AVS 流解错，末尾少两张；AVS2 丢画面；4K AVS2 与隔行 H.264 同时解时画面错。
- **编码**：低延迟输出时一帧超过 8 个切片会停住。RK3576 的 JPEG 编码设了旋转或翻转，得到空壳或没有转的图，却返回成功，现在设置时就报错。
- **动态 HDR 数据**：留住的画面会看到后来画面的数据，有时程序崩溃。现在每张画面有自己的一份。
- **压缩输出**：报给程序的缓冲大小或行距不对；隔行 H.264 每张都带错误标记；10 bit 码流反复报告格式变化。

#### 修复：损坏和丢包的码流

- 丢包的 AV1、AVS 和隔行 H.264 流，时间一长会让 MPP 中止整个程序；AV1 两张画面的分界丢了，解码器从此不再出画面。现在都会继续解。
- 损坏的码流不再让解码器读写缓冲以外、永远等下去，或把内存用光。覆盖所有支持的解码格式中我们找到的问题。
- 缺了参考的画面不再交给硬件。中途加入的 AV1 流以前会这样得到错的画面，没有标记。
- 一个损坏的 AV1 包被拒收后，后面完好的包不再跟着被拒收。

#### 行为变化

- **解不了的画面带标记交出。** 帧的 `errinfo` 里有 `MPP_FRAME_ERR_UNSUPPORT`，日志说明原因；画面没有内容，不要使用。包括：4:2:2、4:4:4、12 bit 的 VP9 和 AV1，单色 AV1，4:2:2 加 MBAFF 的 H.264，带片组或冗余画面的 H.264；RK3588 上还有宽超过 1920 或超过 8160 个宏块的 VP8，以及很小的 VP9（宽或高小于 64）和 AV1（不超过 64）中引用别的画面的那些。请先看 `errinfo` 和 `discard` 再用一张画面。rcdl 已经这样做，其中一部分改由 CPU 解码。
- **AV1、VP9：一张画面失败后，直接或间接引用它的画面也带标记**，通常直到下一个关键帧。以前它们多半当作好画面交出。rcdl 不交出带标记的画面，所以丢包的直播流会停在最后一张好画面，而不是显示坏画面。
- **空间分层的 VP9 每个时刻只给最大的一层**，与 libvpx 相同。
- **RK3576 上 AV1 带胶片颗粒**，与软件解码相同。
- **RK3588 上隔行 H.264 会等前一场写完。** 全部按场编码的流整段解码慢 1.6–2.5 %；没有场的流不等待。
- **压缩输出不适用时改给普通输出**，日志有一行说明：RK3588 上带超分辨率、宽不是 16 的倍数或高不是 8 的倍数的 AV1，以及 AVS2；隔行 H.264。请按格式变化时报出的格式处理，不要假定一定是压缩的。
- **流中途可以切换普通 / 压缩输出。** 从不再引用旧画面的地方开始；开放 GOP 的流和 AVS2 可能要到复位或新的流。画面的行距以画面自己报的为准。
- 动态 HDR 数据属于画面，不要在 `mpp_frame_deinit` 之后使用。

#### 开关

| 开关 | 默认 | 作用 |
|---|---|---|
| `base:vp9_all_layers=1` | 关 | 分层的 VP9 给出每一层 |
| `base:disable_film_grain=1` | 关 | AV1 不加胶片颗粒 |
| `base:disable_error=1` | 关 | 引用的画面有错也继续解；现在对 AV1 和 VP9 也有效 |
| `base:dis_err_clr_mark=1` | 关 | 与上一个同时设：画面不带错误标记，解不了的画面也不带 |
| 环境变量 `allow_small_inter=1` | 关 | RK3588：很小的 VP9 和 AV1 照旧交给硬件，画面常常是错的 |
| 环境变量 `h264d_field_wait=0` | 1 | RK3588：隔行 H.264 不等前一场，快一点，画面可能有错 |

#### 已知限制

- 损坏的 H.264、H.265、VP9、AV1、AVS2 码流，偶尔仍有错的画面不带标记。
- 损坏的 AV1 在 RK3588 上（厂商内核 6.1）可能让内核在复位解码单元时重启整块板。这是内核的问题，MPP 挡不住；我们没有在 RK3588 上测损坏的 AV1。
- RK3588：12 bit 的 H.265，以及亮度与色度位深不同的 H.265，没有画面，只有一行日志；8256 宽的 VP9 解不了，画面带标记。
- H.265 压缩输出报的垂直偏移是 4 行，但画面从第 0 行开始，不要加这个偏移。
- 直接调用 MPP 时，帧信息（`MPP_DEC_SET_FRAME_INFO`）请在第一个包之前或格式变化时给；在第一个包之后、第一张画面之前再给，解码可能停住。
- 直接调用 MPP 编码、并使用时域分层或长期参考的程序，请给编码器不带缓存的输出缓冲，或自己把缓冲写回；否则 RK3576 上码流里会有损坏的包，而且多半没有报错。rcdl 和 `ffmpeg-rcdl` 的默认设置不受影响。MPP 自己分配的缓冲不带缓存，前提是程序能打开 `/dev/dma_heap` 下的 `system-uncached`。

## [0.12.1] - 2026-12-22

### 变更
- **大模型：短 prompt 和 d1 的决策更快，结果逐位不变**。prompt 末尾不满 64 个 token 的一段，现在按 16、32 或 48 行计算，不再补满 64 行，权重共用，内存多约 16–29 MB。d1 对多个框的读数改为向量化。固定频率：RK3588S 上 d1 编码 17 / 80 / 407 个 token 从 107 / 223 / 946 ms 降到 82 / 193 / 914 ms，一张图找 16 个框从 1.99–2.04 s 降到 1.85 s；RK3576 上 Qwen3.5-0.8B 读 16 / 80 个 token 从 146 / 430 ms 降到 108 / 397 ms。末段是 1、2 或超过 48 个 token 时基本不变。来自 [#11](https://github.com/ruisv/rcdl/pull/11)，感谢 crouchggj。

### 修复
- **视频编码：一帧没能在 `feed()` 的时限内编完时，会被编两次，或在 MPP 还在读时就被释放**。MPP 对“输入满了”和“已收下、还没编完”返回同一个错误，RCDL 都当成前者。4K 编码在默认的 20 ms 时限下就可能卡住：编了几帧之后，`feed()` 不再接受新的帧；也可能多出一帧。时限更短时往往一帧也送不进去，`timeout_ms=0` 时程序会卡死。现在返回真就表示这一帧已收下、只编一次；`flush()` 在输出积满时也不再丢掉结束标记。正常情况下的码流不变。

## [0.12.0] - 2026-12-21

### 新增
- **自研 NPU 栈支持 RK3576**。RK3588 的 `.rnpu` 文件直接能用，不需要重新编译；单核、双核都可以。在一块板子上用我们编译的 80 个模型（检测、分割、OCR、人脸、语音、深度、视觉 Transformer 等）检查过：每次运行的输出都相同，双核与单核逐位相同；其中 79 个模型的 23,535 个 NPU 算子还按浮点逐个重算，误差与 RK3588 相当。YOLOv8n 单核 10.9 ms、双核 7.1 ms（librknnrt 为 12.3、9.0 ms），ResNet-18 为 3.7、2.3 ms（3.4、2.6 ms），SigLIP 为 86、67 ms。RK3588 的结果逐位不变。见 `docs/OPEN_NPU.zh.md` 的 RK3576 一节。最初的实现来自 [#6](https://github.com/ruisv/rcdl/pull/6)（感谢 Smaug175）。
- **大语言模型支持 RK3576**。`rcdl.llm` 用同一份模型目录在 RK3576 上运行，双核或单核都可以：Qwen3.5-0.8B（含图像与投机解码）、Qwen3.5-2B、LFM3-1.7B、LFM3-VL-2B、d1-2B 和 PaddleOCR-VL-1.8。六个模型在 100 和 1500 个 token 的 prompt 之后，logits 都与 RK3588 逐位相同。0.8B 每秒生成 17.4 个 token（投机解码 26.0），2B 为 8.2；读 prompt 每秒约 210 和 160 个 token，受 CPU 限制（固定频率）。为此自研后端在 RK3576 上补了 int8 卷积的 float32 输出；视觉编码器默认用芯片的全部核，不再写死三个。工作缓冲区按缓存行对齐，两种芯片的结果逐位不变。 见 `docs/LLM.zh.md` 的「在 RK3576 上」。
- **`npuCoreCount()`（Python：`rcdl.npu_core_count()`）**。这块板的芯片有几个 NPU 核：RK3588 三个、RK3576 两个、RK356x 一个。

### 变更
- **`.rnpu`：CPU 上的步骤更省内存带宽，两种芯片都更快**。CPU 张量按缓存行对齐；NPU 与 CPU 之间的布局转换、转置和矩阵乘分小块进行；逐元素运算在输入不再使用时原地写；注意力的运行时权重直接从 NPU 张量读取，中间隔着转置或切片、或张量是 int8 时也可以；Softmax、Sigmoid、Exp 的 `exp` 一次算四个，对每一个浮点数都与 C 库结果相同。所有模型的结果逐位不变。RK3588 单核：SenseVoice 从 314 ms 降到 212 ms，Moonshine 编码器从 340 ms 降到 266 ms，D-FINE 从 76 ms 降到 68 ms，Depth-Anything V2 S（308）从 97 ms 降到 93 ms。
- **大模型加载快 5 到 9 倍**。权重打包改用 NEON 和多线程，直接从映射的文件读，不再先复制一份；能证明不会溢出的 int8 层也不再逐个扫描权重。文件已在内存缓存中时：RK3588S 上 Qwen3.5-0.8B 从 9 s 降到 1.0 s，d1-2B 从 18 s 降到 1.9 s；RK3576 上分别从 7.5 s 降到 1.5 s、从 15.5 s 降到 3.1 s。写进 NPU 的字节不变，结果逐位相同；`.rnpu` 模型的权重打包走同一条路径。新增 `load(..., load_head=False)`：不加载整个词表的输出层，省约 260 MB NPU 内存，给只做决策、不生成文本的程序（d1 的 `Decider`）用。来自 [#10](https://github.com/ruisv/rcdl/pull/10)，感谢 crouchggj。
- **在不支持的芯片上打开 `.rnpu` 模型会直接说明原因**。自研 NPU 栈支持 RK3588 / RK3588S 和 RK3576。以前在 RK356x 上会把 RK3588 的寄存器发给 NPU，约 2 秒后超时、NPU 被复位，报错看不出是芯片不对；现在立即报错，说明是哪种芯片，并提示改用为它编译的 `.rknn`。
- **大模型：prompt 与 d1 的决策更快，CPU 上的那部分换成了 NEON**。`w8` 模型每层的 Hadamard 旋转、LFM3 / d1 的三明治 norm、RMS 因子、RoPE（cos / sin 加载时算成表，只转有频率的那几对）都改用 NEON，注意力把各行的 q / k / v 写进缓存时分给多个线程。RK3588S 固定频率：d1 的 39 个文字请求从 25.5 s 降到 20.0 s；LFM3-1.7B 4,096 token 的 prompt 从 12.3 s 降到 9.9 s；Qwen3.5-2B / 0.8B 的 4,096 token prompt 从 11.8 / 8.5 s 降到 10.7 / 7.6 s；逐 token 生成不变或快 1–4%。新内核的每一次舍入都与原来的代码相同（编译器合成的乘加也写明了），所有模型的结果逐位不变。来自 [#8](https://github.com/ruisv/rcdl/pull/8)（感谢 crouchggj）。
- **`.rnpu`：CPU 上的步骤更少、更快**。加载时把导出器生成的 RMSNorm 算子串（`Pow`、`ReduceMean`、`Add`、`Sqrt`、`Div`，以及其后的乘因子、乘权重和给 NPU 的 fp16 转换）合成一步，把整张 fp16 转换与紧跟其后的加法或乘法合成一遍；CPU 上的加减乘除改用 NEON，fp16 的 rows 转换按 4 行一块写，转换前后只同步张量自己那段缓存。融合的内核按原来每一步的顺序做同样的运算，结果逐字节不变（我们编译的 72 个模型，4 个视觉编码器上的 100 张图）。RK3588S 固定频率：d1 与 LFM3-VL 的视觉编码器每张图从 447 / 381 ms 降到 414 / 350 ms。`RCDL_NPU_NO_FUSE=1` 关闭这两种融合。来自 [#9](https://github.com/ruisv/rcdl/pull/9)（感谢 crouchggj）。

### 修复
- **在解码出来的帧上画框，后面的画面会出现拖尾**。`VideoFrame.draw_rects` 直接写在解码器交出来的缓冲里，而 H.264、H.265、VP8、VP9 和 AV1 的解码器还要用这块缓冲预测后面的帧，框就随着运动被带进后续画面（README 的“带框视频出”示例就是这样）。它也影响后续帧的检测输入。现在第一次画之前，RGA 先把这一帧复制到它自己的 dma-buf，解码器的缓冲随即归还；代码不用改，`frame.fd` 会变。自己往帧的 fd 里写时，先调用新增的 `VideoFrame::makeWritable()`（Python：`frame.make_writable()`）；C++ 中直接对 `frame.view()` 调用 `rgaDrawRects` 的程序也要加这一句，`stream_detect` 与 `video_det_demo` 两个示例已改。JPEG 图片、ROS 的 overlay 和 FFmpeg 的 `drawbox_rcdl` 没有这个问题。
- **RK3576：异步检测流水线的默认设置不能用**。`EnginePool`、`AsyncDetectionPipeline` 与 `video_detector()` 默认三个上下文、每个绑一个 NPU 核，第三个绑到 RK3576 没有的核 2 上，加载时报 `RKNN_ERR_TARGET_PLATFORM_UNMATCH`。现在按芯片的核数轮流分配。ROS 的 `streams.launch.py` 与 `npu_core:=3`、`npu_bench` 的默认参数同样修正。直接选一个芯片没有的核时，报错会说明它有几个核。1080p H.264 → YOLOv8n，默认三个 worker 为 77.9 fps（两个 59.1 fps）。
- **RK3576：RGA 只用了两个核中的一个，还拒绝了硬件能做的操作**。RK3576 有两个 RGA2 核、没有 RGA3，且都带 IOMMU。以前任务全部绑在第一个核上；内存超过 4 GB 的板子上，普通缓冲区的硬件填色、GRAY8 与超过 8 倍的缩放按 RK3588 的限制被拒绝。现在两个核都用（输出逐字节相同），四个线程同时把 1080p NV12 缩到 640×360 从每秒约 600 次提高到约 1160 次，上述操作也走硬件。RK3588 不变。见 `docs/RGA.md` 第 3 节。
- **RGA：灰度图转 RGB 或 YUV 时颜色错误**。RGA2 把 GRAY8 源图的亮度同时当成色度用，灰度 64 会变成 RGB (0, 133, 0)，而接口返回成功。RK3588 上，源和目标都低于 4 GB 时会走到这条路径：用 `system-dma32` 分配的缓冲区，或内存不超过 4 GB 的板子上的任何缓冲区。现在这种转换由 CPU 完成；明确要求 `rga` 时会报错。GRAY8 到 GRAY8、RGB 或 NV12 到 GRAY8 不受影响。

## [0.11.0] - 2026-12-21

### 新增
- **文档识别：PaddleOCR-VL-1.8，视觉编码器与解码器都在 NPU 上**。PaddleOCR 文档解析里的 0.9B 识别模型：一次读页面上的一个元素（一段文字、一张表、一个公式、一张图表、一个印章），任务就是 prompt（`OCR:`、`Table Recognition:` 等，见 `rcdl.llm.ocr.PROMPTS`）。`rcdl.llm.convert` 认它的 checkpoint：ERNIE-4.5-0.3B 解码器走稠密模型的引擎，引擎新增三个开关（不与嵌入共用的词表头、没有 q/k norm 的注意力、连续分段的三维 RoPE），其它模型的结果与转换产物逐位不变。视觉编码器（SigLIP-400M 与投影）由 `python -m rcdl.llm.vision export-pocr`（只要 torch）→ NPU 编译器（fp16，`--ksplit-linear 2048`）→ `attach` 做成。图像按模型自己的处理器缩放（PaddleOCR 的 smart_resize 与 Pillow 的 bicubic；Pillow 版本相同时 pixel_values 与 HF 逐位相同），默认最多 200,704 像素。`rcdl.llm.ocr.otsl_to_html` 把表格的 OTSL 输出转成 HTML。在 OmniDocBench 页面切出的 145 个元素与另外 76 张表上（对 HF float32，同一像素上限）：`w8` 的文字 NED 0.0524（float32 0.0536）、公式 0.1758（0.1784）、表格 TEDS 0.9750（0.9769），回复与 float32 完全相同的有文字 96.3%、公式 95.0%、表格 86.1%。RK3588S 固定频率：视觉编码器每张图 2.0 s（同板 llama.cpp 用 CPU 要 23–44 s），回复的首 token 2.2–2.3 s，`w8` 每秒生成 49–54 个 token。转换好的 `w8` 模型（带 1,024 patch 一档的编码器）在 Hugging Face 的 `ruisv/rcdl-paddleocr-vl`（1.40 GB）。见 `docs/LLM.zh.md` 的“文档识别”。
- **文档识别：整页**。`rcdl.llm.ocr.DocParser(model, layout).parse(page)` 用 PP-DocLayout_plus-L（`ruisv/rcdl-pp-doc`）找出页面上的元素，按阅读顺序逐个用 PaddleOCR-VL 读，结果拼成 Markdown（标题、段落、`$$` 公式、HTML 表格），每个元素的类别、分数、框和文字也都返回。阅读顺序是递归的 XY cut：文字栏先于横带，空隙对齐的两栏仍按栏读，图片与说明的网格按行读，竖排的古籍从右往左、一页一页读；页眉、页脚、页码不进 Markdown，图表与印章默认不读（与 PaddleOCR-VL 自己的流水线一样）。都是纯函数（`filter_layout`、`xy_cut`、`reading_order`、`to_markdown`），有 numpy 之外不依赖任何东西的测试。在 OmniDocBench v1.6 十种来源各 5 页、共 50 页上，用它自己的端到端评测：文字编辑距离 0.071、公式 0.053、表格 TEDS 0.864、阅读顺序 0.191。RK3588S 上平均每页 16 个元素、60 s。见 `docs/LLM.zh.md` 的“整页”。
- **NPU 编译器：`--ksplit-linear K`**。fp16 里输入通道多于 K 的线性层拆成几段、每段 K / 2 个输入通道或更少，后一段在 EW 阶段加上前一段的结果。不拆时卷积缓冲每次只放得下一窄条 token，每一条都要把整层权重重读一遍：SigLIP 的 MLP（4,304 → 1,152）在 1,024 个 token 上从 51.5 ms 降到 7.6 ms，PaddleOCR-VL 的视觉编码器从 3.2 s 降到 2.0 s。部分和在段与段之间舍入到 fp16，所以结果会有很小的变化（这一层的相对误差 2.1e-4 → 3.6e-4）；不加这个选项时编译结果逐字节不变。后面跟激活函数的层，激活单独做成一个逐通道卷积。
- **大模型服务：服务端的默认采样参数**。`rcdl.llm.serve` 新增 `--temperature`、`--top-p`、`--top-k`、`--min-p`、`--presence-penalty`、`--frequency-penalty` 与 `--repetition-penalty`：请求没给这些字段时用它们，请求自己给的优先；都不设时与以前一样，greedy、不惩罚。适合传不了采样参数的客户端（有些 agent 框架做不到）：greedy 的长回复可能复读，Qwen 建议的参数都带 `presence_penalty`；不过它会让工具调用变差（2B 在 BFCL v3 上 75.0% → 71.8%，见 `docs/LLM.zh.md`）。按 [#5](https://github.com/ruisv/rcdl/issues/5) 的建议加入。
- **大模型：认 OpenAI 的 `developer` 角色**。为 OpenAI 新模型写的客户端用它代替 `system`。以前服务返回 400（`each message needs a role of system, user, assistant or tool`），现在当作 system 消息处理，Python 的 `chat` 等也一样；和 system 消息一样，Qwen3.5 要求它排在最前面。来自 [#5](https://github.com/ruisv/rcdl/issues/5) 的反馈。

### 变更
- **`.rnpu` 模型加载后少占内存，加载时的峰值也低了**。以前加载器把整个文件读进内存、解析成树，整棵树（含所有权重）一直留着；格式 4 的文件解析时还把每个大块再复制一份；NPU 上直接读运行时权重的索引按每个权重 8 字节存着。现在文件映射进来，权重从映射里直接写进 NPU 缓冲，CPU 上的常量拷一份自己的，解析树加载完就扔掉，空出来的内存还给系统；运行时权重的索引改成按段记录。所有 `.rnpu` 模型都受益，省下的约等于文件大小。PaddleOCR-VL 的视觉编码器（0.92 GB）：加载并读过一张图后，进程占用从 2.94 GB 降到 1.44 GB，加载快约 1 s。结果逐位不变。
- **大模型：Qwen3.5-2B、LFM3 与 d1 的 prompt 快 1.5–2 倍**。这几个模型的 `mlp.down` 输入通道多（2B 6144，LFM3 / d1 7680），NPU 的卷积缓冲在一组权重之外只剩一个 bank 给输入，64 个 token 的块被切成十几个列带（2B 13 个，LFM3 / d1 16 个），每一带都把这一层的权重重读一遍。现在 `w8` 模型的这一层沿输入通道切成每段不超过 2048 的几段，每段一个列带，各段的 float32 累加和在 CPU 上相加，结果逐位不变。RK3588S 固定频率：2B 的 4,096 / 16,384 token prompt 从 19.2 / 83.7 s 降到 11.7 / 54.0 s；LFM3-1.7B 的 512 / 8,192 token 从 2.7 / 50.3 s 降到 1.4 / 26.7 s；d1 的决策快一倍；0.8B 的 prompt 快 1–3%。逐 token 生成慢约 1%（每层多几个 NPU 任务）。`fp16` 层不切：它的部分和只能以 fp16 写出，结果会变。来自 [#7](https://github.com/ruisv/rcdl/pull/7)（感谢 crouchggj）。

### 修复
- **大模型服务：对话请求缺少 `messages`，或者它不是消息对象组成的数组时，连接直接断开**。现在返回 400。

## [0.10.1] - 2026-12-18

### 新增
- **Qwen3.5-2B 下载即用（文字）**。`ruisv/rcdl-qwen3.5` 新增 `qwen3.5-2b-w8/`（W8，带 MTP 投机解码与草稿词表，1.96 GB），`scripts/fetch_models.sh qwen3.5-2b-w8` 下载并核对；0.10.0 就能加载。它比 0.8B 更会调用工具，懂得也更多：BFCL v3 的 1240 题 75.0%（0.8B 63.8%）；100 道题共用一份 14,858 个 token 的工具表（agent 的用法）时调对 71 次（0.8B 63 次）；MMLU / C-Eval 57.6% / 61.0%（0.8B 43.2% / 51.4%）。W8 的困惑度比 float32 高 0.31%。RK3588S 固定频率：投机解码 20.4 token/s，512 个 token 的 prompt 233 token/s。上下文和 0.8B 一样便宜（每个 token 的键值缓存 14 KiB）：一次喂入 32,768 个 token 约 3.6 分钟，之后同样的系统提示与工具只喂新增的部分。它的视觉编码器（24 层）以 float16 编译后与 float32 的余弦只有 0.994–0.9995，这次不提供，看图用 0.8B。见 `docs/LLM.zh.md` 的“选哪个模型”。

### 修复
- **大模型：没有投机解码时，某些长度的 prompt 算错**。两块交错喂入时（默认），奇数号块在第二条线程上算。最后一块只有 2 行、而模型没有两行的 pass（没开投机解码，或模型没有 MTP 层：LFM3、d1）时，这一块用了第一条线程还在 NPU 上用着的缓冲区，长度为 66、194、322……（64 的奇数倍加 2）的 prompt 算出的 logits 差到 20 以上。0.4.1 起就有。Qwen3.5 默认开投机解码，不受影响；受影响的是 LFM3-1.7B、LFM3-VL-2B 与 d1-2B 的这些长度，以及 `llm_run` 不加 `--spec` 的命令。修复后 LFM3-1.7B `w8` 的 MMLU / C-Eval 是 52.4% / 44.0%（0.10.0 写的是 52.2% / 43.6%）；文档里 Qwen3.5-0.8B 的 MMLU / C-Eval 也是用 `llm_run` 测的：`w8` 应为 43.2% / 51.4%（原写 C-Eval 50.6%），`fp16` 应为 43.2% / 51.8%（原写 43.8% / 51.6%）。现在这样的块用第二条线程自己的缓冲区；新的板上测试覆盖这些长度。
- **大模型：长上下文之后的生成比 0.10.0 之前慢**。注意力里给一组 16 个 key 打分的内层函数，在 0.10.0 里被三条注意力路径调用（全局、滑窗、d1 的掩码注意力），编译器就不再把它内联：16K 个位置时，每生成一个 token，注意力多花约 8%（固定频率下约 15.3 → 16.6 ms），16K–32K 的上下文整体慢约 2–4%；短上下文不受影响。现在强制内联，速度回到之前的水平，结果逐位不变。

## [0.10.0] - 2026-12-17

### 新增
- **LiquidAI 的 LFM3 模型（可选，LFM Open License v1.0）**。`rcdl.llm.convert` 认 LFM3-1.7B 与 LFM3-VL-2B 的 checkpoint，转成 `fp16` 或 `w8`（int8，带 Hadamard 旋转）。引擎加了短卷积层、滑窗注意力（环形缓冲，与全长缓存逐位相同）、每头的输出门、三明治 norm 和按层的 RoPE；对话格式 `lfm3`（思考默认关，工具调用用 XML）。RK3588S 固定频率、W8：生成 15.3 token/s，512 token 的 prompt 187 token/s（同板 llama.cpp Q8_0 是 13.2 / 85）；连续生成 10 分钟速度不降，llama.cpp 过热降频到 9.5。W8 的困惑度比 float32 低 0.02%，MMLU / C-Eval 52.2% / 43.6%（float32 52.6% / 44.6%）。**许可证不是 Apache-2.0**：年收入超过 1000 万美元的公司商用要向 Liquid AI 另取许可；转换器把 `LICENSE` 一起拷进模型目录，并写一份 `NOTICE.md` 说明改动了什么（`--source` 写明 checkpoint 的来源）。现成的 `w8` 模型在 Hugging Face：`ruisv/rcdl-lfm3`（LFM3-1.7B、LFM3-VL-2B）与 `ruisv/rcdl-d1`，`scripts/fetch_models.sh lfm3-1.7b-w8` 下载并核对。见 `docs/LLM.zh.md`。
- **LFM3-VL 的视觉编码器在 NPU 上**。`python -m rcdl.llm.vision export-lfm3`（只要 torch）→ NPU 编译器 → `attach`。编码器里的 3 × 3 卷积要看图像的 patch 网格，所以分成九段在 NPU 上以 float16 运行，段间的卷积在 CPU 上按网格现算（C++，`rcdl_py.llm_vision_conv`），一份编译件处理任何宽高比。147,456 像素一张图 0.38 s（llama.cpp 用 CPU 约 2.3 s），输出与 float32 的余弦 0.9996–0.9998，`fp16` 看图写出的 64 个 token 与 float32 相同。
- **d1：一次前向做决策**。`rcdl.llm.d1.Decider(model).decide(state, questions, media)`：对一个状态（文本、JSON 或图片）问若干具名问题——是否、单选 / 多选、等级、从状态里读文本 / 数字 / 日期、估计值、框——不生成文字，直接得到经校准的概率与值，形式与 LiquidAI 的 `system_one` 相同。提示与 d1 自己的 runner 逐 token 相同；在我们 177 个问题的请求集上 `fp16` 的答案全部同于 float32。RK3588S 固定频率、W8：180 个 token 的状态加 1 个问题一次决策 1.3 s。引擎新接口 `Model::encode`（整条序列逐层走完，全局注意力层用 d1 的 set 掩码；与 prompt 一样两块交错，CPU 与 NPU 同时干活，结果逐位不变）与 `Model::tokenLogits`；`rcdl.llm.convert` 认 d1-2B。

### 变更
- **带图对话的首 token 更快**。文字与图像的行一次喂入同一组块（`Model::feedMixed`，Python 的 `LlmModel.feed_mixed`），不再按段分开、每段至少占一整块；每一行的数值与分开喂入时逐位相同。

### 修复
- **大模型：装上 tokenizers 1.0 之后文字处理报错**。tokenizers 包的 1.0 把 `encode`、`decode` 与词表移到了编译后的 tokenizer 上，`rcdl.llm` 报 `'tokenizers.Tokenizer' object has no attribute 'encode'`（新建的环境会装到 1.0，0.9.0 也一样）。现在有编译版就用编译版，0.x 与 1.x 都能用。1.0 的编码结果不带字符偏移，而 d1 从状态里读值要用它：改为由 token 的字节算出，在我们请求集的全部提示与 2000 段混合文字的每个 token 上都与 0.x 给的相同。
- **视觉大模型：长宽比超过约 144:1 的图像报错**。`smart_resize`（Hugging Face 的算法）把短边钳位到 32 之后，面积可能超过 `max_pixels`：50×9000 得到 32×5120，即 640 个 patch，超过编码器的 576 个，请求报 `past the encoder's 576 patches`。现在超出时回缩长边（`max_pixels` 小于 2048 时短边也回缩），50×9000 得到 32×4608，即 144 个 token；放得下的尺寸与 Hugging Face 的结果完全相同（核对了约 413 万种尺寸）。编码器小于 256 个 patch 时，`vision.attach` 也不再写出大于 `max_pixels` 的 `min_pixels`。修复来自 [#4](https://github.com/ruisv/rcdl/pull/4)（感谢 crouchggj）。
- **视觉大模型：一个请求超过 16 张图，或 `--sequences` 下几个带图的请求同时排队时，图像在送进模型之前就丢了**，请求报 `negative ids stand for images given in chat messages`。模型只缓存最近 16 张图，而 prompt 里的图要到 prefill 时才从缓存里取。现在 `chat_ids` 返回的 id 自带图像（`images`），生成时从这里取，在 `Batcher` 里排队等待时也一样，不再依赖缓存；缓存仍是 16 张，只给以普通列表传入的 id 兜底（在 `submit` 时取出）。RK3588S、0.8B W8：一个请求 20 张图，以及 4 个各带 6 张图的请求同时发出（`--sequences 2`），以前报错，现在都正常，同时发出的回复与逐个发送时逐字相同。服务端多线程下，`Model` 延迟创建的成员（分词器、语法用的 token 表、视觉编码器）只创建一次。来自 [#4](https://github.com/ruisv/rcdl/pull/4)。
- **大模型服务：流式回复开始之后出现的请求错误**（例如上一条），以前会在已经开始的事件流里再写一个 HTTP 400 响应，客户端收不到 `[DONE]`；现在和引擎的错误一样，作为流里的一个 `error` 事件发出，随后是 `[DONE]`。
- **大模型服务：图像只接受 data: URL**。`image` 部件，或 `image_url` 里的路径，以前会被服务端当作它所在机器上的文件打开，现在返回 400。data: URL 里没有可读的图像时也返回 400（以前直接断开连接）。

## [0.9.0] - 2026-12-14

### 新增
- **大模型服务：结构化输出与对数概率**。`response_format` 支持 `json_object` 和 `json_schema`，另有 llama.cpp 的 `grammar` 字段（GBNF）：回复逐个 token 受语法约束，只从能保持匹配的 token 里采样，所以一定能解析；开启思考时，约束从思考结束后开始。JSON Schema 支持 `type`、`enum`、`const`、`properties` 与 `required`、`items`、`anyOf` / `oneOf`、`$ref`，属性按 schema 的顺序出现。约束让生成慢 10–15%。`logprobs` / `top_logprobs`（`/v1/completions` 上是 `logprobs` 0–5）按 OpenAI 的格式返回每个 token 的对数概率、字节和最可能的候选，是模型自己的分布（温度、惩罚、偏置和语法之前）。要对数概率的请求逐个 token 解码，不走投机解码（26 对 43 token/s）。Python：`generate_ids` / `chat` 的 `grammar=`、`logprobs=`（结果在 `last_logprobs`），`rcdl.llm.json_grammar(schema)`、`json_object_grammar()`。语法引擎移植自 bllm（GBNF，与 llama.cpp 一致，能处理只含半个 UTF-8 字符的 token）。
- **ffmpeg-rcdl：`dnn_classify` 的 `rcdl` 后端**。接在 `dnn_detect` 后面，对检测到的框（`target=person` 时只对这一类）逐个分类：RGA 把框直接从解码帧裁进分类模型的输入、拉伸到它的尺寸，NPU 推理，最好的类别加到框上（`labels=`、`confidence=`）。模型是一个图像输入、一个分数向量输出（logits 或概率都行，按第一个框判断）。RGA 收不下的框（比如比它的最小尺寸还小）由 CPU 裁剪缩放。碰到画面边缘的框裁到画面内，而不是像 FFmpeg 的 OpenVINO 后端那样整帧跳过。板上测试：公交车与行人的框都分到了类别，非目标框不分类；只要类别不随缩放方式改变，就与同一模型在 RCDL 这边对同样像素给出的类别相同。

- **语音识别：短语音用 6 s 窗口**。Paraformer 固定按 24 s 窗口算，1 秒的指令也付 24 s 的代价。`paraformer_*_t100_fp16_rk3588`（`.rknn` 与 `.rnpu`）是同一个模型按 6 s 窗口（100 帧、40 个 token）的构建；`ParaformerAsr.from_files` 发现它们在 24 s 三段旁边时自动加上（`windows=False` 不加），每句话用能装下它的最小窗口，用满短窗口全部 token 的句子再用长窗口跑一遍。C++：`ParaformerAsr::addWindow`、`windows()`、`lastWindow()`。RK3588S 上一句 3 s 左右的语音：librknnrt 605–656 → 153–178 ms，开放运行时 401–436 → 109–136 ms；参考音频的转写不变（都与 FunASR 一致）。语音助手（带大模型）从说完到回复的第一段音频：1.84 → 1.23 s（librknnrt）、1.02 s（开放运行时），默认调频。新模型文件随 `scripts/fetch_models.sh` 从 Hugging Face 下载；导出与转换见 `model_zoo/speech/`（`export_paraformer.py` / `check_paraformer.py` 新增 `--frames`、`--tokens`）。
- **ROS 2：检测节点可以同时处理多帧（`contexts`）**。`detector` 新参数 `contexts`（默认 1，`decoder:=yolo`）：节点内部用库的 `AsyncDetectionPipeline`，回调只把帧 letterbox 进一个空闲的 NPU 上下文、随即放手，推理和解码在几个上下文上重叠，结果仍按帧的顺序发出。实测：单路 1080p 峰值 52.5 → 151.2 帧/秒（RK3588S，`contexts:=3`）；四路（RK3588，`contexts:=2`）152.8 → 176.8 帧/秒，比库自己的异步流水线（170.3）还多。`benchmark.py` 新增 `--contexts`。

- **大模型服务：几个请求一起生成**。`rcdl.llm.serve --sequences N`（2–4）：新请求的 prompt 单独读入，之后每一步把各请求的一个 token 一起送进模型（新的 `decode_batch`，权重读一遍），只剩一个请求时仍走投机解码。RK3588S 默认调频、0.8B W8：4 个一起合计 76 token/s，单个不投机 28、投机 36；同时发出的 4 个对话请求合计 57 token/s，逐个请求是 24。每个请求的回复与单独请求时相同（greedy 时逐 token 相同，批量解码的 logits 与逐个解码逐位相同）；单请求速度不变。C++：`LoadOptions::sequences`、`Model::use`、`decodeBatch`、`llm::logprobs`；Python：`load(sequences=)`、`Model.use`、`rcdl.llm.batch.Batcher`、`LlmModel.decode_batch`、`LlmSampler.pick(logits)`。每多一个序列多占一份上下文内存（8192 时约 180 MB）。

### 变更
- `EnginePool`（以及用它的 `AsyncDetectionPipeline`）不固定核时，从现有 Engine 复制出的上下文沿用那个 Engine 的核（以前一律是 `NpuCore::Auto`），与按路径构造时沿用 `base.core` 一致。

### 修复
- **RGA 写进主机内存时，图像首尾偶尔有几十个字节是旧的**。目标是普通内存（numpy 数组、`new` / `malloc` 出来的缓冲、`cv::Mat`，即没有 dma-buf fd 的 `ImageView`）时，RGA 以前按虚拟地址直接写。这样的缓冲首尾所在的 cache 行和别的数据共用（malloc 按 16 字节对齐，cache 行是 64 字节），RGA 工作期间若有别的线程写了这些数据，驱动在任务结束后的 cache 维护会把 CPU 手里的旧行写回去，盖掉 RGA 的结果。不报任何错，只是偶尔在图像开头或结尾出现一小块旧像素。在旁边另开一个线程不停写邻居字节，letterbox、resize、cvtColor、cropResize、copy 每次都出错（两块板都是）。现在 RGA 只写 dma-buf，再由 CPU 拷进主机缓冲，行尾的填充字节保持不动；修复后每次都与写进 dma-buf 的结果逐字节相同。而且更快，因为省掉了驱动每次导入用户页的开销：从 1280×720 NV12 letterbox 到 640×640 NV12，2.26 → 1.73 ms（RK3588S）、1.91 → 1.44 ms（RK3588）。新增检查程序 `rga_host_dst`。
- **旧版 RGA 内核驱动上，任务失败或超时可能让内核告警（`__mmdrop`）甚至死机**。任务里带有主机内存的虚拟地址时，驱动会持有进程 `mm_struct` 的一份引用；1.3.7 之前的驱动在同步任务失败或超时后把它释放两次，可能把还在运行的进程的页表释放掉。上面一条让目标图不再走虚拟地址，现在源图也不走了：主机内存里的源图先拷进 dma-buf（`cropResize` 只拷要读的矩形），任何 RGA 任务都不再带用户地址，所以在哪个驱动版本上都不会触发。问题由 [#3](https://github.com/ruisv/rcdl/pull/3) 报告（感谢 mrtian2016）。驱动本身仍建议升级到 1.3.7 以上（`sudo cat /sys/kernel/debug/rkrga/driver_version` 查看），它影响板上所有用 RGA 的程序。主机内存的源图也因此更快：1080p NV12 letterbox 到 640×640 RGB，3.10 → 2.56 ms（RK3588S）、3.10 → 2.55 ms（RK3588）；从 1080p 裁一块到 224×224，1.25 → 0.55 ms、1.20 → 0.49 ms；7 个线程同时处理 1080p 主机帧时，吞吐是原来的 2.4 倍和 2.9 倍。像素结果不变。每个线程为源图多保留一块中转缓冲（最多 16 MB）。新增检查程序 `rga_host_src`。
- **每次任务都新分配 dma-buf 时，偶尔有几个 64 KB 的块没写到或读错，RGA 的结果写进了已经释放的内存**。原因在 Rockchip 的 IOMMU 内核驱动：释放缓冲时，只有 IOMMU 的使用计数大于零，驱动才清掉它缓存的地址翻译；而 RGA 任务一结束计数就归零，断电（断电才会清空缓存）却由内核线程稍后完成，通常 20 µs 内，CPU 忙于磁盘中断时会拖到几毫秒。在这之间释放的缓冲会留下旧翻译，下一个任务如果赶在断电之前开始，就会按旧翻译访问已经还给内核的物理页。不报任何错。每次任务新分配目标缓冲时，一万次里出现 1 到 10 次（两块板都是）；一直复用缓冲则不会出现。现在库只在本进程没有 RGA 任务在跑、且 IOMMU 已断电时才释放 dma-buf（`DmaBuf`、`Image`、`Engine` 的输入缓冲、解码器的画面缓冲），修复后两块板共 88 万次没有出错，包括多线程、双进程和磁盘繁忙的情况。每次任务都新分配缓冲的程序，单线程吞吐最多降低约 5%，4 线程约 12%；复用缓冲的程序没有开销。同一块板上其他使用 RGA 的程序不受这个修复保护，处理办法见 `docs/RGA.md` §7.2。新增检查程序 `rga_fresh_dst`。
- **`VideoEncoder` 偶尔把输入队列满报成错误**（`encode_put_frame failed: MPP_NOK (-1)`）。MPP 的编码器在输入超时用完还没有空位、或非阻塞时两帧的输入队列在 10 ms 内腾不出来时，返回的是 `MPP_NOK`，不是解码器用的 `BUFFER_FULL`。现在它和 `BUFFER_FULL` 一样当作背压：`feed()` 返回 false，调用方取走包再送。

### 文档
- **唤醒词编码器在 librknnrt 上的输出随内存负载变化**，写进 `docs/API.md` 的唤醒词一节：输入固定，另一个进程在读写内存时，20 次里 18 次与第一次不同，测试片段上逐帧余弦最低从 0.997 降到 0.960（RK3588、librknnrt 2.3.2）。同样条件下，开放运行时（`.rnpu`）每次都一样；注册表里其余 46 个 `.rknn` 在 librknnrt 上也每次都一样。和大模型同板跑语音时，建议唤醒词用开放运行时。对应的板上测试在 librknnrt 上用宽一些的门槛。

## [0.8.0] - 2026-12-11

### 新增
- **容器文件与网络流：`MediaReader` / `MediaWriter`**。由 FFmpeg 的 libavformat 解封装、走网络协议（MP4、MKV、MPEG-TS、MOV、FLV、WebM；RTSP、RTMP、HLS、SRT、HTTP、UDP、TCP），视频交给板上的 VPU 解码，帧仍是 dma-buf 里的 `VideoFrame`，经 RGA 直接进 NPU；像素不经过 FFmpeg。直播源低延迟读取（RTSP 走 TCP，探测时读到的第一个关键帧不丢，打开后约 20 ms 出第一帧），断开后自动重连（`reconnect`、`reconnects`、`last_error`），另一线程可用 `stop()` 结束等待，C++ 的 `MediaReaderConfig::interrupt` 还能打断进行中的打开。`read_packet()` 取压缩包（Annex-B，关键帧前带参数集）用于转封装或转发；`MediaWriter` 把 `VideoEncoder` 的包或读到的包写进任意容器或推到网络上；源的时间倒回时（文件循环、直播重连后从零开始）接着上一帧往后写，录下的时间轴不会塌在一起。Python 的 `decode_video` 也接受容器文件和网络地址。URL 里的用户名和密码、查询参数的值（SRT 的 passphrase、token）和 RTMP 的推流码不出现在 `info` 和错误信息里。FFmpeg 私有链接，RCDL 的头文件不含它的类型；没有 libavformat 时类照样存在，构造时报错（`media_io_available()`）。板上测试：MP4、MKV、MPEG-TS 解出的每一帧与原始码流逐字节相同；断流重连；编码写进三种容器再读回；不解码转封装；真实 RTSP 相机（2560×1440 H.264 与 640×360 H.265）。
- **帧带上码流标明的颜色信息**。`ImageView` 新增 `yuv_range`、`yuv_matrix`：解码帧取自 H.264 / H.265 的 VUI，码流没说时取容器的（`VideoFrame.yuv_range`、`.yuv_matrix`；`VideoDecConfig::yuv` 可另给），JPEG 与 MJPEG 为全范围 BT.601，V4L2 相机取自驱动给出的 quantization 与 Y'CbCr 编码。预处理默认按帧自己的信息转换（`YuvRange::kAuto`、`YuvMatrix::kAuto`；Python 为 `studio_range=None`、`matrix="auto"`），不带信息的图像仍按 studio swing、BT.601。Python 里各任务吃 numpy 图像的入口（`process`、`classify`、`embed` 等）也接受 `studio_range=`、`matrix=`，说明一份主机内存里的拷贝是什么颜色；`process_frame` 直接用帧自己的。`VideoEncoder` 把输入的范围与矩阵写进码流的 VUI（`VideoEncConfig::yuv`，Python 的 `studio_range=`、`matrix=`），重新编码的全范围相机画面读回来仍是全范围；`stream_detect` 示例和 ROS 的 `video_encoder` 节点按帧自己的写。
- **ffmpeg-rcdl：FFmpeg 里用上板子的硬件**。`ffmpeg/`：FFmpeg 9.1 的补丁与源码，conda 包 `ffmpeg-rcdl`（`ffmpeg-rcdl`、`ffprobe-rcdl` 两个程序，FFmpeg 的库静态链接，不与环境里别的 FFmpeg 冲突），也可用 `ffmpeg/build.sh` 在板上自己编。开了 FFmpeg 自带的 rkmpp 解码 / 编码（DRM_PRIME 帧，即 dma-buf），并新增三样：`dnn_detect` 的 `rcdl` 后端（检测模型在 NPU 上，帧经 RGA 直接进模型输入，结果是帧的检测 side data）、`drawbox_rcdl`（在 DRM_PRIME 帧上画框）、`scale_rcdl`（RGA 缩放与颜色转换）。一条命令：相机 RTSP 进 → 硬解 → NPU 检测 → 画框 → 硬编 → MP4，帧不离开硬件的缓冲。板上测试：检测结果与 RCDL 的 `DetectionPipeline` 逐帧相同（硬解的 DRM_PRIME 帧与软解的帧都是）；整链 30 帧每帧都有框；`scale_rcdl` 的输出与 RCDL 的 RGA 转换逐位相同；相机主码流（2560×1440）整链实时。程序是 LGPL v3（FFmpeg 的 rkmpp 需要 version3）。
- **ROS 2：`video_source` 接受容器文件和网络流**（`path:=rtsp://...`、`.mp4` 等）：直播流到一帧发一帧，断开后重连，相机没响应时一直重试，停用（deactivate）时不等正在进行的打开超时；`fps` 默认 -1，按文件自身的帧率。帧的颜色信息随 `rcdl_msgs/FrameRef` 跨进程传递（新字段 `yuv_range`、`yuv_matrix`），`camera` 节点给出驱动标明的范围与矩阵。

### 变更
- **预处理的 YUV 默认值改为“按图像自己的信息”**（以前固定为 studio swing、BT.601）。很多相机和 Rockchip 自带的样例码流是全范围的，以前会再扩展一次，暗部和亮部被截断；现在按码流标明的转换。明确传入 `YuvRange` / `studio_range` 的调用不受影响。
- **CPU 上的预处理快了，结果逐位相同**。YUV → RGB 缩小时只转换输出要混合的源像素，不再先把整帧转成 RGB；取整改用一条 FCVTAS 指令（以前是 libm 的 `lround` 调用，每个像素三次）；行按小块分给空闲的核（RK3588 的小核约是大核一半的速度，平均分配会让大核等小核）。2560×1440 帧 letterbox 到 640×640 从 24–36 ms 降到 4–6 ms（RK3588S，schedutil）。全范围 BT.709（IP 相机常见）RGA 没有对应模式，走的就是这条路：相机主码流上 YOLO11n 的整帧从 57 ms 降到 36 ms。
- ROS 2：`rcdl_msgs/FrameRef` 新增两个字段，消息的类型哈希随之改变，新旧版本的节点之间不能互通帧。
- `rcdl/media/video_codec.h` 在没有 RCDL 编译定义的程序里编译时不再触发 `-Wundef` 警告。

### 修复
- **检测：阈值以上的框会随阈值变**。量化模型里相邻锚点的分数常常完全相等，NMS 遇到平局时谁胜出取决于排序，而排序又受“还有哪些候选过了阈值”影响：同一帧用 0.1 和 0.25 的阈值，0.25 以上的框在约一成的帧里不同（people 样例 150 帧里 16 帧）。现在平局按模型的锚点顺序打破，阈值以上的结果与阈值无关（检测与旋转框）。

## [0.7.0] - 2026-12-10

### 新增
- **ROS 2：所有节点都是受管（生命周期）节点**。C++ 与 Python 节点都实现 configure / activate / deactivate / cleanup / shutdown：configure 读参数、加载模型（或打开相机、文件），activate 开始收帧，deactivate 停止，cleanup 释放模型与设备。默认 `autostart:=true`，启动时自己转到 active，与以前的用法相同；`autostart:=false` 时等生命周期管理器或 `ros2 lifecycle set`。`vision.launch.py` 也有 `autostart` 参数。
- **ROS 2：更多任务节点**。`semantic_segmenter`（逐像素类别，mono8）、`obb_detector`（旋转框，角度在 `bbox.center.theta`）、`face_detector`（RetinaFace 的框与五点；给身份模型和一个放照片的图库目录时认出人名）、`text_reader`（PP-OCR：检测 → 按四边形裁剪摆正 → 可选方向分类 → 识别，新消息 `rcdl_msgs/TextLineArray`）、`stereo_matcher`（双目视差，给焦距和基线时出深度）；`detector` / `segmenter` 新增 `decoder:=detr`（RF-DETR、RF-DETR-Seg）。板上测试逐帧对比库的结果，全部相同。
- **ROS 2：JPEG 传输**。`video_encoder codec:=jpeg` 在标准的 `image/compressed` 话题上发 JPEG（rviz、rqt_image_view、Foxglove 能直接看），`video_decoder` 也收这个话题，解出来仍是 dma-buf 帧。
- **ROS 2：多路流**。`streams.launch.py`：N 路视频各自解码、检测（每路一个进程，检测分散到 NPU 的三个核上）；`benchmark.py --streams N` 测它。RK3588 板上四路 1080p、YOLO11n 合计 155.8 帧/秒，与不经 ROS 的同类流水线（每路一个解码器 + `DetectionPipeline`，159.3）相当；库的异步流水线 `AsyncVideoDetectionPipeline` 是 169.3。
- **ROS 2：基准测试更新**（`docs/ROS2.zh.md`）：新的几条链路（语义分割、旋转框、人脸、RF-DETR）、多路流、拆成多个进程（与一个进程相同：54.5 对 54.7 帧/秒）；峰值搜索越界后再折半两次。另做了 30 分钟的压力测试：旁边反复启动并杀掉拿着帧不还、或中途崩溃的订阅者，发布端一直每秒 30 帧，内存与描述符数不变。
- **ROS 2：双目的 `stereo.launch.py`；所有模型节点的 `npu_core` 参数。**
- **ROS 2 Lyrical**。三个包在 RoboStack 的 ROS 2 Lyrical 上编译、测试通过，conda 包 `ros-lyrical-rcdl-*` 与 Jazzy 的同时发布。
- **用 apt 装的 ROS 2**。说明里新增从源码编译 RCDL 与这三个包的做法（Ubuntu 24.04 + packages.ros.org 的 Jazzy，全部用系统的编译器与库），板上测试在这样的环境里通过。

### 修复
- **视频解码器：MJPEG 一帧也解不出来**。`VideoDecoder` 的 MJPEG 模式把字节流交给 MPP 的码流解析器，而 MPP 只在“一个包一张完整图、输出缓冲事先给定”的任务方式下解 JPEG，所以从来没有输出（`video_source` 播放 `.mjpeg` 文件、`decode_video` 都受影响，文档却写着支持）。现在 MJPEG 的字节流先按 JPEG 的段结构切成整张图（EXIF 里缩略图的标记不会误切），每张交给 `JpegDecoder`；帧的 pts 是这张图第一个字节送进来时给的 pts。`JpegDecoder::decode` 新增带 pts 的重载。Python 的 `decode_video` 也认 `.mjpeg` / `.mjpg` 扩展名了。
- **ROS 2：节点被重映射到另一个节点的普通图像话题时收不到图**。`transport:=auto` 时，节点按未重映射的话题名去查有没有普通图像的发布者，重映射后（例如 `-r image:=/cam/image_raw`）查不到，就一直不订阅。现在按重映射后的名字查。
- **ROS 2：组件容器在帧已经流动时可能装不上后面的组件**。`component_container_mt` 里一个模型节点满负荷时，它的帧订阅一直就绪却取不走，多线程执行器空转，容器的加载服务得不到处理（实测：4 路流的第二路一直装不上）。launch 文件现在用隔离式容器（见“变更”），并把帧的来源放在最后装；`streams.launch.py` 每路一个容器。

### 变更
- **ROS 2：launch 文件改用隔离式容器**（每个节点自己的执行器和线程；Jazzy 的 `component_container_isolated`，Lyrical 的 `component_container --isolated`）。多线程容器里，帧已就绪而模型节点还在忙时执行器空转，实测检测链路每秒 39 帧，隔离式容器里 54 帧（RK3588S 板）。`RCDL_ROS_CONTAINER=single|multi` 可换用别的容器。
- ROS 2：节点在 ROS 关闭时（Ctrl-C）把生命周期走到 `finalized`，Lyrical 不再在每个节点退出时警告 “LifecycleNode is not shut down”。
- ROS 2：`rcdl_transport` 的 `FramePublisher` / `FrameSubscriber` 接受任意节点（`rclcpp::node_interfaces::NodeInterfaces`：普通节点、生命周期节点都行）；原来接受 `rclcpp::Node*` 的构造函数保留。
- ROS 2：三个包的 CMake 改用目标链接（`rclcpp::rclcpp`、`${msgs_TARGETS}`），不再用 Lyrical 已去掉的 `ament_target_dependencies`。
- ROS 2：`audio_capture.py` 新增 `wait_for`：播放录音前等这些节点进入 active（`voice.launch.py` 用它等 chat 节点加载完模型，否则录音里的第一个请求可能落空）。
- ROS 2：`benchmark.py` 新增语义分割、旋转框、人脸、RF-DETR 几张图。
- ROS 2：`vision.launch.py` 的 `task` 新增 `semantic`、`obb`、`face`、`text`；`overlay` 把旋转框画成包住它的正框。
- `rcdl/rcdl.h` 现在包含全部任务的头文件（新加 DETR、双目、RTMO、框 + 分数检测、Kokoro、音频标签、说话人、视频跟踪）。

## [0.6.0] - 2026-12-10

### 新增
- **ROS 2：分割、姿态、深度、跟踪、分类节点**。`segmenter`、`pose_estimator`、`depth_estimator`、`tracker`、`classifier`（C++ 组件）。帧从 dma-buf 经 RGA 直接进 NPU 的输入；结果用标准消息（`vision_msgs` 的检测与分类，`sensor_msgs/Image` 的掩码与深度），姿态用新消息 `rcdl_msgs/PoseDetectionArray`。板上测试逐帧对比库的 Python 接口：框、关节点、轨迹、类别、掩码像素都相同，深度图逐位相同。分割节点只在有人订阅掩码时才组装掩码，否则只出框。
- **ROS 2：V4L2 相机节点 `camera`**。相机的采集缓冲经 `VIDIOC_EXPBUF` 导出为 dma-buf，直接作为帧发出：NV12、NV21、BGR、RGB、灰度不拷贝；MJPEG 由硬件 JPEG 解码器解进 dma-buf；YUYV 由 CPU 转成 NV12。帧的时间戳是驱动记录的采集时刻。用内核的虚拟测试相机（vivid）测过 MJPEG 以外的各格式，各格式取出的画面一致。
- **ROS 2：语音与语言模型节点**（Python）：`audio_capture.py`（麦克风或录音）、`audio_player.py`（扬声器或 `.wav`）、`wake_word.py`、`speech_recognizer.py`、`speech_synthesizer.py`、`chat.py`（话题按句流式输出，另有可取消的 action `chat`）；新消息 `rcdl_msgs/Audio` 与 action `rcdl_msgs/action/Chat`。`voice.launch.py` 是一个完整的语音助手：唤醒词 → 识别 → 语言模型 → 按句合成 → 播放，播放期间不听。
- **ROS 2：`vision.launch.py`**（任意一个视觉任务接在视频文件或相机后面，可选画框、每节点一个进程）与 **`benchmark.py`**（按 ros2_benchmark 的方法测整图：固定帧率输入与峰值吞吐，延迟的均值 / 中位数 / p95 / 最大值，CPU 占用）；两块板上的结果写在 `docs/ROS2.zh.md` 的“基准测试”。
- **ROS 2：每个推理节点在 `/diagnostics` 上报告**帧率、每帧用时、从时间戳到结果的延迟，以及不拷贝 / 普通图像 / 丢失的帧数。

### 修复
- **实例分割：`full_frame_masks=False` 的掩码窗口少了边上的一两行、一两列**。掩码先在模型的画布上按框裁剪，再缩放回原图，缩放的采样会越过框边一两个像素；窗口原先按框的整数边界截断，丢了这些像素（720p 视频里每个人几百个）。现在窗口按缩放实际能触及的范围计算，与整帧掩码逐像素相同。
- **预处理：RGA 不接受时退到 CPU，却要求图有 CPU 指针**。只有 dma-buf 描述符的图（解码出的帧、相机的缓冲）遇到 RGA 不接受的形状（例如 308 × 308 的深度模型输入）时，`auto` 的 CPU 退路报错 “src needs a CPU pointer”。现在 CPU 路径临时映射 dma-buf（带缓存同步）。Python 里 Depth Anything 308 的 `process_frame` 因此也能用了。

- **ROS 2：`video_source` 循环播放时每遍都停顿**。每播完一遍它都关掉解码器再新建一个，而 0.5.2 起关闭前要等发出去的帧归还（最多 1 秒）：2 秒长的码流循环播放时，解码 + 检测的整图从 46.8 帧/秒掉到 36。H.264、H.265、MJPEG 现在循环时不重建解码器，直接从头接着送。

### 变更
- ROS 2：`detector` 新增参数 `model_input`；`overlay` 对带轨迹编号的检测按编号上色。
- ROS 2：推理节点把处理帧的线程固定在大核上（RK3588 的四个 A76）。运行时只在 NPU 推理那一段用大核，之后在 CPU 上的解码落在哪个核由调度决定；带桌面会话的板子上，分割节点每帧因此在 40 到 44 ms 之间摆动（全在小核上是 72 ms），固定后稳定在 40 ms。

## [0.5.3] - 2026-12-09

### 新增
- **NPU 内核驱动模块：开机即用**。`kernel/rknpu-rcdl/npu-install.sh install` 把模块装到当前内核下，并装一个 systemd 服务，在所有普通服务之前从内核自带的驱动手里接管 NPU；`status`、`disable` / `enable`、`rearm`、`uninstall` 管理它。服务绝不让开机失败；接管没完成（内核挂了、板子卡死被断电）时下次开机不再尝试，直到 `rearm`；rknpu 是模块的内核上先等原驱动绑定再接管（否则 NPU 停在 200 MHz 且不下电，实测）。两块板上各重启多次、开机接管后全套测试和跨休眠测试通过。说明见 `docs/NPU_DRIVER.zh.md` 的“开机即用”。
- **全机默认使用开放运行时：`/etc/rcdl/rcdl.conf`**。写 `open_npu = 1` 后，这台机器上的程序不设 `RCDL_OPEN_NPU` 也会把 `.rknn` 路径换成旁边的 `.rnpu`；环境变量设了就以它为准。`RCDL_CONFIG` 可以指向另一个文件。

### 变更
- **`docs/NPU_DRIVER.zh.md`：系统休眠在第二块板上实测**。RK3588 板上加载模块后做了真实的 suspend-to-idle 和 suspend-to-RAM（此前只跑过 `pm_test`）；两块板上都测了程序加载着模型跨过休眠继续推理（两种运行时、单 / 双地址空间、模块与板子自带的驱动），输出逐位不变。没有发现需要修改的代码。

## [0.5.2] - 2026-12-09

### 修复
- **视频解码器：码流中途关闭时 MPP 报断言**。`VideoDecoder` 在一段码流播到一半时销毁（节点退出、文件没读完就放弃），里面还有解好没取走的画面和正在解的一帧，MPP 的缓冲槽记账会报断言（`mpp_buf_slot: Assertion ...`），有时进程因此中止。现在销毁前先把已解好的画面取出放掉，再等解码线程放下其余的。0.5.1 的打包验证里在 ROS 的整图测试上遇到（退出时偶发）。
- **ROS 2：节点退出时的两处异常**。`FrameSubscriber` 的定时器在节点关闭后还去查询话题的发布者，抛出 `rcl node's context is invalid` 使进程中止；`video_encoder` 退出时冲刷最后几帧也可能在节点已不能发布时抛出。两处都改为安静结束。
- **ROS 2：`video_source` 关闭解码器前等帧归还**。发出去的帧还被订阅者拿着时不再直接销毁解码器：等它们归还（正常播完最多等 1 秒，退出时 0.3 秒），还不归还的由发布者放手。

### 新增
- **`rcdl_transport::FramePublisher::forget()`**：放掉发布者替订阅者保管的全部帧，给即将收回帧缓冲的来源（要关闭的解码器）用。

### 变更
- ROS 板上测试只在本机做 DDS 发现（`ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`），同一网络里另一台机器在跑同样的图时不再互相干扰；退出阶段只给启动器发一次中断，并检查没有节点崩溃或报断言。

## [0.5.1] - 2026-12-09

### 新增
- **NPU 内核驱动模块：自己创建地址空间**。NPU 一次寻址 4 GB，驱动在任务之间切换地址空间。厂商代码新建地址空间要调用两个没有导出给模块的内核函数，所以本模块以前做不到（0.5.0 里 `LoadOptions::address_space_split` 只能用板子自带的驱动）。现在模块创建非托管的 IOMMU 域并配上自己的 IOVA 分配器，这种域里的对象只走驱动自己的分配路径。拆到两个地址空间的模型在两块板上与单地址空间、与厂商驱动逐位相同，速度不变；切换时不再每次打一行日志。
- **`docs/NPU_DRIVER.zh.md` 补全**：新增的改动 11–18、局限、排错与验证情况。

### 修复
- **NPU 内核驱动模块：系统休眠后内核崩溃**。系统休眠会自己关掉再打开 NPU 的电源域，模块没有像下电前那样先降时钟，电源域恢复时内核出错（板子醒不来或重启）。现在挂起时降时钟，唤醒时重新写读裕量、重设时钟。RK3588S 板上实测：加载模块后 3 次 suspend-to-idle、2 次 suspend-to-RAM，醒来后 NPU 结果不变。
- **NPU 内核驱动模块：其余审查项**。导入的 dma-buf 在内核里固定进地址空间 0（原先映射到上一个任务留下的地址空间）；超时从 NPU 拿到任务时算起，并在锁下读取正在运行的任务，超时的阻塞任务不再被重复清理；有程序打开着内核驱动的设备节点时拒绝接管；接管 / 交还期间连同 NPU 的供电一起保持；卸载时保持不住电源域就不交还（NPU 留在无驱动状态直到重启）；加载时没有得到工作频率就不下电；probe 出错路径下电时不再空等 IOMMU，并归还 IOMMU 组的引用；卸载时不再对不在其中的域调用 detach（一条内核 WARNING）。

## [0.5.0] - 2026-12-08

### 新增
- **ROS 2 支持：`ros/` 下的三个包**（Jazzy，说明见 `docs/ROS2.zh.md`）。把硬件解码 / 编码（MPP）、RGA 和 NPU 做成标准的 ROS 2 节点，帧在节点之间不拷贝：它留在解码器写入的 dma-buf 里，同一进程和**同一块板上的不同进程**拿到的都是同一块缓冲。
  - **`rcdl_transport`**：`FramePublisher` / `FrameSubscriber` / `FramePool`（C++）。话题 `<名字>/rcdl` 上发一条很小的 `rcdl_msgs/FrameRef`；缓冲本身给同进程的订阅者直接交帧对象，给其他进程的订阅者经发布端的 Unix 套接字传 dma-buf 的文件描述符（`SCM_RIGHTS`），订阅者放手时归还。同时提供普通的 `sensor_msgs/Image` 话题（只在有人订阅时才拷贝），订阅端在没有本机的 RCDL 发布者时自动改收普通图像，所以 rviz、rosbag、任何相机驱动都不用改。
  - **`rcdl_ros`** 的节点（都是可组合节点）：`video_source`（码流文件硬解）、`video_decoder`（压缩视频话题硬解）、`video_encoder`（硬编码成 `sensor_msgs/CompressedImage` 和文件）、`detector`（NPU 检测，输出 `vision_msgs/Detection2DArray`，逐帧与库的结果相同）、`image_converter`（RGA 缩放 / 转色）、`overlay`（画检测框）；`detect.launch.py`（解码 → 检测 → 画框 → 编码，一个进程或每节点一个进程）；工具 `frame_bench`；Python 的 `rcdl_ros.frames.FrameSubscriber`（rclpy 节点里把帧映射成 numpy 数组，不拷贝）和示例节点 `frame_info.py`。
  - 实测（RK3588S，默认调频）：一帧跨进程一跳 0.8 ms，640 × 640、1080p、4K 都一样，发布端每帧 0.2 ms；标准 `sensor_msgs/Image` 在 Fast DDS 上是 22 / 24 / 101 ms 与每帧 7.7 ms（1080p）。H.264 1080p 解码加 YOLO11n：节点在一个进程里 55 帧/s，各占一个进程 54 帧/s，不经 ROS 的库内流水线 51.5 帧/s。
  - conda 包拆成 `ros-jazzy-rcdl-msgs`、`ros-jazzy-rcdl-transport`、`ros-jazzy-rcdl-ros` 和合集 `ros-jazzy-rcdl`，与 RoboStack 的 ROS 2 装在同一个环境；`librcdl` 与 `rcdl` 不依赖 ROS，不用 ROS 时安装方式不变。
- **大语言模型：多块板**。三种用法，说明与数字见 `docs/LLM.zh.md` 的"多块板"一节（实测：一块 RK3588S 与一块 RK3588，千兆以太网，Qwen3.5-0.8B `w8`，固定频率）。
  - **`python -m rcdl.llm.router`：几块板前面的分发服务**（只用标准库）。每块板各跑一个 `rcdl.llm.serve`，分发服务对外是同样的 OpenAI 兼容端点：一段对话的下一轮回到回答上一轮的那块板（上下文还在那里），新对话交给手头请求最少的板子，连不上的板子跳过一段时间并把请求改发给别的，`/health` 报告每块板。两块板同时回答两段对话，总速度 65.3 token/s（一块板 32.9）。
  - **`rcdl.llm.client`：OpenAI 兼容服务的小客户端**（`stream_chat` / `chat`，只用标准库）；`examples/voice_assistant.py --llm http://主机:端口` 用它把语言模型放到另一块板上。语音模型在同一块板上不停运行时生成速度从 29.7 降到 18.3 token/s，分到两块板后不受影响。
  - **一个模型跑在两块板上**：前段板运行前几层（`python -m rcdl.llm.front MODEL_DIR`，C++ `LoadOptions::front_layers` + `Model::serveFront()`，`llm_run MODEL_DIR front`），另一块板运行其余各层、输出头、采样、草稿层和保存的上下文（`load(..., front="主机:端口")`、`serve --front`、`LoadOptions::front`），两者之间经 TCP 只传每一块在前段各层之后的行。结果与一块板逐位相同（logits、投机解码的 token、同种子的采样文本；保存 / 恢复上下文时前段板保存它那几层的部分）。prompt 的各块同时在两块板上运行：2048 / 8000 个 token 的 prompt 从 3.9 s / 17.3 s 降到 2.1 s / 8.9 s；生成速度不变（逐 token 28.7 对 29.3 token/s，投机解码 40.9 对 40.9），每个 token 在网络上约 0.25 ms。每块板只把自己那几层的权重放进 NPU 内存。前段板断开时请求报错并写明原因，下一个请求重新连接。
  - **默认调频下的时钟教程**。一个模型在两块板上生成时，每块板约一半时间在等对方，默认的调频策略会降频：逐 token 19.1 token/s（一块板 29.2），投机解码 26.8（一块板 36.1）；两块板都保持 CPU、内存和 NPU 时钟后为 28.7 / 40.9。RCDL 不改板子的调频设置；文档给出查看、保持与恢复的命令和 systemd 单元的写法，由用户决定。读 prompt 不受影响。
- **开放 NPU 后端：第二个 NPU 地址空间**。NPU 一次寻址 4 GB，内核驱动可以在作业之间切换地址空间。`npu::Device::open(path, domain)` 打开一个在指定地址空间里分配缓冲、提交作业的句柄；`LoadOptions::address_space_split`（`llm_run --space-split L`）让语言模型从第 L 层起的权重放进第二个地址空间，结果逐位相同，生成速度不变，长 prompt 慢约 2%。需要内核驱动按需创建地址空间（板子自带的驱动可以；本仓库的驱动模块目前不行，会在第一次分配时报错）。

### 修复
- **大语言模型：多轮对话的下一轮不再重读整段对话**。对话模板把上一轮的回复写进下一轮 prompt 时不带思考块（关闭思考时是一个空的思考块），所以回复结束后的上下文并不是下一轮 prompt 的开头，而递推状态无法回退，下一轮实际上从头读入。现在在每次回复开始之前保存上下文（`generate_ids(keep_at=...)`，`Model.turn_length()`；`chat` / `stream_chat` / 服务自动使用），下一轮只读入上一轮的回复和新消息：一段 950 个 token 的对话，下一轮开始回答的时间从 2.0 s 降到 0.25 s。
- **大语言模型：Qwen3.5 的系统提示现在会被单独缓存**。它的模板要求系统消息后面必须有一个问题，单独渲染系统消息会失败，`system_length()` 因而一直返回 0；现在取两个不同问题的 prompt 的公共开头。系统提示相同的新对话不再重读它。
- **NPU 内核驱动模块：两种提交不再拖住或打崩内核**。（1）任务缓冲没有内核映射（创建时未带 `RKNPU_MEM_KERNEL_MAPPING`）或任务下标超出缓冲时，提交现在返回 `EINVAL`；原先前者是内核空指针解引用（板子自带的驱动仍是这样），后者越界读内核内存。（2）提交到驱动没有的地址空间时约 0.1 s 返回 `EINVAL`；原先不可中断地等满三倍超时，并把地址空间的使用计数减成负数，此后每次切换都要等满 6 秒。
- **开放 NPU 后端：运行时的几处防护**。`Device::submit()` 拒绝没有内核映射的任务缓冲（`Buffer::kKernelMapping`），不再把它交给驱动；`Buffer::import()` 先让 NPU 回到地址空间 0 再导入（驱动把导入的 dma-buf 映射到 NPU 当时所在的地址空间，而那可能是上一个进程留下的另一个），并拒绝导入到其他地址空间；使用第二个地址空间的 `Device` 关闭时让 NPU 回到 0；`Conv2d` 绑定缓冲时检查它与卷积在同一个地址空间；导入的缓冲销毁时不再把进程的 NPU 内存计数减成负数；自动查找 NPU 节点时，一个不应答的节点不再让整个查找失败。

## [0.4.1] - 2026-12-07

### 变更
- **大语言模型：长 prompt 快 2.3–11 倍，短 prompt 快约 1.5 倍，生成快 2–57%**。一次喂入 64 / 512 / 2048 / 8192 / 16384 / 32768 个 token 的 prompt 从 0.19 s / 1.59 s / 9.2 s / 70 s / 238 s / 19 min 降到 0.13 s / 0.95 s / 4.0 s / 18.5 s / 42 s / 1.75 min，之后逐 token 生成从 28.7 / 26.8 / 19.8 / 17.1 / 10.5 提到 29.2 / 28.1 / 24.4 / 21.3 / 16.6 token/s（RK3588S，默认调频；64 与 2048 之后各一组）。改动：
  - 注意力在 CPU 上改为小矩阵乘：键值缓存按 16 个位置一块存放（键转置），4 个 query 向量 × 16 个键或 16 维的累加值留在寄存器里，prompt 的一块里每段键值转一次 float32 供 16 行共用，生成时直接读 float16 块。上下文达到 1024 个 token 后，prompt 的注意力里的两个矩阵乘（分数与加权的值）改在 NPU 上以 float16 计算，softmax 仍在 CPU 上，NPU 从按它的布局另存的一份键值缓存读取（`LoadOptions::npu_attention`，Python `load(..., npu_attention=False)` 关闭，省下这份副本的 NPU 内存，约每个用到的 token 14 KiB）。
  - 多于一块的 prompt 同时算两块、相差一层，一块的 CPU 工作与另一块的 NPU 工作重叠，结果逐位相同（`LoadOptions::overlap`，Python `load(..., overlap=False)` 一次一块）。
  - Gated DeltaNet：卷积按通道向量化，第 t 个 token 的状态更新与第 t+1 个的行和合成一遍（累加顺序不变）；silu、sigmoid（递推、SwiGLU、注意力门控）改为向量化的指数函数；NPU 输入输出的转换向量化，SwiGLU 与 down 层输入的量化合成一遍；prompt 里最后一块之前不再算输出头。
  - 精度：整块喂入与逐 token 生成在 1024 个 token 以内仍逐位相同，更长时在 float16 舍入范围内一致。`fp16` 与 float32 的困惑度差在 512 与 32K 窗口上都是 +0.001%；`w8` 在 32K 窗口上为 +0.07%（以前 +0.11%），在 512 窗口上为 +0.23%（以前 +0.13%）——更快的指数函数和不同的求和顺序带来的上下千分之一的变化，`w8` 的 int8 激活会把末位差异放大成舍入翻转。MMLU / C-Eval（各 500 题）`w8` 43.2% / 50.6%（以前 45.0% / 51.2%），`fp16` 43.8% / 51.6%（以前 43.0% / 52.0%），都在一个标准误（2.2 个点）以内。

## [0.4.0] - 2026-12-06

### 新增
- **大语言模型：`rcdl.llm`**，第一个模型族是 Qwen3.5（文本，Gated DeltaNet 与门控注意力混合），已验证 0.8B。所有线性层在 NPU 三核上运行，Gated DeltaNet 的递推、注意力、norm 与残差流在 CPU 上以 float32 运行；prompt 按 64 个 token 一块喂入，生成逐 token。`python -m rcdl.llm.convert` 把 Hugging Face 上的原始 checkpoint 转成模型目录（只依赖 numpy），有两种精度：`fp16`，以及 `w8`（int8 权重每通道一个 scale，int8 激活每 token 一个 scale；残差流与三个层的输入经 Hadamard 旋转，不增加权重字节）。Python：`rcdl.llm.load(dir)` 的 `chat` / `stream_chat` / `generate` / `perplexity`，对话模板在 Python 中渲染（测试中与 checkpoint 的 Jinja 模板逐字节一致），分词用 `tokenizers` 包，多轮对话只喂新增的 token，上下文默认 8192 个 token（`max_context`，键值缓存每个 token 14 KiB）；C++：`rcdl/llm/model.h`、`rcdl/llm/sampler.h`；命令行工具 `llm_run`。对 transformers 的 float32 模型（WikiText-2，8160 个目标）：`fp16` 困惑度相差 −0.002%，`w8` +0.13%（同板 rkllm 1.3.1 W8A8 为 +2.94%）；MMLU / C-Eval 各 500 题 `w8` 45.0% / 51.2%（float32 43.4% / 51.6%，rkllm 39.0% / 47.6%）。RK3588S 上 `w8` 生成 28.9 token/s（固定频率；默认调频 28.3），同板 rkllm 为 23.4（默认调频 12.4）。**投机解码**：用模型自带的多 token 预测（MTP）层每步出一个草稿，与当前 token 一起过模型（两行，权重只读一遍），模型自己的选择就是草稿时一步得到两个 token；输出与逐 token 解码逐 token 相同（采样时同分布），被拒绝的草稿靠 Gated DeltaNet 状态的双份拷贝零拷贝撤销；草稿词表（`python -m rcdl.llm.draft_vocab`，由模型对内置提示词的回复统计）让草稿只读常用 token 的那部分输出头。`w8` 在对话 prompt 上平均 38.2 token/s（是 rkllm 的 1.63 倍）。说明：`docs/LLM.md`（中文：`LLM.zh.md`）。
- **`python -m rcdl.llm.serve`：OpenAI 兼容的 HTTP 服务**（只用 Python 标准库）：`/v1/chat/completions`（流式、思考内容 `reasoning_content`、工具调用 `tool_calls`）、`/v1/completions`、`/v1/models`；Python 的 `chat_message(..., tools=...)` 同样返回解析好的 `tool_calls`；同一段对话的下一轮复用已有上下文。Python 与服务的采样：temperature、top-k、top-p、min-p、重复 / 存在 / 频率惩罚（与 OpenAI 相同，统计本次回复）和 `logit_bias`；要求服务做不到的事（`n` 大于 1、`logprobs`、JSON 模式、超出上下文的 token 数）的请求在回复开始前得到 400。**语音助手接入大模型**：`examples/voice_assistant.py --llm DIR`，不是指令的话由模型用一两句话回答，会话内保留历史；启动时先喂一次系统提示，回复按句朗读，模型写完一句就合成一句：从请求说完到第一段音频，默认调频下 1.84 s（以前先写完整段回复时为 3.0 s）。
- **转换好的 Qwen3.5-0.8B 下载即用**：`w8`，含草稿词表与视觉编码器，是 Hugging Face 上的一个目录（`ruisv/rcdl-qwen3.5`），用 `scripts/fetch_models.sh qwen3.5-0.8b-w8` 获取（该脚本现在接受目录名），每个文件都校验 SHA-256；`model.json` 也记下草稿词表和编码器的 SHA-256。板上测试不设 `RCDL_LLM_MODEL` 时会在 `models/` 里找它。转换器现在在任何 CPU 上都生成相同的字节（有一个指数改用 float64 计算：numpy 的 float32 指数在 x86 和 ARM 上舍入不同）。
- **大语言模型：prompt 快 1.65 倍**（固定频率下 512 个 token 的 prompt 322 token/s，原为 195；2048 个 token 243，原为 151），结果逐位不变：NPU 各层之间的工作（norm、激活、旋转、准备 NPU 的输入与取回输出）按行分给四个大核，Gated DeltaNet 的递推一次为四行读取状态，注意力对共用同一组键值的 query 头只转换一次缓存的键和值。
- **大语言模型：前缀缓存、单核运行**。`Model::save()` / `restore()`（Python `save()` / `restore()`）保存和恢复整个上下文（递推状态、键值缓存、草稿层）；`rcdl.llm.Model` 据此保存最近几个上下文（每次生成结束时和对话的系统提示结束处），以其中之一开头的 prompt 从它接着算，`serve` 默认保存 8 个；同一段对话只留最近的两份（重新生成回复时从前一份接着算），系统提示处的另算，长对话不会累积多份键值缓存。`npu_core` 让模型只用一个 NPU 核：语言模型每步是一百来个很短的 NPU 作业，与视觉模型共用核时每个都要排在它们后面，分核后两边互不等待。
- **大语言模型读图像**（Qwen3.5），保持图像的宽高比：按 Hugging Face 图像预处理器的方式缩放（边长是 32 的倍数，最多 384 × 384 的像素量），送进 checkpoint 自带的视觉编码器；编码器按 576 个 patch 一次性编译到 NPU，小一些的图补齐、补齐部分在注意力里屏蔽（`python -m rcdl.llm.vision export` 导出 ONNX，`scripts/rnpu` 带上导出的 sample 编译，`attach` 放进模型目录）。图像的行按交错的多模态旋转位置进入语言模型（`Model::feedEmbeddings()`），对话消息里的 `image` / `image_url` 部分、`serve` 的 data: URL 都可用。与 float32 的 Hugging Face 模型在四种形状的五张照片上对比：prompt 的 id 与位置相同，编码器输出的平均余弦相似度 0.9995–0.9997，`fp16` 下其中三张的 64 个 token 描述逐个相同（另两张在 float32 前两名 logit 相差 0.006 和 0.021 处分开）。
- **开放 NPU 后端：输出 float32 累加值的 int8 卷积**（`Conv2dDesc::float_output`）：int8 乘积的整数和以 float32 写出（2^24 以内逐位精确），不做重新量化，由读取方乘上 scale。语言模型每个 token 的激活 scale 因此不必写进命令流。`npu_linear_probe` 新增对应的 `w` 精度，对整数和逐位检查。
- **自研运行时的模型发布到 Hugging Face**。已有的 10 个仓库里，每个 `.rknn` 旁边都加上了对应的 `.rnpu` 构建（30 个）；另有 13 个新仓库，只有 `.rnpu`：Kokoro 语音合成（含音色和中英发音词典，词典来源的许可声明随附）、SenseVoice、Moonshine、CAM++、EfficientAT、RF-DETR 与 RF-DETR-Seg、D-FINE、PP-DocLayout（L、S）与 PP-LCNet 文档方向、PE-Core、Depth Anything V2 Metric（室内、室外）、Lite Any Stereo V2、MiniFASNet、EdgeTAM。`.rnpu` 只需要 RCDL 和板子自带的 NPU 内核驱动。`scripts/fetch_models.sh` 从 Hugging Face 下载并按 SHA-256 校验它们（`.rnpu` 行 30 条，新模型 40 个文件）；`model_zoo/publish_hf.py` 把 `.rnpu` 和大于 10 MB 的词典存进 LFS。每个仓库都有中英文 model card，其中的代码在板上用公开频道的全新环境原样跑过。
- **`npu_linear_probe`**：按给定顺序在一个进程里运行一串线性层（单个 token 和短序列，fp16 与 int8，单核或三核），每层对照 CPU 参照检查：fp16 与精确结果相差不超过 1 个 ULP 加一次 float32 累加舍入，int8 不超过一个输出步长；`--time` 给出每层的 NPU 时间和读权重的带宽。前面运行过什么都不应改变一层的结果，下面第一个修复就是这样查出来的。

### 修复
- **开放 NPU 后端：三核按输出通道切分的卷积偶尔算错一组通道**。这种切分原来由核 0 替三个核读取输入（与厂商运行时相同的做法），大约每 2600 个作业中有一个会在核 1 或核 2 上算错一组通道（int8 为 32 个、fp16 为 16 个），每次位置都不同；fp16、int8 和 float32 输出都会出现，单个 token 和 64 个 token 的线性层也都会。现在每个核读取自己的输入：在 31200 个作业中没有再出错，固定频率下也没有变慢。现有构建的输出逐位不变。
- **开放 NPU 后端：输出通道达到 8192 的卷积任务让 NPU 进入坏状态**。按 DPU 的分组对齐后（fp16 每组 16 个、int8 每组 32 个）有 8192 个输出通道的任务本身算得对，但之后的作业会挂起（驱动超时后软复位），或者算错，直到重启。现在一个任务最多计算 8176（fp16）或 8160（int8）个通道，更宽的卷积按整组分成几段依次运行（三核时每个核的那一份再分段），结果逐位不变；8192 个及以上通道的深度卷积、转置卷积和带行列因子的卷积则会被拒绝。编译器把很宽的线性层按 8176 个通道切分，在 int8 下对齐后正好 8192，所以也会触发。单核上 8224 个输出的卷积以前因寄存器装不下而无法构建，现在也能运行。
- **卷积的权重缓冲按实际大小分配**，不再是两倍：权重占用的 NPU 内存和 4 GB 地址空间减半。现有构建的输出逐位不变。

## [0.3.1] - 2026-12-03

### 修复
- **`Engine.label_map()` 在自研运行时上找不到标签文件**。不带参数时它只去掉 `.rknn` 后缀来找 `<模型>.labels.txt`，所以直接打开 `.rnpu` 或设置 `RCDL_OPEN_NPU=1` 时，开放词表检测只能显式传入路径。现在 `.rknn` 和 `.rnpu` 共用旁边同一个标签文件；新增的板上测试覆盖两种构建。

### 变更
- **基准与检查图改在自研 NPU 运行时上生成**。`benchmarks/bench.py` 默认打开每个模型旁边的 `.rnpu`（`--runtime rknn` 改用 librknnrt），表中的模型大小是实际加载的那个文件。`infer` 列在自研运行时上是一次模型运行的耗时（NPU 段加上段间的 CPU 算子），取与 `e2e` 同一批运行的中位数；预热至少持续 1 秒，让调频跟上负载。新增 `--compare` 和 `--rows`，可以把另一块板的计时并进同一张表。
- **新增任务的检查图**：DETR 检测（RF-DETR、D-FINE）与 DETR 实例分割、文档版面分析（两个模型）与文档方向、一阶段多人姿态（RTMO）、度量深度、双目深度、LVFace 人脸识别、人脸活体、PE-Core 零样本分类、EdgeTAM 视频目标跟踪，以及五个语音任务（SenseVoice、Moonshine、Kokoro、CAM++、EfficientAT）。凡有标准答案的，图和结果列都写明对照结果：语音识别对参考文本计词错和字错，Kokoro 合成的语音由板上的 Moonshine 和 SenseVoice 识别回来，视频跟踪对已知的运动计 IoU，度量深度和活体对浮点模型。`benchmarks/RESULTS.md` 现在给出 RK3588S 和 RK3588 两块板的数字，README 图库扩到 33 张。

## [0.3.0] - 2026-12-03

### 新增
- **自研 NPU 栈的使用指南，中英文各一份**。`docs/NPU_COMPILER.md`（编译器与量化工具：全部选项、量化方法、混合精度、验证、完整示例）、`docs/NPU_RUNTIME.md`（运行时：架构、`.rnpu` 文件格式、在 C++ 和 Python 中的用法、环境变量、调试）和 `docs/NPU_DRIVER.md`（内核驱动），每份都有 `.zh.md` 中文版；`docs/OPEN_NPU.md` 是总览，同样有中文版（`OPEN_NPU.zh.md`）。各 README 列出了这三个部分。
- **NPU 内核驱动开源：`kernel/rknpu-rcdl`**（GPL-2.0）。在瑞芯微 rknpu 0.9.8 源码上加入 RCDL 的修复，做成一个模块（`rknpu_rcdl.ko`），从板子启动时所用的驱动手中接管 NPU，之后再交还（`npu-swap.sh take` / `back`）；RCDL 的运行时和 librknnrt 无需任何改动即可在其上运行。它构建时不含厂商的 devfreq，现在会在每次上电时自己重新设置 NPU 的 SRAM 读裕量（read margin）和时钟，因此 NPU 空闲时会像在厂商驱动下一样断电（此前，真正断电后的第一个任务可能让板子宕机，模块则一直让 NPU 保持上电）。另外：接管与交还不再泄漏电源引用（只从空闲的驱动接管，交还前先断电）；任务超时按正确的单位比较；IOVA 分配会清掉已释放区间的缓存，而不是被耗尽。已在一块 RK3588S 板子（6.1.118，驱动编译进内核）和一块 RK3588 板子（6.1.141，驱动为模块）上验证：每个构建的输出都与厂商驱动下逐位相同；分别上电 722 次和 531 次，每次之后的任务都正确；两种运行时上的测试集结果与厂商驱动下相同。指南：`docs/NPU_DRIVER.md`（中文：`NPU_DRIVER.zh.md`）。
- **语音合成：`KokoroTts`**（Kokoro-82M v1.1-zh，Apache-2.0），在开放 NPU 后端上以 fp16 运行：输入普通话或英文文本，输出 24 kHz 语音，可选用模型的任一音色（由 `scripts/kokoro_export.py` 导出；默认两个普通话音色和一个英文音色）。文本前端是我们自己实现的（`KokoroFrontend`）：以 jieba 的词典（MIT）配上 pypinyin 的读音（MIT）作为发音词典（`scripts/kokoro_lexicon.py`），按 jieba 的方式基于它切分文本，再加上移植自 misaki 的变调和儿化（Apache-2.0）；在 230 个句子上，它输出的符号有 1.6% 与 misaki 本身不同。模型由三个固定形状的构建组成：处理 128 个符号的文本侧，以及面向 256 或 512 帧（每帧 25 ms）的音高与能量、解码器（一句话在能容纳它的较短那一对上运行），中间由 CPU 计算时长、谐波源和逆 STFT。与 PyTorch 模型在相同音素上对比，99.1% 的 token 分到的帧数相同（没有一个相差超过一帧），对齐后 log-mel 谱相差 0.23；语音识别听两者也一样（SenseVoice：两者的字错误率都是 0.93%；Moonshine：词错误率都是 1.04%）。在 RK3588 上：一句 4.3 s 的话，NPU 三核 0.94 s 合成完，单核 1.3 s。配上英文词典（`kokoro_lexicon_en.txt`：misaki 的美式英语词典，Apache-2.0；它们缺少的名称再取自 CMU Pronouncing Dictionary，BSD-2-Clause）后，前端按 misaki 英文 G2P 的方式读英文（已移植：the、to、a 按后一个词定读音，大写词和专有名词，-s / -ed / -ing 依词干读，数字、年份和金额，连字符词和连写词），但不用它的 spaCy 标注器：misaki 按用法定读音的词（live、read、use、that）由相邻的词来选读音，依据是一张从十本公有领域书籍中统计出的表，这些书按 misaki 的方式做了标注（在未参与建表的书上，这类词有 97.6% 读得与 misaki 相同，只用默认读音为 93.9%）；不在任何词典里的词按组成它的词来读，否则逐个字母读（misaki 把这类词交给 espeak-ng，GPL 许可，我们既不随附也不链接它）。在 120 个句子上（20 句日常用语，100 句取自 Wikipedia），4.6% 的符号与带 espeak-ng 的 misaki 不同，日常用语则完全相同；用 Moonshine 把合成的语音识别回来，词错误率为 8.0%，用 misaki 的符号合成的为 6.9%，差异出在名称上。不含汉字的文本按英文读，普通话中的拉丁字母单词也按英文读；没有英文词典时这些词会被略去，与模型自带的普通话流程一样。该词典占用 31 MB 内存。
- **视频目标跟踪：`VideoObjectTracker`**（EdgeTAM，Apache-2.0），在开放 NPU 后端上以 fp16 运行：在一帧上点一下或画一个框，得到目标在这一帧及之后每一帧上的掩码，以及目标是否还在画面中。EdgeTAM 的 predictor 的记忆随视频增长；这里拆成五个固定形状的构建（`scripts/edgetam_export.py`：帧编码器；对 7 个记忆槽和 16 个目标指针做记忆注意力，空缺的会被掩掉；2 个和 3 个提示点的掩码解码器；带空间 perceiver 的记忆编码器），记忆由跟踪器保存。用导出的模型搭建时，跟踪器给出的掩码与参考 predictor 相同（两段视频，各 25 帧，IoU 1.000）；NPU 构建在相同的帧上平均为 0.988 和 0.995。在 RK3588 上：每跟踪一帧，NPU 单核 870 ms，三核 490。
- **双目深度：`StereoMatcher`**（Lite Any Stereo V2 S，MIT），在开放 NPU 后端上以 fp16 运行：输入一对校正过的图像，输出左图的视差，单位为原图像素、尺寸为原图尺寸（`rcdl.match_stereo`），再结合相机焦距和基线由视差得到度量深度（`rcdl.disparity_to_depth`）。`scripts/las2_export.py` 沿用原仓库的导出，只把相关体（correlation volume）改写为 NPU 具备的 4-D 算子（右图特征每次平移一列，每个视差做一次乘积，每 8 个通道求一次和），因此整个模型都在 NPU 上运行。在 Middlebury 2014（8 个场景，宽 640）上，其端点误差与浮点模型相同，为 1.655 px。在 RK3588 上：每对图像 NPU 单核 194 ms，三核 98 ms。
- **`MoonshineAsr`：英文语音识别**（Moonshine v2 streaming small，MIT），在开放 NPU 后端上以 fp16 运行，直接输入原始采样。模型拆成两个固定形状的构建（`scripts/moonshine_export.py`）：处理 10 s 窗口的编码器，它给出每个解码层交叉注意力的 key 和 value；以及单步解码器，带 128 个 token 的缓存，由 CPU 在步与步之间保存。贪心解码直到 `</s>`；更长的录音在每个窗口最后 2 s 中最安静的 20 ms 处切开。在 LibriSpeech 和 SenseVoice 的英文测试音频上，NPU 构建的转写结果与浮点模型逐字相同。在 RK3588 上：一个窗口 357 ms，每个 token 17.5 ms（一句 5.9 s 的话 0.8 s 识别完）。SentencePiece 解码现在会把字节回退（byte-fallback）片段（`<0x41>`）还原为对应的字节。
- **开放 NPU 后端：空洞卷积上 NPU**。卷积引擎的 atrous 字段（CONV_CON3，取值为膨胀率减一：实测得出）把空洞卷积的抽头拉开，其任务和列带按抽头覆盖的窗口来定大小；填充超过寄存器上限 15 的一维空洞卷积（11 个抽头、间隔 5：填充 25）先由一次 depthwise 拷贝补上其余的填充。它们以前在 CPU 上运行：Kokoro 的生成器里有 16 个，占去了它单核 13.6 s 中的大部分。
- **开放 NPU 后端：任意步长的一维转置卷积**。反卷积模式不支持的那些（步长不是 2、4、8 的，以及 depthwise 的）按输出相位拆开：每个相位是一个普通卷积，所有相位合成一个卷积的各个通道（填充的偏移折进各自的抽头），然后交错排列。转置卷积和 LSTM 一样，值得为它把输入搬到 NPU 上。
- **开放 NPU 后端：超过 2047 个位置的一维序列**。长行上的逐通道缩放或平移（其后任意一串逐元素算子作为它的查找表）以卷积按列带运行，DPU 对两条这样的行求和或求积也按自己的列带运行（它的 cube 宽度是 13 位）。这类行上单独的激活仍留在 CPU 上：查找表中每个值都会舍入到输出的量化步长，wav2vec2 的特征编码器承受不了。连同上文的空洞卷积和转置卷积，model zoo 中 MMS-TTS 的解码器从 4.3 s 降到 1.5 s，DeepLabV3 从 323 ms 降到 124 ms（fp16，单核，结果相同）。
- **开放 NPU 后端：缩放和平移在运行时才生成的组归一化**（AdaIN：由风格向量得到的 1 + gamma 和 beta）仍然只是一个 NPU 卷积，由 CPU 把它们折进卷积的逐通道系数。
- **开放 NPU 后端：填充序列上的循环层**。LSTM、GRU 和 RNN 在运行时接收序列长度（ONNX 的 sequence_lens：反向从各自序列的最后一步开始，超出长度的输出为零）。CPU kernel 用一次矩阵乘法算出所有门中来自输入的部分，并同时运行两个方向：一个 512 步、输入 640、隐藏 256 的双向 LSTM，单核从 951 ms 降到 104 ms。
- **开放 NPU 后端：激活值无法一次全部放进内存的模型**现在可以编译了：规划器对样本逐张量的统计量改在图内计算（只有这些数值从 onnxruntime 中取出），以前则要保留每一个张量（Kokoro 的解码器，数千个 61441 个位置的特征图：占用 15 GB 并被杀掉，现在 1.9 GB）。数值相同，所以构建也相同。
- **.rnpu 格式 4：重复的权重只存一份**。多次运行同一层权重的模型（ALBERT，十二次）把每个大数据块只写一次，之后引用它；没有重复的模型仍是格式 3，逐字节不变。
- **开放 NPU 后端：超过 2047 个 query 的注意力上 NPU**。分数的 softmax 在一行像素上运行，这一行的宽度原先受限于卷积的 11 位寄存器；读回该行最大值（打包的 fp16 像素）的卷积现在和其他卷积一样按列带运行，于是一行最多可到 DPU 的 8191（EdgeTAM 的 64 x 64 个 query：其记忆注意力单核从 1108 ms 降到 615 ms）。三核运行时，卷积核太少、不够给每个核分一组的卷积（depthwise 卷积：softmax 的指数）改为把列带分给三个核（同一记忆注意力从 382 ms 降到 293 ms，结果逐字节相同）。
- **开放 NPU 后端：更多卷积上 NPU**。折入了 BatchNorm 的转置卷积以前留在 CPU 上，因为折叠后的权重没有记录形状；现在它改用 NPU 的形式（特征金字塔的 2x 上采样步）。某一轴上超过 16 个抽头、且该轴步长为 1 的卷积核（SegNeXt 的 1 x 21 和 21 x 1 depthwise 条形卷积）拆成两个卷积相加。`--input-type` 可为每个图像输入各指定一种类型（`u8,u8`，一对双目图像），`--legal all` 让单个构建把所有能交给 NPU 的算子都交给 NPU，与 `RNPU_LEGAL=all` 相同。
- **开放 NPU 后端：CPU 上少数几行乘大常量权重时，以 fp16 读取权重**。乘以 256K 个值或以上的常量 [K, N] 矩阵、且总共只有 16 行或更少的 MatMul 会被标记；它在 CPU 上运行时，权重以 fp16 保存并按点积读取，内存流量减半（Moonshine 的单步解码：40.6 降到 16.7 ms，其 512 x 32768 的 logits 从 6.8 降到 1.4 ms）。
- **第二个图文模型：PE-Core-S16-384**（Meta Perception Encoder，Apache-2.0），通过普通的 `embedder()` 使用，图像塔在开放 NPU 后端上以 fp16 运行，另附一张 COCO-80 文本表，由其文本塔在板外算好。与浮点模型在 23 张图上对比：嵌入向量余弦平均 0.99991，每张图得分最高的 COCO 类名都相同。RK3588 上单核 / 三核 167 / 143 ms：其旋转位置编码仍在 CPU 上运行。
- **`DetrSegmenter`：DETR 实例分割**（RF-DETR-Seg Nano），在开放 NPU 后端上以 fp16 运行：沿用 `DetrDetector` 的解码，每个 query 的 78 x 78 掩码 logits 双线性缩放到图像尺寸，在其框内取正值部分（`InstanceMask`，与 YOLO 分割器给出的相同）。与浮点模型在 20 张 COCO 图上对比：检测 F1 0.988，掩码平均 IoU 0.994。在 RK3588 上，单核 / 三核：209 / 159 ms。纯函数：`decode_detr_seg`。
- **MIT 权重的人脸识别**（LVFace-T）：同样的五点对齐裁剪，同样的 `face_recognizer()`，在开放 NPU 后端上以 fp16 运行，可替代权重限非商业研究使用的 ArcFace R50。与浮点模型在 15 张对齐人脸上对比：嵌入平均余弦 0.99994，两两相似度相差不超过 0.003；RK3588 单核 20 ms。
- **文档方向**（PP-LCNet_x1_0_doc_ori）：判断页面旋转了 0、90、180 还是 270 度，通过普通的 `classifier(apply_softmax=False)` 使用，在开放 NPU 后端上以 fp16 运行。与浮点模型在 21 页、每页四个方向上对比：全部 84 张的 top-1 相同，概率相差不超过 0.0005；RK3588 上单核 / 三核 3.2 / 1.3 ms。
- **`RtmoPoseEstimator`：一阶段多人姿态**（RTMO-s，17 个 COCO 关键点），在开放 NPU 后端上以 fp16 运行。RTMO 的导出模型在图内对 NMS 保留下来的人解码关键点，图的大小随画面而变；这里在 NMS 处把它切成两个固定形状的构建：稠密网络，以及一次处理 8 个人的关键点解码器，两者之间由 CPU 做 NMS。与浮点导出模型在 20 张 COCO 图上对比：得分 0.3 及以上的人 F1 0.996，关键点平均 OKS 0.998。在 RK3588 上，单核 / 三核：55 / 28 ms，每 8 个人 8 / 5 ms。纯函数：`rtmo_grid`、`rtmo_select`。
- **`BoxScoreDetector`：快速文档版面分析**（PP-DocLayout-S，PicoDet-S，23 类），在开放 NPU 后端上以 fp16 运行：稠密检测头在图内解码，导出时在 NMS 之前截断，NMS 在 CPU 上按类别进行。图像直接拉伸到 480 x 480 的输入上。与浮点模型在 21 页文档上对比，检测结果一致性 F1 0.992；RK3588 上单核 / 三核 19 / 9 ms。纯函数：`decode_box_scores`。
- **`DetrDetector`：DETR 系列检测，无需 NMS**（RF-DETR Nano、D-FINE Nano，以及用于文档版面分析的 PP-DocLayout_plus-L：标题、正文、表格、图片、公式、页眉……共 20 类），在开放 NPU 后端上以 fp16 运行。模型回答 300 个 query，每个给出一个框和各类别的 logits；每个高于阈值的（query, 类别）对就是一个检测。图像按这些模型训练时的方式拉伸到输入尺寸，由 RGA 或 CPU 直接写进 NPU 的输入张量。RF-DETR 的 COCO 类别 id 会转换为其他 COCO 模型所用的 80 个索引。与浮点模型在 20 张 COCO 图上对比（分数 0.5，IoU 0.5），构建的检测结果一致性 F1 为 0.983（RF-DETR）和 0.998（D-FINE），每个未匹配的检测都在阈值 0.03 以内；PP-DocLayout_plus-L 在 21 页文档上为 1.000。在 RK3588 上（默认调频策略），单核 / 三核：RF-DETR Nano 130 / 101 ms，D-FINE Nano 73 / 49 ms，PP-DocLayout_plus-L 409 / 249 ms。纯函数：`decode_detr`、`coco_category_to_index`。
- **开放 NPU 后端：冗余 Cast 之后的 ViT 融合投影，以及留有余边的 patch embedding（fp16）**。Gather 之后转换到张量原本类型的 Cast 会被去掉（LVFace 把 Q、K、V 从 float 转成 float，这让注意力规划器看不到融合投影的 Gather：每个方向 112 次转换，Q、K、V 都在 CPU 上）；其他位置的这类 Cast 则保留，比如展开写出的 LayerNorm 里的 Cast 会让该 LayerNorm 以 float32 留在 CPU 上。步长使部分行列不被任何 patch 读到的 patch embedding（112 上的 9 x 9），先裁掉这些行列，再把图像切成 patch。LVFace-T：单核从 30 ms 降到 20 ms。
- **开放 NPU 后端：两种单位的张量相加上 NPU（fp16）**。查找表的输出，以及与它的乘积，以该表的量化步长为单位保存；超出查找表范围的门控形式则以真实单位保存。两个这样的特征图相加（RTMO 中 YOLOX 的 SiLU 残差和）以前会落到 CPU 上，其后的 concat 也一样；现在量化步长较细的那个操作数会由 NPU 上的一个恒等 depthwise 卷积转换成较粗的步长。RTMO 的稠密网络构建：转换从 39 次降到 26 次，RK3588 单核从 63 ms 降到 55 ms。
- **开放 NPU 后端：超出 NPU 步长上限的 patch embedding，以及 2 x 2 的 stem 池化，上 NPU（fp16）**。卷积核等于步长且步长超过 7 的卷积（ViT 的 16 x 16 patch embedding）编译为把图像切成 patch（CPU 上一次拷贝）加 NPU 上的一个 1 x 1 卷积（RF-DETR：136 降到 130 ms）；步长为 1、ceil 模式不起任何作用的 ceil 模式最大池化（D-FINE 中 HGNetv2 的 stem）不再留给 CPU。
- **开放 NPU 后端：Transformer 和语音模型的计算图搬上 NPU**。在 fp16 构建中，编译器现在会把以下这些放到 NPU 上：
  - token 序列上的线性层（乘常量权重的 MatMul / Gemm），连同其偏置和 ReLU；
  - 两个激活值的乘积（注意力的分数和 value），每个头一个卷积，第二个操作数在每次运行前作为其权重载入；
  - 一维卷积，其前面的零值 Pad 折进卷积自身的填充；
  - 两个 NPU 张量的加法和乘法；
  - 加法之后的 BatchNormalization 或逐通道缩放；
  - 查找表激活（SiLU、sigmoid、HardSwish、GELU、tanh、Mish…）、最大池化和 2x 最近邻上采样，全部以 fp16 运行。DPU 写出的是查找表的整数，所以这样的张量把自己的量化步长作为缩放系数带在身上。下一个卷积把这个缩放折进权重，转到 CPU 时则由转换过程乘上它。每层的量化步长取自样本的取值范围，因此 fp16 不会溢出。在混合了不同单位的拼接中，带缩放的成员乘上一个增益后再拷入。
  - `x * Clip(x + 3, 0, 6) / 6` 会被识别为 HardSwish（YOLOP），int8 构建中也是如此。
  - 卷积核等于步长的转置卷积（ConvTranspose），int8 和 fp16 都支持，使用 NPU 自身的反卷积模式。YOLO 分割的 proto、PP-OCR 的 DB 头以及 Depth-Anything 和 EdgeSAM 的上采样器都属于这一类，它们在 int8 下与参考实现逐位相同。
  - tanh 形式的 GELU（`gelu_pytorch_tanh`，SigLIP）导出时是九个逐元素节点，现在合并为一个 GELU，在其线性层的查找表里运行；
  - 3072 个输入通道的线性层（ViT 的 MLP 输出层），以及宽度超过 2047 像素的 token 行（折成高和宽两维）；
  - 使用 `--int8-linear` 时，int8 模型中 Transformer 的线性层；以及任何模型中的注意力乘积（它们自己以 fp16 运行）。

  - 在 token 序列通道上的 LayerNorm（fp16），约 17 个 NPU 任务：均值和平方和用卷积计算，1/√ 在 DPU 上用 int16 位技巧加两步牛顿迭代求得（不需要查找表，没有要校准的范围）；样本的取值需要 bf16 的范围时求和用 bf16，不需要时用尾数更精细的 fp16；在所有试过的形状上，与浮点对比余弦都达到 0.999998 或更高；
  - 只有一个操作数来自 NPU 的 Transformer 残差相加（另一个只转换一次），这样残差流就留在 NPU 上；
  - 注意力：每个头的分数、softmax 和 value，所有头在同一个 NPU 段里完成（fp16）。softmax 用 DPU 的跨通道归约求每个 query 的最大值，经查找表求指数，用卷积求和，再用 int16 位技巧加三步牛顿迭代求 1/x：在所有试过的形状上与浮点对比余弦为 0.9999998。缩放和每个 key 一个值的常量掩码（Paraformer 的）折进分数里。各个头直接从投影输出的位置读取：Q 读作 NPU 上其 token 张量的通道切片，K 和 V 从其 CPU 副本重排，每个头与 value 相乘的结果直接写进合并后的 token 张量，因此注意力前后的 Split / Reshape / Transpose 不再运行，无论在 CPU 上还是别处；
  - 沿特征维切分的 token 张量（通道视图），以及 token 张量的激活或与单个常数的乘 / 加；
  - token 张量乘以每个 token 一个的值（CPU 根据长度生成的掩码：Paraformer 的解码器），实现为对掩码做 1 -> K 的卷积，并在其 EW 阶段乘上该张量；
  - 输出超过 8191 的线性层（Paraformer 的 8404 个 token 的词表），按 8176 一片切开，写进同一个输出；
  - batch B > 1 的 fp16 算子（NeuFlow 的两帧）：对 batch 中各元素独立处理的算子以 batch 1 运行 B 次，在输入处拆开，在输出处合并；
  - 行数据在流式载入的权重旁边放不下的卷积，改用更窄的列带（NeuFlow 的 3x3 384 -> 192 卷积和 6x6 步长 2 卷积）；
  - 使用 `--int8-linear` 时，int8 模型中 Transformer 的 LayerNorm、注意力头和残差流。DPU 自己就能在 int8 和 fp16 之间转换：存储的整数一个任务就转成 fp16，fp16 转回 int8 则是把两个 fp16 surface 合成一个 int8 surface。fp16 的 LayerNorm 和注意力在 int8 张量之间运行。残差流保持 fp16，int8 舍入永远碰不到它（其离群值正是 int8 最难处理的），每次相加加上 `ls * s * (q - zp)`，其中 layer scale 由 DPU 逐通道施加。输出只被 CPU 读取的 LayerNorm 以 fp16 交出结果，不做舍入。ViT 的融合 `qkv` 投影（Reshape 到 `[1, M, 3, H, d]`、Transpose、Gather）像分开的 Q、K、V 投影一样原地读取，这些节点都不再运行。在 Depth-Anything 中，CPU 承担的节点从 458 个降到 81 个：LayerNorm、Gather 和残差相加一个不剩，237 次转换只剩 41 次。
  - 以逐元素算子形式导出的组归一化（Matcha 的解码器，按其帧做掩码）。CPU 只计算每组的均值和方差，对其值扫两遍（`GroupNormCoef`）。它们转成逐通道的缩放和平移，由 NPU 上的一个 depthwise 1x1 卷积作为运行时权重和偏置施加，其后的 Mish 放进该卷积的查找表；
  - 作用在一个张量上、其余操作数都是常数的任意一串逐元素算子，作为一张取值查找表（`Activation::kTable`）：Matcha 的 SnakeBeta（其 sin² 导出为 Abs、Clip、Sub 和一个多项式）在它前面的卷积里运行。编译器在查找表的 1025 个点上对这串算子采样，输入按 2 的幂缩放到函数仍在变化的范围；
  - 掩码在运行时计算的注意力（Matcha 的，由其帧长度得到），每个 key 一个值、所有 query 共用：每个头的分数把它作为卷积的运行时偏置；
  - 卷积核大于步长的一维转置卷积（Matcha 的上采样器：卷积核 4，步长 2，填充 1），在 NPU 的反卷积模式下按单行运行，填充保持原样（`Conv2dDesc::deconv_h` = 1）；
  - int8 构建中，NPU 张量之后带激活的逐通道缩放和平移（YOLOP 在 Concat 之后的 BatchNormalization 和 LeakyReLU）：一个 depthwise 卷积，与它取代的 CPU 往返一样只量化一次（YOLOP int8：NPU 段 13 -> 3，165 -> 约 110 ms）；大特征图的均值也支持 int8；
  - 权重无法整体放进卷积缓冲区的 fp16 卷积（RTMW 在 8 x 6 特征图上 512 通道的 7 x 7 卷积）：按放得下的输入通道切片计算，每片在其 EW 阶段加上前一片的结果（RTMW：41 -> 17 ms）；
  - `auto_pad` 为 SAME_UPPER / SAME_LOWER 的卷积和最大池化（偶数卷积核只在一端填充：PP-OCRv6 的检测器，235 -> 102 ms）；
  - 逐通道斜率在 [-2, 2) 内的 int8 PReLU，放在卷积的 BN 阶段（斜率 round(a * 2^14) 以 int16 从内存读取），逐位精确，在真实图像上也是如此。斜率在 [0, 1) 之外时，BS 阶段先从负值上去掉斜率的 2^14，再由 BN 相乘，与厂商运行时的做法相同：它用逐通道乘数把累加器放大到每个输出量化步长 2^L 个单位，负值再多移 14 位，最后由输出转换器去掉 2^L。若先乘后移位，负斜率乘负值会饱和；
  - pixel shuffle（`DepthToSpace`）拆成两个各沿一个轴、权重为 0 / 1 的转置卷积：先沿行，再沿列（行方向步长为 1 的反卷积现在也能运行）。一个 4 x 4 反卷积的开销相当于在其输出上做一次卷积，因此拆开后的两半只需其 1/8 的时间。4 倍或 8 倍的最近邻 Resize 拆成一串 2x 的（PP-OCRv6 检测器中 FPN 的：85 -> 75 ms）；
  - AveragePool 实现为 depthwise 卷积；窗口平铺特征图且步长超过 7 的拆成两个（PP-LiteSeg 的 8 x 8：先 4 x 4，再 2 x 2）；在 16 x 16 及以下特征图上、窗口放不进缓冲区的全局平均，经由 4 x 4 均值逐级完成（PP-LiteSeg 的 1024 通道）。不计入窗口所及填充的 AveragePool（PP-LiteSeg 的 3 x 3，步长 2）对每个输出行和列各取一个因子，行为 kh 除以计入的行数，列为 kw 除以计入的列数（`Conv2dDesc::row_scale` / `col_scale`）：在因子变化处拆分任务，每个任务读取自己的逐通道乘数。PP-LiteSeg 的骨干网络和池化金字塔都在 NPU 上运行：加上下文的 CPU 改动，62 -> 19 ms，与浮点对比余弦 0.99622（之前 0.99611）；
  - int8 中，单独出现的逐通道或标量缩放及其后所加的常数（PP-LCNetV3 的可学习仿射块，w x + b），当其输入由 NPU 算子产生、输出也由 NPU 算子读取时，作为一个 depthwise 1 x 1 卷积运行：CPU 往返也是在同样的两处量化，所以结果完全相同，只是省去了两次转换。PP-OCRv4 / v5 的检测器：70 -> 41 ms。偏置校正（`--calib-method mse --bias-correct 8`）在一张图上提高了它们的余弦（0.987 -> 0.994 和 0.934 -> 0.980），但没有采用：在不属于任何校准集的含文字 COCO 图像上，它们的文字区域与浮点结果的重叠度，v4 没有变化（150 张图，+0.013，95 % 区间 -0.032 到 0.056），v5 则下降（200 张图，0.392 -> 0.341，-0.087 到 -0.016）。Real-ESRGAN 采用了它（0.99836 -> 0.99924；在 40 张这样的图像中 40 张都更接近浮点）；YOLO26n-obb 和 PP-OCRv6 的检测器用了它反而变差，保留原来的范围。偏置校正并非对所有模型都安全：用了它，YOLOv8n 的 AP 从 0.406 降到 0.301，YOLO26n 从 0.430 降到 0.419，所以所有 YOLO 构建都不用它。YOLO26 的 int8 构建只采用 MSE 范围（偏置校正对它们有损）：与浮点对比最差的输出，YOLO26n 0.900 -> 0.938，pose 0.978 -> 0.992，seg 0.561 -> 0.585，语义分割 0.9963 -> 0.9989。这些是各自在一个样本（即挑选这些设置时所用的那个样本）上的余弦，不是任务在测试集上的精度。在不属于任何校准集的 471 张 COCO val2017 图像上，全部使用同一流水线，box AP 依次为 int8 / librknnrt 的 int8 / 浮点：YOLOv8n 0.408 / 0.409 / 0.411，YOLO11n 0.428 / 0.428 / 0.436，YOLO26n 0.428 / 0.428 / 0.440。YOLO26n 的 MSE 范围使其 AP 变化 0.001（95 % 区间 -0.007 到 0.007）：余弦上的提升并不等于精度上的提升；
  - int8 中，hard swish 之后的 w x + b（PP-LCNetV3 的可学习仿射块）放进激活的输出转换器，一次量化代替两次（`Conv2dDesc::post_mul` / `post_add`）。转换器的偏移只能是整数个量化步长；b 因此损失的部分是一个已知常数，从读取该张量的卷积的偏置中扣除。PP-OCRv4 / v5 的检测器：38 -> 33 ms，并且更接近浮点：在不属于任何校准集的含文字 COCO 图像上，它们的文字区域与浮点的重叠度为 0.80（之前 0.67；288 张图，+0.10 到 +0.16）和 0.51（0.40；378 张图，+0.09 到 +0.14），这组图像没有用于挑选任何设置。不对这个常数做偏置校正的话，它们没有改善（v5 下降 0.003）；
  - 单输入通道的 int8 卷积（按两个通道处理，第二个通道权重为零：单通道张量反正也要占满一个 16 通道的 atom），squeeze-and-excitation 的门控除外，因为那样 CPU 上的乘积拿到的会是 int8 的 sigmoid（OSNet x0.25 中：余弦相差 0.0009）；
  - fp16 中，4 x 4 级联无法整除的任意尺寸特征图（12 x 80、3 x 80）的均值，分解为相等分块的逐级均值，每个轴取自己的 2 到 7 之间的因子：PP-OCRv6 的 medium 识别器 41-45 -> 22-23 ms。它在 99.88 % 的步上选出与浮点相同的类别（之前 99.92 %；60 张图）。int8 中不这样做：每一级都会重新量化，PP-OCRv6 的检测器当时因此在测试页上得到了不同的文字；
  - 归一化结果被多个仿射读取的 LayerNorm（Depth-Anything 为其 head 引出的分支：某个 block 的 norm1 和共享的最终 norm），拆成每个仿射一个 LayerNorm，各自带自己的 gamma 和 beta 在 NPU 上运行；Relu(Relu(x)) 合并为一个。Depth-Anything（308）：CPU 节点 71 -> 55；
  - int8 中，偶数倍的 half-pixel 线性 Resize 拆成一次最近邻 Resize，再沿列、沿行各做一次 depthwise [1/2, 1, ..., 1, 1/2] / s 滤波，首尾 s / 2 行和列另乘一个因子（它们读到了填充）：结果精确（`RNPU_BILINEAR=0` 让它们留在 CPU 上）。模型输出处的这类 Resize 除外：CPU 自己做缩放比转换 int8 结果的开销更小；
  - 两个 NPU 张量的 int8 逐元素最大值（用 EW ALU）和乘积（用 EW 乘法器，各输入按其整数值）；
  - PP-LiteSeg 的融合块：通道均值实现为权重 1 / C 的 1 x 1 卷积；通道最大值先按 16 通道对齐、对半取最大值直到剩 16 个通道，再做四轮与一个副本取最大值，副本的通道由 0 / 1 卷积置换（通道 c 取 c ^ s）；四个单通道图上的卷积实现为四个卷积求和；门控实现为 C 个输出的卷积，权重重复，1 - gate 则是同一卷积取负（sigmoid(-z) = 1 - sigmoid(z)）。PP-LiteSeg 作为一个 NPU 段运行，输出的 x8 缩放在 CPU 上：19 -> 17 ms（20 次取最好），与浮点对比余弦 0.99615；
    Real-ESRGAN 在 int8 下也完全在 NPU 上运行：单核 197 -> 34 ms，三核 19 ms，与浮点对比余弦 0.99836（PReLU 和尾部在 CPU 上时为 0.99783）；fp16 61 -> 56 ms；
  - squeeze-and-excitation 块（EdgeSAM 的 RepViT）：大于 16 x 16 的特征图上的均值，逐级做 4 x 4 均值（depthwise，步长 4）直到只剩一个窗口；x 逐通道乘以其门控，作为一个 DPU 任务，其 BN 阶段从门控所在的张量读取门控值（`DpuOpDesc::bn_mul_operand`、`DpuOp::bindChannelOperand`）。在两个空间轴上的 ReduceMean 视为全局平均池化。EdgeSAM 的编码器从 59 个段中的 183 个 CPU 节点降到 2 个段中的 9 个；
  - 把只被它读取的 CPU 张量转置成 token 的操作（EdgeSAM 的解码器把图像嵌入 [1, C, H, W] 当作 [1, HW, C] 使用）没有开销：张量原样送上 NPU；
  - 输出超出 fp16 查找表所能容纳范围的 GELU、SiLU、Mish 或 HardSwish（NeuFlow 的 MLP，数值达数百），实现为 x 乘以其门控：门控以 1 为界，由一个恒等 depthwise 卷积的查找表得出，再在 DPU 上乘以 x，按真实单位计算；
  - batch 上的 fp16 算子展开现在也覆盖乘常量权重的 MatMul 和保持 batch 为第一个轴的 Reshape，因此 NeuFlow 的交叉注意力 MLP 按帧在 NPU 上运行；
  - 通道在前的张量上的逐像素掩码（[1, C, T] 乘 [1, 1, T]），与逐 token 的掩码一样；token 张量乘以或加上每个特征一个的常数；同一 token 张量两种形状之间（[M, K] 与 [1, M, K]）的 Reshape 没有开销；
  - 直接作用于图像的 ViT patch embedding（kernel == stride，超过 NPU 的步长上限 7：Depth-Anything 的 14x14）：先由 space-to-depth stem 做 2x2 拷贝成 12 个通道，再做权重重排过的 7x7 步长 7 卷积。

  乘以全 1 常量和加上全 0 常量的操作（定长导出模型中的掩码）会被折叠掉。

  以低于 opset 17 导出的 LayerNorm（求均值、相减、平方、求均值、相加、开方、除以或乘以其倒数、缩放、平移）合并为一个 LayerNormalization。作用在 `[1, C, L]` 或 `[1, C, H, W]` 通道上的 LayerNorm（EdgeSAM 的 LayerNorm2d、Matcha 的编码器）变为夹在两个转置之间的 LayerNormalization，这两个转置在 NPU 上没有开销：`[1, H, W, C]` 和 `[1, C, H, W]` 是同一个 NPU 张量。

  新的层选项：fp16 卷积可在其 EW 阶段加上或乘以第二个张量（`Conv2dDesc::add`、`add_mul`），可用 bf16 运行（`Conv2dDesc::bf16`），或每个像素读取一个打包的 fp16 值（`Conv2dDesc::packed_input`）；`DpuOp` 运行逐寄存器配置的 DPU 阶段（包括跨通道归约），在 int8 和 fp16 之间转换（`DpuOpDesc::int8_in`、`int8_out`），并乘以从内存读取的逐通道值（`DpuOpDesc::bn_mul_pc`）；`Activation::kExp`。

  token 序列 `[..., M, K]` 在 NPU 上是 M 个像素、K 个通道。它与 CPU 之间的转换不需要转置，`[1, M, K]` 与 `[1, K, M]` 之间的 `Transpose` 没有开销。

  运行期间，CPU 工作移到大核上，空闲的工作线程自旋等待。否则在 `schedutil` 下，CPU 算子之间等待 NPU 的间隙会让这些工作落到降了频的慢核上。`RCDL_NPU_SPIN=0` 和 `RCDL_NPU_BIG_CORES=0` 可以关闭这两项。

  注意力的 K 和 V（其乘积的运行时权重）从 CPU 副本一次性直接写成 NPU 的权重布局，在所有核上并行完成（`Conv2d::weightOrder16`、`weights16`、`syncWeights`；运行时偏置：`biasesF32`、`syncBiases`）。以前要先转换一次，再在单个线程上重排。这次重排在单核下占 Paraformer 编码器 508 ms 中的 116 ms，现在是 24 ms。性能剖析（`npu_run --profile-all`）会把它单列一行。

  CPU 回退也更快了。通道张量在 CPU 的浮点布局与 NPU 的 int8 或 fp16 布局之间的转换在所有核上运行，每次转置一块像素（NEON）：PP-OCRv4 的检测器 33.5 -> 25.5 ms，v5 的 34.6 -> 25.6，v6 的 72.7 -> 70.6，Depth-Anything（308）115.4 -> 110.9，YOLOP int8 104.5 -> 102.2、fp16 117.8 -> 114.4，NeuFlow 347.5 -> 331.2（RK3588S，单核，schedutil；交替运行五轮、每轮 20 次，取中位数）。token（行）布局的转换同样按 32 个 token 一块进行，softmax 也按其轴上的每一行拆分，而不只是按外层的块（NeuFlow 上采样中的 softmax 以前只在一个核上跑）。最后一个轴发生变化的转置按 16 x 16 的块进行（EdgeSAM 的 4096 x 256：7.9 ms -> 0.9）。归约、全局池化、切片和其余转置按输出拆分（每个输出仍按顺序累加其输入），作为多通道图像输入的嵌入按块做归一化，Reshape 与其输入共享存储。以上所有改动的输出都逐字节相同。合在一起，与改动前的运行时相比，交替运行五轮（单核，schedutil）：EdgeSAM 的解码器 75.8 -> 47.5 ms、编码器 172.5 -> 164.9，PP-OCRv6 的检测器 71.6 -> 57.6，NeuFlow 320 -> 269，Depth-Anything（518）540 -> 515、（308）110.6 -> 102.9，Matcha 79.7 -> 76.2；Paraformer 编码器和 Vocos 看不出可分辨的变化。并行任务按每个工作线程四块切分，工作线程做完一块就领下一块：慢核（A55，或调频策略尚未升频的 A76）领得少些。线性 Resize 分两遍完成（先沿行，再沿列），完全落在特征图内部的池化窗口跳过边界检查（PP-LiteSeg 的 x8 输出 12.5 -> 3.5 ms，其 3 x 3 池化 9.7 -> 4-5 ms）。逐元素算子在所有核上运行（按行广播的，每块从自己的那一行开始），块只有几个值的 Concat 或 Split（NeuFlow 的坐标：每行一个值，248K 行）改用循环拷贝，而不是每块调用一次，同样在所有核上运行。

  NeuFlow 两帧之间的交叉注意力是两个带 batch 的张量的 MatMul，现在按帧展开并在 NPU 上运行（单核 339 -> 328 ms，三核 248 -> 233 ms）。在 20 对 COCO 图像（每对为一张图及其平移）上，其 fp16 构建与浮点相差 0.003 像素（端点误差；最大 0.013）。

  fp16 的语音、光流和分割模型用真实输入编译（在真实音频、文本和图像上跑一遍它们的流水线），而不是随机输入：查找表的输出量化步长，以及哪些部分因 fp16 的范围而留在 CPU 上，都取决于样本的取值。在一段真实语音上，Paraformer 编码器中有四个注意力超过 32768，留在 CPU 上；用随机输入时它们看起来是安全的。

  板上实测，`schedutil` 调频策略下：
  - ArcFace 从 310 ms 降到 63 ms；
  - YOLOP fp16 从 1.2 s 降到 0.12 s，int8 从 650 ms 降到 110 ms；
  - SigLIP 从 1.5 s 降到 NPU 单核 0.12 s、三核 0.076 s（librknnrt 的构建：0.18 s 和 0.12 s）；
  - EdgeSAM 的编码器耗时 0.175 s，解码器从 0.66 s 降到 0.077 s，Paraformer 的解码器从 0.49 s 降到 0.063 s（三核 0.047 s），在一段真实语音上与浮点对比余弦 0.999998；
  - NeuFlow 从 1.39 s 降到 0.33 s；
  - Depth-Anything（308x308，int8，`--int8-linear`）单核从 3.3 s 降到 0.125 s，与浮点对比余弦 0.9998（librknnrt 的构建：0.995）；
  - Paraformer 的编码器（400 帧）从 4.6 s 降到单核 0.44 s、三核 0.29 s（librknnrt 的构建：0.46 s 和 0.40 s）；
  - Matcha 的解码器（512 帧）从 4.1 s 降到 0.088 s，与浮点对比余弦 1.000000，其编码器耗时 15 ms；Vocos 23 ms；
  - Real-ESRGAN fp16 现在只需一次 NPU 提交。
- **修复：缩放后超出 int32 的浮点值被量化到相反的一端**（一个极大的正值变成 -128），出现在开放后端为 NPU 转换张量的地方：现在会饱和。
- **修复：开放后端的 CPU 线程池一次只能接一个任务，却没有说明**。第二个线程在已有任务运行时提交的任务会让线程池的工作线程崩溃（异步视频流水线的各个阶段，在其张量转换交给线程池之后就会遇到）。现在发现线程池正忙的调用方会在自己的线程上运行任务。
- **修复：开放 NPU 后端中跨整个输入宽度、写出较少输出列的卷积**（每列一个因子的列带）在每行末尾没有跳过任何输出列。
- **修复：输出通道数为奇数的开放 NPU 后端反卷积**。NPU 的 DECONV 模式会把它们写错（3 和 7 会写错；4、6、8、12、16、20 和 24 都精确，int8 和 fp16 皆然）。`Conv2d` 补一个全零通道，它落在同一个输出 atom 的填充里。
- **开放 NPU 后端：图像输入经 Engine 零拷贝。**
  `Engine::inputFd()` 返回 `.rnpu` 模型图像输入的 dma-buf，
  RGA 由此可以把一帧直接写进 NPU 读取的内存。

- **开放 NPU 后端：编译器的量化优于 min / max。**
  以下都是编译期选项，按模型选用：
  - `--calib-method mse` 把每个激活的范围设为其直方图上 uint8 量化误差最小的那个范围。
  - `--bias-correct N` 逐通道消除量化给每个卷积输出带来的平均误差：
    1. 在 onnxruntime 中模拟规划好的 int8 网络。NPU 以 int8 保存的每个张量都按其
       scale 和零点做伪量化，每个 NPU 卷积都使用它的 int8 权重。
    2. 在 N 个校准输入上逐通道测量每个卷积的平均输出误差，并从偏置中减去。
    3. 逐层进行：测量每一层深度的卷积时，它之前的卷积都已校正。
       一次性全部校正会发散。
  - `--sensitivity N` 按「把每个 NPU 算子保留为浮点能带来多少收益」给它们排序。

  板上，PP-OCRv5 文字检测模型与浮点模型的余弦从 0.934 提升到 0.980
  （librknnrt 的构建：0.905）。RetinaFace 从 0.986 提升到 0.989，它在一个难判的误检候选上的
  分数现在与浮点模型一致，并重新以 int8 发布：每帧 3.1 ms，而它此前所需的 fp16 构建要
  17 ms。`docs/OPEN_NPU.md` 介绍了该后端的架构、编译器及其量化选项、调试方法、
  实测的硬件规律，以及如何扩展它。
- **开放 NPU 后端：注册表中的每个模型都能不依赖 librknnrt 运行。**
  `scripts/fetch_models.sh` 列出的全部 47 个模型都能用 `scripts/rnpu` 编译，
  并在开放后端上通过 `Engine` 运行（`RCDL_OPEN_NPU=1` 会把每个 `.rknn` 换成它旁边的
  `.rnpu`）：int8 的检测、分割、姿态、OCR 和超分模型，fp16 模型，
  ViT / SAM / SigLIP / Depth-Anything 这些 transformer，NeuFlow，以及每一个语音图。
  在相同输入上，每个模型与浮点模型的接近程度都不逊于 librknnrt 自己的构建
  （fp16 和 CPU 图的余弦在 0.9999 或以上；举例来说，YOLOP int8 的可行驶区域掩码为 0.9952，
  librknnrt 为 0.9932）。
  在一块 RK3588S 板子上（厂商内核 6.1.118，rknpu 0.9.8），整套板上测试集在开放后端上
  与在 librknnrt 2.3.2 上一样全部通过：两种方式都是 746 个通过、8 个跳过。
  int8 构建无法与浮点模型吻合时，就把模型构建为 fp16，或把该层留在 CPU 上。
  为此做了这些工作：
  - 通道多到一行放不进一条卷积缓冲区行（2048 个 64 字节条目：1024 通道、宽 80 的 1x1）
    的 fp16 卷积，现在像厂商运行时那样按列带运行；此前它们会不报错地算错。
  - 经卷积缓冲区流式加载的权重不再在三个核之间共享（此前结果每次运行都不一样）。
  - 输入超过 52 行的任务（窄的 16 通道特征图一个 bank 能放 64 行）会让卷积缓冲区的行环
    （FEATURE_GRAINS）回绕：它最初几行输出出错，且每次运行错得不同。现在这个环容纳
    任务的行与卷积核的行，与厂商运行时的设置一致。
  - 步长为 1、大于 5x5 的最大池化编译成若干 5x5 池化的级联，结果完全相等
    （YOLOP 的 13x13 池化曾让 NPU 卡死）。
  - int8 LeakyReLU 改为在 DPU 的 BN 阶段以 PReLU 运行，逐位精确，取代查找表。
  - 内存：CPU 张量按生命周期共用一块 arena，常量留在文件中原本的位置
    （Paraformer 编码器加载时的内存从 3.4 GB 降到 0.6 GB）；一层只有在以未绑定方式运行时
    才分配自己的缓冲区（一个 640x640 的层曾占着 13-50 MB 从未使用的 NPU 内存）。
  - 编译器新增 `--equalize`（跨层均衡）、`--float-outputs`，支持多输入模型的 `.npz` 样本，
    并把样本使其超过 fp16 范围一半的 fp16 张量留在 CPU 上。
  - `Engine` 与 librknnrt 一样，把 int8 模型的浮点输入呈现为 uint8（除非该输入列在
    `float_inputs` 中），并按 ONNX 模型中的名字给输入命名。
  - 调试：`RCDL_NPU_POISON=1` 在每次运行前用 NaN 填满 CPU arena，并指出第一个读取了
    从未写入过的数据的算子。
- **开放 NPU 后端：任意 ONNX 模型，由 RCDL 自己的编译器编译，
  作为由 NPU 段和 CPU 算子组成的图运行。** `scripts/rnpu`
  （`PYTHONPATH=scripts python3 -m rnpu model.onnx out.rnpu ...`）固定输入形状，
  在 onnxruntime 中把模型运行一次以得知每个张量的形状，折叠所有因静态形状而成为常量的部分
  （Shape 及其下游的一切，BatchNormalization 折进它前面的卷积），并放置每个算子：
  能在 NPU 上运行的以 int8 放在 NPU 上（融合了 ReLU、sigmoid、SiLU 和残差加法的卷积，
  最大池化，全局平均池化，加法，最近邻 x2 上采样，以及作为同一缓冲区视图的沿通道拼接和拆分），
  否则以 float32 放在 CPU 上，并在两者交界处转换张量。输入约定与 rknn-toolkit2 相同
  （图像输入以 NHWC 送入，u8 或 float32，mean / std 在模型内部），因此编译出的模型
  可以替代它的 `.rknn`。量化来自模型的 QDQ 节点（onnxruntime 的静态量化；其量化器
  折进零点的 ReLU 会被放回），或来自 RCDL 自己在一组图像上的校准（min / max 或 percentile）。
  `rcdl::npu::Model`（`include/rcdl/npu/model.h`）加载编译结果（`.rnpu` 格式 3），
  所有形状都是静态的，CPU 算子（`src/npu/cpu_ops.cc`：约 80 个 ONNX 算子，
  带广播的逐元素运算、归约、softmax、归一化、基于分块多线程 GEMM 的
  MatMul / Gemm / Conv / ConvTranspose、池化、数据搬移类算子、Resize、GridSample、
  LSTM / GRU）在加载时一次性构建。
  `examples/npu_run` 在 `.npy` 输入上运行一个模型，`python3 -m rnpu.check`
  把它与 onnxruntime 对比。板上实测（RK3588S，BSP 内核 6.1.118，rknpu 0.9.8）：
  只为 CPU 编译的 ResNet-18、Real-ESRGAN Compact、OSNet 和 Depth-Anything-V2-Small
  复现了 onnxruntime 的结果（余弦 1.000000）；编译为 int8 时，ResNet-18 作为一次
  NPU 提交运行，YOLOv8n 作为三次，两者与浮点模型的余弦都处于 int8 应有的水平
  （0.9995；各输出 0.983 到 0.9997）。
- **开放 NPU 后端第一步（实验性）：不依赖 librknnrt，在 RK3588 NPU 上运行一个量化卷积。**
  `rcdl::npu::Device` / `Buffer` 直接与 rknpu DRM 驱动交互（分配、cache 同步、任务提交）；
  `rcdl::npu::Conv2d` 把一个逐张量量化的 uint8 卷积（任意卷积核尺寸、步长、填充、
  depthwise、不是 16 或 32 倍数的通道数、需要多个任务的输入）编译成 NPU 寄存器命令并运行。
  分块、权重打包和寄存器序列移植自 Mesa 的 rocket 驱动（MIT；版权声明见
  `src/npu/conv.cc` 和寄存器数据库 `src/npu/registers.xml`）；`scripts/gen_npu_regs.py`
  从该数据库生成 `src/npu/regs.h`。`examples/npu_conv_probe` 对照 CPU 参考检查 21 种形状，
  最大到 YOLOv8n 640×640 的第一层：每个输出字节都等于硬件所设定的重量化结果
  （半值向上舍入），在全部三个核上都如此，与 librknnrt 在同一进程或另一进程中同时运行时
  也如此。配置时加 `-DRCDL_NPU_ONLY=ON` 可以只构建这一部分，不需要 librknnrt、RGA、MPP
  或 Python。尚未接入 `Engine` 或流水线。
- **开放 NPU 后端：第一层直接读取图像。**
  `Conv2dDesc::pixels`（`PixelInput`）让卷积读取交错排列的 8 位像素（RGB888、RGBA8888
  或 RGBX8888，行间距为任意整数个像素），并在 NPU 的输入转换器中做逐通道归一化
  `(x - mean) / std`，与厂商运行时给模型第一层送数据的方式相同：CPU 不必把图像过一遍，
  在 YOLOv8n 640×640 的 stem 上，NPU 时间比把三个通道填充到十六个约减少一半。
  `Buffer::import()` / `Buffer::exportFd()` 以 dma-buf 在 NPU 和其他设备之间传递帧，
  `Conv2d::bindInput()` 让已编译的卷积原地改为指向其中一个。
  `examples/npu_rga_probe` 在主线内核上运行这条链路：V4L2 RGA 驱动把一帧 NV12
  转换进 NPU 导出的内存，NPU 第一层的输出与基于 RGA 所写内容的 CPU 参考逐位精确一致。
  `scripts/npu_regcmd_decode.py` 把寄存器命令转储翻译成寄存器名和字段名，并能比较两份转储。
- **开放 NPU 后端在厂商内核上运行。** 在一块使用厂商 BSP 内核（rknpu 0.9.8）的 RK3588S
  板子上，`npu_conv_probe` 的全部 32 个用例在三个核上都通过，包括另一个进程中 librknnrt
  正在三个核上运行检测模型的时候。该驱动能导入 dma-heap 缓冲区（`system`、`system-dma32`、
  无 cache 的各个 heap、`cma`），所以 NPU 能原地读取 RGA 或解码器写好的帧。probe 的
  `dmabuf` 用例现在依次从 dma-heap（`--heap`，默认 `system`）、udmabuf、NPU 导出的缓冲区
  获取帧，并说明实际用的是哪一种。`examples/npu_rga_probe` 新增 librga 后端
  （`--rga librga`，存在 `/dev/rga` 时为默认）和 `--frame import|export`。librga 把一帧
  1280×720 NV12 转换成 640×640 的 RGB888 或 RGBX 缓冲区，该缓冲区由 NPU 导入或由 NPU
  导出，两种方式下第一层输出都与 CPU 参考逐位精确一致。NPU 时钟固定在 800 MHz 时，
  像素输入的 640×640 stem 约需 1.38 ms NPU 时间，librknnrt 2.3.2 运行同一层需要 1.56 ms。
- **开放 NPU 后端：构成 ResNet18 的那些卷积。** 大于卷积缓冲区的权重以流式方式穿过它，
  3×3 512→512 层的 2.36 MB 权重就需要这样。输入可以只有一行，因此分类器作为 1×1 卷积
  运行，全局平均池化作为 7×7 depthwise 卷积运行。权重可以逐输出通道量化
  （`Conv2dDesc::weight_scales`、`weight_zero_points`）。ReLU 可以融合进卷积，
  原地读取另一个张量的残差加法（`Conv2dDesc::add`，Conv + Add + ReLU）也可以。
  `Conv2d::bindOutput()` 和 `bindAddend()` 让张量在层与层之间一直留在 NPU 内存中。
  `npu_conv_probe` 检查 59 个用例，在三个核上都逐位精确。硬件在逐通道乘法器和输出转换器中
  半值向上舍入，在加数的转换器中半值取偶。
- **开放 NPU 后端：最大池化，以及整个网络一次提交。**
  `rcdl::npu::Pool2d` 在 NPU 的池化单元（PPU）上运行最大池化。与 ONNX 一样，填充不参与
  取最大值。`rcdl::npu::Program` 把任意多层的任务（`Conv2d::commands()`、
  `Pool2d::commands()`）串成一次 NPU 提交，所有张量都留在 NPU 内存中，与厂商运行时
  运行网络的方式相同。`examples/npu_layer_probe` 检查五种池化形状和一条七层的
  ResNet 式链路：像素输入的第一层、一个最大池化、一个 basic block，以及一个由 shortcut
  承担加法的下采样 block。它在三个核上每一层都逐位精确。
- **开放 NPU 后端：ResNet18 端到端，不依赖 librknnrt。**
  - `scripts/npu_compile.py` 把 QDQ ONNX 模型（即 onnxruntime 静态量化写出的形式）
    编译成 `.rnpu` 文件。它融合 Conv + ReLU 和 Conv + Add + ReLU，把输入归一化折进
    像素输入的第一层，并把全局平均池化和 Gemm 映射为卷积。
  - `rcdl::npu::Network` 加载该文件，把整个网络作为一次 NPU 提交运行，所有张量都留在
    NPU 内存中。
  - `examples/npu_classify` 对一个文件中的图像运行它。
  - `model_zoo/npu_open/` 存放 ResNet18 的导出、量化和评估脚本。

  在 3,925 张 Imagenette 验证图像上（1000 类 ImageNet），ResNet18 int8 的 top-1 为
  78.19%，浮点模型为 77.99%，librknnrt 2.3.2 在同一 ONNX 上为 77.76%。NPU 时间每张
  3.94 ms，librknnrt 为 3.90 ms（NPU 1 GHz）。
- **开放 NPU 后端：ResNet18 3.14 ms，比 librknnrt 少 20%。** 对卷积核为 5 或更大、
  步长为 2 的第一层，编译器改为先对图像做一次 2×2 space-to-depth 复制（3 → 12 通道），
  再接一个步长 1 的卷积，算出的整数完全相同：ResNet18 的 logits 在每张验证图像上都
  逐位相同。图像的 3 个通道只占卷积引擎每个像素读取的 16 个 lane 中的 3 个；12 个通道
  能占满其中大部分，第一层从 1.31 ms 降到 0.64 ms。`--no-stem-s2d` 保留原来的层。
  填充与卷积核一样高的卷积，不再丢失其后面的行任务。
- **开放 NPU 后端：最大池化融合进它前面的卷积，ResNet18 2.94 ms
  （比 librknnrt 的 3.90 ms 少 25%）。**
  `Conv2dDesc::max_pool` 在卷积自己的任务中运行池化，处理刚离开 DPU 的输出，因此这个
  输出不会写入内存。只要卷积能放进一个任务，`rcdl::npu::Network` 就会把唯一读取其输出的
  最大池化融合进去（`npu_classify --no-fuse` 让两者保持分开）。DPU 的输出模式是两个使能位：
  一个把输出实时送往池化单元，另一个把它写入内存。在 ResNet18 上，融合后的第一层耗时
  不超过单独的卷积，logits 保持逐位相同。
- **开放 NPU 后端：sigmoid 和 SiLU、逐元素加法、最近邻上采样。**
  `Conv2dDesc::activation` 在 DPU 的查找表中运行 sigmoid 或 SiLU，融合进卷积
  （即厂商运行时的 ConvExSwish）。查找表是 RCDL 自己的，在 [-8, 8] 上采样。
  `Program` 在第一个需要某张表的卷积之前，用一个单独的任务加载它，所有使用同一函数的层
  共用这张表。`rcdl::npu::Add` 原地把两个张量相加（位于激活之后的残差，如 YOLO 的
  C2f bottleneck）。`rcdl::npu::Upsample` 借助 DPU 读 DMA 的反池化把张量放大一倍。
  板上实测：查表插值向下舍入，BN 阶段的乘法半值向上舍入，输出转换器半值取偶，
  这一点只有在数值恰好落在正中时才看得出来。`npu_conv_probe`（65 个用例）和
  `npu_layer_probe`（16 个）在三个核上都逐位精确。
- **开放 NPU 后端：YOLOv8n 端到端，不依赖 librknnrt，精度与 librknnrt 相当，
  耗时比它少 25%。**
  - `scripts/npu_compile.py`（`.rnpu` 格式 2）编译 rknn_model_zoo 导出的 YOLOv8：
    SiLU（Sigmoid + Mul）和 sigmoid 融合进各自的卷积，激活之后的残差加法作为 `Add` 层，
    最近邻上采样，以及 SPPF 的最大池化。Concat 和 Split 没有任何开销：它们的输入和输出
    是同一缓冲区的通道切片，被它们拼接的张量共用一套量化参数。如果这改变了卷积的输入
    scale，就重新量化它的偏置。sigmoid 输出无论校准时见到什么，都保持完整的 [0, 1]
    范围（scale 1/255）。分数求和分支（ReduceSum、Clip）作为 1×1 卷积运行。
  - `rcdl::npu::Network` 能加载有多个输出、且张量是同一缓冲区切片的网络。
    `examples/npu_infer` 写出每张图像的每个输出，并能转储第一张图像的每个张量。
  - 对池化单元来说太宽的步长 1 最大池化（YOLO 在 20×20 特征图上的 5×5）改为以均衡的
    列任务运行，不再让 NPU 卡死。
  - `model_zoo/npu_open/yolov8/` 准备 letterbox 处理后的 COCO 图像，用 onnxruntime 量化
    （percentile 校准），并用 pycocotools 给板子的输出打分。

  在 500 张 COCO val2017 图像上，YOLOv8n 的 mAP50-95 为 0.3998（浮点 0.4001，
  librknnrt 2.3.2 为 0.3941）。它作为一次包含 165 个任务的 NPU 提交运行；librknnrt
  分 50 次提交运行它。每张图像 NPU 时间 12.6 ms，librknnrt 为 16.1–19.3 ms
  （RK3588S，NPU 核 0 运行在 1 GHz，CPU 调频策略 `performance`）。
- **开放 NPU 后端：窄层把两行打包进 32 个通道；YOLOv8n 单核 11.0 ms，三核 4.25 ms。**
  - NPU 一次计算 32 个通道，因此 16 通道输出与 32 通道输出开销相同。以两行为行跨度、
    一行为通道面跨度来读，16 通道张量就是同一段字节里一个高度减半的 32 通道张量。
  - `Conv2dDesc::pack_rows`（默认开启）把输出较窄（16 通道或更少）的卷积，作为在这个
    视图上的等价卷积运行：32 个通道、行数减半、卷积核和步长在竖直方向上更大，权重在构建时
    改写，张量本身不动。窄输入也随之打包。YOLOv8n 的 3×3/2 stem 变成竖直步长为 4 的
    5×3 卷积核；C2f bottleneck 中 16→16 的 3×3 层变成 32→32 的 3×3。
  - DPU 把后 16 个通道写在下一行：面跨度为一行，每行之后留出一行的 notch（间隔）。
  - 卷积引擎以其特征 DMA 的 GROUP_LINE_OFF 模式读取打包后的输入（实测）。默认情况下
    DMA 以四行为一组取行，组内各行必须连续，行跨度是从一组到下一组的步进。在该模式下
    行跨度按单行计，面跨度从第一行的末尾算起。厂商运行时用这个模式读取张量中较窄的窗口。
  - 只打包输入并不划算，所以由输出决定。一个 16→32、步长 2 的 SiLU 层从 694 µs
    变为 712 µs：无论哪种方式，它的瓶颈都是 DPU 输出。
  - `Conv2d` 也支持非方形卷积核，以及横向和纵向不同的步长（`Conv2dDesc::stride_h`）。
  - 在一块 RK3588S 板子上实测（rknpu 0.9.8，NPU 1 GHz，DDR 2112 MHz，CPU 调频策略
    `performance`）：
    - 单核上，YOLOv8n 的 stem 从 1834 µs 降到 1014 µs，每个 16 通道 3×3 层从 440 µs
      降到 241 µs。
    - 整个网络单核从 12.27 ms 降到 11.03 ms，三核从 4.66 ms 降到 4.25 ms。
    - 相同时钟下 librknnrt 2.3.2 需要 16.1–16.7 ms，其三核模式为 16.2–16.4 ms。
  - 输出与普通布局逐位相同：500 张 YOLOv8n 图像，单核和三核均如此。
  - `npu_conv_probe` 把每个打包用例与同一卷积的非打包版本逐字节比较。`--no-pack` 让所有
    用例都以普通方式运行，`npu_infer` 和 `npu_classify` 也接受这个选项。
  - DDR 时钟按需调节，这会让 NPU 时间分散。本日志中更早的数字没有固定 DDR 时钟。
- **开放 NPU 后端：三个 NPU 核在硬件上共享操作数并保持同步；整个网络作为一个作业运行。
  三核上 YOLOv8n 4.7 ms，ResNet18 1.45 ms。**
  - CNA_CONV_CON2 的第 28..30 位（寄存器数据库中标为保留）让核 0 为全部三个核取一个
    操作数（实测）。值 0x20 共享权重：让核 1 和核 2 指向全零权重，它们仍然算得完全正确。
    值 0x50 共享输入。
  - 按行拆分的卷积现在共享权重，按输出通道拆分的卷积共享输入。每个核分到相同数量的
    任务，每个核对每个共享操作数只读一次。
  - 各核的第 k 个共享任务一起运行：在每个核都到达自己的那一个之前，任何核都不会越过它，
    输入读取也包括在内。这道屏障让整个网络能作为三个核的一个作业运行，层与层之间不必回到
    驱动。
  - 无法共享的层在自己的屏障后面等待：每个核上一个很小的共享 1x1 卷积。这包括加法、池化、
    上采样，以及输出无法均分的卷积。带融合加数的卷积也是如此：DPU 的读 DMA 不会在屏障处
    等待，曾出现某个核读到另一个核尚未写好的加数行（此前 ResNet18 上每 1,000 次运行出现
    5 次）。
  - 厂商运行时使用同样的位，拆分规则也相同。它就是这样把 ResNet18 中间的 19 个卷积作为
    一个作业运行的。
  - 在一块 RK3588S 板子上实测（rknpu 0.9.8，NPU 1 GHz，CPU 调频策略 `performance`）：
    - YOLOv8n 从 5.8 ms 降到 4.69–4.80 ms。librknnrt 自己的三核模式需要 16.3 ms。
    - ResNet18 从 1.82 ms 降到 1.44–1.46 ms。librknnrt 自己的三核模式需要 1.93–2.02 ms。
  - 输出与单核逐位相同：500 张 YOLOv8n 图像、3,925 张 ResNet18 图像，以及 4,000 次
    ResNet18 运行和 300 次 YOLOv8n 运行中的每个中间张量。
  - `npu_layer_probe --core 3` 检查两种共享方式和屏障。
  - 卡死的作业可能泄漏驱动的 NPU 地址空间。在故意制造卡死的实验之后，测试板需要重启。
- **开放 NPU 后端：权重较重的卷积按输出通道拆分到各核；ResNet18 三核 1.82 ms，
  与 librknnrt 的 1.79 ms 持平。**
  - 按行拆分时，每个核都要读全部权重。权重比输入大、或输出不足三行的卷积，现在改为给
    每个核分一段连续的完整 32 卷积核组，保持完整高度。ResNet18 的 3x3 512 通道卷积每个从
    249 µs 降到 112 µs，它的分类器在全部三个核上运行。
  - 厂商运行时对 ResNet18 做了同样的选择：layer1 按行，layer3 和 layer4 按输出通道。
  - 输出保持逐位相同，3,925 张 ResNet18 图像和 500 张 YOLOv8n 图像均如此（YOLOv8n 的时间
    不变：5.8 ms）。
- **开放 NPU 后端：每一层都拆分到全部三个 NPU 核；YOLOv8n 5.8 ms，ResNet18 2.25 ms。**
  `kAllCores`（示例中的 `--core 3`）为全部三个核构建一个层、一个 `Program` 或一个 `Network`。
  - 卷积和加法把输出行分成三条带，每个核一条。
  - 最大池化和上采样拆分其 16 通道面。池化单元处理不好比它预期短的带：3x3/2 池化的
    4 行带会让它卡死，7x7 窗口下的 6 行带会写出张量的边界。
  - 每层作为三个核的一个作业运行。`Device::submitAllCores()` 把作业排入队列而不等待，
    驱动只在三个核都完成前一个作业后才启动下一个。因此网络逐层推进而不必回到 CPU，
    调用只等待最后一个作业。
  - 在某一层中没有工作的核运行一个空操作任务。单核作业如果排在三核作业之后，会在那个核
    一空闲时就开始运行。
  - 每个核加载自己的查找表，并重新加载自己的权重。
  - 在一块 RK3588S 板子上（rknpu 0.9.8，NPU 1 GHz，CPU 调频策略 `performance`），
    YOLOv8n 从 12.66 ms 降到 5.81 ms，librknnrt 为 16.1–19.3 ms。librknnrt 自己的三核
    模式运行它需要 16.3 ms，因为它把每个需要加载查找表的卷积都放在一个核上。ResNet18 从
    2.98 ms 降到 2.25 ms：它后部的小层流式加载权重，而每条带都要流式加载全部权重。
  - 输出与单核逐位相同：全部 500 张 YOLOv8n 评估图像，以及全部 3,925 张 ResNet18 图像。
  - 把 77 个作业排入队列需要 CPU 时间。在 `schedutil` 调频策略下，YOLOv8n 每张图像
    需要 8.9 ms。
- **开放 NPU 后端：串联网络的逐层性能剖析。**
  `Network::profileChain()`（`npu_classify --profile-chain N`）测量每一层给整条链增加的
  时间：驱动为第 0..i 层计的时间，减去为第 0..i-1 层计的时间。把每层放进单独的提交来计时
  （`--profile`）会给它算上一次提交和一次查找表加载，这使 YOLOv8n 各层之和为 30.6 ms，
  而整个网络只有 12.6 ms。串联剖析的总和为 12.56 ms。`Program::lastHwUs()` 和
  `Network::lastHwUs()` 给出驱动自己为一次提交计的时间，`npu_infer --repeat` 会打印它。
- **开放 NPU 后端：在提交中途加载查找表会损坏结果。** 此前提交使用驱动的 ping-pong 模式，
  在该模式下命令处理器会在一个任务仍在运行时就取下一个任务。寄存器有两组，所以这对
  寄存器是安全的。加载查找表则不安全：它写入的是表本身，因此会在仍在使用该表的层运行时
  改写它。现在提交像厂商运行时那样不使用 ping-pong，查找表可以在链中任意位置加载。
  实测速度在噪声范围内不变。`npu_layer_probe` 检查切换查找表的链（SiLU、sigmoid、
  再回到 SiLU），与每层单独运行的结果对比。
- **开放 NPU 后端：寄存器列表长度为奇数的串联任务会让其所在的提交卡死。** 前一个任务的
  尾部让命令处理器少取一对寄存器，因此处理器始终到不了该任务的操作使能。现在取的数量
  遵循驱动的公式。
- **`npu_run --profile`** 报告每一步在多次重复（最后 32 次）中的中位数，而不是最后一次
  重复的时间：某一次运行中的某一步可能是很大的离群值（一个 Add 耗时 12 ms，其余几次只要
  0.2 ms）。
- **开放后端的 Engine 分散到 NPU 的各个核上。** 核交给库来决定（`NpuCore.AUTO`）的 Engine
  运行在核 0 上，其他所有 Engine 也一样，不管有多少个：三个 Engine 同时运行时 YOLOv8n
  每秒只有 81 帧，而每个 Engine 各占一个核时是 218 帧。现在 Engine 选择本进程中 Engine
  最少的那个核（第一个仍是核 0），三个 AUTO Engine 达到 216 帧（YOLO11n 69 -> 187，
  ResNet18 341 -> 950；RK3588S，默认调频策略）。
  `Engine.assigned_core` 表明选了哪个核。这一选择在创建 Engine 时做出，并且只在进程内部进行。
- **宽线性层按输入列拆分**（fp16 构建；`RNPU_WIDE=0` 关闭）。1536 列或更宽的层，因为权重
  无法和输入一起放进 NPU 的缓冲区，每处理几个 token 就要把权重重新读一遍；拆成约 512 列
  一组后，各组的权重可以留在缓冲区中，各组结果再相加。单核，RK3588S，固定时钟：
  Paraformer 的编码器 434.8 -> 377.0 ms，解码器 62.9 -> 55.6，SigLIP 124.3 -> 90.9。
  输出与浮点模型的余弦不变（SigLIP 0.999955 -> 0.999951）。
- **开放 NPU 后端：被 onnxsim 写成 Gemm 的线性层，重新成为作用于 token 的线性层**
  （fp16 构建）：激活被融合，宽层的权重被拆分，中间不再经过 CPU。Vocos 从 20.1 降到
  12.6 ms，Matcha 的解码器从 73.7 降到 67.9（RK3588S）。
- **开放 NPU 后端：int8 模型输出处单独存在的激活改在 CPU 上查表**，在其整数传过来时完成，
  不再单独占用一个 NPU 卷积：YOLOP 在 640 x 640 x 2 上的两个 sigmoid 原先各需 13.9 ms，
  总耗时从 94.5 降到 64.1 ms（RK3588S）。
- **开放 NPU 后端：在 int8 构建中，YOLOv5 的 Focus（卷积之前四个间隔为 2 的 Slice 和一个
  Concat）编译成一个步长为 2 的卷积**，因此 NPU 直接读取图像：YOLOP 从 98.1 降到 94.9 ms。
- **开放 NPU 后端：两个 NPU 张量之间的 int8 算子以查找表运行**，每个通道 256 个整数
  （逐通道常量的 Add、BatchNormalization、激活函数），激活之前的偏置也并入该激活的查找表：
  得到相同的整数，由相同的 kernel 计算。PP-OCRv4 和 v5 的检测模型从 23.4 降到 20.6 ms
  （RK3588S）。
- **`RCDL_NPU_KEEP_AWAKE=1`**：模型运行期间，一个空闲优先级的线程让负责 NPU 中断的那个
  CPU 不进入深度空闲状态。包含很多 NPU 段的模型在每段之后都要等一次中断：唤醒词模型
  从 8.6 降到 5.9 ms，OSNet 从 3.9 降到 2.9（中位数，RK3588S，performance 调频策略）。
  默认关闭：模型运行期间它会占用一个 CPU 的空闲时间。
- **开放后端上的 fp16：NPU 没有专门单元的算子，用它已有的单元组合实现。** 空洞卷积和
  分组卷积，步长为 1、2、4、8 的任意卷积核的转置卷积，带填充的平均池化，2 倍线性 Resize，
  edge 和 reflect 模式的 Pad，沿行和列的切片，LRN，两张特征图的 Max 或 Min，Where，Mod，
  归约，Trilu，沿通道的 softmax，查表实现的逐元素函数，等等。只有当 NPU 能承担整个改写、
  且原本在 NPU 上运行的部分没有任何一项移到 CPU 时，才保留这个改写。默认只采用耗时最多比
  CPU 自身算子多十分之一的改写（在边长 40 到 160 像素的特征图上测得，RK3588S）；
  `RNPU_LEGAL=all` 连较慢的也采用，`0` 则一个都不采用。在 463 个随机形状和参数的单算子
  模型（101 种算子）中，默认有 299 个完全在 NPU 上运行且结果正确，用 all 时为 393 个
  （94 种算子）；134 个用例保留在 `tests/test_rnpu_npu_nodes.py` 中。沿通道的 Hardmax、
  ArgMax 和 ArgMin 也在其列（需 `RNPU_LEGAL=all`，平局时取第一个），还有逐步运行的 LSTM
  和 GRU（正向、单序列、无初始状态），以及按常量索引的 GatherElements。
- **开放后端完整运行 ONNX 自身节点测试所覆盖的 172 个算子中的 129 个，以及适用的 1488 个
  测试中的 1307 个**（此前为 91 和 783），使用的是它的 CPU kernel。标准中由其他算子定义的
  算子（Attention、RMSNormalization、RotaryEmbedding、GroupNormalization、各种损失函数……）
  会被展开；新增的有 TopK、ScatterElements、ScatterND、GatherND、OneHot、Einsum、LRN、
  CumProd、Det、ReverseSequence、MaxUnpool、BitShift 和各种按位运算算子、作为独立算子的
  QuantizeLinear 和 DequantizeLinear、整数卷积和整数乘积、三维池化，以及任意多个输入的
  Sum、Max、Min 和 Mean。`tests/test_rnpu_onnx_nodes.py` 确保它们保持通过。
- **什么也不填充的 Pad 被删除，int8 张量之后的逐元素算子改为查表**（开放后端）。torch 导出
  AveragePool 时会带一个不填充任何行列的 Pad：OSNet 有两个，它们在 CPU 上复制数据，并在那里
  切断了 NPU 的段（5.16 -> 2.92 ms，结果逐位相同）。如果某个单输入算子（Sigmoid、
  HardSigmoid……）是唯一读取某个转给 CPU 的 int8 张量的算子，它就变成一张 256 个值的表，
  在张量传过来时查表，结果逐位相同；`RCDL_NPU_NO_TABLE=1` 关闭此功能。
- **注意力的 K 和 V 不经浮点中转即可到达 NPU。** 开放后端原先把它们读成 CPU 上的浮点数
  （从 NPU 的 fp16 转换过来，再转换回去），以便写成卷积的权重。现在只被 NPU 读取的 K 或 V
  直接从 NPU 的张量变成权重，数据逐位相同：八个模型快了 2-9 %（Paraformer 编码器
  359.4 -> 339.8 ms，解码器 56.7 -> 51.8，EdgeSAM 解码器 48.5 -> 44.6，Matcha 编码器
  9.1 -> 8.4；单核，RK3588S，固定时钟），全部 49 个构建的输出逐位不变。
  `RCDL_NPU_NO_DIRECT=1` 关闭此功能。
- **只在负方向上很大的注意力分数在 NPU 上运行**（fp16）。编译器原先把数值超过 32768 的
  张量一律留在 CPU 上；而 -59546 这样的分数，无论具体是多少，都会让对应 key 的概率为零，
  只有很大的正值才会溢出。Paraformer 编码器的 50 层中有 4 层因此把注意力放在 CPU 上：
  379.0 -> 359.4 ms。把输入放大到五倍、输入噪声或常量都不会产生 NaN，余弦也与之前相同。
- `npu_run --profile-segment N`：通过运行 NPU 段的前 k 个算子，得出该段每个算子的时间。
- **YOLO11n 和 YOLO26n 的注意力在 NPU 上运行**（`--int8-linear`）：编译器把 PSA 块改写成
  规划器能接受的 token 注意力（为两个头生成 Q、K、V 的卷积重新排列了通道，使每一项各自
  连续，数值不变）。测试图像（COCO val2017 中的 4,409 张）：AP 不变（yolo11n -0.0001，
  95 % 区间 -0.0009 到 +0.0009；yolo26n +0.0002，-0.0015 到 +0.0016）。单核，五次交替
  运行：18.3 -> 15.6 ms 和 22.6 -> 16.5 ms。
- **`--pc-outputs`：输出只被 CPU 读取的 int8 卷积采用逐通道的步长和零点**，折进通道乘数
  和偏置，并在 CPU 上还原；卷积仍以 int8 在 NPU 上运行。YOLOv8n-pose 使用了它：其关键点
  和框的输出原本共用一个步长。测试图像（4,409 张）：AP 0.4804 -> 0.4924（+0.0120，
  95 % 区间 +0.0100 到 +0.0139），没有可测出的时间开销。
- **YOLOv8n 改由本编译器量化**（percentile 范围，20 张校准图像），不再使用外部 QDQ 模型。
  已经没有从未用过的测试集可用来评估它：在 QDQ 模型校准集之外的 451 张开发图像上，它相对
  该模型的 AP 为 -0.0027（95 % 区间 -0.0070 到 +0.0020）；MSE 范围的构建在 4,235 张这样的
  测试图像上为 -0.0015（-0.0025 到 -0.0004）。
- **开放后端的 ResNet18 改由本编译器量化**（MSE 范围，20 张 ImageNet 校准图像），不再使用
  在 200 张 Imagenette 训练图像上校准的外部 QDQ 模型。在 3,925 张有标注的 Imagenette
  验证图像上（1000 类，最大值并列时由这些类别平分）：top-1 为 78.25 %，QDQ 构建为
  78.22 %（差值 +0.03 个百分点，95 % 区间 -0.24 到 +0.32），浮点 77.99 %，librknnrt
  从同一 ONNX 得到 77.86 %。这么小的差异不算提升。

- **开放 NPU 后端，fp16：由 CPU 运行的大型全连接层以 fp16 读取权重**（加载时转换一次）：
  对只是流式读取权重的层来说，内存流量减半。ArcFace R50（其 25088 -> 512 层，51 MB 的
  fp32 权重）耗时 20.7 ms，原先为 21.6 ms（RK3588S，固定时钟，单核）；它对 150 张人脸的
  嵌入与浮点模型的接近程度不变。`RNPU_W16=0` 保留 fp32 权重。

- **`--int8-gates`：int8 构建中 squeeze-and-excitation 与其门控的乘积在 NPU 上计算**
  （经 fp16 转换再转回），而不是在 CPU 上；适用于特征图足够大、往返一趟的开销超过额外舍入
  代价的场合。PP-OCRv4 检测模型的 RSE 块对最大 96 x 120 x 120 的特征图做门控，它的耗时
  从 20.7 ms 降到 19.5 ms（RK3588S，固定时钟，单核），NPU 段从 18 个减为 9 个；它在 0.3
  阈值下的掩码与默认构建在 99.9 % 的像素上一致，找到的文字区域数量相同。

- **`--lut-once`（fp16）：每次运行只加载一次查找表。** NPU 的查找表一次只能存放一个函数，
  交替使用 hard swish 和 squeeze-and-excitation 门控的模型几乎在每一层之前都要重新加载它。
  启用该选项后，小的 hard sigmoid 不用查找表运行（先在 EW 阶段与 1 取最小值，再经过其 ReLU：
  `Conv2dDesc::add_min`），所有 hard swish 共用同一个表步长。PP-OCR 的 fp16 方向分类器
  从 125 个 NPU 任务减到 103 个，耗时从 0.90 ms 降到 0.86 ms（RK3588S，固定时钟），在全部
  160 张测试图像上预测结果不变。

- **`--npu-until TENSOR`：模型的前段交给 NPU，其余交给 CPU。** 每个 NPU 段都要付出一次提交
  和一次中断的代价；一个流式唤醒词模型的大量小算子把它的 NPU 工作切成了 94 段，比单用 CPU
  运行还慢。把卷积前端放在 NPU、编码器放在 CPU 后，它的耗时从 9.2 ms 降到 4.7 ms
  （RK3588S，固定时钟，单核），输出与浮点模型同样接近。

- **`--int8-se16`：int8 构建中的 squeeze-and-excitation 块在 NPU 上以 fp16 计算。** 块的输入
  在 NPU 上转为 fp16，其均值、门控的两个小卷积和 hard sigmoid 以及乘积都以 fp16 计算，
  结果只量化一次，而此前量化的是 CPU 上的浮点乘积：特征图不再往返 CPU，门控也不再被量化。
  PP-OCRv6 的检测模型在一个 NPU 段中运行，耗时从 55.6 ms 降到 52.8 ms（RK3588S，固定时钟，
  单核）；在 120 张已知文本的合成页面上，它的 F1（0.865）和端到端字符错误率（8.4 %）与
  默认构建一样好。

- **`--fp16-ops N`：int8 构建的混合精度。** 编译器按「给每个卷积一份浮点副本能挽回多少精度」
  对 NPU 的卷积排序（在伪量化模拟中用留一法评估，与 `--sensitivity` 打印的相同），并把排名
  前 N 的卷积在其 int8 输入和输出之间以 fp16 计算：这些卷积不做权重量化、以 fp16 求和，
  它们周围的张量保持原样。

- **开放 NPU 后端：像 rknn-toolkit2 那样裁剪模型，每个输入都按声明使用。** `--inputs` /
  `--outputs` 编译模型中两组张量之间的部分（把解码器的噪声作为输入，取代其
  `RandomNormalLike`；在 TopK 之前截断检测头）；`--plain-inputs` 按模型声明的形式送入
  4-D 的状态和缓存张量；校准列表的一行可以为每个输入各列一个文件。
  `--fix-input NAME=V` 把一个输入固定为常量，例如必须等于填充后尺寸的长度
  （SenseVoice-Small 的长度，其掩码来自 `Range(0, length)`），从而使它产生的形状是静态的。
- **`--gate-step-max STEP`：GELU / SiLU 输出很大时也保持精确。** NPU 的查找表会把插值输出
  截断为整数个步长，而输出达到数百的查找表需要粗步长：这会带来一个偏差，之后的每次求和都会
  把它累加起来。超过 STEP 时，激活改为按 x 乘以其门控来计算（门控是细步长的有界查找表，
  乘法在 DPU 上完成）。MobileSAM 的编码器：与浮点模型的余弦 0.99888 → 0.99991，每个激活
  多两次运算。

- **`AudioTagger`：录音里有什么**（EfficientAT mn10_as，AudioSet 的 527 类：语音、音乐、
  动物、警报……），在开放 NPU 后端上以 fp16 运行，10 s 音频约 17 ms。前端是重写的
  EfficientAT 原版前端（预加重、居中 STFT、Kaldi mel、log），与原实现相差在 2.2e-5 以内；
  16 kHz 音频用加窗 sinc 上采样 2 倍。在 AISHELL-1 第 1 段音频上，它的概率与浮点模型相差在
  0.002 以内（Speech 排第一，0.81）。
- **以米为单位的度量深度**：Depth Anything V2 Metric Small，室内（最远 20 m）和室外（最远
  80 m），在开放 NPU 后端上以 fp16 运行，通过 `depth_estimator(normalize=False)` 使用。
  室外构建在 `bus.jpg` 上与浮点模型的余弦为 0.999999（相对误差中位数 0.09%）。
- **`FaceLiveness`：是真人脸还是照片**？（MiniFASNet V2 和 V1SE，Silent-Face-Anti-Spoofing），
  在开放 NPU 后端上以 fp16 运行，每个模型约 1.2 ms：两个模型分别看到按原实现方式裁剪、
  放大 2.7x / 4.0x 的人脸框，两个活体概率取平均。在 `zidane.jpg` 中的人脸上与浮点模型对比，
  每个概率都相差在 0.004 以内。`FaceRecognizer.run_transform` 在任意仿射裁剪上运行模型。
- **`SpeakerEmbedder`：谁在说话**（CAM++ zh-en，3D-Speaker），在开放 NPU 后端上以 fp16 运行：
  把 16 kHz 音频转为单位长度的 192 维声纹嵌入，用点积比较。窗口为 3 s：较短的音频重复填满
  窗口，较长的音频分窗嵌入后取平均。它对 AISHELL-1 片段的嵌入与浮点模型的余弦为 0.99997；
  用 TTS 的同一个音色合成的两句话彼此得分 0.89，与这些片段的说话人最高只有 0.10。
- **`SenseVoiceAsr`：带语种、情感和音频事件标签的多语种语音识别**（SenseVoice-Small：中文、
  英文、粤语、日语、韩语），在开放 NPU 后端上以 fp16 运行。一个模型，CTC 在 CPU 上：采用
  Paraformer 的前端（fbank、LFR 7/6、CMVN），`language` 和 `itn` 在每次调用时选择，每次调用
  约 10 s 音频（更长的音频先用 VAD 切分）。在 `data/audio` 中的四段 AISHELL-1 音频上，它每个字
  都转写正确（每段约 370 ms）；每一帧的 argmax 都与浮点模型相同。`scripts/sensevoice_mvn.py`
  根据导出的元数据写出 `am.mvn`；`ctc_collapse`、`sentencepiece_text` 和 `sensevoice_tags`
  是其中的纯函数步骤。

- **RCDL 加载时不再需要 librknnrt。** 瑞芯微的运行时在 `.rknn` 模型首次需要时才加载
  （`dlopen`），RCDL 的库和程序都不再依赖它：没有它时，RCDL 照样可以导入，开放 NPU 后端
  照样运行 `.rnpu` 模型，`.rknn` 模型则会失败，并在报错信息中说明需要安装什么。
  `RCDL_RKNNRT` 指定该库的路径。（构建时仍然使用 `rknn_api.h`。）

### 变更
- **版本记录以中文为先。** `CHANGELOG.md` 是中文版，`CHANGELOG.en.md` 是英文版；发布说明
  同时包含两种语言。
- **破坏性变更（C++）：RCDL 的头文件不再包含瑞芯微的 `rknn_api.h`，构建 RCDL 也不再需要它。**
  无论模型由哪个运行时运行，其张量都由 RCDL 自己的 `rcdl::TensorInfo`（`backend/tensor.h`）
  描述；只有构建 `.rknn` 路径（`RCDL_WITH_RKNN`，找到该头文件时开启：`scripts/fetch_sdk.sh`）
  才需要 `rknn_api.h`。没有它时 RCDL 也能完整构建并运行 `.rnpu` 模型，遇到 `.rknn` 模型则
  拒绝运行并说明解决办法。迁移 C++ 代码：
  - `rknn_tensor_attr` → `rcdl::TensorInfo`（字段名相同；`name` 是 `std::string`；
    `shape()` 给出 `dims[0 .. n_dims)`）；
  - `rknn_tensor_type` / `RKNN_TENSOR_UINT8` … → `rcdl::TensorType` /
    `TensorType::Uint8` …；`rknn_tensor_format` / `RKNN_TENSOR_NHWC` … →
    `rcdl::TensorFormat` / `TensorFormat::NHWC` …；
    `RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC` / `_DFP` / `_NONE` →
    `rcdl::QuantType::Affine` / `Dfp` / `None`；`get_format_string()` →
    `rcdl::tensorFormatName()`。数值与 librknnrt 的一致，因此强制类型转换可以双向转换；
  - `Engine::inputAttr()` / `outputAttr()` 返回 `const TensorInfo&`，
    `inputType()` / `outputType()` 返回 `TensorType`，`inputFormat()` 返回
    `TensorFormat`；`Engine::handle()` 是以 `std::uint64_t` 表示的 `rknn_context`
    （`.rnpu` 模型为 0）；
  - `dtypeName()`、`elementSize()`、`dequantizeToFloat()` 和 `quantParams()` 改为接受
    RCDL 的类型；
  - 自己调用 librknnrt 的应用需要自行包含 `rknn_api.h`；RCDL 的 CMake 包不再替你找它。
  Python API 不变。

### 修复
- **对有 4 维输入的模型运行 `python -m rnpu.trace`** 会以 `AttributeError` 中止（它与编译器共用的输入约定要读 `--plain-inputs`，而它没有这个选项）；现在它和编译器一样接受 `--plain-inputs`。
- **按设计含有 `inf` 的模型的 int8 校准。** RT-DETR 用 `inf` 填充被它屏蔽的 anchor；
  percentile 和 mse 方法因此失败（"range not finite"），minmax 则取到无穷大的范围。现在
  范围只在有限值上统计。其他所有构建编译出的字节与之前相同。
- **开放 NPU 后端：转置后进入组归一化的序列。** 在 CPU 上生成、为做组归一化而从 [1, T, C]
  转置为 [1, C, T] 的张量，被当成了同一个按 token 读取的 NPU 张量，而组归一化把它按通道
  读取：结果出错（T 等于 C 时也不会报形状错误）。这里的转置现在保留为真正的转置。
- **开放 NPU 后端：长行上的卷积操作数。** 在单行特征图的列带中，行 notch（超出其 13 位）
  被清零的地方，操作数的面 notch 也随之被清零：从第三组通道开始，操作数从错误的列读取
  （帧掩码乘以 32 个及以上通道、12000 个及以上位置的数据时）。
- **开放 NPU 后端：对查找表乘积的拆分把其中的整数当成了数值。** 在 fp16 中，sigmoid（或任何
  查找表）写出的是整数乘以其步长，与它的乘积 x sigmoid(x) 也带着这个步长。编译器在给出这些
  步长的 pass 之前就规划了 split、concat、池化、上采样和求和，因此对 x sigmoid(x) 的拆分
  （RF-DETR 的 C2f 块）保留了实际单位，其后的卷积读到的值大了 4096 倍，超出了 fp16 的范围。
  现在在后续 pass 运行完之后，会重新推导它们的单位，直到达到不动点。
- **开放 NPU 后端：经过偏置在前的 Linear 的 batch 留在了 CPU 上。** 2 到 8 的 batch 会展开为
  每个 batch 元素各一份的算子；而 Add(bias, x W)（有些导出就是把常量放在前面来写 Linear
  的）没有被展开，其后的所有内容都在 CPU 上处理整个 batch（RF-DETR 的窗口注意力，4 个窗口：
  在 RK3588 上单核从 290 降到 136 ms，默认调频策略）。
- **开放 NPU 后端，三核：步骤很多的模型会耗尽 NPU 地址。** 每个需要等待前一步的步骤都会
  得到一道由三个新 1 x 1 卷积构成的屏障，每个卷积都有自己的缓冲区（每个占 135 KB 地址）；
  RF-DETR 的 1200 个步骤产生了 14878 个缓冲区，分配因此失败。现在屏障的任务在每个
  program 中只构建一次（690 个缓冲区）。
- **开放 NPU 后端：用 `--plain-inputs` 编译的 4-D 输入被报告为 NHWC。** Engine 把 `.rnpu`
  模型的每个 4-D 输入都标记为 NHWC，因此读取其逻辑形状的任务把 [1, 1, 128, 1000] 的 mel
  输入当成了 [1, 1000, 1, 128]；而且量化模型的 4-D 浮点输入即使不是图像，也被呈现为 uint8。
  按声明送入的输入现在是 NCHW，只有图像才采用 uint8 呈现。
- **开放 NPU 后端：已发布模型中让编译器或运行时出错的图**（现在每个都有与 onnxruntime 对比的
  测试）：
  - 整数张量（token id、TopK 的索引）可能被放在 NPU 上，而 fp16 会把 49406 舍入为 49408：
    它们留在 CPU 上；
  - 按 batch 元素拆分的节点取了常量沿该 batch 维的全部内容（流式编码器的帧计数器 [1..6]）；
    以这种方式拆分的未命名节点名字相同；
  - 沿输入拆分的线性层把 Split 的 sizes 写成了一个输入，而 opset 12 没有这个输入；
  - 检查较慢算子形式时，把 -inf 的注意力掩码转换成了整数；
  - 输入为查找表输出的 LayerNorm，把它当作以查找表单位表示的加数；
  - 窗口没有读到最后几行的池化或卷积，算出了 2^30 个输出行；
  - 行不是整数个 16 字节单元的图像，在填充为 1 的步长 2 卷积下无法被 NPU 的任务读取：
    改由 CPU 转换；
  - 长序列上的 1-D 卷积（wav2vec2 的 64000 列）超出了列带 11 位的输入和输出宽度，以及单行
    输出 13 位的 notch。
- **开放 NPU 后端：最大池化可能让 NPU 卡死，或使它在下一次池化时卡死。** 最后一个窗口没有
  读到输入最后一行的池化，会把这一行留在池化单元里，导致下一个池化超时（80 行上一个步长 2
  的 5x5 池化，之后接一个 3x3 池化）；现在只把窗口能覆盖到的行交给池化单元。步长 2 的池化
  在输出宽度超过 33 到 80 列（取决于卷积核：5x5 为 33，3x3 为 80）时会卡死，2x2 的在 129 列
  时算错：现在把它们拆成不超过 32 列的任务。融合进前面卷积的最大池化，只有在其窗口覆盖到
  每一行和每一列时才会融合。
- **开放 NPU 后端，fp16：由查找表运行、再被卷积读取的算子，在通道很多时会丢失精度**
  （Softsign、Tanh、Sigmoid、Erf：128 个通道上约为输出范围的 0.3%）。查找表的输出以步长为
  单位，读取方把步长折进自己的权重，而 2^-15 的步长会让约 0.1 的权重落入 fp16 的次正规数；
  这样的查找表现在使用 2^-12 的步长，误差大约降为原来的三分之一。
- **开放 NPU 后端，`RNPU_LEGAL=all`：使用 half pixel 坐标的 4 倍或 8 倍线性 Resize 算出了
  不同的结果**（插值核被截短了）。
- **开放 NPU 后端：卷积核与步长为 3、5、6 或 7 的 ConvTranspose 或 DepthToSpace 算出了
  不同的结果。** NPU 的反卷积模式支持步长 2、4 和 8，其他步长一律按 1 处理且不报错：规划器
  把这些交给 CPU，运行时拒绝它们（其中包括 3 倍的 pixel shuffle）。
- **开放 NPU 后端：卷积或线性层按相反方向读取的特征图或 token，对其做 Transpose 时
  在运行时被拒绝。**
- **开放 NPU 后端：对超过 2047 个像素沿通道做的 fp16 softmax 能通过编译，运行时却被拒绝；**
  它现在留在 CPU 上。
- **开放 NPU 后端：不报任何错误却算错的结果。** 标准的测试发现了以下问题：batch 大于 1 的
  4-D 输入只转换了第一张图像；省略了第一个输出的 LSTM、GRU 或 RNN 越界写到了给它的那一个值
  之外；被忽略的属性（IsInf 的方向、ConvTranspose 的输出形状、LSTM 的 peephole 和序列长度、
  SpaceToDepth 的 CRD 模式、Upsample 的 floor、Resize 的抗锯齿、BatchNormalization 的训练
  模式）；整数按浮点做除法；以及单独出现的 QuantizeLinear 或 DequantizeLinear 被当作标记
  而丢弃。现在这些要么正确计算，要么被拒绝。
- **开放 NPU 后端：运行模型会让其他程序没有空间分配大缓冲区。** 一个模型会创建数百个最大
  128 KB 的 NPU 缓冲区，内核会在它们释放后保留其地址以供重用。当大块分配在这些地址之间
  找不到空间时，厂商驱动不会把它们让出来，因此跑过几个语音模型之后，librknnrt 的 NeuFlow
  （497 MB）在重启前都无法加载。现在命令列表之类的缓冲区从共享的 1 MB 块中切分，其他小缓冲区
  则分配得刚好超过上述 128 KB：五个模型共运行 50 次后，地址空间与运行前一样。
- **开放 NPU 后端：CPU 算子工作线程偶发崩溃**（几次完整测试运行中出现一次，发生在文字识别
  模型的 softmax 中）。为某个作业唤醒的工作线程，可能用上一个作业的计数器领取下一个作业的
  一块，并把它计为完成。于是调用方返回了，而此时其他工作线程仍在对它已释放的内存运行它的
  kernel。现在工作线程在线程池的锁内领取分块，而且只为唤醒它的那个作业领取。
- **开放 NPU 后端：通道数不是 16 倍数的张量在 int8 与 fp16 之间转换时，会写出其 fp16 张量的
  边界。** 转换按完整的 int8 面搬移数据（88 个通道按 96 个处理）；现在它的张量也有这么大。
- **开放 NPU 后端：与加数相乘的 fp16 卷积把加数当作单位比例。** 存放查找表整数的加数
  （其单位是 2 的幂）会让乘积偏差同样的倍数。现在它的单位会折进权重。
- **开放 NPU 后端：行不是整数个 16 字节单元的图像，在第一个行任务之后读到的行发生错位**
  （518 个 RGB 像素：每行 1554 字节，第二个任务从第 42 行开始）。任务的输入地址必须 16 字节
  对齐。现在这类图像的行任务从对齐的行开始，若在其上的卷积需要从奇数行开始，则不做行打包。
- **开放 NPU 后端：一个模型只持有几百个 NPU 缓冲区，而不是几千个。** 层的权重、偏置和斜率
  是共享 4 MB 缓冲区的切片，层只有在单独运行时才构建自己的命令链（在模型中由 program 取用
  它的命令）。Paraformer 编码器的 NPU 映射从 4500 个降到 800 个。每个模型有几千个映射时，
  同时加载两条语音流水线会让 NPU 地址空间碎片化到放不下一个 4 MB 缓冲区（`dma map fail`）。
- **开放 NPU 后端：** 沿通道的 int8 ReduceSum 只有在其输出带有量化参数时才放到 NPU 上（作为
  全 1 的 1x1 卷积）：QDQ 模型中未量化的分数求和曾让编译器中止（YOLOv8n 的导出）。
- 一次运行把 CPU 工作绑定到的快核，是容量与最快核相差在四分之一以内的那些核。RK3588S
  启动时两个大核簇的容量可能分别是 1024 和 1002，只取 1024 的核会把五个自旋线程挤到两个核上：
  Paraformer 编码器耗时 1.8 s 而不是 0.78 s。
- **开放 NPU 后端：** 运行时替换权重的卷积，在权重大小不是整数页时会重新分配其权重缓冲区。
  已编译的命令仍指向旧缓冲区，NPU 因此卡死。
- **开放 NPU 后端：** 带 `transB` 的 CPU Gemm 每次运行都用跨步读取来转置权重矩阵。ArcFace
  的 25088 → 512 层耗时 322 ms；现在改为计算各行的点积。

## [0.2.1] - 2026-11-30

### 变更
- **conda 包不再附带 `librknnrt`。** 瑞芯微从 2.5.0 起更改了许可证，新许可证没有明确允许再分发这个库。
  RCDL 现在使用板子镜像自带的 `librknnrt.so`（`/usr/lib`），或你放进环境 `lib` 目录的版本；要求 2.3.2 或更新。
  `import rcdl` 找不到这个库时，会提示去哪里获取。基于 `librcdl` 编译的 C++ 应用还需要瑞芯微的
  `rknn_api.h`：RCDL 的头文件会包含它，以前由 `librknnrt` 包提供。见 `docs/INSTALL.md`。
- **支持 librknnrt 2.5.0。** 整套板上测试集在它上面与在 2.3.2 上一样全部通过
  （RK3588S，驱动 0.9.8，librga 1.10.6），使用的是已发布的模型，这些模型仍是 2.3.2 构建。
  `scripts/fetch_sdk.sh` 现在默认拉取 2.5.0 的头文件。用 rknn-toolkit2 2.5.0 转换 YOLO26 或 YOLOE
  需要关闭一条融合规则；具体写法见 `docs/INSTALL.md`。

### 修复
- **`TextToSpeech` 遇到 NaN 采样点会死循环。** 它缩短停顿时用比较运算查找安静的采样点，
  而 NaN 在两个方向上的比较都不成立，于是永远越不过这个采样点。现在，无法证明安静的采样点一律算作有声。
- **当环境里的 OpenCV 模块比构建时用的少时，`find_package(rcdl)` 无法链接**
  （headless 版 OpenCV：`cannot find -lopencv_cvv`）。现在配置文件会去掉环境中没有的模块。

## [0.2.0] - 2026-11-26

### 新增
- **语音：整条语音链路跑在 NPU 上。** 唤醒词（`KeywordSpotter`，采用 sherpa-onnx 的开放词表 zipformer transducer，
  换一个唤醒词只需一行文本）、语音端点检测（`SileroVad` + `VadSegmenter`）、中文语音识别（`ParaformerAsr`，
  三段式，CIF 在 CPU 上）、用拼音匹配的闭集语音指令（`CommandMatcher`），以及语音合成（`TextToSpeech`：
  Matcha-TTS + `VocosVocoder`），C++ 和 Python 均可用。网络都是 NPU 上的 fp16 构建；Kaldi fbank / LFR / CMVN 前端、
  逆 STFT、关键词搜索、CIF 和 TTS 文本前端在 CPU 上运行，不依赖任何第三方库，而且每一项都由一个不需要模型的测试
  对照 numpy 或 sherpa-onnx 参考实现锁定。`examples/voice_assistant.{py,cc}` 在一段录音上
  （或在它自己合成的一段会话上）跑通「唤醒词 → 聆听 → 识别 → 指令 → 语音回复」整个流程。
  从 BCDL 移植，测试相同；模型注册表、输入和输出见 `docs/MODELS.md`。在 RK3588S 板子上实测：
  唤醒词实时率 0.21，一句话识别 0.76 s，一句话合成实时率 0.27。参考音频的转写结果与 FunASR 完全一致，
  合成出的句子再转写回来与原文相同。
- **`model_zoo/speech/`：八个语音计算图如何为 RK3588 构建**，用 rknn-toolkit2 构建为 fp16。
  其中包括一个固定形状的三段式 Paraformer 导出（CIF 留在 CPU 上），以及在此之上 RK3588 还需要的改图：
  - Matcha 的 `sin²` 折算为 NPU 上的多项式。`Sin` 没有 NPU 内核，18 次 CPU 往返占了解码器一半的时间：
    955 ms 降到 253 ms。
  - 唤醒词编码器的 `Max(constant, x)` 改写为 `Relu`。
  - Paraformer 的残差流按 1/32 缩小后传递。按原始尺度会超出 fp16 的范围，编码器返回 NaN 和空的转写结果，
    且不报任何错误。

  `find_overflow.py` 能在转换前发现最后这一类问题。
- **Hugging Face 上的预编译模型。** 许可证允许再分发的已验证构建都已发布，下载即可加载；每个仓库都带
  model card，写明在板上实测的速度和精度、一段可运行的代码片段，以及无法从文件中读出的解码设置：
  `ruisv/rcdl-yolo`（YOLOv8n、YOLO11n 和 YOLO26n 的检测、分割、姿态、旋转框和分类；AGPL-3.0）、
  `ruisv/rcdl-ppocr`（PP-OCR v4/v5/v6 及其字典）、`ruisv/rcdl-depth-anything-v2-small`、
  `ruisv/rcdl-siglip-b16`、`ruisv/rcdl-xfeat` 和 `ruisv/rcdl-superres`；语音方面有 `ruisv/rcdl-silero-vad`、
  `ruisv/rcdl-paraformer`、`ruisv/rcdl-matcha-tts` 和 `ruisv/rcdl-vocos`。唤醒词模型是唯一没有发布的语音网络：
  上游没有给出它的许可证。
- **`model_zoo/`**：哪些模型已发布、每个已验证模型的许可证允许做什么、其余模型为什么没有发布
  （预训练权重或训练数据带有非商用条款，或上游没有声明许可证），以及各 model card 的源文件。
  `model_zoo/publish_hf.py` 逐个文件上传仓库，并回读核对每个文件的大小和 SHA-256。

### 修复
- **`examples/xfeat_demo` 无法在 OpenCV 5.1 下编译**：5.1 删除了 `cv::Mat_ << a, b, ...` 逗号初始化写法，
  而 5.0 只是把它标为弃用。示例里的合成形变现在逐元素写出，可在 4.x、5.0 和 5.1 上编译。

### 变更
- **`scripts/fetch_models.sh` 从 Hugging Face 下载已发布的构建**，并按注册表里的 SHA-256 逐个校验，
  因此现在不需要转换主机也能用。可以传入文件名只拉取这几个文件，支持 `HF_ENDPOINT`（镜像）和 `RCDL_MODELS`，
  并会报告与已发布构建不一致的本地文件。
- 快速上手先下载模型和测试图片；README、`docs/INSTALL.md`、`docs/MODELS.md` 和 `models/README.md`
  改为指向已发布的模型，不再说仓库不分发任何权重。
- **支持的 SoC 明确为 RK3588 / RK3588S、RK3576 和 RK356x**，即 RKNPU2 运行时支持的平台，
  目前只在 RK3588 / RK3588S 上测试过。预编译模型都是 RK3588 构建；其他 SoC 需要为它编译的 `.rknn` 文件。
- README 按 RCDL 现在的定位来介绍它：面向 RK3588 NPU、覆盖视觉和语音的通用 AI 框架，
  任务表和性能表中加入了语音任务。README 还新增了章节索引、在没有 conda 的板子上（Miniforge）
  和在已有环境中的安装步骤，以及附有 RCDL 交流群的社区交流一节。

## [0.1.1] - 2026-09-20

### 修复
- **走 RGA 的 `letterbox` / `resize` / `cropResize` 写入 YUV 目标时没有用上硬件。** librga 1.10.6
  会拿一个白名单校验*源*缓冲区的色彩空间字段，而 `IM_RGB_TO_YUV_*` 这些值不在白名单里；
  本库又把旧式模式同时写在了两个缓冲区上，所以每个 RGB → NV12 任务都在选核之前就以
  `src unsupported color space mode` 被拒：`PreprocBackend::Rga` 抛出异常，`::Auto` 则不声不响地回退到 CPU。
  现在模式只写在目标缓冲区上，对 YUV → RGB 来说像素完全相同。`cvtColor` 从未受影响——`imcvtcolor()`
  以调用参数的形式接收模式——所以现有的 RGB → NV12 覆盖测试（全部经 `cvt_color` 走 CPU 后端）没能发现这个问题。
  现在由 `test_rga_letterbox_into_nv12` 覆盖，它同时断言 `backend="rga"` 确实运行、`backend="auto"` 不会悄悄降级。

  **这影响已发布的 0.1.0 包**，而且不只是镜像自带 librga 1.10.6 的板子：conda 包自带这个 librga，
  所以不管板子镜像带的是什么，0.1.0 的安装都会遇到它。如果你把 letterbox、resize 或 crop-resize 的结果
  写入 NV12（或任何 YUV）目标，请升级——在默认的 `auto` 后端下症状是静默的：像素正确，速度却是 CPU 的速度。
  `cvtColor` / `cvt_color` 从未受影响。
- `rga_probe` 的第 8 个用例断言 RGB → YUV BT.709 在 RGA3 上能成功，这与 `docs/RGA.md` 中的色彩矩阵表矛盾，
  导致每次运行都报出一个虚假的 `<-- unexpected`。现在期望与实测行为一致，并且这个用例还额外覆盖了
  唯一能完成这一转换的配置（RGA2 搭配 dma32 缓冲区，色彩空间模式只写在目标缓冲区上）。

### 变更
- **`docs/RGA.md` §5 中的 RGA 色彩矩阵表在 librga 1.10.6 上重新实测**，以浮点参考实现为基准、
  覆盖完整的分量立方体，给出逐格的误差数字，而不是笼统的「±1 LSB」（BT.601 limited range 的 YUV → RGB
  误差峰值实际为 1.05，所以对硬件输出做 `max <= 1` 断言会时而失败）。三处更正：BT.709 full range
  在旧式 `IM_*` 枚举中*两个方向*都没有，而不是某个核或内存的限制；RGB → YUV BT.709 limited range
  由 RGA2 搭配 dma32 缓冲区完成，之所以留在 CPU 上，是因为结果偏差 3 LSB，而不是没有核接受它；
  RGA2 和 RGA3 在 YUV → RGB BT.709 limited range 上结果不一致，RGA3 是准确的那个。这一节现在还记录了
  色彩空间模式可以写在哪个缓冲区上，以及 `imcheck` 和 `improcess` 在这一点上说法不一致。
- **README 面向用户重写**：先讲安装，再给可直接运行的快速上手（图片检测、视频进 / 带框视频出、
  用 `find_package` 的 C++），然后是列出入口和已验证模型的任务表、模型获取方式，以及折叠起来的效果图库。
  新增 [`docs/INSTALL.md`](docs/INSTALL.md)：板子要求、权限、conda 安装和源码安装、问题排查。
  `docs/MODELS.md` 和 `models/README.md` 现在说明模型从哪里来、怎样用你自己的模型，
  不再描述维护者的模型暂存流程。
- 开发路线图不再发布在 `docs/` 中；仓库里的文档都是用户文档。

## [0.1.0] - 2026-09-18

首次发布。

### 新增
- **conda 包**，发布在 `https://mirrors.ruis.ai/conda`（linux-aarch64）：`rcdl`
  （Python 绑定，3.9–3.14）和 `librcdl`（`librcdl.so`、头文件、`find_package(rcdl)`），
  外加它们链接的瑞芯微用户态库——`librknnrt` 2.3.2、`librga` 1.10.6 和 `rockchip-mpp` 1.1.0——
  因此环境除了内核驱动之外不需要板子镜像提供任何东西。完整的板上测试集在安装好的包上
  与在源码构建上一样全部通过。
- **RGA 核绑定。** 每个 RGA 操作现在都固定它运行的核——resize / convert / letterbox / copy 用 RGA3 核，
  颜色填充、GRAY8 和超过 8× 的缩放比例用 RGA2——而不是交给驱动的负载均衡器去选。两代核的重采样结果不同
  （一次 1080p → 640×360 的 blit 上 78% 的字节不同，最多相差 147 LSB），所以一帧可能落在任一代核上时，
  结果就不可复现；而且在原版内核上，负载均衡器放到 RGA2 的任务只要缓冲区位于 4 GB 以上，就会在映射时失败。
  `imconfig` 的调度设置是线程局部的，因此流水线的各个工作线程互不干扰。只有一代核的板子（RK356x）
  就用它仅有的那一代。
- **给 RGA2 核用的 4 GB 以下内存。** `DmaBuf::Heap::SystemDma32` / `SystemUncachedDma32`
  （即 `system-dma32` dma-heap）、`DmaBuf::below4G()`、`ImageView::below4g`（由 `Image::alloc` 和视频解码器设置），
  以及 `VideoDecConfig::pool_heap`（Python：`VideoDecoder(pool_heap=
  "system-dma32")`、`VideoDecoder.pool_heap`、`VideoFrame.below_4g`）。仅 RGA2 支持的操作——颜色填充、GRAY8、
  大缩放比——只有在两个缓冲区都带有这个标记时才在硬件上运行；否则 `rgaCanHandle()` 会提前给出否定答复，
  `rgaHwFillUsable(dst)` 则逐个缓冲区回答。在内存大于 4 GB 的板子上不再探测普通堆，
  因此那一次失败的任务和随之而来的一页内核日志都没有了。
- **批量画框。** `rgaDrawRects(dst, rects, n, backend, &used)` 配合
  `RectSpec {x, y, w, h, abgr, thickness}`，Python 中为 `VideoFrame.draw_rects(boxes,
  color, thickness, backend)`。CPU 路径为所有框只映射一次帧、只同步一次 cache
  （1080p 上 20 个框 0.3 ms，而旧的逐条带映射 + 同步要花好几毫秒）；`PreprocBackend::Rga` 在 RGA2 上
  提交 `imrectangleArray` 批次（实测更慢——每个框约 0.5 ms——而且需要 dma32 池）。两种后端输出的字节完全相同：
  先裁剪，在 4:2:0 上对齐到偶数，太小画不出边框时画实心，按顺序绘制，颜色用 BT.601 studio range
  和硬件的整数矩阵。`tests/test_rga_overlay_py.py` 对照 numpy 参考实现锁定这一行为。
- `rga_probe` 示例：填充能访问哪个堆、核掩码是否生效以及是否按线程生效、NV12 上的填充颜色、
  `imrectangleArray` 的开销随框数的变化、RGA3 与 RGA2 的重采样对比，以及 dma32 缓冲区上的 GRAY8 和 12× 缩放。
- `video_det_demo --overlay cpu|rga`，其报告会写明池所用的堆和实际运行的画框后端。

### 变更
- 4:2:0 目标上的 CPU 颜色填充现在用经典的 8 位整数系数写入 BT.601 **studio** range 的值
  （纯红 → Y=82 Cb=90 Cr=240），与硬件填充逐字节一致；之前写入的是 full range。
  `rgaDrawRect()` 在边框超出帧边缘时于边缘处闭合，而不是丢掉越界的那条边，并新增 `backend` 参数。
- 当两个缓冲区都在 4 GB 以下时，`rgaCanHandle()` 接受 GRAY8 以及 1/16..1/8 和 8..16 范围内的缩放比例；
  之前一律拒绝。

### 修复
- `core/dma_buf.cc` 在没有 `<linux/dma-heap.h>` 的 sysroot 上无法编译——即 conda-forge 的 sysroot，
  内核头文件是 4.18：回退定义用了 `__u64` / `__u32`，却没有包含 `<linux/types.h>`。
  这是在构建 conda 包时发现的，那是第一次走到这个分支的构建。
- 画框每帧要花好几毫秒：每画一条带就映射一次帧、同步一次整个缓冲区。另外已写入文档（docs/RGA.md §3.5）：
  在 `schedutil` 调频策略下，NPU 等待之后的 CPU 阶段运行在低频上，在这块板子上这让后处理 + 画框
  读出来是 15 ms，而不是 1.7 ms。

- **BT.709 色彩矩阵**，用于 YUV 转换。`YuvMatrix { kBt601, kBt709 }` 和 `YuvColorSpace { range, matrix }`
  （在 `preproc/geometry.h` 中）取代了 `letterbox` / `resize` / `cvtColor` 及其 RGA 和 CPU 变体中单独的
  `YuvRange` 参数。`YuvRange` 仍可隐式转换，含义是 BT.601，所以现有调用照常编译、行为不变。
  `DetectionPipelineConfig`、分类器和嵌入器的预处理配置新增 `yuv_matrix`；Python 的
  `letterbox` / `cvt_color` / `VideoFrame.letterbox` 新增 `matrix="bt601"|"bt709"`，
  `DetectionPipeline` / `Engine.detector()` 新增 `studio_range` 和 `matrix`。
  RGA 以 BT.709 limited range 执行 YUV → RGB（与参考实现相差 ±1 LSB）；
  `rgaCanHandle()` 拒绝 BT.709 full range 和 BT.709 RGB → YUV，这两者 librga 或这块板子的驱动做不了，
  因此 `Auto` 把它们交给 CPU 路径，CPU 路径实现了全部四种矩阵/范围组合。
- 项目骨架：CMake 构建（`librcdl.so`、示例、nanobind 模块、`find_package(rcdl)` 导出）、conda 环境配置、
  工作站 → 板子的工作流脚本、泄露扫描 pre-commit 钩子。
- `rcdl::Engine`：加载 `.rknn`，绑定零拷贝的 I/O 张量（`rknn_create_mem` + `rknn_set_io_mem`），运行推理，
  对输出反量化（int8 仿射 / DFP / fp16 / fp32），把上下文绑定到 NPU 核，并复制上下文
  （`rknn_dup_context`）以获得多核吞吐。
- `rcdl::DmaBuf`：RAII 的 dma-heap 缓冲区，带显式的 CPU cache 同步；是 NPU / RGA / VPU 零拷贝共用的缓冲区类型。
- 示例：`model_info`、`npu_bench`、`dma_buf_probe`。
- Python：`rcdl.Engine`（numpy 输入/输出）、`rcdl.DmaBuf`、`rcdl.dequantize`。
- `rcdl::Image` / `rcdl::ImageView`：以 dma-buf 为后备的图像描述符，每个硬件单元都按 fd 使用它；
  另有 `engineInputView()`，让预处理操作可以直接写进 NPU 已绑定的输入张量。
- `preproc/rga`：RGA（im2d）硬件预处理：`rgaLetterbox`（一次 `improcess` 完成裁剪 + 缩放 + 色彩转换 + 边框填充）、
  `rgaResize`、`rgaCvtColor`、`rgaCropResize`、`rgaCopy`、`rgaFill`、`rgaDrawRect`，
  并由 `rgaCanHandle()` 在不抛异常的前提下给出 RGA3 的约束（缩放范围、最小尺寸、stride 对齐）。
- `preproc/letterbox_cpu`：受保护的 CPU 回退（采用 OpenCV 像素中心约定的双线性插值、BT.601 转换、
  OpenMP 行循环）；以及 `preproc/letterbox`：与后端无关的 `letterbox` / `resize` / `cvtColor`，
  硬件接受请求时用 RGA，否则用 CPU。
- `tasks/detection`：逐类别 NMS、融合单张量的 YOLO 解码函数，以及在 CPU 端做 DFL 归约的 anchor-free LTRB
  多尺度解码函数。两种实际部署的导出约定都能处理（NCHW 与 NHWC 分支张量、sigmoid 在图内或图外），
  并从模型自身的输出签名中解析出检测头布局（`resolveYoloHead`）——网格、类别数、`reg_max`、步长、
  通道顺序——因此模型不匹配时会明确报错，而不是解出一堆垃圾。
- `pipeline/DetectionPipeline`：同步流式检测，每帧零分配：RGA 把源帧直接 letterbox 到 NPU 输入 dma-buf，
  然后推理，再解码。带分阶段性能统计。
- 示例 `det_demo`：在图片上检测、画框，并报告各阶段的延迟分解。
- Python：`rcdl.Engine.detector()`、`rcdl.DetectionPipeline`、`rcdl.detect`、
  `rcdl.letterbox`、`rcdl.cvt_color`、`rcdl.decode`、`rcdl.decode_yolo_ltrb`、
  `rcdl.nms`、`rcdl.compute_letterbox`、`rcdl.rga_available`、COCO 类别名。
- 测试：numpy 解码/NMS 参考实现（`test_detection.py`）、预处理参考实现 + RGA/CPU 一致性
  （`test_letterbox.py`），以及板上端到端检测检查（`test_detection_board_py.py`）。
- `media/VideoDecoder`：通过 MPP 在 VPU 上做 H.264 / H.265 / VP9 / AV1 硬件解码，送入与取出解耦，支持重排序。
  帧被解码到**由 RCDL 分配的 dma-buf 组成的外部缓冲区组**中，因此 `VideoFrame::view()` 携带的 fd
  可以被 RGA 和 NPU 直接导入：解码 → letterbox → 推理，全程没有任何拷贝。处理 info-change 重新协商
  （码流的真实尺寸和 stride 要在最初几帧之后才知道），外部缓冲区组无法提交时回退到 MPP 的内部池。
  *在 RK3588 上实测：1080p H.264 解码 324 fps，4K H.265 解码 244 fps，每一帧都携带 dma-buf fd。*
- `media/VideoEncoder`：H.264 / H.265 / MJPEG 编码，CBR/VBR/FixQP 码率控制，SPS/PPS extradata，以及零拷贝输入：
  带 dma-buf fd 的 `ImageView` 会被包装后原地读取。*实测：直接从解码帧编码 1080p H.264 达 197 fps，
  解码→编码→解码的亮度 PSNR 为 47.2 dB。*
- `media/VideoFrame`：解码帧的 RAII 句柄，析构时把缓冲区归还给解码器的池，并为必须读取像素的场景
  提供显式的 CPU 访问窗口（`beginCpuRead`/`endCpuRead`）。
- `media/JpegCodec`：走同一条 `rk_mpi` 路径的 JPEG 硬件编码/解码。
- `backend/EnginePool`：N 个 `rknn_dup_context` 副本，共享同一个模型的权重，每个 NPU 核一个，以 RAII 方式租借出去。
- `pipeline/AsyncDetectionPipeline`：在三个 NPU 核上重叠执行预处理、推理和解码，并按提交顺序返回结果。
  letterbox 在调用线程上执行，直接写入所租借上下文自己的输入 dma-buf，因此 `submit()` 返回时源帧
  已被完全消费，不需要任何生命周期约定。*在 ResNet-18 上实测：481 fps，同步为 99 fps——提速 4.86x——
  结果与同步流水线逐字节相同，且保序。*
- LTRB 检测解码函数现在用导出中的 **score-sum 分支**做预过滤。每个类别分数都非负，因此每个格子的分数和
  是最大值的上界，低于置信度阈值的格子可以直接跳过，不必读取它的类别通道——而这正是解码的全部开销
  （8400 个格子 x 80 个类别，按 H*W 跨步）。*在 640 输入的 YOLOv8n 上实测：后处理 29.9 → 4.1 ms/帧，
  完整的 VPU → RGA → NPU → 画框 → VPU 流水线 14.4 → 37.2 fps，检测结果逐字节相同。*
- `pipeline/TrackingPipeline`：一次调用完成检测加跟踪，可选第二个 Engine 用于 ReID 门控的关联。
  直接接收解码出的 `VideoFrame`（只用几何信息的路径上没有拷贝；只有必须读取外观裁剪图时才打开 CPU 窗口）。
  *已验证：在一段 24 帧的平移序列中，3 个目标保持 3 个稳定的 id。*
- `tracks/ByteTracker`：ByteTrack，带匀速卡尔曼滤波、匈牙利关联、低分找回轮次、BoT-SORT 外观融合
  和 BoostTrack++ 相似度，另有 `tracks/reid` 嵌入基础函数。
- 示例：`video_decode`、`video_roundtrip`、`jpeg_roundtrip`、
  `video_det_demo`（VPU → RGA → NPU → 画框 → VPU）、`async_bench`、`async_check`。
- Python：`rcdl.VideoDecoder` / `VideoEncoder` / `VideoFrame` / `JpegEncoder` /
  `JpegDecoder` / `decode_video`、`rcdl.ByteTracker`、`reid_preprocess`，以及用于从解码帧走零拷贝路径的
  `DetectionPipeline.process_frame()`。
- `docs/RGA.md`：实测得到的 RGA 约束，其中两条厂商文档里没有（见下文）。

- 任务头（M4），每个都是一个纯解码函数加一个绑定 `Engine` 的轻量类；这个类在构造时解析模型真实的输出布局，
  不匹配时抛出异常并打印完整签名：
  `tasks/classification`（数值稳定的 softmax、top-k、torchvision 中心裁剪几何）、`tasks/embedding`
  （L2 / 余弦 / 欧氏距离，`EmbeddingBank`）、`tasks/pose`（COCO-17 关键点 + 骨架）、`tasks/instance_seg`
  （原型掩码，经裁剪并撤销 letterbox 映射回源图像素）、`tasks/segmentation`（argmax 标签图、可选置信度、调色板）、
  `tasks/obb`（旋转框、旋转 IoU 和 NMS）、`tasks/depth`（仿射 / 逆深度处理、着色）。
  *在 RK3588 上用真实模型验证*：实例分割找到与检测相同的 1 辆公交车 + 4 个人，每个框的掩码覆盖率为 32–63%；
  PP-LiteSeg 把一张 Cityscapes 街景分成 11 类（道路 41%，植被 31%）；姿态模型把 17 个关键点全部放在正确的身体部位；
  OBB 找到 4 架飞机和 ~24 辆角度一致的车辆；YOLOv8n 和 YOLO11n 在 `bus.jpg` 上各自独立得出一致的结果。
- 姿态和 OBB 解码函数能处理**两种**实际部署的导出形状：每个尺度分开的 `(box, cls[, sum])` 分支，
  以及厂商自己的姿态/OBB 导出所产生的**融合** `[1, 4*reg_max + nc, H, W]` 张量
  （与检测导出不同，类别 sigmoid 留在 CPU 上）。
- 整个任务层的 Python 绑定——分类、嵌入 + `EmbeddingBank`、实例分割、语义分割、深度——
  绑定 Engine 的类以 `Engine.classifier()` / `.embedder()` / `.instance_segmenter()` / `.segmenter()` /
  `.depth_estimator()` 暴露，numpy 辅助函数 `classify` / `embed` / `segment_instances` / `segment` /
  `estimate_depth` 与 `detect` 并列。掩码、标签图和深度图以形状正确的 numpy 数组返回。
- 示例：`cls_demo`、`seg_demo`（根据模型的输出签名选择实例分割或语义分割路径）、`depth_demo`。
- `docs/API.md`、`docs/CPP_API.md`、`docs/MODELS.md`。
- 用 scikit-build-core 打包的 pip wheel，已在板上验证：安装后的包（而不是构建目录）报告 RGA 和 MPP 可用，
  并能端到端运行检测。
- **单目深度现在有模型了。** `DepthEstimator` 原本有解码函数、有 numpy 参考实现，却没有可运行的网络：
  Depth-Anything-V2-Small（ViT-S，DPT 头）已按 308×308 和 518×518 转换为 int8，并在 `scripts/fetch_models.sh`
  中注册。在完全相同的 letterbox 输入上对照未经改动的 fp32 ONNX 验证——余弦 0.9894，Spearman 0.9951——
  结果发现 308×308 的构建比网络原生的 518×518 分辨率快 2.9×，而且*更*准确。具体数字、
  视差而非深度的约定，以及 DPT 头里的 `align_corners` 上采样为什么留在 CPU 上，见 `docs/MODELS.md`。
- **`TrackingPipeline` 现在绑定到了 Python**：`Engine.tracker(reid=...)`、`rcdl.track()`、
  用于零拷贝视频路径的 `process_frame()`，以及 `has_reid` / `last_embed_count` / `letterbox` / `profile`。
  它是模块里唯一没有暴露的流水线类，这也是它的 ReID 部分此前从未被实际运行过的原因：
  单用 `ByteTracker` 时，裁剪、嵌入和关联循环都得调用方手写。
- **外观嵌入现在也有模型了。** `ImageEmbedder`、`EmbeddingBank` 和跟踪器的 ReID 部分之前与深度有同样的问题
  ——有解码函数、有 numpy 参考实现，却没有东西可跑。OSNet x0.25（MSMT17 行人 ReID，512 维）已转换为 int8，
  校准数据是项目自己的检测器从 COCO 图片中裁出的人像，并已注册。在 `bus.jpg` 上，同一个人重新裁剪、
  缩放后的得分为 0.960 / 0.993，不同人之间为 0.38–0.47；与 fp32 ONNX 对比余弦为 0.9922。
- **姿态、OBB、OCR、人脸、深度和 ReID 的板上断言**（`tests/test_tasks_board_py.py`，23 个端到端测试）。
  这五个任务头此前只有 numpy 参考实现，它们能锁定解码数学，却看不到*模型契约*的变化——
  融合的输出布局、通道顺序、作用在错误位置的激活函数。本项目到目前为止的每一次静默失败都出在这个缺口里。
  新测试锁定硬件实际返回的结果：姿态关键点必须落在其所属人物的框内，DOTA 场景中停放的车辆必须朝向一致，
  且旋转 NMS 后不能留下重复框，RetinaFace 关键点必须按 眼睛 → 鼻子 → 嘴 的顺序排列，OCR 行必须与确切字符串一致，
  深度图必须让道路比天空近，并在 letterbox 填充变化时保持一致。ReID 检查的是跟踪器所依赖的性质
  ——同一人与不同人相似度之间的差距——并通过 `EmbeddingBank` 做端到端检索检查。跟踪在一段合成平移上检查，
  那里的正确答案是可知的——每个目标在每一帧中都存在，所以任何超出目标数的 id 都是关联失败，而不是场景变化
  ——只用几何信息和 ReID 两种模式都覆盖。
- `rcdl::AsyncVideoDetectionPipeline`：压缩视频进，检测结果出，VPU 解码、RGA letterbox 和 N 个上下文的 NPU 推理
  各自在独立线程上运行，结果按解码顺序返回。`submit()` 接受基本码流的任意分块（由 MPP 的解析器切分），
  并以返回值而不是等待的方式报告背压，正是这一点让单线程的驱动方不会与它自己的有界队列死锁。
  在 Python 中绑定为 `Engine.video_detector()`，每个阶段都释放 GIL，因此只负责泵送字节的 Python 调用方
  也能获得 C++ 的吞吐：**1080p H.264 → YOLOv8n 达到 72–97 fps，逐帧方式为 23–28 fps，
  六次运行提速 3.1–3.7x**，且每帧检测结果与同步路径完全相同。示例：
  `video_det_async`（`--sync` 在一次运行中测量两者）。
- `rcdl::TextAngleClassifier` + `decodeTextOrientation()`：PP-OCR 的 0°/180° 文本行方向头。缺了它，
  旋转的文本不只是「不支持」，而是会被*错误*解码：在示例页面上实测，旋转 180° 的全部 16 行，
  识别器返回的要么是空字符串，要么是一个孤零零的括号，结果中没有任何信息表明内容丢了。
  前面加上这个分类器后，它们的识别结果与正向时完全相同。翻转判定故意设计成不对称的
  （只有类别 1 超过阈值才翻转），因为把一行正向文本翻过去，是唯一比不分类还糟的结果。
  在 Python 中绑定为 `Engine.text_angle_classifier()`，并由 `ocrLineFitWidth()` 提供参考预处理——
  以模型的高度为准缩放裁剪图、限制宽度、左上角对齐、其余部分填充，这并不是库里其他地方所用的居中 letterbox，
  用它方向判对 16/16，用居中 letterbox 只有 9/16。模型：`ppocr_cls_rk3588.rknn`（`ch_ppocr_mobile_v2.0_cls`，
  192×48 BGR，int8），校准数据是 RCDL 自己的检测器裁出的文本行，并对照 Paddle fp32 原模型检查——
  留出集上标签 100% 一致，概率 MAE 0.0000。
- `ppocrv5_det_rk3588.rknn`：PP-OCRv5 移动版检测器，作为较新的构建保留并配一个对等性测试，而不是宣称它有改进：
  在示例页面上它找到与 v4 检测器相同的 16 个区域，并得出相同的 15 个字符串。与之配套的识别器
  故意**没有**放进注册表——它在 toolkit 的模拟器里是对的，在 NPU 上却是错的（float16 下 16 行只有 1 行完全正确，
  int8 下 0/16，int16 拒绝运行），所以部署的识别器仍是 PP-OCRv4。表格见 `docs/MODELS.md`。
- `Engine` 现在把 **int16** 量化输入呈现为 float32，而不是把原始 int16 交给调用方，
  这样 16 位模型的 scale 和 zero-point 不会泄漏到每一个调用点。（目前唯一构建过的 int16 模型
  在这个驱动上无法运行，这正是需要这个映射的由来，也是它没有端到端演示的原因。）
- `similarityTransform()` / `faceAlignTransform()` / `arcFaceTemplate()`：计算身份嵌入所依据的 5 点人脸对齐。
  用单个复数商实现，而不是 Procrustes SVD，因为这种形式**无法表示镜像翻转**：镜像拟合与正确拟合
  对五个关键点匹配得一样好，会悄无声息地嵌入错误的人脸。已绑定到 Python（`face_align_transform`，
  把 (2,3) 结果交给 `cv2.warpAffine`）。
  *在示例图片中的四张人脸上验证：拟合自身的残差均值为 1.3–7.3 px，检测器在每张对齐后的裁剪图上
  都以 0.99–1.00 重新找到人脸，眼睛和嘴角都落在模板对应的行上。* 身份模型本身没有进注册表——
  它需要先用同一个人的人脸对来确定阈值。
- `yolo26n_rk3588.rknn`：新一代检测器，加入时**解码函数一行未改**，这正是检测头解析设计的目的：
  YOLO26 的框分支是 4 个通道而不是 64 个（没有 DFL），`resolveYoloHead()` 仅凭模型签名就切换到普通 LTRB 路径。
  现在三代模型在 `bus.jpg` 上都返回同样的 1 辆公交车 + 4 个人，由一个跨代测试锁定，该测试还会断言解析出的布局；
  后处理降到 6–8 ms，v8n 为 13、11n 为 13–18——推理没有变快，为 36–38 ms，对比 26。
- `yolo26n-seg_rk3588.rknn` 和 `yolo26n-pose_rk3588.rknn`，以及随之加入的 `KeypointDecode::kCellRelativeWhole`
  ——YOLO26 系列中唯一确实需要代码的部分。YOLOv8/YOLO11 以半个格子为单位预测关键点偏移，YOLO26 去掉了这个加倍；
  张量里没有任何东西能区分两者，而用旧公式会把每个关节放到离格子中心两倍远的地方——仍然是一副骨架，
  仍然画得出来，但仍然是错的。用同一个模型对两种公式实测：新模式下 16/16 个高置信度关节落在其所属人物的框内，
  旧模式下为 5/16，板上测试断言的正是这一点。
- `yolo26n-obb_rk3588.rknn` 和 `yolo26n-cls_rk3588.rknn` 补齐了 YOLO26 系列，并为唯一需要代码的约定变化
  加入了 `ObbConfig::angle_scale`：YOLO26 以**弧度**回归旋转框角度，而 YOLOv8 经图内 sigmoid 输出的是
  半圈的比例。用错的约定解码，框仍然落在目标上，只是转了个角度——而旋转 NMS 随后会合并另一组框，
  所以数量也会变。分类器不需要代码，但确实需要 `apply_softmax=False`：它的 softmax 在图内，再做一次 softmax
  不会改变 argmax，却会把得分从 0.939 压平到 0.003。两者都对照框架自身的输出做了锁定。
- `tasks/features`：XFeat 稀疏局部特征：`xfeatPreprocess`（通道均值灰度 + 缩放 + InstanceNorm）、
  `decodeXfeat`（对 65 个 logit 做 softmax，第 65 个是拒绝桶，散射回全分辨率，方窗 NMS，top-k，
  **双三次**描述子采样，采样前对稠密图归一化、采样后对每个描述子归一化）、`FeatureExtractor`，以及
  `matchFeatures`——带余弦下限的互为最近邻匹配，用 OpenMP 单趟同时保留两个方向，而不是把相似度矩阵整个算出来。
  配套 `xfeat_640x480_i8_rk3588.rknn`、`xfeat_demo` 和 Python 绑定
  （`Engine.feature_extractor()`、`extract_features`、`match_features`、`decode_xfeat`、`xfeat_preprocess`）。
  这是第一个回答关于*两*帧问题的任务头，也是唯一一个可以人为制造真值的：把一张照片按已知的量旋转，
  每个对应点都有确切的正确答案。*已在板上验证：2033 个匹配中 76.6% 落在 12°/0.85 形变所对应位置的 3 px 以内
  （中位数 1.36 px），浮点 ONNX 在 CPU 上为 77.4% / 1.35 px——而在两个不同场景之间只有 69 个匹配，
  而不是 2033 个。*
- `EngineOptions::float_inputs`（Python：`Engine(..., float_inputs=[0])`）：指定哪些输入的张量是归一化后的**特征图**
  而不是图像字节，这些输入会以 float32 而不是 u8 提交给运行时。XFeat 就是这种情况：它的输入是 InstanceNorm 的输出，
  大约 ±3，而量化模型通常走的 u8 路径根本没有负数范围，于是一半输入会被截到零点，
  任务头却照样返回看起来像关键点的关键点。`FeatureExtractor` 会检查 `inputType()`，
  在以普通方式打开的 Engine 上拒绝构造。
- `tasks/superres`：通过对固定尺寸的超分模型分块实现 ×4 超分：`planTiles`（覆盖全图，最后一块贴齐远端边缘，
  而不是超出边缘）、`tileWeight`（一个永不为零的交叉渐变，所以归一化融合不需要处理边界情况）和 `SuperResolver`，
  它从模型自身的形状读出放大倍数和分块大小。配套 `realesr_general_x4v3_128_fp16_rk3588.rknn` 及其 int8 版本、
  `sr_demo` 和 Python 绑定（`Engine.upscaler()`、`upscale`、`plan_tiles`、`tile_weight`）。
  这里有两件事在出错时仍会产出看起来合理的图像，所以两者都由测试锁定：张量**在两个构建中都要求 0..255**
  ——int8 是字节，fp16 是仍在 0..255 范围内的浮点数，因为 ÷255 在模型内部；喂 0..1 时对照参考测得 7.3 dB，
  而不是 63.2——以及模型是 RGB，而这里每个图像入口都是 BGR。
  *注册表经实测保留 fp16 为默认：它以 63.2 dB 复现浮点模型，int8 只有 31.5，而且锐化过头、超过原图
  （边缘能量 66.4，原图为 62.3），换来的是 1.6× 的速度。评判这一系列模型要看边缘能量，而不是 PSNR——
  它是按感知质量训练的，PSNR 得分比双三次缩放还低，看起来却明显更清晰。*
- `backend/custom_ops`：librknnrt 没有实现的算子的 CPU 内核，在每个 Engine 上注册
  （`EngineOptions::custom_ops`，默认开启；`rknn_register_custom_ops` 需要一个活动的上下文，
  所以注册在构造期间进行，并在每次 `dup()` 时再做一次）。
  促成这一点的算子是 `GridSample`：librknnrt 2.3.2 既没有它的 NPU 实现，也没有把它列入自己的 CPU 回退列表。
  toolkit 会把这样的节点降为一个通用 CPU 节点，只在日志里留下一行，而运行时随后会**在 `rknn_init` 内部段错误**
  ——调用方根本无法捕获。改为把该节点声明为自定义算子再转换，同一张图就能加载，
  缺少注册也会降级为 `rknn_run` 时的一个错误。
  有两个未写进文档的细节在内核里做了处理，因为两者都会悄无声息地产出一个看似合理的输出场：
  运行时以**带引号的文本**返回算子属性（int 属性可能以 `"1"` 的形式到达），并且它把采样网格标为 NCHW，
  实际却按 ONNX 的定义排布，所以要由形状而不是格式字段来决定坐标对是否交错存放。
- `tasks/optical_flow`：稠密双帧光流：`decodeFlow`（平面或交错布局，并带上模型->源图的像素尺度换算，
  这一步在别处往往是被悄悄施加的）、`flowColorize`（Middlebury 色轮，按流场自身的第 99 百分位归一化，
  这样一个快速运动的物体不会把整帧压平）、`flowEndpointError`、`flowPreprocess` 和 `OpticalFlowEstimator`。
  配套 `neuflow_v2_512x384_fp16_rk3588.rknn`、`flow_demo` 和 Python 绑定
  （`Engine.flow_estimator()`、`estimate_flow`、`decode_flow`、`flow_colorize`、
  `flow_endpoint_error`、`flow_preprocess`）。
  *用人为制造的真值验证——在一张照片上移动一个窗口，正确的流场就是那个常量：0-16 px 平移下
  端点误差为 0.10-0.13 px。测试集还评测了一个 3 度的旋转，它的真实流场在整帧上各处不同：
  NPU 上为 0.751 px，而浮点 ONNX 和 toolkit 的模拟器都是 0.145 px。差距不在内核——从一次真实调用中导出的数据
  与 numpy 参考实现吻合到 4.6e-06——而是模拟器根本不模拟 fp16 运算，而均匀平移看不出这一差别。*
  每个 GridSample 都夹在两个 NPU 子图之间，所以一帧约需 1.4 s：这个任务头结果正确，但不快。
- `benchmarks/bench.py` + `benchmarks/RESULTS.md`：每个已注册模型都在板上计时，数字可以重新生成，
  而不是从某次会话里引用。表中有两列，第二列才是重点：`infer` 只是 NPU，`e2e` 是整个任务，
  因为这里有好几个任务头的后处理占了较大的那一半（实例分割四分之三的时间花在组装掩码上；
  XFeat 匹配花 ~190 ms，推理 ~44 ms）。第三列写明每个模型实际找到了什么，
  这样一个变快了却再也找不到公交车的构建就不会被当成改进。重新生成只替换表格，保留解释它的文字。
- **PP-OCRv6 medium 检测**（`ppocrv6_medium_det_rk3588.rknn`），同时消除了此前在这里记录的阻碍。
  `paddle2onnx` 在 v6 的 Paddle 导出上会以 SIGABRT 中止——但 v6 的上游**直接发布了 ONNX**，
  所以那一步本来就不需要：用 `onnxslim` 固定完全动态的形状，导出就完成了。int8 配方和 20 张图的校准集
  与 v4、v5 检测器相同，因此三者可以比较。
  *在示例页面上找到与 v4、v5 相同的 16 个区域，并得出相同的 15 个字符串——这说明没有退化，
  一页纸能说明的也就这么多。它还说明了 **DB 阈值是随权重一起发布的**：v6 自带的是
  `bin 0.2 / box 0.45 / unclip 1.4`，本库是 `0.3 / 0.6 / 1.5`，两者都能找到全部 16 个区域，
  而本库更紧的默认值交给识别器的裁剪图小几个像素，最后一个字符就读得不一样了。注册时在旁边记录了这组阈值；17.8 MB。*
- **`TextRecognizer` 现在按 PP-OCR 自己的适配方式送入裁剪图，这是一个行为变化**：`fit="pad"`
  ——把裁剪图缩放到模型的高度，在那里限制宽度，左对齐，其余部分填充——取代 `fit="stretch"` 成为默认值。
  这与 `ocrLineFitWidth()` 已经用于方向分类器的规则相同，也与 PaddleOCR 的 `resize_norm_img` 所用的规则相同。
  *为什么一直没被注意到：对于任何比输入宽高比更宽的裁剪图（48x320 是 6.7:1，大多数页面上的文本行都是这样），
  宽度上限让两种方式完全相同，所以一页长文本行区分不出它们。把示例页面上的每一行只截取开头 30%
  （1.5:1 到 5.7:1），部署中的识别器 PP-OCRv4 在参考适配下 15 行中有 15 行解码成整行的前缀，
  拉伸下只有 15 行中 10 行；截取 20% 时是 13 对 8。PP-OCRv6 对这一差异不敏感，但这不是继续制造这一差异的理由。
  `fit="stretch"` 和 `fit="letterbox"` 仍然可用，`fit_width` 会报告上一张裁剪图占了多宽。*
- **SigLIP base/16：图文双塔模型，其中一座塔在板上**
  （`siglip_b16_224_fp16_rk3588.rknn`，加上预先算好的文本表及其标签列表）。拆分方式与 YOLOE 相同：
  标签集一旦确定，文本端就是一张固定的表，所以它在转换主机上运行，板子拿到的是一个普通的图像编码器。
  零样本分类于是就是与这张表做点积——用 `ImageEmbedder` 和 `cosineSimilarity`，两者早已存在。
  *实测：`bus.jpg` -> `bus` 得分 +0.092，第二名 +0.040；`bird.jpg` -> `bird` 得分 +0.080；
  `space_shuttle_224.jpg` -> `airplane`。用的是浮点，而这也是注册表里最鲜明的 int8 失败案例：
  int8 构建能编译、能运行、返回格式正确的单位向量，却让每个标签彼此相差不到千分之一——
  `bus.jpg` 返回的是 `skateboard +0.005`。整个嵌入空间坍缩了，却没有任何地方报告，这正是 ViT 在 PTQ 下的表现。
  一个板上测试锁定了这一对比，让这个说法始终可以检验。*
- **`ImageEmbedder` 支持浮点输入模型**，通过主机缓冲区中转裁剪图，而不是拒绝。最需要浮点构建的模型
  ——图文双塔、ViT——恰恰是被 int8 毁掉的那些，所以专门把图像变成向量的类，不应该是驱动不了它们的那个。
- **PP-OCRv6 medium 识别**（`ppocrv6_medium_rec_logits_rk3588.rknn`、
  `data/ppocr_keys_v6_18710.txt`），导出方式与 v5 当初不得不采用的方式相同——它的 softmax 是 18710 路，
  比这个运行时的 f16 路径能处理的范围超出更多。
  *三个识别器中置信度最高（0.930，v5 为 0.928，v4 为 0.661），但真正有用的结果是它们的差异出在哪里：
  没有真值转写时，分别训练的模型之间的一致性是唯一可用的证据，而在 v4 读得不一样的那个字符上，v5 和 v6 彼此一致。
  统一 v6 的两个约定——ASCII 括号，以及 `OEM ODM` 中间的空格——之后，它们 16 行中 16 行一致。
  v4 仍是默认，36 ms、8 MB，而 v6 是 40 MB。v6 的检测器缺席是上游原因：paddle2onnx 转换它时以 SIGABRT 中止，
  转换同一版本的识别器却没问题。*
- **PP-OCRv5 识别现在可用了，之前「这个运行时跑不了它」的结论是错的**——
  `ppocrv5_server_rec_logits_rk3588.rknn`，配 `data/ppocr_keys_v5_18385.txt`。两个独立导出的 v5 识别器
  在模拟器里都完全复现了各自的 Paddle 参考，到了板上却 16 行只读对 1 行，看起来像是 18385 类输出头本身的问题。
  实际问题范围更窄：每个时间步的分布加起来是 0.64-1.00，而且没有峰值，而 6625 类的 v4 头加起来正好是 1.00。
  输出加和不为一的 softmax 说明是算子算错了，而不是模型训练错了——而且 CTC 根本不需要它，
  因为 argmax 在 softmax 下不变。导出现在输出 logits（范围 -42..+23，完全在 f16 以内），softmax 移到 CPU 上，
  只用于计算得分，通过头文件里早就为这种情况准备好的 `OcrRecConfig::apply_softmax` 标志实现。
  *与 v4 识别器相比，16 行中有 15 行读得完全相同，平均置信度 0.928，v4 为 0.661；唯一的差别是
  一段小字配料表深处的一个字符。它仍作为备选而不是默认：88 ms 对 36，44 MB 对 8。教训在于该在哪里宣告「没救了」
  ——「跑不了这个模型」和「跑不了这一个算子」从解码出的文本看完全一样，只有后者能修，
  而区分它们只需要一次一直都能做的测量。*
- **第二个语义分割模型和一个开放词表掩码分支**，两者都通过现有代码解码。`yolo26n_sem_640_{i8,fp16}`
  预测与 PP-LiteSeg 相同的 19 个 Cityscapes 类别，所以两者可以互相校验：它们对 92.1% 的像素给出相同标签，
  道路 IoU 为 0.967，而它快 2.3x（NPU 21 ms 对 45）。`yoloe_11s_coco80_seg` 加入了 YOLOE 的掩码分支，
  得到 `InstanceSegmenter` 无需改动即可读取的 13 输出 yolov8n-seg 布局——yolov8n-seg 的 5 个实例全部匹配，
  IoU 0.76-0.98。
  *语义分割模型导出为 logits，而不是 ultralytics 的 ONNX 导出默认生成的、固化在图里的 `[1,H,W]` 类别图：
  图内的 argmax 无法打分，而一旦把 8x 上采样也去掉，以拷贝量为由把它固化进图的理由也就不存在了。
  它的校准集是行车记录仪画面，而不是其他 YOLO 构建所用的 COCO 子集，而这个选择决定了大部分精度——
  bcdl 测得，用通用的替代数据校准时，这个网络的 int8 构建只有 61% 的像素判定与浮点一致；用街景则达到 91.8%，
  而 mIoU 0.746 表明代价真正落在哪里（细小和罕见的类别，其中一类 int8 再也找不到了）。
  值得直说：int8 与它自己的浮点版本之间的差异，大约和 PP-LiteSeg 与它的差异一样大。*
- **`yolo_head_classes()` 对实例分割头也能给出答案**——开放词表的分割构建每个尺度有四个张量而不是三个，
  而调用方想知道一个模型声明了多少类别时，不应该需要知道该由哪一类检测头来回答。现在它会回退到实例分割解析器。
- **检查图**——`benchmarks/bench.py --figures` 为每个任务在 `benchmarks/figures/` 中画一张标注图，
  README 以这组效果图开头。它们存在的原因是计时表格无法核对：一行写着 `22 ms` 和 `18 vehicles`，
  与天上画着十八个框完全不矛盾。绘图与产生这些数字在同一次运行中进行，所以一张图不可能描述的是
  与旁边那行数字不同的构建；某个任务画图时抛出异常，会在不画图的情况下重新测量，而不是从表格中删掉。
  有几张图要表达的是一种对比，而不是一幅画面——开放词表那张点名了一个 COCO 中没有的类别，
  人脸识别那张展示的是对齐后的裁剪图，因为标准姿态是模型的契约，光流和特征那两张用了已知的形变，
  所以每个匹配都有确切的正确答案。
  *文字绘制中固化了 OpenCV 5 的一项行为变化：字形步进现在取决于笔画粗细（同一个字符串在粗细为 1 时
  量出来是 456 px，粗细 2+ 时是 496 px），所以常用的「粗黑笔画垫在细彩色笔画后面」的描边方式，
  渲染出的光晕会比它本该衬在后面的填充宽 ~9%，留下最后几个字符的残影。现在改为以 1 px 偏移
  重复绘制同一粗细来画描边。*
- `tasks/face`：**身份嵌入**（`FaceRecognizer`、`FaceRecogConfig`），补全了人脸栈：RetinaFace 找到人脸及其五个关键点，
  `faceAlignTransform` 把它们对齐到 ArcFace 模板上，而这里返回 `cosineSimilarity` / `EmbeddingBank`
  已经在使用的 512 维单位向量。配套 `arcface_r50_112_fp16_rk3588.rknn`、`Engine.face_recognizer()` 和
  `rcdl.embed_face()`。与它在其他方面很相似的 OCR 裁剪不同，这个类自己负责形变，
  并读取 `inputType(0)` 来决定喂 u8 还是 0..255 范围内的 float32。
  *由它负责形变的理由是测出来的，而不是断言的：同一张人脸用框裁剪而不是五点对齐，与它自己对齐后的版本相比
  只有 0.493，而旋转、缩放、亮度、模糊和 JPEG q40 都保持在 0.980-0.999，示例中四个不同的人之间
  则在 -0.10 到 +0.08 之间。框裁剪会返回一个格式正确的单位向量，身份信息却丢了一半，输出中没有任何东西会说明这一点。
  选浮点是出于数据上的原因：int8 需要由对齐后的裁剪图组成的校准集，本仓库提供不了；fp16 则不需要，
  并且在相同的裁剪图上以余弦 1.00000 复现 fp32 ONNX——因此在这个网络上，重采样器的选择
  （内部形变与 cv2.warpAffine 之间为 0.982-0.999）对嵌入的影响比量化还大。尚未确定：工作阈值，
  这需要同一个人的两张真正不同的照片。*
- `tasks/open_vocab`：开放词表检测（YOLOE），**不需要新的解码**。YOLOE 的文本端在转换主机上运行：
  每个提示词的 CLIP 文本嵌入被折叠进分类卷积，所以到达板子的是一个普通的 anchor-free LTRB 头，
  每个词一个类别通道，`DetectionPipeline` 无需改动即可读取。因此词表是一个转换时参数，
  运行时唯一的状态是 `rcdl::LabelMap`（class_id → 提示词，`fromFile`/`fromList`，以及对照模型声明的类别数
  做 `requireSize` 检查）。配套 `yoloe_11s_coco80_rk3588.rknn` 和
  `yoloe_11s_streetwear_rk3588.rknn`，Python 端另有 `Engine.label_map()` / `DetectionPipeline.num_classes`。
  *`requireSize` 是硬性检查而不是警告，因为它要捕获的失败是看不见的：来自另一个构建的标签文件
  不会移动任何框、不会改变任何分数，只会把每个结果改个名字。从两方面验证——COCO 构建与 yolov8n
  对公交车位置的判断一致（IoU 0.906），六个提示词的构建找到了四双 `sneakers`，这个词在 COCO 里根本没有对应类别，
  每一双都在 yolov8n 找到的某个人的脚下。int8 用同样的词复现了浮点模型的每一个检测（IoU > 0.7 时 6/6 和 5/5）。*
- `tasks/panoptic_drive`：库中第一个 **anchor-based** 检测头：`decodeYoloV5Anchor`、`AnchorDetector`、
  `AnchorDetectConfig` 和 `Anchor`（以模型输入像素为单位的先验框）。每个格子针对每个先验框预测一个相对格子的偏移量，
  以及一个作用于该先验框尺寸的乘数——这种运算是 anchor-free 的 LTRB 解码函数表达不了的。
  配套 `yolop_cut_640_i8_rk3588.rknn`，它的两个分割输出（可行驶区域、车道线）是普通的 2 类 logit 体，
  由绑定到同一次推理的输出 3 和 4 的 `Segmenter` 解码；以及 Python 绑定
  （`Engine.anchor_detector()`、`decode_yolov5_anchor`）。
  *模型名里的 `_cut` 说明了一切：官方发布的导出用 `ScatterND` 写操作把解码固化进了图里，编译时不报任何错，
  得到的张量里 objectness 和类别列却从未被写入——读它的检测器在任何阈值下都找不到目标。
  把图在三个检测头卷积处切开、在 CPU 上做这些运算，能在全部 25200 个候选上以 6.1e-05 的误差复现参考解码。
  在板上：一帧街景上 yolov8n 的 7 辆车全部匹配，IoU 0.65-0.95，可行驶区域占 22% 的像素，且全部在地平线以下。
  先验框是模型的一部分，不是可调的旋钮——用单位先验框解码同样的张量会得到 114 个框、中位面积 12 px²，
  而正确结果是 18 个、中位面积 ~3000，什么也匹配不上。
  量化结果要用对指标才看得出来：在板上，int8 和 fp16 构建在车道输出上有 99.76% 的像素一致，IoU 却只有 0.762，
  因为车道线只占画面的 1%，一致率被那 99% 正确判为「不是车道」的像素主导。只有 IoU 这个数字会变——
  `quantized_algorithm="mmse"` 把车道相对浮点 ONNX 的 IoU 从 0.610 提到 0.814（可行驶区域从 0.905 提到 0.982），
  而检测几乎不变，所以只按框评分的话，发布出去的就会是更差的那个构建。测试用 int8，是因为 fp16 构建接收 float32 输入，
  因而无法直接 letterbox 到 NPU 张量里。*
- `tasks/wholebody`：自顶向下的全身姿态：输入一个人的框，输出 COCO-WholeBody 的 133 个关键点
  （身体 17、脚 6、脸 68、每只手 21）。`cropGeometry`（框先按 1.25 外扩，再放大到模型的宽高比，
  绝不为了适配而裁掉——手和脚就在那里）、`decodeSimcc`（每个轴做一维 argmax，每个输入像素两个 bin）、
  `bodyPart`/`bodyPartRange` 和 `WholeBodyEstimator`。配套 `rtmw_s_133_256x192_fp16_rk3588.rknn`、
  `wholebody_demo` 和 Python 绑定（`Engine.wholebody_estimator()`、
  `estimate_wholebody`、`crop_geometry`、`decode_simcc`、`body_part*`）。
  开销模型与 `tasks/pose.h` 相反：每个人一次推理（~25 ms），而不是每帧一次，所以要先跑检测器。
  *对照普通姿态头验证——布局中的前 17 个点就是按顺序排列的 COCO 身体关节，所以一个单独训练的
  自底向上模型能回答同一个问题：在一个 541 px 的人身上，16 个共有关节的中位误差为 5.2 px。
  其余 116 个按结构检查，因为切错的布局也能通过只比较身体的检查：68 个面部关键点落在鼻子 4 px 以内，
  每只手的点簇都在各自的手腕处。经实测选用浮点——int8 构建在容易的裁剪图上吻合（中位 1.1 px），
  在困难的裁剪图上 133 个关节只保住 22 个。*
- `tasks/promptable_seg`：SAM 系列分割：用一次点击或一个框作为提示，得到那里任何东西的掩码，全程不需要类别列表。
  `encodeBoxPrompt` / `encodePointPrompt`（SAM 的标签：框的两个角为 2 和 3，点击为 1/0，并补上 `-1` 点，
  使一个固定形状的导出能同时服务两种提示）、`maskFromLogits`（把解码器的 logit 图经 letterbox 投影回源帧，
  所以填充区域永远不会参与）和 `PromptableSegmenter`。
  配套 `edge_sam_3x_{encoder,decoder}_fp16_rk3588.rknn`、`sam_demo` 和 Python 绑定
  （`Engine.prompt_segmenter()`、`prompt_mask`、`encode_box_prompt`、`encode_point_prompt`、`mask_from_logits`）。
  编码器/解码器的拆分特意在 API 中保持可见：编码一帧要 ~350 ms，针对该嵌入的每个提示要 ~140 ms。
  *对照第二个模型而不是它自己的提示来验证：给定 yolov8n 的公交车框，掩码与 yolov8n-seg 的公交车掩码
  IoU 为 0.944，同时只填满提示框的 74%。两部分都经实测以浮点发布——int8 编码器能保住大的形状
  （IoU 0.53-0.82），但一次在浮点下返回画面 3.5% 的点击，在 int8 下只返回 0.07%，
  所以这个任务头会拒绝 int8 编码器，而不是运行它。*
  有一个陷阱在代码中做了处理，因为别的地方都发现不了它：编码器以 NCHW 输出嵌入，
  而解码器对应的输入报告为 NHWC，所以在传递时做了转置。
- `rcdl::floatToHalf`，与已有的 `halfToFloat` 并列（Python：`rcdl.float_to_half`）——
  当周围的图承载 fp16 时，CPU 内核写出数据要用的就是这个方向。它位于硬件路径上，所以对照 numpy 自身的转换
  在 8k 个值上检查，包括次正规数、最大正规数和溢出到无穷大，而不只是几个抽查值。

### 修复

- 两条 OCR 文本行裁剪路径向 RGA 请求了硬件会拒绝的 blit。适配到 320×48 识别器输入的裁剪图，
  可能落在一个只有 11 px 宽的矩形里，而 librga 的 `imcheck` **接受**这种请求，然后在提交时失败——
  每张裁剪图一次 ioctl 加一页驱动日志，之后 `PreprocBackend::Auto` 才回退到 CPU，并照样得出正确结果。
  在 RK3588 上实测：宽 32、48、64 或 80 px 的目标矩形会失败，96 px 可以，所以识别器和方向分类器
  在低于这个宽度时现在直接走 CPU，这么小的裁剪图本来就该在 CPU 上处理。*`docs/RGA.md` 中最小尺寸那一行
  写的是「拒绝 → CPU」；那只是设想而不是实际行为，现在文档已如实说明——实测的边界不是一个简单的最小值
  （320×80 的源放大到 320×96 可以，80×128 的源放到同一个目标却不行），所以这条规则放在已知适用的地方，
  而不是放在 `rgaCanHandle()` 里。*

- `VideoDecoder` 把 `decode_get_frame` 返回的 `MPP_NOK` 当成致命错误。MPP 返回它并附带空帧，表示「还没有就绪的帧」，
  所以信号是帧指针，而不是返回码。旧规则在 1080p 下碰巧能用，却会让每一路 4K H.265 码流挂掉。
- 旋转 IoU 用 float32 执行 Sutherland–Hodgman 裁剪。当两个框共用一条边时，这条边上每个顶点的有向距离都是零，
  落在哪一侧由舍入决定，于是多边形自相交，面积与两个框都毫无关系：对一个旋转框，`rotatedIoU(box, box)`
  返回 **−39.6** 而不是 1.0。处于一般位置的框不受影响，所以随机交叉检查发现不了它。裁剪现在用 double 执行。
- `scripts/sync.sh` 从来没有把根目录的 Markdown 文件拷到板子上。它们在 `.gitignore` 中用 `!/README*.md`
  列入白名单，但 rsync 的 gitignore 过滤器不像 git 那样遵守这种否定规则——这个问题一直没被发现，
  直到板上的 `pip install .` 报出「Readme file not found」。
- `PreprocBackend::Auto` 在 RGA 于 `imcheck` 阶段接受请求、随后在提交时拒绝的情况下，会一路落到抛出异常。
  现在除了预检时的拒绝，运行时的拒绝也会回退到 CPU。
- RGA letterbox 用 **CPU** 画边框，而这次写入无论排在什么顺序都不安全。放在 blit 之前，librga 导入目标缓冲区时
  会丢弃它，边框条带回来时带着 64、128 或 192 字节一段的陈旧内容；放在 blit 之后，条带边缘落在缓存行中间，
  填充的读-改-写会把陈旧字节写回到硬件刚写好的像素上。由于目标通常是 NPU 的输入张量、每帧复用，
  两种写法都会把上一帧的像素喂给模型——而且悄无声息，因为框看起来依然合理。在一段 letterbox 为
  816x1088 → 640x640 的 16 帧片段上实测，同样字节的三次运行在 **16 帧中有 7 到 16 帧**结果不一致
  （框差 ~1 px，分数差 ~0.005）；同一片段放在不需要边框的正方形画布上，每次都完全相同。
  现在边框**由 RGA blit** 而来，源是按格式/填充/尺寸只分配一次的纯灰缓冲区：对目标的每一次写入
  都来自同一个引擎，且有序，同样的三次运行现在每一帧都完全相同。代价是多一次 RGA 操作
  （640x640 下约 +0.4 ms/帧：每帧 letterbox 从 2.39 ms 变为 2.8-2.9 ms）。
  RGA 不接受的目标仍以 CPU 条带填充作为回退。硬件颜色填充仍然只在一个私有的临时缓冲区上探测一次，
  而不是在实际使用的目标上尝试（被拒绝的填充会破坏它指向的内容）。
- 当 `dst - scaled == 1` 时，RGA letterbox 会留下画布上一个像素宽的条带不写，并且对 4:2:0 目标
  没有把目标矩形对齐到偶数。由于目标通常是 NPU 的输入张量、每帧复用，这条带把上一帧的像素喂给了模型。

### 已知硬件限制（RK3588，实测）

- **板子内存大于 4 GB 时，RGA 颜色填充不可用。** 驱动把 `imfill` 路由到 RGA2 核，而 RGA2 没有 IOMMU，
  无法映射 4 GB 以上的页。`rgaFill()` 在第一次失败后回退到 CPU 填充，letterbox 只画边框条带。见 `docs/RGA.md`。
- **RGA3 的缩放范围是 [1/8, 8]，而不是 `imcheck` 所接受的 [1/16, 16]**——更宽的范围属于 RGA2，
  所以超出较窄窗口的比例会被路由到 RGA2，并在提交时失败。`PreprocBackend::Auto` 会提前拒绝它，
  也会捕获运行时的拒绝。
- **RGA 要求行 stride 对齐**：3 字节紧密排列的 RGB 和 YUV 亮度为 16 像素，4 字节紧密排列的 RGB 为 4 像素。
  RCDL 分配的图像总是对齐的；外来的缓冲区（覆盖一张 810 像素宽 JPEG 的 `cv::Mat`）可能不对齐，会走 CPU 路径。
- **在这块板子上，RGA 拒绝任何方向的 GRAY8**，会回退到 CPU。
- **MPP 无法通过它的流式 API 解码 MJPEG。** JPEG 被强制走 MPP 的「advanced」路径，在这条路径上，
  调用方必须把目标帧挂到数据包的元数据上（`KEY_OUTPUT_FRAME`），而且输入数据包本身也必须由 `MppBuffer` 承载。
  两者缺一，`decode_get_frame` 就会永远返回 `MPP_NOK` 加空帧，也永远不会触发 info-change。
  因此 `JpegDecoder` 自己解析 JFIF 的 `SOFn` 头，在解码前确定输出缓冲区的大小——这也让它能以准确的原因
  （`lastError()`）而不是猜测，拒绝渐进式、算术编码和无损 JPEG。Baseline 4:2:0、4:2:2、4:4:4 和灰度都能解码，
  并以 NV12 返回。
