# RCDL 集成 SuperPoint + LightGlue 方案评估（2026-12-22）

> 目标项目：`E:\Gdsc\projects\2403红外测温\sc-InfraredRecognition`
> RCDL 仓库：`E:\Gdsc\projects\aimonitor\rcdl_custom\ruisv--rcdl`
> 本文区分「已实测的 PC 可行性」与「未验证的板端运行」，不把方案当作已集成完成。

## 0. 结论摘要

1. **XFeat 预处理与 SP+LG 无关**：`xfeat_preprocess` / `XFeatRKNN._preprocess` 只服务 XFeat/XFeatRKNN 备选路径；SP+LG 走 `SuperPoint.extract` + `LightGlue`，不调用 XFeat 预处理。
2. **RCDL 当前没有 SuperPoint/LightGlue task**：只有通用 `Engine`（`.rknn`/`.rnpu`）和 XFeat 稀疏特征 `FeatureExtractor`/`matchFeatures`/`decodeXfeat`。
3. **推荐先做混合路线（NPU SuperPoint CNN 骨干 + CPU decoder + CPU LightGlue）**，保留现有 SP+LG CPU 基线作为兜底；全 NPU LightGlue 暂不建议作为第一步。
4. **PC 已实测**：SuperPoint CNN 骨干可导出 ONNX 并由 RCDL `scripts/rnpu` 编译成 fp16 `.rnpu`（19 nodes，12 NpuConv + 3 NpuPool）；但 **板端推理未验证**。LightGlue 固定长度 ONNX 导出失败（动态形状/control flow），全 NPU 路线仍需自定义固定形状 wrapper。
5. **XFeat 补丁是备选研究产物**：已应用并验证 CPU 后处理与参考一致，但 RKNN Toolkit2 转换/INT8 校准/板端 NPU 推理未实测；不要把它当作 SP+LG 集成必需项。

---

## 1. 为什么会出现 XFeat 预处理？它与 SP+LG 的关系

### 1.1 XFeat 预处理是 XFeat 模型契约

- XFeat 的输入不是图像字节，而是 **归一化灰度 map**：channel mean 灰度 → resize → InstanceNorm（约 ±3）。
- RCDL 的 `xfeatPreprocess` 明确写在 `include/rcdl/tasks/features.h`：它把 BGR 做 channel mean、resize、InstanceNorm，输出 `[1,1,in_h,in_w]` 的 float map，供 XFeat 的 NPU 骨干使用。
- `src_rk/xfeat/xfeat_rknn.py` 的 `_preprocess` 同样是 XFeat 专用：RGB channel mean、resize 到固定 `input_size`、返回归一化 map 和缩放因子。
- 因此，XFeat 预处理只在 `matcher_type=xfeat/xfeat_rknn/xfeat_lightglue/xfeat_lightglue_rknn` 路径出现；它是 XFeat 模型的输入适配，不是 SP+LG 的前处理。

### 1.2 SP+LG 的前处理完全不同

- SuperPoint：RGB → luma 灰度（`0.299, 0.587, 0.114` 加权）→ resize 长边 1024（kornia bilinear/antialias）→ 归一化 [0,1] → CNN 骨干。
- LightGlue：直接接收 SuperPoint 输出的 `keypoints`、`keypoint_scores`、`descriptors` 和 `image_size`，不再做图像预处理。
- `src_rk/infrared_rec.py` 的 `transform_matrix` 调用 `extractor.extract(image_ir)` / `extractor.extract(image_vi)`，然后 `matcher(...)`；没有 `xfeat_preprocess` 调用。
- 之前修复 XFeat RKNN 是因为 RCDL 只有 XFeat 稀疏特征任务，我们在研究“备选配准模型”的适配；这不是 SP+LG 集成的前置条件。

### 1.3 一句话回答

> XFeat 预处理是为了让 XFeat 模型的输入满足“归一化 map”契约；SP+LG 不需要它。SP+LG 有自己的 SuperPoint 灰度/缩放预处理，LightGlue 只做特征匹配。

---

## 2. RCDL 现状与能力边界

### 2.1 已有 API

- `rcdl.Engine(path, float_inputs=..., custom_ops=...)`：加载 `.rknn` 或 `.rnpu`，`infer(inputs)` 返回 float32 NCHW 输出；4D 输入按 NHWC 喂入（`--input-type f32` 时 float32）。
- XFeat 专用：`Engine.feature_extractor()`、`rcdl.extract_features`、`rcdl.decode_xfeat`、`rcdl.match_features`、`rcdl.xfeat_preprocess`。
- RCDL 文档 `docs/API.md` 的 “Sparse features and matching” 只列 XFeat；仓库 grep 没有 SuperPoint/LightGlue 实现或 task。

### 2.2 开放 NPU 编译器 `scripts/rnpu`

- 支持：CNN conv/pool/relu/upsample/add；Transformer 线性层/LayerNorm/注意力（fp16 或 `--int8-linear`）；CPU fallback 覆盖 GridSample、InstanceNorm、Softmax、TopK、Gather、Einsum 等。
- 限制：固定输入形状；拒绝 `If/Loop/Scan`、`NonMaxSuppression`、`NonZero`、`Random*` 等；不支持动态 keypoint 数量。
- 文档要求 onnx 1.23 / onnxruntime 1.32；当前 PC label 环境为 onnx 1.18 / onnxruntime 1.23.2（SP 骨干编译仍成功，LightGlue 导出失败）。

---

## 3. 三种集成路线

### 路线 A：保留 SP+LG PyTorch CPU 基线（最小改动，推荐兜底）

- `src_rk/infrared_rec.py` 现有 `transform_matrix` 已实现 SP+LG CPU 路径；`matcher_type` 默认 `superpoint_lightglue`。
- RCDL 只负责 NPU 分割/其他任务，SP+LG 不经过 RCDL。
- 优点：精度不变、无需 XFeat 预处理、无需改 RCDL。
- 缺点：ARM CPU 延迟需板端实测；PC 640×640 CPU 基准约 3.3–3.9s/对（10 对 demo，不含 `cp_subpixel_fine`），native 8000×6000 更重；不能把 PC 耗时等同 RK3588。
- 适合：先确认板端 CPU 耗时是否可接受；若可接受，这是最稳妥方案。

### 路线 B：NPU SuperPoint CNN 骨干 + CPU decoder + CPU LightGlue（推荐先做）

架构：

```
IR/VIS 图像
  → 灰度 + 固定分辨率（如 1024×1024）归一化
  → RCDL .rnpu fp16: SuperPoint CNN 骨干（conv1a..conv4b + convPa/Pb + convDa/Db）
  → 输出 raw logits [1,65,128,128] + raw descriptors [1,256,128,128]
  → CPU decoder: softmax → reshape → NMS → threshold → top-k → grid_sample → L2 normalize
  → PyTorch CPU LightGlue（现有 matcher）
  → 仿射矩阵合成回原 IR/VIS 坐标
```

实施步骤：

1. **导出固定形状 ONNX**
   - 输入 `[1,1,1024,1024]` float32（归一化灰度）。
   - 输出 raw detector logits `[1,65,128,128]` 和 raw descriptor map `[1,256,128,128]`；softmax/NMS/top-k/grid_sample 留在 CPU。
   - 已实测导出 `output/registration_research/sp_backbone_1024.onnx`；onnxruntime 与 PyTorch 对照：scores max diff ≈6.5e-5，descriptors max diff ≈1.1e-3。

2. **编译 RCDL `.rnpu`（fp16）**
   ```bash
   PYTHONPATH=scripts python -m rnpu sp_backbone_1024.onnx sp_backbone_1024_fp16.rnpu \
     --shape 1,1,1024,1024 --input-type f32 --precision fp16 \
     --sample sp_sample.npy --ref sp_backbone_1024_ref.npz
   ```
   - PC 实测编译成功：19 nodes，20 tensors；`NpuConv:12 NpuPool:3 CpuToNpu:1 NpuToCpu:2 Preprocess:1`。
   - CPU 参考编译：26 nodes；`Conv:12 MaxPool:3 Preprocess:1 Relu:10`。
   - 板端推理/精度/耗时未验证。

3. **适配层**
   - 方案 B1（Python，改动小）：在 `src_rk` 新增可选 `rcdl_superpoint.py`，用 `rcdl.Engine` 跑 `.rnpu`，CPU decoder 用 numpy/torch 实现，复用现有 `LightGlue` CPU。RCDL 当前无 SP task，因此这是最直接的集成方式。
   - 方案 B2（C++ task，贴近 RCDL 风格）：在 RCDL 新增 `include/rcdl/tasks/superpoint.h` + `src/tasks/superpoint.cc`，提供 `SuperPointConfig`、`decodeSuperPoint`、`SuperPointFeatureExtractor`；并在 Python binding 暴露。工作量更大，但可复用 RCDL 的 Engine/输出读取机制。
   - 输入契约：`.rnpu` 4D 输入按 NHWC float32 喂入；输出 float32 NCHW。若使用 int8 `.rknn`/`.rnpu` 且输入是归一化 map，Engine 需 `float_inputs=[0]`；fp16 `--input-type f32` 构建按 float32 输入即可。
   - 固定 1024×1024 方形处理分辨率会改变原版“长边 1024 保持比例”的几何；需要用缩放矩阵把处理坐标合成回原 IR/VIS 坐标（类似 XFeat 路径的 `_compose_affine`），并验证匹配质量是否下降。

4. **集成到 `infrared_rec.py`**
   - 新增 `matcher_type="superpoint_rcdl"`（或兼容命名 `superpoint_rknn`）。
   - 复用现有 LightGlue CPU 匹配；失败时回退现有 SP+LG CPU 路径。
   - 板端验收：NPU 输出与 CPU 基线一致性、匹配数/内点率/残差、耗时、连续帧稳定性。

### 路线 C：全 NPU SP+LG（激进，不建议第一步）

- 将 LightGlue 固定 padding N（如 2048）+ mask，禁用早退/剪枝或由 CPU/Python 编排；attention/LayerNorm/linear 走 RCDL `.rnpu` fp16/int8-linear。
- 障碍：
  - LightGlue 动态 keypoint 数量、早退 `break`、点剪枝 `torch.where`/`index_select` 不能直接静态导出。
  - 已实测固定 N=2048 导出失败：legacy TorchScript exporter 因动态形状/`index_put_` 报错；`dynamo=True` 在 torch 2.8/onnx 1.18 因 `prims.transpose` 报错。
  - 需自定义固定形状 wrapper：避开动态形状/control flow，使用 MatMul/Softmax/MatMul 注意力模式，padding mask 作为输入；并匹配 RCDL 要求的 onnx 1.23/ort 1.32。
  - RCDL 没有 LightGlue task；需新增 C++ task 或 Python 编排。
- 15–25ms 仍是估算，未在 RK3588 板端验证；不建议在混合路线 B 验证前投入。

---

## 4. PC 实测记录（非板端）

| 项目 | 结果 | 证据文件 |
|------|------|----------|
| SP 骨干 ONNX 导出 | 成功；5,207,925 bytes；输入 (1,1,1024,1024)，输出 (1,65,128,128)+(1,256,128,128) | `sp_backbone_1024.onnx`、`export_sp.log` |
| ONNX vs PyTorch | scores max diff 6.48e-5；descriptors max diff 1.08e-3 | `check_sp_onnx.log` |
| RCDL CPU 参考编译 | 成功；26 nodes（Conv12 MaxPool3 Preprocess1 Relu10） | `sp_backbone_1024.rnpu`、`compile_sp_cpu.log` |
| RCDL fp16 编译 | 成功；19 nodes（NpuConv12 NpuPool3 CpuToNpu1 NpuToCpu2 Preprocess1） | `sp_backbone_1024_fp16.rnpu`、`compile_sp_fp16.log` |
| LightGlue 固定 N=2048 导出 | 失败（legacy：动态形状/`index_put_`；dynamo：`prims.transpose`） | `export_lg.log`、`export_lg_dynamo.log` |
| XFeat 补丁验证 | 通过；CPU 后处理与参考 XFeat 完全一致（max diff 0）；10 对 demo 合成公式/裁剪/空匹配等测试完成 | `patched_verify.json`、`verify_patched.log` |

说明：以上均为 PC（x86 label Python 3.10 + torch 2.8 + onnx 1.18 + ort 1.23.2）结果；RCDL `.rnpu` 板端运行需要 RK3588 NPU 与 `build/npu_run`，当前未执行。

---

## 5. 建议落地顺序

1. 保留路线 A 作为可用基线，板端实测 SP+LG CPU 耗时与质量。
2. 做路线 B：SP 骨干 `.rnpu` fp16 + `src_rk` 可选适配层（通用 `rcdl.Engine` + CPU decoder + 现有 LightGlue CPU）；固定 1024×1024 处理分辨率并合成仿射回原坐标。
3. 若 B 的 CPU LightGlue 仍超预算，再做路线 C：自定义固定形状 LightGlue ONNX（padding mask、MatMul/Softmax/MatMul 注意力模式、无 control flow），用 RCDL `.rnpu` fp16/int8-linear 编译并新增 task。

---

## 6. 未验证 / 阻塞

- RKNN Toolkit2 转换、INT8 校准、RKNNLite/NPU 板端推理未实测（PC 无 rknn-toolkit2，板 192.168.112.8 之前不可达）。
- RCDL `.rnpu` 板端推理未实测；LightGlue 固定形状导出未成功。
- LoFTR split 仅有 Phase 0 PC 对比脚本，无 backbone/transformer/matching/pipeline 实现与权重；不建议当前投入。
- 目标项目 `src_rk` 的 XFeat 补丁未提交；`git status` 另有无关 `.codegraph/.gitignore` 删除，不应混入本次改动。

---

## 7. 关键文件索引

- 目标项目 SP+LG 路径：`src_rk/infrared_rec.py`（`transform_matrix`、`_feature_match_splg`）
- 目标项目配置：`src_rk/config.py`（`matcher_type` 默认 `superpoint_lightglue`）
- SuperPoint/LightGlue：`src_rk/lightglue/superpoint.py`、`src_rk/lightglue/lightglue.py`
- RCDL 特征任务：`include/rcdl/tasks/features.h`、`src/tasks/features.cc`
- RCDL Python Engine：`python/rcdl/__init__.py`
- RCDL 编译器：`scripts/rnpu/`、`docs/NPU_COMPILER.zh.md`、`docs/OPEN_NPU.zh.md`
- PC 可行性产物：`output/registration_research/sp_backbone_1024.onnx`、`sp_backbone_1024.rnpu`、`sp_backbone_1024_fp16.rnpu`、`sp_backbone_1024_ref.npz`、`export_sp.log`、`compile_sp_cpu.log`、`compile_sp_fp16.log`、`check_sp_onnx.log`、`export_lg.log`、`export_lg_dynamo.log`

---

## 8. 路线 B 实现落地（2026-12-23，`feat/image-matching`）

### 8.1 RCDL 侧已完成

- 新增 `include/rcdl/tasks/superpoint.h` 与 `src/tasks/superpoint.cc`：`SuperPointConfig`、`superpointPreprocess`、`decodeSuperPoint`、`SuperPointFeatureExtractor`；CMake 已接入 `rcdl`。
- `src/python/rcdl_py.cc` 暴露 `SuperPointConfig`、`superpoint_preprocess`、`decode_superpoint`、`SuperPointFeatureExtractor`；`python/rcdl/__init__.py` 新增 `Engine.superpoint_extractor()` 与 `extract_superpoint_features()`。
- 新增 `scripts/superpoint_export.py`：从 `superpoint_v1.pth` 导出固定输入 `[1,1,1024,1024]` 的 CNN 骨干 ONNX（`logits [1,65,128,128]` + `descriptors [1,256,128,128]`）。
- 新增 `tests/test_superpoint.py`（12 项 numpy oracle / 预处理测试）；`docs/API.md`、`docs/MODELS.md` 补充 SuperPoint 契约与用法。
- **板端实测（RK3588，USB ADB 设备 c39726e8928fb3dd，源码副本 `/home/linaro/rcdl-sp`）**：
  - 进入 RK3588 板端本地编译：`cmake --build build -j8 --target rcdl_py` 成功。
  - 板端 pytest：`tests/test_python_exports.py tests/test_superpoint.py tests/test_features.py` 共 **29 passed**。
  - fp16 `.rnpu` 板端 NPU 提取 demo `12_10_2.JPG`（1024×1280）：`N=2048`，`extract` 热身后约 **0.64s/帧**（含 CPU 预处理 + NPU 骨干 + CPU decoder），坐标映射回 1280×1024 原图，descriptor 单位长度。
  - 与 PC PyTorch CPU 参考（同预处理、同固定 1024 输入）对比：2048 个参考点中 **2034 (99.3%)** 被 NPU 结果在 0.01px 内接受；score 相关系数 0.99996；descriptor cosine 均值 0.999994（min 0.999730）。
  - 结论：**SuperPoint CNN 骨干 + 固定 1024 输入的 fp16 `.rnpu` 已在 RK3588 NPU 上跑通并保持精度**；LightGlue 匹配仍在 CPU（未移植到 RCDL）。

### 8.2 尚未完成

- 目标项目 `sc-InfraredRecognition/src_rk` 的 `superpoint_rcdl` 适配层与 `infrared_rec.py` 的 `matcher_type` 接入、坐标仿射合成（RCDL 侧任务只提供特征，LightGlue 匹配仍由 PyTorch CPU 执行）尚未提交；需在目标项目单独做。
- INT8 `.rnpu` 校准/精度未测；当前板端验证的是 fp16 构建。
- LightGlue 固定形状 ONNX 导出与全 NPU 路线（路线 C）仍未做。
- 调研资料中提到的跨模态微调（MINIMA/LightGlue 权重微调）不属于本次部署集成范围，尚未开展。

### 8.3 LightGlue 板端实测（2026-12-23）

在 RK3588 板（USB ADB `c39726e8928fb3dd`）上用板端自带的 **PyTorch 2.0.0 CPU（8 线程）**加载目标项目 `src_rk/lightglue` 的 LightGlue（9 层，`depth_confidence=0.95`、`width_confidence=0.99`）与 `superpoint_lightglue.pth`，输入是 RCDL `SuperPointFeatureExtractor`（fp16 `.rnpu` NPU 骨干 + CPU decoder，`top_k=2048`）提取的 256 维特征。脚本：`output/registration_research/board_splg_bench.py`。

| 图像对 | IR→VIS 尺寸 | RCDL 特征数 | LightGlue 原始匹配 | stop 层 | SP 提取 IR/VIS | LightGlue 匹配 | 端到端/对 |
|---|---|---:|---:|---:|---:|---:|---:|
| 12_10 | 1280×1024 → 8000×6000 | 2048 / 2048 | 391 | 7 | ~0.69s / ~0.69s | ~10.94–11.19s | ~12.34–12.57s |
| 56_1 | 640×512 → 4000×3000 | 2048 / 2048 | 831 | 7 | ~0.70s / ~0.69s | ~9.97–10.64s | ~11.36–12.02s |

- 板端与 PC 参考（同一批 RCDL 特征交给 PC PyTorch 2.8 的 LightGlue）对比：两对图的匹配索引数组**完全一致**（391 / 831，stop 层同为 7），确认板端 LightGlue 推理结果正确。验证脚本：`output/registration_research/verify_board_lg_on_pc.py`，原始数据：`output/registration_research/splg_board_results.json`、`splg_pc_verify.json`。
- 以上 `extract` 时间含 CPU 预处理 + NPU 骨干 + CPU decoder；LightGlue 匹配耗时明显大于特征提取，是当前 RK3588 端到端的主要瓶颈。
- RANSAC 指标：在原图 VIS 像素坐标用 `estimateAffinePartial2D` 阈值 3.0px 时，12_10 内点 9/391（2.3%，内点残差中位 1.39px），56_1 内点 42/831（5.05%，中位 1.87px）——3px 对 8000/4000 宽的可见光原图是很严的阈值；按 PC 640×640 基准同比例放大阈值（VIS 宽度/640）后，12_10 为 195/391（49.9% @37.5px），56_1 为 471/831（56.7% @18.75px）。两种口径的几何尺度与特征分辨率不同，不能直接与 PC 640 基准数值混用，正式验收需固定预处理/坐标/阈值协议。
- 本实测用板端独立脚本跑通了“RCDL SuperPoint NPU 提取 + PyTorch CPU LightGlue 匹配 + RANSAC 仿射估计”；目标项目 `src_rk` 的 `superpoint_rcdl` matcher_type 尚未接入，生产代码路径仍需补这一步。

### 8.4 LightGlue CPU 性能调优（2026-12-23 板端）

在不改变任何模型权重、输入特征、匹配结果的前提下，调优板端 PyTorch CPU 线程数可显著降低 LightGlue 匹配耗时：

- `top_k=2048`、`12_10` 同一批 RCDL 特征，仅改 `torch.set_num_threads`：2 线程 7.78s、3 线程 5.91s、**4 线程 4.96s**、5 线程 8.87s、6 线程 8.46s、8 线程 11.01s；所有设置下 raw=391、stop=7 相同。4 线程（对应 RK3588 的 4 个 A76 大核）比默认 8 线程快约 2.2×。
- 整条链路（RCDL SuperPoint 提取 + PyTorch CPU LightGlue）在 `torch.set_num_threads(4)` 下：`12_10` 端到端 **6.63–6.79s/对**（提取 ~0.70/0.71s，匹配 ~5.23–5.27s）；`56_1` **6.40–6.45s/对**（提取 ~0.70/0.70s，匹配 ~5.00–5.04s）。raw 仍为 391 / 831，stop 层与 3px RANSAC 内点数与 8 线程时一致。
- 降采样点数实验（8 线程）：`top_k=2048` raw 391/831，scale-adjusted inliers 195/471；`top_k=1024` raw 111/403，inliers 38/195（匹配约 3.3–3.5s）；`top_k=512` raw 46/152，inliers 13/75（匹配约 1.0–1.3s）。降点显著损失匹配数/内点，默认仍建议保留 2048 点，优先用 4 线程优化。
- 原始数据：`output/registration_research/splg_threads_results.json`、`splg_tuning_results.json`、`splg_board_results_4t.json`；脚本：`board_lg_threads.py`、`board_lg_tuning.py`、`board_splg_bench.py`（支持 `python3 board_splg_bench.py 4`）。
- 生产接入时可在创建 LightGlue 前/目标项目 `src_rk` 初始化处调用 `torch.set_num_threads(4)`；本次仅在板端测试脚本中验证，尚未改动目标项目运行时代码。

### 8.5 XFeat 作为 detect+describe 的板端对比（2026-12-23）

同一 RK3588 板，RCDL 已有 XFeat 任务（`xfeat_640x480_i8_rk3588.rnpu`，`float_inputs=[0]`，`top_k=2048`，int8 NPU 骨干 + CPU decoder）输出 64 维描述子；分别用 RCDL 余弦 mutual-NN（`match_features`）与目标项目 `xfeat-lighterglue.pt`（LighterGlue：6 层、64→96 维投影、1 head、早退禁用、剪枝 0.95，PyTorch CPU 4 线程）匹配。脚本：`output/registration_research/board_xfeat_bench.py`。

| 图像对 | XFeat 每图提取 | 匹配器 | 原始匹配 | 匹配耗时 | RANSAC 3px 原生内点 | scale-adjusted 内点 |
|---|---:|---|---:|---:|---:|---:|
| 12_10 | ~0.036–0.042s | 余弦 NN | 90 | ~0.049s | 3（3.3%） | 10（11.1%） |
| 12_10 | 同上 | LighterGlue | 198 | ~0.882s | 6（3.0%） | 77（38.9%） |
| 56_1 | ~0.036–0.043s | 余弦 NN | 123 | ~0.063s | 4（3.3%） | 15（12.2%） |
| 56_1 | 同上 | LighterGlue | 206 | ~1.325s | 7（3.4%） | 55（26.7%） |

对比 8.3/8.4 的 SuperPoint+LightGlue（2048 点，4 线程）：SP 提取 ~0.70s/图、LightGlue ~5.0–5.27s、raw 391/831、scale-adjusted 内点 195/471（49.9%/56.7%）。结论：

- **XFeat 可直接作为 detect+describe 特征器**，且比 SP 提取快一个量级；现有 XFeat 特征可接 LighterGlue（已实测）或余弦 NN，**不能直接接 SuperPoint 的 256 维 LightGlue 权重**（维度/训练域不匹配）。
- XFeat+LighterGlue 比 SP+LightGlue 快数倍，但在这两对跨模态 demo 上匹配数和内点明显更少；这与调研中“跨模态需微调/换跨模态权重”的判断一致。若要统一用标准 LightGlue/FastGlue 匹配 XFeat 64 维特征，需要重训对应输入投影/匹配头。
- RCDL 侧需新增统一调度（特征器 superpoint/xfeat × matcher lightglue/lighterglue/fastglue/cosine）才能把这条对照路径产品化；目前仅为板端验证脚本。

### 8.6 MINIMA / FastGlue 检索下载与 MINIMA-LightGlue 板端对比（2026-12-23）

- **MINIMA 已下载**（`output/third_party/`，详见 `MINIMA_FastGlue_MANIFEST.md`）：
  - 源码 zip `MINIMA-main.zip`（34,807,741 bytes，SHA-256 `5691C626…C1C6FB`），已解压 `MINIMA-main/`
  - 权重 `minima_lightglue.pth`（GitHub Release，47,484,144 bytes，SHA-256 `BD981BE2…F5B126`）
  - 训练依赖子模块已补入 `third_party/LightGlue` 与 `third_party/glue_factory_minima`（`glue_factory_minima-main.zip`、`LightGlue-main.zip`）
  - 官方 MINIMA 只提供 `sp_lg`（SuperPoint+LightGlue）、`loftr`、`roma`、`xoftr`；仓库内无 XFeat 实现/权重，**没有官方 MINIMA-XFeat**；已下到的是 MINIMA-LightGlue（256 维）。
- **FastGlue 未找到公开源码/权重**：GitHub 仓库搜索仅有无关的 Go fastglue；论文 HTML/PDF 全文没有 GitHub/code/weights/release 链接。论文已保存为 `output/third_party/fastglue_paper.pdf/.txt`、`fastglue_article.html`。论文说明：以 LightGlue 为基础用 ReLU 线性注意力替换 scaled dot-product attention、GNN 层数降到 5 层、保留 token confidence/pruning；在 SuperPoint 最多 1024 点评测；RK3588 **CPU ONNX** 665.85 ms vs LightGlue 840.45 ms（注意是 CPU ONNX 不是 NPU；与调研笔记 666/822 略有差异，以论文原文为准）。因此 FastGlue 集成目前被“无官方实现/权重”阻塞，只能联系作者或按论文自行改代码并重新训练。
- **FastGlue 扩大检索（2026-12-23）**：OpenAlex（W7167347946）只有 DOI 与 DOAJ location、无仓库全文/代码链接；Crossref 仅出版元数据；Semantic Scholar（paperId 2f98a3ec…）0 citation、只有 OA PDF；arXiv `all:FastGlue` 0 条、OpenReview 0 条、Hugging Face models/datasets/spaces 0 条、Zenodo 0 条；GitHub repo/readme 搜索只命中 Go 的 zerodha/fastglue，相关 repo/issue/commit 查询均 0；Sourcegraph 公共代码搜索 `FastGlue LightGlue` 0 命中（`FastGlue` 仅命中 Z3 `restart_emafastglue` 子串和 Go 框架）；Gitee/GitLab/GitCode 均无结果；GitHub Code Search API 需认证（401）未能穷尽代码级检索；论文全文 PDF 中 github/code/weights/release/supplement 均为 0 次。详细检索表见 `output/third_party/MINIMA_FastGlue_MANIFEST.md`。**结论：截至 2026-12-23 没有发现 FastGlue 图像匹配模型的公开官方仓库或权重，只有论文；需联系作者（Ziang Wang / Tao He 等）索取或自行实现并重训。**
- **MINIMA-LightGlue 板端实测**（同一批 RCDL SuperPoint 2048 点特征、PyTorch CPU 4 线程、9 层默认配置；脚本 `output/registration_research/board_minima_lg_bench.py`）：

| 图像对 | 权重 | 原始匹配 | 匹配耗时 | 3px 原生内点 | scale-adjusted 内点 |
|---|---|---:|---:|---:|---:|
| 12_10 | 原始 superpoint_lightglue | 391 | 5.28s | 9（2.3%） | 195/391（49.9%） |
| 12_10 | MINIMA minima_lightglue | **785** | 4.82s | **22（2.8%）** | **490/785（62.4%）** |
| 56_1 | 原始 superpoint_lightglue | 831 | 5.12s | 42（5.05%） | 471/831（56.7%） |
| 56_1 | MINIMA minima_lightglue | 805 | 4.72s | 40（4.97%） | 469/805（58.3%） |

- 结论：MINIMA-LightGlue 与现有 `LightGlue(features='superpoint', weights=...)` 结构兼容，可直接替换权重，无需改代码/接口；12_10 匹配数与内点显著提升，56_1 基本持平；仅两对 demo，不能替代跨模态完整评测。结果文件：`output/registration_research/minima_lg_board_results.json`。

### 8.7 统一匹配适配层、FixedLightGlue 固定形状 ONNX / RCDL NPU 实测（2026-12-23）

#### 8.7.1 目标项目统一适配层（任务 3）

- 新增 `src_rk/registration_adapter.py`（目标项目未提交工作区）：`UnifiedRegistrationMatcher` 统一 `detector ∈ {superpoint_rcdl, xfeat_rcdl}` × `matcher ∈ {lightglue, lighterglue, cosine_nn}`。
  - 维度契约显式校验：`superpoint_rcdl` 256 维 ↔ `lightglue`；`xfeat_rcdl` 64 维 ↔ `lighterglue`；`cosine_nn` 维度无关。错误组合（如 XFeat 64 维 + SuperPoint LightGlue 256 维权重）构造时直接 `ValueError`，不静默加载。
  - `combo_record()` 记录 detector/matcher、descriptor_dim、RCDL 模型路径、LightGlue/LighterGlue 权重路径、top_k、线程数、cosine 阈值，写日志便于板端 A/B。
  - `extract()` 调 RCDL NPU 特征 task，返回原始图坐标 xy/scores/descriptors 与耗时；`match_features()` 按 matcher 选择 LightGlue、LighterGlue 或余弦 mutual-NN；`match_pair()` 返回 pairs/scores/xy/timing meta。
  - `torch.set_num_threads(4)` 在 matcher 初始化时设置（可用配置 `registration_num_threads` 覆盖）；LightGlue 使用 `torch.inference_mode()`。
- `src_rk/config.py` 新增配置项：`registration_detector`、`registration_matcher`、`rcdl_superpoint_model_path`、`rcdl_xfeat_model_path`、`registration_top_k`、`registration_min_cossim`、`registration_num_threads`、`registration_lightglue_weights`、`registration_lighterglue_weights`。
- `src_rk/infrared_rec.py` 新增 `matcher_type="unified_rcdl"` 分支与 `_feature_match_unified_rcdl()`：RCDL 特征 → 统一匹配 → `cp_subpixel_fine` → `_estimate_affine_partial` → 融合图/四点返回；失败 identity。
- 已通过 `py_compile`；PC 校验 `validate_combo` 正确接受 `superpoint_rcdl+lightglue`、`xfeat_rcdl+lighterglue`、`xfeat_rcdl+cosine_nn`，并拒绝 `xfeat_rcdl+lightglue`（报错提示 64-d vs 256-d 及兼容 matcher 列表）。

#### 8.7.2 FixedLightGlue 固定形状 ONNX（任务 4 前半）

- 新增 `output/registration_research/fixed_lightglue.py`：固定 N=2048 输入 `desc0/desc1 [1,N,256]`、`kpts0/kpts1 [1,N,2]`（归一化坐标）、`valid0/valid1 [1,N,1]`（padding mask）；禁用早退/点剪枝，9 层全部执行；self/cross attention 改写为显式 `MatMul(Q,K^T) → mask → Softmax → MatMul(Attn,V)`；位置编码用显式 sin/cos + RoPE；输出 `sim [1,N,N]`, `z0 [1,N,1]`, `z1 [1,N,1]`，匹配过滤在 CPU 后处理。
- 导出：opset 17，`fixed_lg_2048.onnx`（43.5MB），`fixed_lg_1024.onnx`（43.5MB）；PyTorch 推理校验（关闭早退/剪枝的原版 vs FixedLightGlue）在 12_10 上均为 478 条匹配，匹配索引数组完全一致。
- PC ONNX Runtime 校验（N=2048，12_10）：`sim` 与 PyTorch 最大差 1.08e-3，`z0/z1` 最大差约 5e-4；后处理后匹配 478 条与 PyTorch 完全一致（索引差 0）。
- RK3588 板端 ONNX Runtime CPU 1.14.1，4 线程：N=2048 固定模型 3.463s（3 次：3.487/3.463/3.463s，负载 0.727s）；N=1024 模型 1.15s（1.168/1.155/1.149s）。N=1024 仍高于论文的 840.45ms LightGlue（论文为 1024 点评测、可能有更优线程/构建条件；论文 FastGlue 665.85ms 未复现）。

#### 8.7.3 RCDL `.rnpu` fp16 在 RK3588 NPU 的真实运行（任务 4 核心）

- 编译命令（PC，`scripts/rnpu`）：`PYTHONPATH=scripts python -m rnpu fixed_lg_2048.onnx fixed_lg_2048_fp16.rnpu --shape 1,2048,256 --shape 1,2048,256 --shape 1,2048,2 --shape 1,2048,2 --shape 1,2048,1 --shape 1,2048,1 --input-type f32 --precision fp16` → **编译成功**。日志 `compile_fixed_lg_fp16.log`：4012 nodes / 3611 tensors，其中 `NpuConv:1251`, `NpuDpu:1404`, `NpuAdd:72`，但同时有 `CpuToNpu:221`, `NpuToCpu:275`, `Gather:54`, `Transpose:129`, `Reshape:324`, `Concat:76`, `Mul:92`, `Split:36`, `Cos/Sin:2` 等大量 CPU 侧算子/切换。模型 37.6MB。
- RK3588 板端 `rcdl.Engine` 真机运行 fp16 `.rnpu`（USB ADB，Cortex-A76×4 + A55×4，模型加载 1.303s）：N=2048、12_10 一对，3 次 `infer` 耗时 **2.935s / 2.870s / 2.871s，中位 2.871s**（输出 `sim,z0,z1` 直接由 Engine 返回）。
- 与板端 PyTorch CPU 4 线程（同批 2048 点特征，默认早退+剪枝）的 4.96–5.27s 相比：**约 1.7× 加速**；与板端 ONNX Runtime CPU 4 线程固定模型 3.463s 相比：**约 1.2× 加速**。没有达到论文 665/840ms 的绝对数字。
- 精度（同一批 RCDL SuperPoint 特征，12_10）：RCDL fp16 `sim` 相对 ORT/PyTorch 最大差 2.29、均值 0.153（fp16 量化漂移）；后处理匹配 482 条 vs ORT 478 条，重叠 466 条；3px 原生 RANSAC 内点均为 11（RCDL 内点残差均值 1.339px vs ORT 1.303px），几何质量基本一致。当前只验证 1 对 demo，需扩大到 10 对/跨模态集。
- 结论：**LightGlue 固定 N=2048 的 ONNX 已成功编译为 RCDL `.rnpu` 并在 RK3588 NPU 上实际运行、提速约 1.7×**；当前瓶颈是编译器将 attention 大量算子留在 CPU（221 个 CpuToNpu / 275 个 NpuToCpu 切换）导致多段执行，离论文的 CPU ONNX 840ms 仍远，也说明继续消除 Transpose/Gather/Reshape 等 CPU 节点是下一步提速重点。

#### 8.7.4 CPU 低风险优化结论（任务 5）

- 板端 ONNX Runtime 1.14.1 CPU（4 线程）跑固定 LightGlue ONNX：N=2048 3.46s、N=1024 1.15s，优于 PyTorch CPU 4 线程默认路径约 1.4×（2048 口径），可作无 NPU 时的折中。
- PyTorch 4 线程 + `torch.inference_mode()` 已写入统一适配器；实测 `torch.inference_mode` 单独收益未单独量化（时间有限，后续可加）。
- CPU 亲和性：板子 affinity 0-7（A76 大核应为 4-7，max 2352MHz，A55 max 1800MHz），尚未做 taskset 绑定 A/B 实测，列为后续。
- `top_k=1024` 会明显降低匹配数/内点：已测 raw 111/403、scale-adjusted inliers 38/195（对比 2048 的 391/831、195/471），默认不推荐。

### 8.8 RKNN Toolkit 2.5.0 路线实测与结论（2026-12-23）

#### 8.8.1 转换环境与关键坑

- 转换环境：WSL `/root/venv-rknn250`（`rknn-toolkit2` 2.5.0，目标 `rk3588`）；脚本 `output/registration_research/convert_lg_rknn.py`、校准集生成 `make_rknn_calib.py`、板端脚本 `board_fixed_lg_rknn.py` / `board_compare_rknn.py`（均为本地 `output/` 工作区产物，不入库）。
- 板端：`rknn-toolkit-lite2` 2.3.2 + `librknnrt.so`。系统默认 `/usr/lib/librknnrt.so` 为 2.0.0b0，与 2.5.0 编译模型版本不匹配；实测临时切换到 `/userdata/local/tmp/v250_notes/lib/librknnrt.so`（2.5.0）后耗时仍为 ~5.0s，与 2.0.0 runtime 的 5.13s 基本一致，**排除了 runtime 版本导致的性能差异**（测试后已恢复系统库）。
- 编译器溢出根因（不是 attention）：RoPE 位置编码中 `[1,8,N,32]`（N≥1024）的 72 个 RoPE `Mul` 节点触发 RKNN `REGTASK: The bit width of field value exceeds the limit`（N=1024 未规避时报 78041 次，N=2048 报数十万行、日志膨胀到 22 万行且不收敛）。线性层、self/cross attention 与最终 sim 在 N=1024 均可干净编译。
- 规避方案：用 `list_rope_muls.py` 从 ONNX 追踪 Cos/Sin 下游，导出 `rope_mul_names.txt`（72 个张量名），通过 `RKNN.config(op_target={name: "cpu"})` 仅把这批 RoPE Mul 放 CPU，其余线性与 attention 留 NPU：
  - N=1024：`targeted.rknn`，0 次 REGTASK，34.0s 编译成功（71.08MB）。
  - N=2048：`targeted_2048.rknn`，648 次 REGTASK 警告（名单按 1024 图生成，2048 仍有少量节点名差异）但 `build ret 0`，53.4s 导出成功（94.64MB）。
  - 反例：`Cos=cpu,Sin=cpu`、`Mul=cpu,Add=cpu,Cos=cpu,Sin=cpu`、`optimization_level=0/1/2`、`enable_flash_attention=True` 均不能消除溢出（FlashAttention 单独启用报 44380 次 REGTASK）。

#### 8.8.2 板端耗时（12_10，RK3588，4 次推理中位数）

| 后端 | N | 中位耗时 | 相对 PyTorch CPU |
|---|---|---|---|
| PyTorch CPU 4 线程（原版，早退+剪枝） | 2048 | 4.96–5.27 s | 1.0× |
| ONNX Runtime CPU 4 线程（固定模型） | 2048 | 3.463 s | 1.45× |
| ONNX Runtime CPU 4 线程（固定模型） | 1024 | 1.15 s | — |
| **RCDL `.rnpu` fp16（NPU）** | 2048 | **2.871 s** | **1.73×** |
| RKNN fp16（RoPE Mul=cpu，2.0.0 runtime） | 2048 | 5.129 s | 0.97× |
| RKNN fp16（2.5.0 runtime，NPU_CORE_0_1_2） | 2048 | 4.974–5.201 s | ~1.0× |
| RKNN fp16（RoPE Mul=cpu） | 1024 | 2.079 s | — |
| RKNN fp16 | 128 | 0.0873 s | ORT 同 N 为 0.0948 s |

RKNN int8（两组 2048 点样本校准，86.3s 编译）：5.959–6.083 s，比 fp16 更慢。

#### 8.8.3 板端精度（对比 ONNX Runtime CPU，12_10）

| 模型 | `sim` 最大/平均绝对差 | ORT 匹配 / RKNN 匹配 / 重叠 |
|---|---|---|
| RKNN fp16 N=2048 | 3.176 / 0.302 | 478 / 488 / 466 |
| RKNN fp16 N=1024 | 1.555 / 0.148 | 112 / 109 / 108 |
| RKNN int8 N=2048 | 28.876 / 4.092 | 478 / 360 / **200**（精度崩溃） |

#### 8.8.4 结论与选型

1. **RKNN 路线在 FixedLightGlue N=2048 上未带来提速**：fp16 与板端 PyTorch CPU 相当，比 ONNX Runtime CPU 慢约 1.5×，比 RCDL `.rnpu` NPU 慢约 1.8×；int8 更慢且精度不可用。原因是 RoPE Mul 被强制放 CPU 引起频繁 NPU/CPU 数据往返，而 RKNN 未把完整 attention 融合成高效 NPU 段。
2. **推荐 NPU 路线仍为 RCDL `.rnpu` fp16**（2.871s @ N=2048，RANSAC 内点与 ORT 一致）；RKNN 结果保留作为横向对照，统一适配层暂不引入 RKNN matcher 后端。
3. 若要进一步逼近 FastGlue 论文的 665/840ms，下一阶段应优先改造 RCDL 侧 ONNX 图：消除 RoPE/attention 的 Transpose/Gather/Reshape 与 221/275 段 CpuToNpu/NpuToCpu 切换，或评估更少的 N（需按真实检测点数而非强制截断），而非切换 RKNN。

### 8.9 多算法 × 三路线 RK3588 实测对比（2026-12-23）

统一脚本 `output/registration_research/board_matrix3.py`（本地工作区，不入库），同一输入、同一板端、同一计时口径，对比三条 NPU 路线（注：ALIKED 的 RCDL 失败、SuperGlue `.rnpu` 挂起、LoMa RKNN 溢出三项已在 8.10 节修复，最终数据以 8.10 为准）：

- `rknn_lite`：RKNN Toolkit 2.5.0（WSL `/root/venv-rknn250`）转换 `.rknn` + 板端 `rknn-toolkit-lite2` 2.3.2 / `librknnrt.so` 2.0.0b0 运行
- `rcdl_rnpu`：RCDL 编译器（`python -m rnpu`）编译 `.rnpu` + 板端 `rcdl.Engine` 运行（`RCDL_OPEN_NPU=0` 仍走 NPU，加载 `.rnpu`）
- `rcdl_rknn`：`.rknn` 模型由 `rcdl.Engine` 直接加载运行
- 参考基线 `ref_ort`：板端 ONNX Runtime CPU（1.14.1，4 intra 线程）

测试输入：检测器统一用 `12_10_1.JPG`（SuperPoint 1024×1024 灰度；XFeat/ALIKED 640×640）；匹配器统一用 `splg_12_10.npz` 的 SuperPoint 特征（LightGlue / MINIMA-LG 取 N=2048；SuperGlue / LoMa 取 N=1024，LoMa 权重 `loma_B.pt` 已补齐）。耗时均为 3–4 次推理中位数（秒）。

#### 8.9.1 检测器

| 模型 | ORT CPU | RKNN Lite | RCDL `.rnpu` | RCDL `.rknn` | 备注 |
|---|---|---|---|---|---|
| SuperPoint 1024 | 1.877 | 0.382 | **0.328** | 0.365 | `.rnpu` 最快；三 NPU 路输出相对 ORT 一致（logits max 0.464、desc max 6.23） |
| XFeat 640 | 0.045 | 0.053 | **0.020** | 0.053 | `.rnpu` 比 ORT 快 2.3×；误差最小（feats max 0.034 vs RKNN 0.246） |
| ALIKED 640 | 1.006 | 失败 | 失败 | 失败 | 见 8.9.4 |

#### 8.9.2 匹配器

| 模型（N） | ORT CPU | RKNN Lite | RCDL `.rnpu` | RCDL `.rknn` | 输出误差（相对 ORT，max/mean） |
|---|---|---|---|---|---|
| LightGlue（2048） | 3.466 | 4.998 | **2.886** | 5.104 | `.rnpu` sim 2.290/0.153；RKNN sim 3.176/0.302 |
| MINIMA-LightGlue（2048） | 3.478 | 5.142 | **2.873** | 5.072 | `.rnpu` sim 2.486/0.114；RKNN sim 5.032/0.221 |
| SuperGlue（1024） | 1.608 | **0.625** | 挂起（>60s） | 0.621 | cost max 2.286/mean 0.100（RKNN 路精度可用） |
| LoMa（1024） | 1.155 | 2.042（输出无效） | **0.749** | 2.098（输出无效） | `.rnpu` sim 0.135/0.063；RKNN 输出全 inf/z≈-6488 |

要点：

1. **RCDL `.rnpu` 在两个 LightGlue 类匹配器上稳定领先**：LightGlue 2.886s、MINIMA 2.873s、LoMa 0.749s，分别约为 RKNN 的 1.7×/1.8×/2.7× 加速，也快于 ORT CPU。LoMa RCDL `.rnpu` 精度最好（sim max 0.135）。
2. **RKNN 路线在 LightGlue/MINIMA N=2048 慢于 ORT CPU**（约 5s），与 8.8 节结论一致；LoMa 虽快于 ORT 但 fp16 输出数值崩溃（全 inf），不可用。
3. **SuperGlue 是唯一 RKNN 明显的优势项**：N=1024 下 RKNN Lite 0.625s（比 ORT 1.608s 快 2.6×，比 PyTorch 基线快）；但 RCDL `.rnpu` 编译成功、加载成功（0.19s）后推理挂起（`--legal 0` 重编仍挂起），`.rknn` 经 RCDL 加载正常（0.621s），因此 SuperGlue 只能走 RKNN/rcdl_rknn。
4. **RCDL `.rknn` 与 RKNN Lite 等价**：耗时与数值误差基本一致（LoMa 2.098 vs 2.042；LightGlue 5.104 vs 4.998），差别主要是 RCDL Engine 加载耗时更高（0.6–0.86s vs 0.2–0.6s）。适合统一由 RCDL 运行时托管 `.rknn`，但不会带来相对 RKNN 的性能提升。
5. **LoMa 说明**：LoMa 训练使用 DeDoDe 描述子，本轮统一用 SuperPoint 256 维特征做后端等价性/性能测试（OOD 输入，softmax 乘积分数接近均匀，匹配阈值 0.1 下匹配数为 0，故 LoMa 仅报告数值误差与耗时，不报告匹配内点）。RCDL `.rnpu` 的 LoMa 输出与 ORT 高度一致（sim max 0.135），可视为后端正确；RKNN 输出数值溢出需标为无效。

#### 8.9.3 选型结论（按模型）

- **LightGlue / MINIMA-LightGlue**：首选 RCDL `.rnpu` fp16（N=2048 约 2.87–2.89s）。
- **LoMa**：首选 RCDL `.rnpu` fp16（N=1024 0.75s，数值正确）；RKNN fp16 目前不可用（输出 inf）。
- **SuperGlue**：当前仅 RKNN 路线可用（0.625s），RCDL `.rnpu` 运行时挂起待排查。
- **SuperPoint / XFeat**：RCDL `.rnpu` 最快且精度更好（XFeat 0.020s、SuperPoint 0.328s）。
- **ALIKED**：两条 NPU 路线当前都不可用（见下），只有 ORT CPU 1.0s 可用。

#### 8.9.4 ALIKED 失败记录

- RKNN Toolkit 2.5.0：`load_onnx` 后 `build` 在优化规则 `squeeze_nd_add` 抛 `AttributeError: 'IRGraph' object has no attribute 'node_use_target_const'`（传入 `disable_rules=['squeeze_nd_add']` 也无法绕过），与 ALIKED 可变形卷积中的 GatherND/动态 Shape/Squeeze 有关。
- RKNN Toolkit 2.3.0：转换流程可进入编译，但再次触发 `REGTASK: The bit width of field value exceeds the limit`（大量日志、不收敛），同 LightGlue 的寄存器位宽问题。
- RCDL `.rnpu`：用 `--legal 0` 可以编译成功（1.4MB），但板端 `rcdl.Engine` 加载时报 `NpuConv: an fp16 lookup-table output whose tensor scale is not the table's step`（`/block1/gate/Selu_output_0`），属于 RCDL fp16 LUT 对 Selu 的编码/校验缺陷；未继续绕过。
- 对比：ALIKED 完整 ONNX 的后处理在 CPU/PyTorch，本轮仅对比骨干（score_map/feature_map 静态导出），ORT 骨干约 1.0s。

### 8.10 三项阻塞问题修复与复测（2026-12-23 晚）

8.9 节遗留的三项阻塞（ALIKED RCDL Selu LUT、SuperGlue `.rnpu` 挂起、LoMa RKNN 数值溢出）已全部定位并修复，复测数据如下（同一板端、同一输入、`board_matrix3.py`，3–4 次中位数，单位秒）。

#### 8.10.1 修复内容

1. **ALIKED：RCDL fp16 Selu LUT 校验失败**
   - 根因：编译器 `scripts/rnpu/npu.py` 的 `plan()` 对无激活卷积尝试 `fuse_table()` 融合表链时，没有检查该张量是否满足 `lut_step(ACT_TABLE, ...)` 的步长约束（值域或采样点超出 15000 步时返回 None）。仍然融合后生成的 kTable 卷积没有 `lut_step`，运行时用 `2^-12` 建表而张量 scale 仍为 1.0，加载即报 `NpuConv: an fp16 lookup-table output whose tensor scale is not the table's step`。
   - 修复：融合前先检查 `table_chain(out)` 且 `lut_step(ACT_TABLE, ch[1]) is not None` 才融合，否则保持表链在 CPU 上精确执行。默认（真实图像输入）编译即可通过，无需 `--legal 0`。
   - 复测：`aliked_backbone_640.rnpu` 板端 `rcdl_rnpu` 加载 0.597s，推理 **0.533s**（ORT 0.968s，提速 1.8×）；相对 ORT 误差 `score_map` max 0.0117 / mean 9.9e-5，`feature_map` max 0.00315 / mean 1.4e-4。RKNN 路线本轮未改动（仍受 `squeeze_nd_add` 规则与 REGTASK 溢出阻塞），ALIKED 现在至少有可用的 NPU 路线（RCDL `.rnpu`）。

2. **SuperGlue：RCDL `.rnpu` 推理挂起**
   - 根因：并非死锁。编译把 72 个 `Einsum`（注意力 `bdhn,bdhm->bhnm` 与加权和 `bhnm,bdhm->bdhn`）原样下发；RCDL 的通用 CPU Einsum 内核按索引逐元素循环、每个乘积累加都带除法与向量分配，N=1024 时单次几十毫秒、72 个叠加达到数十分钟，看起来像挂起（`RCDL_NPU_TRACE` 显示一直停在某个 Einsum 步骤）。
   - 修复：`scripts/rnpu/ir.py` 新增 `lower_einsum()`（在 `lower_forms()` 中调用），把两操作数、无省略号、带 `->` 的 Einsum 重写为 Transpose + 批量 MatMul（走分块打包的 Gemm 内核），其形状与置换由方程和已推断形状推导，不满足条件的一律跳过。另在 `src/npu/model.cc` 增加 `RCDL_NPU_TRACE=1` 调试开关，逐步打印 NPU 段/CPU 算子，便于后续定位类挂起问题。
   - 复测：`fixed_superglue_1024.rnpu` 板端 `rcdl_rnpu` 加载 0.431s，推理 **0.787s**（ORT 1.602s，RKNN Lite 0.625s）；相对 ORT `cost` max 1.243 / mean 0.0253，优于 RKNN 路（max 2.286 / mean 0.0996），且已快于 CPU 基线，但 RKNN 仍快约 21%。

3. **LoMa：RKNN fp16 输出全 inf / z≈-6488**
   - 根因：不是导出错误，而是模型本身在第 4、5 层 cross-attention 的 `q·kᵀ` logits 极大（原始值 6.0e6，缩放后 7.5e5 / 1.5e5），超过 fp16 上限 65504；RKNN fp16 下 MatMul 输出直接变 inf，经 Softmax 后全图污染（`sim` 全 inf，`z0/z1` 崩到 -6488）。ORT/RCDL 用 fp32 路径计算故正常。此前尝试用 `op_target` 把这几个 MatMul/Add 放 CPU，但这些张量在 RKNN 图优化阶段被融合/改名，`op_target` 名称校验报 `Invalid key`。
   - 修复：在 `export_loma_fixed.py` 的 self/cross attention 中对 key 做**减均值**（`k - mean(k)`，按 token 维）。由于 `softmax(q·(k-c)) = softmax(q·k)`（每行只差一个常数），数学上等价；它消去了 logits 中巨大的公共分量。实测新 ONNX 中间张量超过 60000 的个数从 8 个降为 0（真实样本 L4 cross logits 从 753287 降到 3353，随机样本 711319 → 29123）；新旧 ONNX 的 ORT 输出差：sim max 6.9e-5、z0 max 4.7e-6，完全等价。RKNN 转换时仅需把 RoPE Mul 放 CPU（`--op-target-file thirdparty_models/loma_centered_rope_mul_names.txt`，72 个，规避既有的 REGTASK 溢出），编译 50.6s、0 条 REGTASK 告警，产物 `fixed_loma_1024_centered.rknn`（71.9MB）。
   - 复测（居中化产物已替换板端 `fixed_loma_1024.*`，旧产物本地备份为 `fixed_loma_1024_uncentered.*`）：四条路线输出全部有限；质量脚本 `loma_quality.py` 三条路线均 `finite=true`（LoMa 用 SuperPoint 特征属 OOD，阈值得 0 匹配，仍只报数值一致性）。

#### 8.10.2 复测汇总（修复后）

| 模型 | 路线 | 耗时 (s) | 相对 ORT 误差 (max / mean) | 结论 |
|---|---|---|---|---|
| ALIKED 640 | ORT CPU | 0.968 | — | 参考 |
| | RCDL `.rnpu` | **0.533** | score 0.0117/9.9e-5；feat 0.00315/1.4e-4 | **可用，推荐**（RKNN 两路仍不可用） |
| SuperGlue 1024 | ORT CPU | 1.602 | — | 参考 |
| | RKNN Lite | **0.625** | cost 2.286/0.0996 | 可用，最快 |
| | RCDL `.rnpu` | 0.787 | cost 1.243/0.0253 | **已修复**，精度更好，速度接近 |
| | RCDL `.rknn` | 0.621 | cost 2.286/0.0996 | 可用 |
| LoMa 1024 | ORT CPU | 1.155 | — | 参考 |
| | RCDL `.rnpu` | **0.741** | sim 0.139/0.066；z 0.026/0.017 | **可用，推荐** |
| | RKNN Lite | 2.156 | sim 0.287/0.116；z 0.027/0.013 | **已修复**，数值正常但慢于 ORT |
| | RCDL `.rknn` | 2.266 | sim 0.287/0.116；z 0.027/0.013 | 可用（与 RKNN Lite 等价） |

#### 8.10.3 更新后的选型结论

- **LightGlue / MINIMA-LightGlue**：首选 RCDL `.rnpu` fp16（约 2.87–2.89s）。
- **SuperGlue**：RCDL `.rnpu` 已修复可用（0.787s，精度最优）；若只看速度选 RKNN Lite（0.625s）。
- **LoMa**：首选 RCDL `.rnpu`（0.741s，精度最好）；RKNN Lite/rcdl_rknn 数值已恢复可用（2.16/2.27s），较 ORT 慢。
- **ALIKED**：走 RCDL `.rnpu`（0.533s）；RKNN 仍不可用。
- **SuperPoint / XFeat**：RCDL `.rnpu` 最快且精度更好（XFeat 0.020s、SuperPoint 0.328s）。
- 代码改动：`scripts/rnpu/ir.py`（`lower_einsum`）、`scripts/rnpu/npu.py`（LUT 表链融合门控）、`src/npu/model.cc`（`RCDL_NPU_TRACE`）；`tests/test_rnpu_graph_forms.py / test_rnpu_npu_nodes.py / test_rnpu_attention.py` 17 passed / 42 skipped。
