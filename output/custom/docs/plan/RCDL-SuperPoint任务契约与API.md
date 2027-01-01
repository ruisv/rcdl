# RCDL SuperPoint 任务契约与 Python API

> 本文件原为对仓库 `docs/API.md`、`docs/MODELS.md` 的两处新增说明；按项目约定移到
> `output/custom/docs/` 下，不再改动 `docs/`。对应实现分支：`feat/image-matching`。

## Python API

RCDL 的 SuperPoint 任务采用与 XFeat 相同的混合拆分，但模型只输出两张原始密度图，全部筛选由 CPU 完成：

```python
e  = rcdl.Engine("models/superpoint_backbone_1024_fp16.rnpu")   # fp16, f32 input
sp = e.superpoint_extractor(config=rcdl.SuperPointConfig())     # default top_k=2048
fa = rcdl.extract_superpoint_features(sp, frame_a)              # BGR uint8 HxWx3
fb = rcdl.extract_superpoint_features(sp, frame_b)
# fa.xy (N,2) original pixels, fa.scores (N,), fa.descriptors (N,256) unit rows
```

导出的骨干网络接收**固定方形**归一化灰度输入（例如 `[1,1,1024,1024]`，`--input-type f32 --precision fp16`），输出 `logits [1,65,H/8,W/8]` 与 `descriptors [1,256,H/8,W/8]`。CPU decoder 依次完成：65 通道 softmax（最后一维是 reject bin）、按 XFeat 方式 scatter 回全分辨率、SuperPoint 的两遍 simple NMS、边界剔除、阈值筛选、top-k，以及带 L2 归一化的双线性描述子采样（`align_corners=True`、零填充）。`SuperPointConfig` 提供 `detection_thresh`（0.0005）、`nms_radius`（4）、`remove_borders`（4）与 `top_k`（2048）。

关键点坐标按参考实现的半像素约定映射回**原图像素**：`(p + 0.5) * scale - 0.5`。固定方形输入改变了参考实现中“长边 1024、保持比例”的 resize 几何，因此需要几何变换的调用方必须把模型坐标系中的变换合成回原图坐标系（与 XFeat RKNN 路径相同的尺度合成规则）。

int8 构建同样需要 `float_inputs=[0]` —— SuperPoint 的输入是 `[0,1]` 区间的归一化 map，不是 u8 图像字节；若 Engine 的输入不是 float32，提取器会直接报错。纯函数同样暴露：

- `rcdl.superpoint_preprocess(bgr, in_w, in_h)` → `(input, scale_x, scale_y)`
- `rcdl.decode_superpoint(logits, descriptors, config, scale_x, scale_y)`

**匹配**不属于本任务：LightGlue 是 Transformer，目前在 PyTorch CPU 上运行；调用方在 RCDL 之外把 SuperPoint 特征交给该匹配器（或通用余弦匹配器）。

## 模型契约与实现说明

**SuperPoint 以相同思路再拆分一层。** RCDL 不在 NPU 上运行完整的 SuperPoint head：导出图是连续的 CNN 骨干（`conv1a..conv4b`、`convPa/Pb`、`convDa/Db`），固定输入 `[1,1,S,S]`（默认 `S=1024`），两个原始输出 `logits [1,65,S/8,S/8]` 与 `descriptors [1,256,S/8,S/8]`。65 通道 softmax、两遍 simple NMS、边界剔除、阈值和 top-k 留在 CPU 代码中，带 `align_corners=True` 的双线性描述子采样和逐描述子 L2 归一化也在 CPU。这样计算图只包含直线型 CNN —— 没有 `If`、`TopK`、`NonZero`、`GridSample` 或动态关键点数量 —— 开放 NPU 编译器可在 fp16 下接收它（PC 编译：19 nodes，12 个 `NpuConv`，3 个 `NpuPool`）。

**RK3588 板端已验证（2026-12-23，USB ADB RK3588）：** fp16 `.rnpu` 端到端提取 demo `12_10_2.JPG`（1024×1280）得到 `N=2048`，经过热身之后的 `extract` 约 **0.64s/帧**（含 CPU 预处理 + NPU 骨干 + CPU decoder）。与相同预处理、相同固定 1024 输入的 PC PyTorch CPU 参考对比：2048 个参考点中 **2034（99.3%）** 在 0.01px 内命中；分数相关系数 **0.99996**；描述子余弦均值 **0.999994**（最小 0.999730）。板端 `tests/test_python_exports.py tests/test_superpoint.py tests/test_features.py` 共 29 项通过。

输入是 `superpointPreprocess` 计算出的 `[0,1]` 归一化灰度 map（Rec.601 luma `0.299R + 0.587G + 0.114B`，双线性 resize 到固定方形，`/255`；注意这里是普通双线性 resize，不是 kornia 的抗锯齿 resize，因此强边缘附近的描述子可能与 PyTorch-kornia 参考略有差异）。int8 构建需要 `float_inputs=[0]`；fp16 `--input-type f32` 构建已直接接收 float32。固定方形处理分辨率不同于参考实现的“长边 1024、保持比例” resize，做几何估计的调用方必须把关键点/仿射矩阵映射回原图（`scale_x = width/S`、`scale_y = height/S`，关键点 `(p + 0.5) * scale - 0.5`）。

`scripts/superpoint_export.py` 从公开的 `superpoint_v1.pth` 权重导出骨干；匹配留在 RCDL 之外：当前 IR/VIS 集成仍在 CPU 上使用 PyTorch LightGlue。对 LightGlue 做跨模态微调（调研中性价比最高的精度步骤）与本任务相互独立，尚未开展。
