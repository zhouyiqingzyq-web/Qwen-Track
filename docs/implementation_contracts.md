# 当前实现接口与数据流

本文件描述 `configs/hot.yaml` 默认形状。`B` 为批量，`T=2` 为搜索帧数，`K=4` 为隐式 token 数，`D` 为 DaSSP 维度，`Dv/Dq` 以真实 Qwen 配置为准。所有框在 crop 内用归一化 `xywh`，在线结果在原图用像素 `xywh`。

| 阶段 | 输入 | 输出与约束 |
|---|---|---|
| `read_manifest/read_cube` | 显式域、波段、layout、归一化、帧和标注 | HWC float32 `[0,1]`；可含前置 3 通道伪彩。manifest 路径、波段数与可见性逐项检查。IMEC25 5×5 mosaic 的 25 band 与独立伪彩组成 28 通道；框为逐项 `floor(raw_gt/5)` 后的解码网格像素 `xywh`，`gt_transform` 进入 split 指纹。 |
| `SparseHOT` | 同序列首模板与不重复、有序搜索索引 | 模板 `B×(C或C+3)×128×128`，搜索 `B×T×(C或C+3)×256×256`，框 `B×T×4`。最大间隔仅用于采样。 |
| `TrackerNet.split_input` | 域名、3 个伪彩 band 索引 | 原生 HSI `C` 与视觉 RGB `3` 分开。域与 band 数需匹配。 |
| `OfficialDaSSP.forward` | 模板/搜索原生 HSI 与 RGB | 模板 `B×64×D`、搜索 `B×256×D`；CE 保留率 1，联合编码。 |
| `QwenFoundation.encode` | 学习的 3 通道视图 | 三层未合并 token：模板 64/搜索 256；Merger 与每组 DeepStack：模板 16/搜索 64。 |
| HSVA | 原生 dense + 三层 Vision dense | 各层 `LN→Linear` 残差相加，输出原 grid 与维度。层数/shape 错误应抛异常。 |
| SCCI | 光谱条件 Merger `z16/x64`、历史 `K`、Query `K` | Decoder 序列长度 `16+4+64+4=88`；原生因果 Attention，DeepStack 仅注入视觉位置。 |
| IIFL | Decoder search/query hidden、dense search | 当前 `P:B×K×D` 同时调制当前 dense 特征并作为下一帧显式输入。训练只 detach 下一帧副本。 |
| CENTER + loss | dense search `B×256×D`，GT `B×4` | 原生 Head 输出 score `B×1×16×16`、size/offset `B×2×16×16`、`pred_boxes:B×1×4 cxcywh`。训练按预测峰值框算 L1/GIoU；Gaussian focal 的半径随 GT 尺寸变化。 |
| 在线测试 | 首帧 GT、后续连续图像 | 仅首帧 GT 初始化；后续上一预测框裁剪、回映、更新；每个新序列清空隐状态。 |

冻结预训练权重仅令其参数无梯度；不在 HSVA/SCCI 前向外层使用 `torch.no_grad()`。Qwen 输入适配器仍须通过冻结网络获得梯度。当前 `mode: smoke` 的 `TinyNative/TinyFoundation` 仅验证工程流，不用于论文基线。完整数值等价性与 HOT 官方指标协议仍待验。
