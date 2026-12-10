# QwenHSTrack 当前实现：结构、数据流、梯度与在线状态

> 对应当前工作区 `QwenHSTrack` 源码（2026-12-10）。本页是**实现图**；原 [01–27 号图](https://github.com/zhouyiqingzyq-web/Qwen-Track/tree/main/docs/figures) 同时收录历史草案和研究建议，不能全部当作现有功能。正式模型默认参数见 `configs/hot.yaml`，轻量 smoke 模型见 `configs/smoke.yaml`。图中的 `B` 为批量大小、`C` 为原生波段数、`D` 为 DaSSP token 维度、`Dq` 为 Qwen Decoder 维度、`K=4` 为隐式 token 数。

## 1. 端到端调用图

```mermaid
flowchart LR
  M[HOT manifest: domain / layout / bands / frames / boxes / visible] --> R[read_manifest + read_cube]
  R --> S[SparseHOT: 有序模板/搜索采样]
  S --> C[crop: 模板 z / 搜索 x / 裁剪坐标 GT]
  C --> A[backward_snippet]
  A --> N[TrackerNet.forward]
  N --> L[tracking_loss: focal + 5 L1 + 2 GIoU]
  L --> O[AdamW / 可选 StepLR / checkpoint]
  R --> E[OnlineTracker.initialize: 首帧 GT]
  E --> T[OnlineTracker.track: 上一预测框裁剪]
  T --> N
  N --> H[CENTER: score / size / offset]
  H --> D[decode + map_back + clip_box]
  D --> T
  D --> P[逐序列 xywh + 内部 OPE metrics.json]
```

对应源码：`qhst/protocols/{manifest,spectral,geometry}.py`、`qhst/data/sampler.py`、`qhst/training/{actor,trainer,optimizer,checkpoint}.py`、`qhst/evaluation/{online,runner,metrics}.py`。`tracking/train.py` 与 `tracking/test.py` 提供同类跟踪工程的入口；`lib/train`、`lib/test` 是接口层，核心实现只保留一份。

## 2. 模型总图与张量尺寸

```mermaid
flowchart TB
  I[模板 z: B×C×128×128<br/>搜索 x: B×C×256×256] --> SPLIT[split_input: 原生 HSI / 伪彩 RGB]
  SPLIT --> DS[DaSSP ViPT: 模板和搜索联合编码<br/>HSI prompt + domain adapter]
  SPLIT --> VIEW[learnable 1×1 spectral view<br/>伪彩 logit 残差]
  VIEW --> QV[冻结 Qwen Vision]
  DS --> F[密集特征 fz: B×64×D<br/>fx: B×256×D]
  QV --> VL[3 层未合并视觉 token<br/>模板 64 / 搜索 256]
  QV --> MG[Merger token<br/>模板 16 / 搜索 64]
  QV --> DEEP[3 组 DeepStack token]
  VL --> FUSE[三层 LN + Linear + 小增益残差]
  F --> FUSE
  FUSE --> FC[融合后密集 fz / fx]
  FC --> COND[2×2 池化 + LN + Linear<br/>光谱条件残差]
  MG --> COND
  COND --> SEQ[因果序列: z16, P_prev4, x64, Query4]
  DEEP --> DEC[冻结 Qwen Decoder 前 6 层<br/>视觉位置 DeepStack 注入<br/>裁剪时跳过完整模型末端 RMSNorm]
  SEQ --> DEC
  DEC --> SH[search hidden → 上采样到 256 token]
  DEC --> QH[Query hidden → P_current]
  SH --> REL[search / P_current sigmoid 关系调制]
  QH --> REL
  FC --> REL
  REL --> HEAD[DaSSP CENTER head]
  HEAD --> OUT[score / size / offset / pred_boxes / implicit]
```

`qhst/model.py` 的默认 `spectral_condition_source: fused` 在 `fuse` 后执行 `condition(down(...))`，因此条件中也包含 Qwen Vision 信号。设置 `spectral_condition_source: native` 时，条件仅使用融合前的 DaSSP 密集特征；A9 与 A5 构成两种来源的消融。两种方案的真实精度差异尚未验证。`vision=false` 时不构造 Qwen；`vision=true, context=false` 时只构造 Vision，不构造 Decoder。DaSSP 的 CE keep rate 当前固定为 1，确保密集网格不删 token。

| 位置 | 正式默认形状 | 源码 | 说明 |
|---|---|---|---|
| 原生 HSI 输入 | 模板 `B×C×128×128`，搜索 `B×C×256×256` | `protocols/spectral.py`、`model.split_input` | `C` 取域配置；packed 伪彩额外 3 通道在入口分离 |
| DaSSP 密集 token | 模板 `B×64×D`，搜索 `B×256×D` | `native.forward` | patch stride 16；模板/搜索联合编码 |
| Qwen Vision 层级 | 模板 64、搜索 256 个未合并 token | `foundation.encode` | hook 三个 `deepstack_visual_indexes` 对应层 |
| Qwen Merger / DeepStack | 模板 16、搜索 64 个 token | `foundation.encode` | 2×2 merge；三组 DeepStack |
| Decoder 输入 | `B×88×Dq` | `model.forward`、`foundation.context` | `[z16, history4, x64, query4]` |
| CENTER 图 | 搜索 16×16 网格；`pred_boxes` 为 `B×1×4` cxcywh | `native.predict`、`loss.decode` | 训练用原生 Head 预测峰值框；在线解码可加 Hann window |

## 3. 三个方法模块的内部流

### HSVA：光谱与视觉层级适配

```mermaid
flowchart LR
  HSI[HSI C 通道] --> PROMPT[DaSSP HSI patch / prompt / domain adapter]
  HSI --> V1[每域 Conv1×1 → GELU → Conv1×1]
  RGB[显式伪彩或 3 个指定 band] --> LOGIT[clamp → logit]
  V1 --> RES[0.1 × view residual]
  LOGIT --> RES
  RES --> SIG[sigmoid → 3 通道视图]
  SIG --> VISION[Qwen Vision 三层特征]
  PROMPT --> DENSE[DaSSP 密集 token]
  VISION --> PROJ[每层 LN + Linear 到 D]
  PROJ --> ADD[小增益逐层残差相加]
  DENSE --> ADD
```

DaSSP 骨干权重冻结；`prompt_hsi_blocks_new`、`prompt_hsi_norms_new`、`patch_embed_prompt_hsi` 与 CENTER head 可训练。Qwen Vision 权重冻结，但计算图保留输入梯度，使 spectral view 接收跟踪损失。伪彩若来自独立 RGB 帧，则先按 manifest 配对并与 HSI 拼接。

### SCCI：条件化因果交互

```mermaid
flowchart LR
  F[按配置选择融合后 fz/fx<br/>或融合前 DaSSP fz/fx] --> POOL[2×2 avg pool]
  POOL --> CP[LN + Linear → Dq]
  CP --> MERGE[残差加到 z/x Merger token]
  MERGE --> ORDER[按 z, history, x, query 顺序拼接]
  PREV[P_prev 或可学习 initial] --> HP[Linear → Dq]
  HP --> ORDER
  Q[可学习 Query K 个] --> ORDER
  ORDER --> CAUSAL[Qwen 因果 Decoder + MRoPE]
  DEEP[Qwen Vision 三组 DeepStack] --> CAUSAL
  CAUSAL --> SH[search hidden]
  CAUSAL --> QH[query hidden]
```

因果遮罩使 search 读取模板和历史，末尾 Query 读取当前 search；历史不读取未来 search。DeepStack 仅注入模板/搜索视觉位置，`context=false` 的消融不运行 Decoder。输入顺序由 `model.forward` 实现，位置和视觉 mask 由 `foundation.context` 实现。

### IIFL：隐式特征与当前帧调制

```mermaid
flowchart LR
  QH[末尾 Query hidden] --> P[implicit_out → P_current]
  SH[search hidden] --> UP[context_out + 上采样残差]
  UP --> FX[当前密集 search token]
  FX --> KEY[key 投影]
  P --> RQ[rel_query 投影]
  KEY --> MAT[缩放点积 + sigmoid]
  RQ --> MAT
  P --> RV[rel_value 投影]
  MAT --> MOD[关系加权 / K + 小增益]
  RV --> MOD
  MOD --> HEAD[CENTER head]
  P --> NEXT[推理直接传下一帧<br/>训练 detach 后传下一帧]
```

`context=false, propagate=true` 的 A1 改用本工程的 `MultiheadAttention` 局部 query 更新；它不是 Qwen Decoder。`context=true, propagate=false` 仍使用当前帧 Query 做定位调制，但输出 `implicit=None`，下帧重新从 `initial` 开始。

## 4. 梯度学习与冻结边界

```mermaid
flowchart RL
  LOSS[本帧 tracking_loss] --> CENTER[DaSSP CENTER head: 可训练]
  CENTER --> FUSION[融合 / 条件 / 关系投影: 可训练]
  FUSION --> QWEN[Qwen Vision + 冻结 Decoder: 权重冻结，输入梯度通过]
  QWEN --> VIEW[光谱视图: 可训练]
  FUSION --> PROMPT[DaSSP HSI prompt / adapter: 可训练]
  P[本帧 P_current] --> DETACH[detach]
  DETACH --> NEXT[下一搜索帧 P_prev]
```

每个采样片段含一个模板和按时间排序的搜索帧；每帧损失除以搜索帧数及梯度累积系数后立即反传，随后对本帧 `implicit` 执行 `detach()`。所以后帧损失不沿隐状态回到前帧。原版 Qwen 权重 `requires_grad=False`，不使用包裹整个 Qwen 前向的 `no_grad()`；A8 随机可训练 Decoder 是单独消融。优化器只收集 `requires_grad=True` 参数；可选参数组倍率。当前 `StepLR` **每个 epoch** 调用一次，checkpoint 也按 epoch 保存与恢复。

## 5. 训练与在线测试的状态机

```mermaid
stateDiagram-v2
  [*] --> Sample: 训练：选可见模板和有序搜索
  Sample --> CropGT: 各搜索围绕各自 GT 加扰动裁剪
  CropGT --> Forward: P_prev 初始为空
  Forward --> Loss: 尺度相关 Gaussian focal / 预测框 L1 / GIoU
  Loss --> Backward: 本帧 backward
  Backward --> Forward: P_current.detach → 下一搜索
  Backward --> Update: 片段结束，达到累积步数
  Update --> Sample: clip grad + AdamW
  [*] --> Init: 测试：首帧 GT 固定模板
  Init --> Predict: 上一预测框裁剪新帧
  Predict --> Predict: 更新预测框与 P_current
  Predict --> Export: 序列结束，输出 xywh / OPE
  Export --> Init: 新序列清空隐状态与模板缓存
```

训练数据流：`SparseHOT → homogeneous_collate → backward_snippet → optimizer`；测试数据流：`read_cube → OnlineTracker.initialize/track → decode/map_back → evaluate_model`。在线跟踪器只在首帧使用 GT；后续搜索由上帧预测框决定。Qwen 模板 Vision 输出在测试时缓存，DaSSP 模板和搜索仍每帧联合编码。当前训练是 GT 周围裁剪，测试是预测框闭环裁剪，存在分布差异。

评测产物 `metrics.json` 使用内部 `qhst_ope_v1`：逐序列宏平均、21 个 IoU 阈值的成功率均值、中心误差不超过 20 原图像素的 DP20；按配置决定是否纳入初始化帧。正式 HOT 指标仍需与官方评测脚本逐序列校准。FPS 包含裁剪、模型和解码，不包含读图与初始化。

## 6. 与参考源码的接口边界

| 来源 | 在当前实现中的作用 | 对应文件 |
|---|---|---|
| DaSSP-Net / ViPT | 实际引入的光谱 prompt、域适配骨干与 CENTER head | `lib/models/vipt/*`、`lib/models/layers/head.py`、`qhst/native.py` |
| Transformers 4.57.3 Qwen3-VL | 实际实例化 Vision 与截取的 TextModel Decoder；DeepStack 与 MRoPE 接口 | `qhst/foundation.py` |
| ODTrack | 隐式 token 的跨帧传递与目标关系调制思路；本工程独立实现 | `qhst/model.py`、`qhst/evaluation/online.py` |
| CSSTrack / SSTtrack / HyperTrack / HoTMoE | 目录职责、时序状态、域处理与消融参考；不将其候选筛选、专家路由或在线模板更新冒充已实现功能 | `tracking/`、`lib/`、`qhst/data/`、`qhst/evaluation/` |

## 7. 改进方案与验收顺序

| 顺序 | 方案 | 当前状态 | 验收方法 |
|---|---|---|---|
| 1 | 逐域核对波段排列、伪彩、归一化、GT 坐标与官方读图器 | HOT2023 VIS/RedNIR/NIR 各一帧解码结果已与 DaSSP 公式逐像素一致；其余数据及标注坐标待验 | `tools/check_data.py` + `tools/visualize_data.py` + 官方 loader 固定帧对照 |
| 2 | 区分 native-only 与融合后光谱条件，量化两路贡献 | 两种接口与 A9 已实现；真实精度未验证 | 同权重初始化、同 split 的 A5/A9 消融与模块梯度记录 |
| 3 | 测量完整在线时延、显存与 GPU AMP 稳定性 | CPU smoke 与部分正式前后向已验 | 各域真实序列、`tools/profile_model.py`、在线 FPS 与峰值显存 |
| 4 | Stop Gradient 与有限步截断 BPTT 的帧间隐式学习对照 | 当前仅实现 Stop Gradient | 两帧梯度图、显存与官方协议精度 |
| 5 | LoRA、逐层视觉交互与 CE 空间索引恢复 | 研究建议，尚未实现 | 同预算消融、负载/时延/显存及官方协议精度 |

01–27 号图中的 15b/15c、16、20–27（及 01 的历史分支）属于建议或示意；当前实现应以本页与源码为准。原图 23 的说明写成按优化步调度，而现代码在 `qhst/training/trainer.py` 中每个 epoch 调用 `scheduler.step()`；若未来改变调度单位，应同步更新配置、恢复语义及图示。
