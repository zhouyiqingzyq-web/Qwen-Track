# 模型结构与前向数据流

## 1. 总体结构

```mermaid
flowchart TD
 Z[HSI Template Z] --> N[DaSSP native spectral-spatial encoder]
 X[HSI Search Xi] --> N
 Z --> V[Spectral View Adapter]
 X --> V
 V --> QV[Frozen Qwen Vision]
 QV --> L[Intermediate vision levels]
 QV --> M[Native Merger and DeepStack]
 N --> F[Dense hierarchical spectral-visual fusion]
 L --> F
 F --> SC[Spectral condition projection and pooling]
 M --> SC
 SC --> S[Template / previous implicit features / search / query]
 P0[Previous implicit features] --> S
 S --> D[Frozen native causal Qwen Decoder]
 M -->|DeepStack injection| D
 D --> H[Contextual search hidden features]
 D --> P[Learned implicit features]
 H --> R[Dense feature enhancement]
 P --> R
 F --> R
 R --> B[DaSSP CENTER head]
 B --> O[Predicted box]
 P -. next search only .-> P0
```

## 2. HSVA 层次光谱视觉适配

输入模板 Z 与搜索 X_i，原生 C 波段不丢弃。DaSSP official all-domain 输入为 RGB/伪彩色3通道与原生15/16/25波段拼接，归一化依原始实现。原生分支输出 F_z,F_x（模板和搜索联合编码）。Qwen 分支只接收3通道视图；若数据已含真实伪彩色，则使用对齐的前三通道，否则按 manifest 显式指定波段索引。

v0.1 的视图适配：I'=sigmoid(logit(clamp(I))+0.1*A_d(X))，A_d 为 C→32→3 的1×1卷积网络（GELU）。0.1 是固定系数，不是学习的门限或可靠性机制。原生 HSI 不永久压缩为3波段。

取 Qwen Vision 深度5/11/17（2B 配置），恢复合并前的真实栅格顺序后，逐层 LayerNorm + Linear 投影到 DaSSP 维度 d；使用初始0.01的可训练残差系数进行融合：

F = F_native + Σ_l a_l W_l LN(V_l)。

DeepStack 原生投影和最终 Merger 与这些未合并特征分开保留。现有实现是对 DaSSP 输出的残差融合，并非在 DaSSP 每个内部 block 插入 Qwen 特征。逐层 prompt 注入是可选后续研究，不是 v0.1 已实现功能。

## 3. SCCI 光谱条件上下文交互

将密集光谱视觉特征按2×2平均池化，与 Merger token 对齐，再执行：

U_z = M_z + α W_s LN(Pool(F_z));
U_i = M_i + α W_s LN(Pool(F_i)).

共享条件投影，α 初值0.01。保留原始 DeepStack 注入。Decoder 序列：

S_i = concat(U_z, W_h P_{i-1}, U_i, Q_0).

第一步无上一帧特征，使用可学习 initial token；每步使用独立可学习读取 Query Q_0。历史前缀在搜索 token 之前，Query 在搜索之后。保持原生因果 mask，搜索能够读取模板及历史，Query 能读取所有当前序列前缀；模板不能访问后续搜索。与历史融入 Query 的方式 A 相比，当前方式 B 允许搜索隐层直接吸收历史条件。A 或双重注入可作后续对照，不必默认增加。

H_i = D_Qwen(S_i; DeepStack_z, DeepStack_i)
P_i = W_o LN(H_i^q).

提取搜索位置 H_i^x 与最后 K 个 Query 输出。初始6层 Decoder；DeepStack 在 Layer0/1/2 之后分别注入，要让最后 Query 通过后续 attention 读取全部三组特征，最少4层。3层为不完整注入对照（当前代码要求至少4层）。模型不加载 LM Head、词嵌入表，不调用 generate，不使用 KV cache。原生 MRoPE 与视觉 token mask 须精确适配，不能与用户禁止的 frame gap 混淆。

## 4. IIFL 帧间隐式特征学习

P_i 由跟踪监督自主学习，不规定语义、光谱、空间或运动类别。v0.1 首先将 H_i^x 映射为 d 维并双线性上采样至密集搜索网格，与 F_i 进行可学习残差融合：

F'_i = F_i + β Up(W_c LN(H_i^x)).
R_i = (W_f F'_i)(W_p P_i)^T / sqrt(128).
F''_i = F'_i + γ sigmoid(R_i) W_v P_i / K.
B_hat_i = CENTER(F''_i).

β、γ 初值0.01；R 为目标-搜索相关响应，不是显式可信度或门限。单个 Key/Value 的普通 cross attention 对 key 维 softmax 会恒为1，故选择空间点积+sigmoid 调制。P_i 同时影响当前定位与下一帧传播；训练传给下一帧的副本 detach，测试无梯度。不额外引入历史记忆库、模板更新阈值或物理状态。

```mermaid
flowchart LR
 A[Search i-1] --> B[Shared network]
 B --> C[Implicit P_i-1]
 C --> D[Shared network]
 E[Search i] --> D
 D --> F[Implicit P_i]
 F --> G[Shared network]
 H[Search i+1] --> G
 B --> L1[Box and loss i-1]
 D --> L2[Box and loss i]
 G --> L3[Box and loss i+1]
```

i 为处理顺序，训练采样帧并非连续物理帧，测试连续。每帧只访问历史与当前观测。不同视频初始化独立。

## 5. 张量接口（2B，d=768 仅为示例）

| 表征 | 模板 | 搜索 |
|---|---|---|
| Native HSI | B×C×128×128 | B×C×256×256 |
| Qwen image | B×3×128×128 | B×3×256×256 |
| Dense DaSSP/融合 | B×64×d | B×256×d |
| Qwen unmerged Vision | B×64×1024 | B×256×1024 |
| Qwen merged / DeepStack | B×16×2048 | B×64×2048 |
| Decoder search hidden | — | B×64×2048 |
| Implicit | — | B×K×d |
| Dense head input | — | B×256×d |

K=4 时输入长度16+4+64+4=88，不计任何文本提示（v0.1 无文本）。BF16 的4×768传播张量约6 KiB/样本，仅指传播张量而非全模型显存。实际 d 由原生骨干 embed_dim 获取。

## 6. 工程接口与注意事项

- qhst/model.py：TrackerNet.forward(z,x,domain,rgb_indices,previous=None,template_cache=None)；返回 score、size、offset、implicit。
- qhst/native.py：OfficialDaSSP 使用 build_viptrack、严格加载 checkpoint；当前 ce_keep_rate=1.0 保留全部密集 token；需对照原始候选消除机制。TinyNative 仅 smoke。
- qhst/foundation.py：严格加载 model.visual. 与 model.language_model. 前缀；pack_patches/unshuffle、spatial_positions、vision hook、DeepStack 与 Decoder checkpoint。TinyFoundation 仅 smoke。
- 模板 Qwen 特征可在推理缓存，但原生 DaSSP 仍联合编码模板/搜索。可训练视图存在时不得跨优化步骤缓存过期特征，也不能错误 detach。
- Qwen 合并前分组顺序不能直接 reshape 成 raster；需和官方 processor 逐元素验证。
- Decoder context 输出不是显式 Attention Relations；若后续提取原生 attention，需处理 GQA、QK norm、RoPE、因果 mask、SDPA 返回限制，不能将局部重新归一化权重冒充原始 attention。
- 真实权重与官方输出等价性、位置编码4-plane、DeepStack 形状及 AMP 兼容仍需实际核验。
