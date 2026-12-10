# QwenHSTrack 研究方案与可行性审查

## 1. 研究定位

暂定英文题目：QwenHSTrack: Hierarchical Vision-Language Pretraining with Implicit Inter-frame Feature Learning for Hyperspectral Object Tracking。项目名称不等于最终论文题目。

核心问题：大规模视觉语言预训练形成的层次视觉知识与上下文交互知识，能否在原生高光谱条件约束下，通过帧间隐式特征传递和学习，提升实例判别与持续跟踪能力？

不是将 DaSSP-Net、Qwen、ODTrack 简单拼接，也不宣称首次将视觉语言模型用于高光谱跟踪。重点是预训练知识迁移有效性、光谱信息贯穿上下文交互、逐帧隐式特征演化。无文本生成、无额外语义或 mask GT。

## 2. 预训练模型可利用的知识

| Qwen 组件 | 候选用途 | 取舍 |
|---|---|---|
| Vision Patch Embedding / Vision Blocks | 多尺度感受野和不同深度的空间视觉表征 | 原生预训练权重冻结；可学习光谱视图适配 |
| DeepStack | 多层视觉特征以及原生跨层注入 | 同时获取未合并视觉中间层与官方 DeepStack 投影；两者不是同一张量 |
| Merger | 视觉至多模态隐层空间映射 | 保留原始权重，补充原生光谱残差 |
| LLM Decoder Hidden States | 模板、历史隐式特征、搜索区域及 Query 的上下文交互 | 取部分原生层，不做语言生成 |
| Attention / QKV | 关系分析与后续消融 | v0.1 利用原生 attention 隐式交互，不直接提取注意力矩阵 |
| Video Embedding / KV Cache | 候选短期视频信息或缓存机制 | 第一版排除；不假定随机抽帧为相邻物理帧 |
| LM Head / 文本生成 | 自回归语言输出 | 不使用 |

Qwen3-VL-8B 原始讨论涉及27层视觉、1152维视觉特征、4096维语言隐层及 DeepStack 索引8/16/24；正式初始版改选2B（24层视觉、1024维视觉隐层、2048维语言隐层，DeepStack 索引5/11/17）。配置须以下载权重的 config.json 为准。Patch size 16，temporal patch size 2（单图复制到时间片），spatial merge size 2。128/256像素输入分别得到64/256个未合并 token、16/64个合并 token。temporal patch 并非光谱维度。

Qwen 因果 Decoder 可以形成序列上下文，但不能直接认为其自然语言语义等价于目标实例身份，或注意力大小等于跟踪置信度；预训练前若干层也未必比普通跟踪 Transformer 更有效。通过冻结/随机/合理训练随机、不同视觉预训练和深度对照验证。

## 3. 三项拟议贡献

1. HSVA（Hierarchical Spectral–Visual Adaptation）：原生光谱空间表征与 Qwen 多层视觉知识互补，保持密集定位分辨率。
2. SCCI（Spectral-conditioned Contextual Interaction）：原生光谱特征残差注入预训练多模态 Token，模板和历史信息进入当前搜索上下文。
3. IIFL（Implicit Inter-frame Feature Learning）：由隐式 Query 聚合当前观测，输出特征同时参与当前定位和后续帧交互。与 SCCI 共享 Decoder，不额外构建重复的时序网络。

第三项必须有独立消融支撑，不能只因传递 Token 就认定新颖。论文宜从任务问题出发，而非按开源模型来源拆分贡献。

## 4. 相关方法与潜在竞争关系

| 方法 | 研究中的对照意义 |
|---|---|
| DaSSP-Net | 多域适配和光谱空间 Prompt，主工程/原始基线 |
| ODTrack | 在线稠密时序 Token 学习，RGB 跟踪中的传播范式参考 |
| SSTtrack / CSSTrack | 光谱空间时序联合建模，HOT 任务直接对照 |
| SpectralTrack | 光谱空间融合与历史信息利用 |
| HyperTrack / SP-HST | 多光谱域适配或光谱提示学习 |
| ProFiT / PHTrack 等 | 其他高光谱跟踪基线，根据数据协议及代码状态筛选 |
| HyperVision | 原生高光谱视觉预训练对照 |
| HucrTrack / DRSST-Net / VLHTrack / SProTrack | 上下文、视觉语言、预训练迁移等潜在相关方向 |

后几项为前期讨论中的候选研究，正式引用前须重新核实题名、发表状态、年份、代码可用性及实验协议。不能把仅有 README、结果文件或预告的仓库当作可复现源码。不得直接使用未经验证的性能数字。

## 5. 潜在优势与风险

| 场景/问题 | 假设收益 | 风险 |
|---|---|---|
| 相似目标、背景杂波 | 光谱差异与上下文联合判别 | Qwen 可能偏向类别而非实例 |
| 外观变化、遮挡 | 历史隐式特征辅助身份关联 | 历史漂移；不保证完全遮挡后重捕获 |
| 弱小目标、低对比度 | 保留密集光谱特征 | 伪彩色域偏移，Merger 分辨率偏低 |
| 多光谱域 | DaSSP 域适配 | 需要真实波段顺序及归一化验证 |
| 长视频 | 固定长度隐式 Token，状态存储不随长度增长 | 连续预测误差可能累积 |
| 效率 | 无文本生成、无不断增长的 KV cache | 双 Backbone 与 Decoder 计算开销较大 |

首版保留 DaSSP 完整骨干作为可解释对照，未来可以研究仅保留光谱适配组件、单骨干或教师蒸馏。先验证精度收益，再进行架构精简。

## 6. 历史方案演进与最终约束

最初讨论包括固定长度历史 FIFO、原生双帧 Video Embedding、显式时间间隔、分类型光谱/视觉/语义 Token、连续片段闭环等候选。这些不是当前主方案。用户明确要求沿用 HOT 常规抽帧训练方式，仅进行帧间隐式特征传递和学习，因此删除 frame gap、时间戳、运动参数、轨迹预测、人工定义的 Token 含义、可靠性门限、长短期记忆管理以及独立视频分支。历史 Token 是网络内部激活，不是独立优化变量，也不是物理状态。

仍存在训练和测试的裁剪分布差异：训练围绕当前真值并扰动，测试围绕上一预测结果。应首先保持已有中心和尺度 jitter，不将非连续训练帧之间的裁剪位置变化解释为真实运动。测试效果只能由真实连续视频验证。

## 7. 决策

方向值得研究，但不得在实验之前保证超越 SOTA。核心证据是 Qwen 视觉先验有效、光谱条件有效、预训练 Decoder 相对于合理随机对照有效、跨帧隐式传播有效，且收益与成本可接受。若任一机制无收益，应调整或删除，而不是继续堆叠模块。
