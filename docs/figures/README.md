# QwenHSTrack 方法图与科研流程图

归档前述讨论中的模型结构、模块、数据流、训练梯度、方案对照和科研流程图。01–27 号 SVG 是根据原对话技术内容重新绘制的独立矢量文件，保留主要结构、文字与箭头关系，不是聊天界面原图的逐像素复制。合并重复的示意图，区分历史草案、v0.1 实现设计及 v0.2 建议。所有曲线、参数估算和候选分布示意均非真实 HOT 实验结果。当前本地工作区已完成部分 CPU 联调；真实 HOT 完整序列、GPU/AMP 和官方协议仍需验收。

| 图号 | 图示 | 类型 |
|---|---|---|
| 01 | [Research framework — initial concept](01_research_framework.svg) | 历史方案 |
| 02 | [QwenHSTrack — detailed model architecture](02_full_architecture_v01.svg) | v0.1 |
| 03 | [QwenHSTrack — compact method overview](03_compact_architecture.svg) | v0.1 |
| 04 | [HSVA — hierarchical spectral–visual adaptation](04_hsva_detail.svg) | v0.1 |
| 05 | [SCCI — spectral-conditioned contextual interaction](05_scci_detail.svg) | v0.1 |
| 06 | [IIFL — implicit feature learning and modulation](06_iifl_detail.svg) | v0.1 |
| 07 | [Implicit inter-frame feature propagation](07_implicit_interframe_propagation.svg) | v0.1 |
| 08 | [Intra-frame interaction and inter-frame learning](08_intra_inter_frame_learning.svg) | v0.1 |
| 09 | [Qwen decoder token sequence](09_decoder_token_sequence.svg) | v0.1 |
| 10 | [DeepStack injection and decoder depth](10_deepstack_decoder.svg) | 结构说明 |
| 11 | [Dense vision versus merged token resolution](11_spatial_resolution.svg) | 结构说明 |
| 12 | [Trainable parameters and gradient paths](12_trainable_and_frozen.svg) | 训练机制 |
| 13 | [Frozen DaSSP backbone with learnable prompts](13_prompt_learning.svg) | 训练机制 |
| 14 | [Frozen decoder, trainable interfaces](14_frozen_decoder_gradient.svg) | 训练机制 |
| 15a | [Stop-gradient propagation](15a_gradient.svg) | v0.1 |
| 15b | [Full BPTT — proposed ablation](15b_gradient.svg) | 建议方案 |
| 15c | [Two-frame truncated BPTT — proposed](15c_gradient.svg) | 建议方案 |
| 16 | [Decoder LoRA — optional enhancement](16_decoder_lora.svg) | 建议方案 |
| 17 | [Training and online testing protocols](17_training_testing_protocol.svg) | v0.1 |
| 18 | [Source-project inheritance](18_source_inheritance.svg) | 工程结构 |
| 19 | [Why condition the decoder with native spectra?](19_spectral_condition_comparison.svg) | 方案对比 |
| 20 | [Candidate elimination versus dense baseline](20_candidate_elimination.svg) | v0.2 建议 |
| 21 | [Qwen component builder — v0.2 proposal](21_on_demand_qwen_builder.svg) | v0.2 建议 |
| 22 | [Hierarchical fusion: implemented versus proposed](22_hierarchical_fusion_comparison.svg) | v0.2 建议 |
| 23 | [Proposed learning-rate schedule](23_lr_schedule_illustration.svg) | 示意曲线 |
| 24 | [Success and precision plot formats](24_evaluation_curves_illustrative.svg) | 示意曲线 |
| 25 | [Decoder parameter estimates by model size](25_decoder_parameter_estimates.svg) | 理论估算 |
| 26 | [Estimated new trainable parameter distribution](26_trainable_parameter_estimates.svg) | 理论估算 |
| 27 | [Experimental implementation roadmap](27_experimental_roadmap.svg) | 实验方案 |
| 28 | [当前实现：结构、数据流、梯度与在线状态](28_current_code_flow.md) | 2026-12-10 源码对照 |

## 当前源码对照（2026-12-10）

[28_current_code_flow.md](28_current_code_flow.md) 把总方法、HSVA/SCCI/IIFL 内部流、张量尺寸、冻结/可训练梯度、训练 actor 与在线测试状态统一映射到当前 **QwenHSTrack 本地工作区**源码。该工作区的模型代码尚未同步到本初版仓库；本页以图文说明为准，不表示本仓库已有相同程序文件。默认 SCCI 条件来自融合后特征；本地新增 `spectral_condition_source: native` 和 A9 用于比较融合前 DaSSP 特征。图 23 是建议的调度曲线，而当前训练代码的可选 StepLR 每个 epoch 步进一次。15b/15c、16、20–27 仍是方案/示意，不能作为已完成实验结果。

## 预览

### Research framework — initial concept

![Research framework — initial concept](01_research_framework.svg)

Historical proposal only: explicit video branch and target-state terminology are superseded.

### QwenHSTrack — detailed model architecture

![QwenHSTrack — detailed model architecture](02_full_architecture_v01.svg)

Dashed green: dense bypass / next-observation feature propagation. No motion or frame-gap input.

### QwenHSTrack — compact method overview

![QwenHSTrack — compact method overview](03_compact_architecture.svg)

Compact overview; no explicit temporal interval, motion state or reliability gate.

### HSVA — hierarchical spectral–visual adaptation

![HSVA — hierarchical spectral–visual adaptation](04_hsva_detail.svg)

v0.1 performs output-level fusion, not per-block injection into DaSSP.

### SCCI — spectral-conditioned contextual interaction

![SCCI — spectral-conditioned contextual interaction](05_scci_detail.svg)

History before search; Query after search. Pretrained knowledge effectiveness requires ablation.

### IIFL — implicit feature learning and modulation

![IIFL — implicit feature learning and modulation](06_iifl_detail.svg)

Sigmoid is relation modulation, not a reliability threshold; no extra temporal labels.

### Implicit inter-frame feature propagation

![Implicit inter-frame feature propagation](07_implicit_interframe_propagation.svg)

Training frames may be nonconsecutive; test frames are consecutive. No physical motion state.

### Intra-frame interaction and inter-frame learning

![Intra-frame interaction and inter-frame learning](08_intra_inter_frame_learning.svg)

History is a learned activation, not a separately optimized physical state.

### Qwen decoder token sequence

![Qwen decoder token sequence](09_decoder_token_sequence.svg)

Native causal sequence: search reads history; final query reads the current visual tokens.

### DeepStack injection and decoder depth

![DeepStack injection and decoder depth](10_deepstack_decoder.svg)

At least four layers let all three injections affect the final Query through attention.

### Dense vision versus merged token resolution

![Dense vision versus merged token resolution](11_spatial_resolution.svg)

Preserve the dense feature path for fine target localization; decoder output is complementary.

### Trainable parameters and gradient paths

![Trainable parameters and gradient paths](12_trainable_and_frozen.svg)

Red dashed: gradient pass-through; frozen weights do not update. Green dashed: propagated activation.

### Frozen DaSSP backbone with learnable prompts

![Frozen DaSSP backbone with learnable prompts](13_prompt_learning.svg)

Actual prompt locations and trainable parameter names depend on the official DaSSP implementation.

### Frozen decoder, trainable interfaces

![Frozen decoder, trainable interfaces](14_frozen_decoder_gradient.svg)

requires_grad_(False) ≠ torch.no_grad(); input gradients must be preserved.

### Stop-gradient propagation

![Stop-gradient propagation](15a_gradient.svg)

Current loss supervises current tokens; cross-frame graph is detached.

### Full BPTT — proposed ablation

![Full BPTT — proposed ablation](15b_gradient.svg)

Later losses can optimize earlier feature generation; not implemented in v0.1.

### Two-frame truncated BPTT — proposed

![Two-frame truncated BPTT — proposed](15c_gradient.svg)

Retain cross-frame gradients within a segment; truncate at segment boundary.

### Decoder LoRA — optional enhancement

![Decoder LoRA — optional enhancement](16_decoder_lora.svg)

Optional later experiment (rank 8, alpha 16 suggested); not part of v0.1.

### Training and online testing protocols

![Training and online testing protocols](17_training_testing_protocol.svg)

Green: implicit feature propagation. Blue feedback: predicted box controls next search crop.

### Source-project inheritance

![Source-project inheritance](18_source_inheritance.svg)

ODTrack is a mechanism reference; DaSSP and Transformers provide actual upstream model interfaces.

### Why condition the decoder with native spectra?

![Why condition the decoder with native spectra?](19_spectral_condition_comparison.svg)

The final design allows native spectral cues to reach the propagated implicit representation.

### Candidate elimination versus dense baseline

![Candidate elimination versus dense baseline](20_candidate_elimination.svg)

Token removal pattern is schematic; it is not a measured attention or candidate map.

### Qwen component builder — v0.2 proposal

![Qwen component builder — v0.2 proposal](21_on_demand_qwen_builder.svg)

Proposal from v0.1 review; not yet implemented or validated.

### Hierarchical fusion: implemented versus proposed

![Hierarchical fusion: implemented versus proposed](22_hierarchical_fusion_comparison.svg)

Layer-wise injection is a future experiment, not a feature already present in v0.1.

### Proposed learning-rate schedule

![Proposed learning-rate schedule](23_lr_schedule_illustration.svg)

Step the scheduler at optimizer updates; the actual LR depends on the configured schedule.

### Success and precision plot formats

![Success and precision plot formats](24_evaluation_curves_illustrative.svg)

Both curves are synthetic drawing guides. Replace with official OPE measurements before publication.

### Decoder parameter estimates by model size

![Decoder parameter estimates by model size](25_decoder_parameter_estimates.svg)

Illustrative estimates from prior analysis, ignoring small normalization parameters.

### Estimated new trainable parameter distribution

![Estimated new trainable parameter distribution](26_trainable_parameter_estimates.svg)

Excludes actual native adapters, head, extra projections and buffers; not measured model size.

### Experimental implementation roadmap

![Experimental implementation roadmap](27_experimental_roadmap.svg)

Research plan, not completed experiments. Keep official baseline and dense baseline separate.


## 使用

SVG 为纯文本矢量文件，节点、标签、线条可在 Inkscape/Illustrator 等软件中编辑。GitHub 中可直接查看预览；本地可使用浏览器打开。图示是科研说明用图，论文正式版本需依据真实实验与最终实现更新。原有文档与代码保持不变。
