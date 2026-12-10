# HOT 数据、训练测试协议与梯度学习

## 1. 数据组织

训练：同一视频内最大采样间隔内选择模板与多个搜索帧，搜索帧按真实时间顺序组织，分别围绕当前帧真值进行裁剪，并进行中心和尺度扰动。图像、标注、帧排序保持一致。最大间隔只用于采样，不作为模型输入。训练不要求连续帧，也不新增运动或时序标签。

测试：第一帧由真值初始化模板和预测框，隐式特征清空。之后逐帧输入，围绕上一帧预测框裁剪搜索区域，计算当前预测框并回映至原图，再传播隐式特征。当前/未来 GT 不参与裁剪或特征更新。每个序列重置。空间预测框反馈与隐式特征传播是两条不同链路。

```mermaid
flowchart TD
 T[Training: sampled search frames] --> GT[Current GT crop and jitter]
 E[Testing: continuous frames] --> PP[Previous predicted box crop]
 GT --> X[Shared model forward]
 PP --> X
 P[Previous implicit tensor] --> X
 X --> B[Current box]
 X --> N[Current implicit tensor]
 N -. next observation .-> P
 B -. inference only .-> PP
```

原生15/16/25波段，VIS16、NIR25、RedNIR15、IMEC25；支持 HWC/CHW NPY、普通 MAT（指定变量）、mosaic PNG/TIFF（明确解码映射）、3+HSI packed 输入。实际 HOT2020/2022/2023/2024 与 IMEC25 各版本的数据目录、辐射范围、坐标尺度、波段顺序和训练/测试划分必须用真实数据验证。不能自动猜测或将测试视频用于训练。

## 2. 可训练参数

| 模块 | 冻结参数 | 推荐训练参数 |
|---|---|---|
| Native DaSSP | 原始预训练 ViT | 对应 domain adapter、spectral-spatial prompt、原始 CENTER head |
| Qwen vision | patch embed、vision blocks、位置参数、原始 DeepStack、Merger | 外部 spectral view adapter、hierarchical fusion projection/gain |
| SCCI | Qwen 原生 Decoder/Attention/FFN/RMSNorm | condition projection/gain、history projection、context projection/gain |
| IIFL | 复用冻结 Decoder | initial、query、implicit_out、key/rel_query/rel_value、mod_gain |
| Head | 无 | CENTER head |

以 qhst/native.py 的 train_prefixes 为具体冻结依据（prompt_hsi_blocks_new, prompt_hsi_norms_new, patch_embed_prompt_hsi）。必须核对官方命名、活动域及是否确有梯度，不将设计表当作真实训练统计。默认 Qwen Decoder 冻结；随机可训练对照开启 train_decoder。LoRA 尚未实现。

每帧 P_i 是中间激活，不是 nn.Parameter；共享的 initial/query、各映射才是 optimizer 参数。当前定位必须直接依赖 P_i，避免某个仅负责传播的投影在 detach 后永远没有梯度。首帧某些未参与历史分支/非活动域参数无梯度可正常。

## 3. 梯度策略

冻结不等于 no_grad。requires_grad_(False) 仅禁止权重梯度，仍允许损失穿过预训练模块回到可学习输入适配器；no_grad 或 detach 会切断该路径。冻结 backbone 应保持预期 eval 模式，内部可训练 prompt 仍用正确训练模式；小 batch BN 运行统计按实现固定。

```python
previous = None
for x, gt in sampled_searches:
    out = model(z, x, domain, rgb_indices, previous=previous)
    loss = tracking_loss(out, gt) / len(sampled_searches)
    loss.backward()  # 每帧独立图；实际还需按累积步数归一化
    previous = out["implicit"].detach()
# 在适当梯度累积边界执行 clip / optimizer.step / zero_grad
```

仅截断下一帧传播副本，当前输出仍用于当前 loss。多帧共享参数学习；后续帧梯度不直接回到先前帧图。完整 BPTT 或两帧 TBPTT 可作为后续消融，尚未实现。即使 detach，若把所有 loss 留到最后 backward 仍会保留各帧计算图；逐帧 backward 可缓解显存，但不能在未经处理时复用带梯度的模板缓存。训练中不引入 GT 作为当前 P_i 输入。

跟踪监督为常规 score map focal、L1、GIoU（按当前 loss.py 实现），逐帧平均，不额外添加时序/光谱/文本标签。学习率与权重衰减以配置为准。

## 4. 初始配置与显存

configs/hot.yaml：official；Qwen3-VL-2B 前6层；4个传播 token；模板128、搜索256；模板裁剪因子2、搜索4；center jitter 3、scale jitter 0.25；2个搜索帧，最大间隔200，6000样本/epoch；30 epochs，batch size 1，accum 8，workers 2，seed17，lr=1e-4，weight_decay=1e-4，clip=0.1，amp=true。建议值非最优结果；多域 batch 需确保活动域一致。

前期理论估算（d=768）：3×1024→768 投影约2.36M；四个768↔2048映射各约1.57M；4×2048 Query 0.008M；两组768→128约0.20M，简化合计8.86M。未计实际 LayerNorm、initial、rel_value、head、原生 adapter 等，不能视作完整模型实测参数。2B Decoder 单层约50.33M（估算），6层权重 BF16约0.604GB，只是该子模块权重，不含完整视觉分支、激活、优化器或原生骨干。冻结参数也有前向成本及输入梯度激活开销。

建议初步单卡24GB BF16、逐帧 backward、梯度累积和 Decoder checkpoint。真实峰值显存、速度需实测；不要承诺能直接训练。支持后续 LoRA Q/V（rank8、alpha16、dropout0 建议），原始权重冻结；视效果探索 Q/K/V/O、Vision LoRA 或更深层，均为研究计划。

## 5. 实际梯度与训练验收

- 统计 total/trainable params、每组参数匹配名单；检查优化器仅包含可训练参数且无重复。
- 至少两搜索帧运行 backward：检查活动域 spectral view、native prompt、fusion、condition、query、history、implicit_out、context_out、modulation、head 的梯度是否有限且有非零项。
- 比较 optimizer.step 前后权重；冻结模块保持不变，活动训练模块合理更新。
- 单样本/少样本过拟合，观察 IoU、score、回归损失；确认第二搜索帧依赖第一帧特征。
- 检查 eval/train 切换、AMP dtype、clip、loss 数值、梯度累积最后不足批次、断点恢复、实际显存不持续增长。
- 测试改变未来帧不会影响之前输出；交换历史、置零历史、随机历史及其他视频历史对照，验证实例关联。
- 测试裁剪坐标回映和首帧协议，确保无 GT 泄漏；不同序列重置且无跨视频缓存。
