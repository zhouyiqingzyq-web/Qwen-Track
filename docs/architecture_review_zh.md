# QwenHSTrack v0.1 源码审查与目标框架

本文保留 **2026-12-09 的 v0.1 历史审查快照**，下文“当前”只指当时状态。第4–5节中预测框闭环训练、可靠性门控、在线模板、专家路由等历史建议不属于现在的研究约束，**不作为实施计划**。2026-12-10 的实际源码、P0 修复、当前约束和验收状态以 [源码映射](source_mapping.md)、[接口契约](implementation_contracts.md)、[变更](v0.2_changes.md)、[验证](verification_v0.2.md)及[实验计划](experiment_plan.md)为准。

审查日期：2026-12-09。本文区分“源码已实现”“CPU smoke/正式模型联调已验证”和“真实数据/GPU 待验证”。当前仓库已复制 DaSSP/ViPT 源码、本地衍生 DaSSP 权重及 Qwen 权重；没有 HOT 数据或 DaSSP 作者权重，不能据此报告真实精度。资源来源见 [local_assets_zh.md](local_assets_zh.md)。参考源码：本机 CSSTrack-IMEC25、SSTtrack-master、HyperTrack-main、DaSSP-Net 副本，以及 `supertyd/hotmoe` 的公开仓库 main `ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04`。参考实现的论文名称和软件实现可能不完全等价，采用机制前须以所选配置和 checkpoint 复核。

## 1. 当前工程的目录与调用关系

| 位置 | 当前职责 | 直接调用/产物 |
|---|---|---|
| `run.py` | `train/test` CLI | `qhst.engine` |
| `configs/hot.yaml`, `smoke.yaml`, `ablations/*.yaml` | 模型、数据、训练、测试参数 | `read_cfg`；A0–A8 是结构消融，不是官方训练协议复刻 |
| `qhst/data.py` | manifest 校验、cube 解码、裁剪/反变换、有序稀疏采样 | `SparseHOT` → `DataLoader`；`OnlineTracker` 复用 crop |
| `qhst/native.py` | 官方 DaSSP 包装或轻量 smoke 替身 | `OfficialDaSSP.forward/predict` → 密集模板/搜索特征与 CENTER 图 |
| `qhst/foundation.py` | Qwen Vision/Decoder 包装、patch 排列、MRoPE、DeepStack | `encode` → 多层特征/merger/DeepStack；`context` → 隐状态 |
| `qhst/model.py` | 两路融合、光谱条件、隐式状态传播、响应调制 | `TrackerNet.forward` → `score/size/offset/implicit` |
| `qhst/loss.py` | 热图 focal、L1、GIoU、CENTER 解码 | 训练损失与推理框 |
| `qhst/engine.py` | 训练循环、checkpoint、在线跟踪、内部 OPE | `latest.pt`、每序列文本、`metrics.json` |
| `tools/build_manifest.py`, `check_data.py` | 构建/检查数据协议 | manifest JSON、形状/坐标检查 |
| `tools/check_model.py`, `make_demo.py`, `make_ablations.py`, `fetch_sources.sh` | 梯度/显存冒烟检查、合成数据、消融配置、上游获取 | 开发与复现工具 |
| `tests/test_core.py`, `docs/verification.md`, `README.md` | CPU 单元测试、旧验证记录、使用与边界说明 | 当前证据与限制 |

主要依赖图：`tracking/run → lib 接口 → qhst.training/evaluation → qhst.model`；`model → native + foundation`；`native → 项目内 lib/models/vipt + 本地衍生权重`；`foundation → 环境中的 Transformers Qwen3-VL 模块 + 项目内权重`。正式模型与 smoke 模型共用上层调用，但底层行为差异很大。

## 2. 当前完整数据流

```text
manifest: 序列/域/波段/布局/除数/伪彩索引/逐帧路径/xywh/可见性
  → read_cube: HWC 原生 cube，数值约束 [0,1]
  → crop: z=[B,C,128,128]，x=[B,C,256,256]，训练标签为裁剪坐标 xywh
  ├─ DaSSP: 伪彩 3 通道 + 原生 C 通道 → 联合 z/x 骨干 → fz=[B,64,D], fx=[B,256,D]
  └─ Qwen: 伪彩起点 + 可训练光谱视图 → Qwen Vision
       ├─ 3 个视觉层 [B,64/256,Dv]，残差注入 fz/fx
       ├─ merger [B,16/64,Dq]，接收 DaSSP 池化光谱条件
       └─ DeepStack 三组 [B,16/64,Dq]
  → 因果序列 [template merger 16, history K=4, search merger 64, query K=4]
  → Qwen 前 6 层 Decoder；DeepStack 注入视觉位置
  → search hidden 上采样/残差回 fx；query hidden → 本帧隐式状态 P_t
  → fx 与 P_t 的 sigmoid 关系调制 → DaSSP CENTER head
  → score/size/offset → crop 内 xywh → 原图 xywh
```

上面 64、256、16、64、88 个 token 对应默认 128/256 方形输入和 patch 16、merge 2。`D/Dv/Dq` 以所载权重配置为准。若输入为 packed false-color+HSI，则 `C=3+bands`；进入 DaSSP 前分离出原生和伪彩。训练按 `SparseHOT` 在一个窗口抽取 1 个模板、2 个按时间排序的可见搜索帧。每一帧计算 focal+L1+GIoU，完成当前帧反传后将 `P_t.detach()` 输入下一帧；没有跨帧梯度。推理以首帧 GT 初始化固定模板，每一帧以**上一预测框**裁剪搜索，Qwen 模板视觉输出缓存，DaSSP 模板/搜索仍联合编码；新序列清空隐状态。模型没有显式在线模板更新、置信度门控或重检测。

当前 `model.py` 的结构消融关系：A0 仅 DaSSP；A1 无 Qwen 的局部隐式传播；A2 视觉特征；A3 Qwen 上下文；A4 加光谱条件；A5 全量；A6 去 DeepStack；A7/A8 随机 Decoder 对照。配置标签不能代替真正跑通各组与公平预算核对。

## 3. 五个参考工程：源码结构与可借鉴边界

这些工程总体遵循 `tracking 入口 → experiments/config → lib/train/{dataset,data,actors,trainers} → lib/models/{backbone,layers,tracker} → lib/test/{parameter,tracker,evaluation,analysis}`。`dataset` 负责读序列，`data` 负责采样与裁剪，`actors` 负责模型调用和损失，`trainers` 负责 epoch/优化器/checkpoint；测试 `tracker` 维护在线状态，`evaluation` 实施 benchmark 协议。QwenHSTrack 已按协议、采样、训练和评测拆分 `qhst/`，并增加 `lib/`、`tracking/` 接口；当前接口映射见 [framework_v02_zh.md](framework_v02_zh.md)。

| 项目 | 关键文件与连接 | 实际可借鉴机制 | 移植警戒 |
|---|---|---|---|
| CSSTrack | `tracking/train.py` → `lib/train/train_script.py`/`actors/csstrack.py` → `models/csstrack/{csstrack.py,hivit.py}`、`models/layers/{transformer_dec.py,head.py}`；测试 `lib/test/tracker/csstrack.py` → `evaluation` | `BandSelection` 将模板/搜索光谱关联用于选组；多组 HiViT 特征、时序 query 和 `SSTAttentionFusion`；测试保持有限历史 | IMEC25 版本把 25 波段、4 组及部分特征尺寸写死；应抽取“光谱选组接口”，不直接复制常量和代码 |
| DaSSP-Net | `tracking/train.py` → `lib/train/{base_functions,train_script,actors/vipt.py,data,dataset}` → `models/vipt/{ostrack_prompt.py,vit_ce_prompt_all.py,domain_adapter.py}` + `models/layers/head.py`；`tracking/test_hsi_mgpus_all.py` → `lib/test` | 单共享 ViT 上使用域相关 HSI patch/prompt/adapter 和 CENTER head；官方两阶段训练与域适配；是现项目 native 路的直接依赖 | 官方包/ZIP 与权重、数据域和尺寸必须逐项配对；当前包装设置 CE keep rate=1，且训练器不同，A0 不是官方结果 |
| SSTtrack | `tracking/train.py` → `lib/train/.../actors/ssttrack.py` → `models/ssttrack/{ssttrack.py,hivit.py}`、`models/layers/{adapter.py,transformer_dec.py,head.py}`；`lib/test/tracker/ssttrack.py` 维护 `tgt_all` | 光谱空间适配与多帧 query 解码；固定窗口的历史状态，模型和在线跟踪器职责分离 | 公开代码中的时序列表/设备逻辑有旧环境假设，需只复用设计思想并重做严格状态接口 |
| HyperTrack | `tracking/train.py` → `lib/train/{train_script_HHTrack.py,actors/hhtrack.py}` → `models/HyperTrack/{HyperTrack_online.py,score_decoder.py,head.py}`；`lib/test/tracker/hypertrack.py` 管理在线模板；`experiments/hypertrack_*` 配域 | 波段门控、伪彩和光谱双路不对称注意力、`set_online/forward_test` 模板缓存、评分分支决定模板更新 | 多处 `.cuda()`、波段填零与位置常量依赖特定设备/数据；得先抽出可验证的协议层 |
| HotMoE | `tracking/train.py` → `lib/train/{train_script.py,actors/hotmoe.py}` → `models/hotmoe/{ostrack_prompt.py,vit_prompt.py,vit_ce_prompt_all.py,utils.py}`；`lib/test/tracker/hotmoe.py`；`experiments/hotmoe` | `vit_prompt.py` 中五个候选专家的光谱得分、top-1 router 与负载项；`utils.py` 另含 top-2 dispatch 工具；可用于研究按域/内容分派轻量 adapter | 不同 `vit_*` 变体并非都执行相同路由；论文“稀疏 MoE”不能概括所有配置。引入后必须报告专家使用率、负载损失和实际 FLOPs |

参考源码定位（相对工作区 `/data/zhouyiqing/tmp/QwenHSTrack_v0.1`）：`../CSSTrack/CSSTrack-IMEC25/`、`../Qwen-DasspNet/upstream/DaSSP-Net/`、`../SSTrack/SSTtrack-master/`、`../HyperTrack/HyperTrack-main/`；HotMoE 为 `https://github.com/supertyd/hotmoe`（上列 commit）。这些路径仅说明本机审查来源，目标框架不依赖它们的本机位置。

## 4. 现有实现的具体问题与证据

| 优先级 | 位置 | 发现 | 后果与处理 |
|---|---|---|---|
| P0 | `qhst/engine.py:74–79` | AUC 使用 `IoU >` 且阈值含 0 和 1，完美框的 AUC 为 20/21；`tests/test_core.py` 固化了这一行为 | 内部数值不可直接当官方 AUC；按目标 benchmark 定义修正 `>=`/积分及边界，并与官方工具逐序列比对 |
| P0 | `qhst/data.py:126–143` vs `qhst/engine.py:72–73` | 训练每个搜索帧围绕该帧 GT 裁剪，推理围绕上一预测框裁剪 | 训练未经历定位漂移造成的搜索分布；引入预测框驱动的短序列 rollout，先保留 GT 裁剪 warmup，再比较闭环消融 |
| P0 | `qhst/native.py`、`qhst/foundation.py` | DaSSP/ViPT 源码及本地衍生权重、Qwen 权重已纳入，严格装载和 VIS 两帧 CPU 梯度通过；仍缺作者 DaSSP 权重、官方预处理逐元素等价、GPU/AMP 和真实序列验证 | 先完成作者权重与官方预处理/patch 对齐、GPU AMP、单序列闭环验收，再谈精度 |
| P0 | `qhst/data.py:33–78`、`tools/build_manifest.py` | 波段顺序、mosaic tile、false-color、除数和 xywh 坐标由人工填；仅做范围/形状检查 | 建立每个数据域的独立协议 fixture：原图/解码图/伪彩/框可视化、官方 loader 对齐与 split 指纹 |
| P1 | `qhst/model.py:7–11,53–71` | `down/up`、融合 `zip` 假定方形网格和恰好三层，未显式验证尺寸/层数；Qwen hook 也绑定当前内部结构 | 加结构化 `FeatureGrid(H,W,tokens)`、层数/通道/设备断言；对版本更新用适配器契约测试 |
| P1 | `qhst/model.py:63–67` | `condition(down(fz/fx))` 在视觉特征融合之后执行；所谓“光谱条件”实际包含 Qwen Vision 信号 | 将 native-only 条件与融合后条件分开实验，避免把收益错误归因于纯光谱注入 |
| P1 | `qhst/model.py:20–27`、`qhst/foundation.py:39–63` | A2 等 `vision=true, context=false` 的消融依然构造并加载 Qwen Decoder | 拆分 Vision 和 Decoder 的按需构造；消融的显存/启动时间与实际使用模块一致 |
| P1 | `qhst/model.py:24–31,67–78` | 多个小增益直接相加，Qwen 分支与 DaSSP 分支缺少按质量校准的局部门控；隐状态每帧无条件递推 | 记录增益、激活和梯度分布；先做归一化/门控残差，再加预测可靠性门控与失败恢复，避免错误状态持续污染 |
| P1 | `qhst/engine.py:25–50` | 统一 AdamW 学习率，无调度、自动验证/最佳 checkpoint、逐迭代恢复或 DDP；`batch_size=1` | 明确参数组和权重衰减规则、warmup/衰减、验证选模、完整运行元数据；先复现 A0 再扩展吞吐 |
| P1 | `qhst/loss.py:27–34` | 热图负样本按整个网格求和；框回归只在 GT 中心 cell 取值，未处理越界标签或检测质量校准 | 与官方 CENTER 目标/解码逐项对齐；记录各损失量级，验证不同搜索尺寸下的稳定性 |
| P2 | `qhst/engine.py:54–74` | Qwen 模板 Vision 缓存了，但 DaSSP 始终联合编码，模型整体重算模板；无 online template | 性能和长时遮挡恢复有限；先测真正瓶颈，再选择分解 DaSSP 缓存或有限在线模板，不应绕过联合骨干随意缓存 |
| P2 | `qhst/model.py:24,49–52` | 伪彩起点来自固定三个 band；可训练 1×1 光谱视图只作幅度 0.1 的残差 | 对跨传感器波长位置变化缺少显式描述；可加波长元数据/传感器响应与遮蔽 band augmentation，并做跨域消融 |

风险区分：上述 P0 的 AUC 边界是可直接复现的实现问题；训练/推理裁剪分布差异是可观察的设计问题；其他 P1/P2 为需实验确认收益的改进假设，不能提前写成性能结论。

## 5. 建议形成的 v1 框架

```text
qhst/
  config.py                 配置 schema、版本与兼容性校验
  protocols/               HOT2020/22/23/24/IMEC25 的域、波长、坐标、split 定义
    manifest.py            序列元数据与指纹
    spectral.py            解码、校准、band mask、伪彩定义
    geometry.py            裁剪、逆变换、有效区 mask
  data/
    dataset.py             序列读取与缓存
    sampler.py             训练片段和闭环 rollout 采样
    transforms.py          光谱/空间联合增广
  models/
    native_dassp.py        官方 DaSSP 版本适配器；输出 FeatureGrid
    qwen_vl.py             固定版本 Qwen 适配器；输出 VisionFeatures
    spectral_adapter.py    可选波长感知视图与轻量专家
    fusion.py              显式空间对齐、门控融合
    memory.py              固定模板、隐状态与有限在线模板的状态类型
    temporal.py            因果上下文和状态更新
    head.py                CENTER 输出/解码适配
    tracker.py             单步 forward 与状态转移
  training/
    losses.py              CENTER、框、可选辅助损失
    actor.py               片段训练与损失日志
    optimizer.py           参数组/调度/冻结策略
    trainer.py             checkpoint、验证、恢复、DDP
  evaluation/
    online.py              无 GT 反馈的在线状态机
    protocols.py           官方 OPE 指标适配与导出
    diagnostics.py         漂移、遮挡、域别、速度与时延分析
  tests/                    形状/几何/梯度/因果/官方等价/闭环回归
```

组件契约：`SequenceMeta` 保存域、波长/波段顺序、伪彩、坐标基准和 split；`FrameBatch` 保存像素、有效区 mask、裁剪矩阵；`FeatureGrid` 保存 `[B,H*W,D]` 和 `(H,W)`；`TrackerState` 保存固定首帧模板、可选在线模板、`K` 个隐式 token、上一预测框、质量分数。`TrackerNet.step(frame,state) → prediction,new_state,diagnostics` 应成为训练和推理的同一核心路径；GT 只能由训练 actor 构建标签或初始化首帧状态，在线 step 不接收当前 GT。所有额外专家、模板更新、时序辅助监督由配置开关控制并保持 A0 可运行。

### 模型路线与对照

1. **先校准基线**：官方 DaSSP 原训练/测试，随后本工程 A0；记录相同 split、裁剪、伪彩、预处理、head、CE、评测协议造成的差异。
2. **解决几何与基础融合**：保留 DaSSP 密集定位；Qwen Vision 只提供经归一化和显式空间对齐的残差。首先比较固定 band 视图、可训练视图、真实 false-color。融合门控从接近零初始化，并记录各层贡献。
3. **谨慎引入时序状态**：保留当前因果顺序 `[z,P_{t-1},x,Q]`；分开“当前定位 query”和“下一帧记忆写入”，限定状态维度与更新范围。用短闭环 rollout、状态重置/遮挡恢复测试验证。状态质量门控需由训练可得的目标质量标签或可靠自监督信号校准，不能使用测试 GT。
4. **可选光谱专家**：只有在跨域误差分析表明单适配器容量不足时，引入 2–4 个低成本专家用于光谱视图或融合层，而非复制完整 Qwen/ViT。路由输入使用波长、band mask 与当前特征；比较共享、按域、top-1/top-2，记录使用率、负载均衡、延迟。
5. **预算与因果对照**：A0–A8 加“无记忆/有记忆”“无门控/有门控”“固定/可训练伪彩”“GT 裁剪/闭环训练”四组；所有报告同时列参数量、显存、FLOPs、FPS、训练预算及每域官方 AUC/DP。

### 执行顺序与验收

| 阶段 | 可提交成果 | 必须通过的验收 |
|---|---|---|
| 0 数据与基线 | 带指纹的域协议、官方 loader/指标对照、A0 复现 | 逐像素/逐框校验，官方输出与内部输出可解释地一致；完美框指标符合官方定义 |
| 1 接口拆分 | `FeatureGrid`/`TrackerState` 契约、保持现有 A0/A5 权重兼容的包装层 | smoke 结果与改造前逐项接近；形状、设备、因果和状态重置测试通过 |
| 2 正式模型联调 | 真实权重检查、Qwen patch/DeepStack 等价、AMP/显存报告 | 每域两帧前后向、单序列在线推理、可训练参数非零梯度、无 GT 泄漏 |
| 3 时序与光谱实验 | 闭环训练、可靠性门控、可选专家与完整消融 | 独立验证集选模；每域结果、速度和失败例均有记录 |

当前验证：在本机当前 Python 环境执行 `python -m pytest -q tests/test_core.py` 得到 9 passed、1 failed，失败原因是缺少 `safetensors`，并非 `load_prefix` 断言失败；尚未跑正式 DaSSP/Qwen/HOT。旧 `docs/verification.md` 的 10 passed 属于当时不同环境，不代表本次正式模式验收。
