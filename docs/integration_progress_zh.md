# 初版 Qwen-Track 对照与本地集成进度

审查基准：私有初版仓库 `zhouyiqingzyq-web/Qwen-Track` 的 `main` 提交 `ebc4f6f8673bd8005c9d3314a6810de5b80db6a6`；已读取 `README.md`、`docs/{RESEARCH_INDEX,research_overview,architecture,training_protocol,development_roadmap,experiment_plan}.md`。原始源码基准为其文档记载的 `c5dbc530cbe82091740dc72b4be738658729c426`。本地工程保留 HSVA/SCCI/IIFL、原生 HSI 密集支路、固定长度隐式特征、常规 HOT 抽帧训练和上一预测框驱动的连续测试。不输入 frame gap、显式运动状态、语言标签或未来帧。

## 程序连接与数据流

```text
tracking/train.py → lib/config/qwenhstrack → qhst.config
                  → qhst.protocols.manifest/read_cube → qhst.data.SparseHOT
                  → qhst.protocols.crop → qhst.training.actor
                  → qhst.model.TrackerNet → qhst.loss → optimizer/trainer/checkpoint
                  → 可选 qhst.evaluation.runner 验证选模

tracking/test.py → lib/test/evaluation → qhst.evaluation.runner
                 → 首帧 GT 初始化 OnlineTracker(z, box, P=None)
                 → 后续帧 read_cube → 上一预测框 crop → TrackerNet
                 → score/size/offset 解码 → map_back/clip_box
                 → 更新 box 与 P → 序列 xywh 与内部 OPE 指标
```

`TrackerNet` 内部：DaSSP 处理 `3+C` 波段的模板/搜索联合输入，输出 1/16 密集特征；Qwen Vision 处理可学习伪彩视图并输出三层视觉特征、Merger、DeepStack；密集融合后光谱条件进入 `[模板, 历史隐特征, 搜索, Query]` 因果 Decoder；搜索隐层与 Query 隐层回写密集特征，CENTER head 输出框，当前隐特征传到下一帧。训练的下一帧输入使用 `detach()`，测试使用无梯度状态。默认 128/256 裁剪对应 DaSSP 64/256 个密集 token 和 Qwen 16/64 个合并 token。

## 对照参考工程所做的工程补齐

| 参考位置 | 本项目对应位置 | 已实施与边界 |
|---|---|---|
| DaSSP-Net `lib/train/dataset/hsi3d.py::X2Cube` | `qhst/protocols/spectral.py`、`manifest.py` | 增加显式 `frame_band_minmax_uint8`：mosaic 解码后逐帧逐波段 min-max，再量化为 uint8；默认 `divisor` 仍保留辐射比例。支持平行目录里的伪彩帧，校验尺寸、配对和 split 路径。两种预处理及伪彩路径均进入 manifest 指纹。还需逐像素对照原 loader 的波段顺序与伪彩生成。 |
| CSSTrack/SSTtrack `lib/train/dataset` 可见帧与 `lib/train/data/sampler.py` | `tools/build_manifest.py`、`qhst/data/sampler.py` | 支持导入逐帧 0/1 可见性，检查帧/框对齐，有序非连续采样；不推断任何 HOT 官方 split。 |
| 同类工程 `lib/train/trainers`、`lib/train/admin` | `qhst/training/{actor,trainer,checkpoint,distributed}.py` | 逐帧反传、累积尾批、epoch checkpoint、验证选模与 DDP；新增各 rank Python/NumPy/PyTorch RNG 保存及恢复。仍只支持 epoch 边界恢复。 |
| 同类工程 `lib/test/tracker`、`evaluation` | `qhst/evaluation/{online,runner,metrics}.py` | 每序列重置状态，上一预测框反馈，逐帧结果导出；CUDA FPS 计时前后同步。内部 OPE 仍须与选用的官方 HOT evaluator 逐序列比对。 |
| 初版 `qhst/model.py` 与 Transformers Qwen3-VL 接口 | `qhst/model.py`、`foundation.py` | 增加方形网格、层数、token 数、通道和设备契约检查；仅视觉消融不再构造或加载 Qwen Decoder。未改 HSVA/SCCI/IIFL 算法及全模型参数命名；旧 A2 checkpoint 若包含未使用的 Decoder 参数，将无法直接严格加载，需显式迁移或重新训练。 |
| 初版 `configs/ablations/A0–A8` | `configs/ablations/*.yaml` | 从当前 `configs/hot.yaml` 重新生成九组配置，修正过时的外部 DaSSP 路径和缺失 checkpoint 路径；各组在轻量模型下完成前向/反向。 |

## 模型层仍需按证据推进

1. 用选定 HOT 数据的真实帧核对 mosaic 解码、波段顺序、伪彩与 GT 坐标；用 DaSSP 作者权重重现其原始 CE/训练/测试协议。当前本地 checkpoint 是衍生权重，`ce_keep_rate=1` 与官方默认流程不同。
2. Patch 顺序与归一化已用固定版本的 `Qwen2VLImageProcessorFast`（本地 Qwen3-VL-2B 配置指定的处理器）逐元素比对：64×96 合成 RGB 的 24×1536 patch 最大绝对差约 `5.9e-8`，`grid_thw=[1,4,6]`；复核脚本为 `python -m tools.check_qwen_processor`。三层 hook、Merger、DeepStack 和四平面位置编码仍需与完整官方模型做数值对照；能前向不等于这些内部环节已等价。
3. 保持 A0–A8 的统一数据/优化预算，检查活动域 DaSSP prompt 与视觉/上下文/隐式模块的非零梯度；对照 native-only 条件与融合后条件，避免把视觉信息误记为纯光谱条件增益。
4. 在可用 GPU 上做 BF16/FP32、显存、速度和连续序列测试；用独立验证集选模，最后用官方评价程序报告结果。当前没有真实 HOT 精度和 GPU 性能结论。

本轮 CPU smoke 与单元/集成测试在基础 Python 3.11 环境为 `18 passed, 1 deselected`；被排除的 safetensors 测试在 `SSTtrack_newenv` 用同样的严格加载与缺失权重断言单独通过。九组消融配置经轻量模式逐组前向/反向；正式本地权重下 A2（仅视觉，确认 Decoder 未加载）、A5（两帧前向）、A6（关闭 DeepStack）在 CPU 完成输出形状检查。

本机 HOT2023 的真实 VIS/NIR/RedNIR 单帧解码依次为 `256×512×19`、`248×473×28`、`272×512×18`（前三通道为独立伪彩）；这些例子采用 VIS/RedNIR 4×4、NIR 5×5 mosaic，RedNIR 临时选取 tile 0–14，正式实验前仍须核对传感器波段映射。VIS 的一条 401 帧真实序列与含 `&` 的 RedNIR 300 帧序列通过 manifest 生成。VIS 数据完成有序两搜索帧采样、本地正式 DaSSP+Qwen 权重的 actor 反传，视图、融合、条件、历史、隐特征与关系分支均有有限非零梯度。VIS/NIR/RedNIR 三域真实帧均完成首帧初始化与第二帧正式模型在线预测，输出 `P` 为 `1×4×768`。这些属于输入、训练计算图和前向链路验收，不是精度评测。基础环境缺少 safetensors，`SSTtrack_newenv` 缺少 pytest，且该环境为 Python 3.9、NumPy 2.0.2、timm 1.0.15，与项目声明版本不完全一致；驱动不可用，未运行本轮 GPU 验证。DaSSP 作者权重、完整序列精度、官方 evaluator 对齐仍未完成。
