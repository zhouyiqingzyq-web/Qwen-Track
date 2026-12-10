# QwenHSTrack — 高光谱目标跟踪研究工程 v0.1

## 1. 状态与边界

本工程是依据 DaSSP-Net + Qwen3-VL + ODTrack 最新讨论独立编写的研究原型。正式模式复用本地官方 DaSSP-Net 骨干和 CENTER Head、Transformers 4.57.3 原生 Qwen3-VL 模块与真实本地权重；ODTrack 式帧间隐式传播由本工程独立实现，不复制其完整 backbone。源码没有内置真实模型权重、HOT 数据或上游项目副本。当前环境无法访问 GitHub 下载，且无 GPU/Transformers，**仅 CPU smoke 模式和数据/几何/梯度单测已实际执行**。正式模式是依据公开源码接口实现的待联调版本，不能称作已复现、已验证的 SOTA 跟踪器。不要用 smoke 结果评价真实精度。

## 2. 核心机制

```text
Native HSI / optional precomputed false color + HSI
    ├── Official DaSSP domain adaptation + spectral prompts ── dense z,x
    └── Trainable spectral view ── Frozen Qwen Vision ── dense levels / merger / DeepStack
                     ↓                  ↓
           residual hierarchical fusion   spectral-conditioned merger tokens
                     ↓                  ↓
       dense spatial path             [template, P_prev, search, query]
                     │                  ↓  Qwen causal decoder (first 6 layers)
                     │             search hidden + query hidden
                     │                  ↓
                     └── target-search sigmoid relation modulation
                                        ├── implicit P_current → next search
                                        └── original DaSSP CENTER head → box
```

HSVA：原生光谱路径 + Qwen 多层 Vision 特征残差融合。SCCI：高光谱密集特征池化并残差注入 Merger token，保留 Qwen 原生三组 DeepStack 注入。IIFL：固定数量同质隐式 token；历史在搜索 token 之前，读取 query 在搜索 token 之后，保持因果遮罩。传播 token 同时参与当前定位和下帧输入。单 token 时使用 sigmoid 点积关系而非 singleton softmax。

训练：在同一序列最大采样窗口内从有效帧抽取模板和有序非连续搜索帧；各搜索围绕各自当前 GT 加中心/尺度扰动独立裁剪。模型不接收帧编号、frame gap、速度、轨迹、可靠性阈值等。逐帧常规 focal + L1 + GIoU，当前帧 backward 之后才 detach 用于下一帧的副本。每个训练片段重置传播特征。没有额外语义/掩膜/时序监督。

测试：首帧 GT 初始化模板与框，后续逐帧围绕上一预测框裁剪，预测映射回原图，传播隐式特征。新序列重新初始化。不进行真值更新、未来帧访问或历史阈值选择。Qwen 模板视觉输出只在推理阶段缓存；DaSSP 模板和搜索联合编码，不错误缓存联合特征。

## 3. 快速验证（无权重 CPU）

在项目根目录运行（建议 Python 3.11）：

```bash
# 自行安装适配系统的 PyTorch，再安装依赖
pip install -r requirements.txt
python tools/make_demo.py
OMP_NUM_THREADS=1 python -m pytest -q
OMP_NUM_THREADS=1 python -m tools.check_data --config configs/smoke.yaml --train demo/train.json --test demo/test.json
OMP_NUM_THREADS=1 python -m tools.check_model --config configs/smoke.yaml --device cpu
OMP_NUM_THREADS=1 python run.py train --config configs/smoke.yaml --manifest demo/train.json --out demo/run --device cpu
OMP_NUM_THREADS=1 python run.py test --config configs/smoke.yaml --manifest demo/test.json --checkpoint demo/run/latest.pt --out demo/results --device cpu
```

smoke 使用明确标记的随机轻量网络，不依赖 Qwen、DaSSP 权重。三域各10帧合成数据。输出仅用于验证程序，不能作为论文对照。训练默认 batch size=1，梯度累积支持最后不完整批次；避免不同波段域在同一个 batch 堆叠。

## 4. 正式模式（待服务器联调）

```bash
# 独立环境；参考起点 Python 3.11, torch 2.8.0, torchvision 0.23.0
# 根据 GPU/驱动选择对应 CUDA wheel；例如支持 cu128 的机器：
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-official.txt
bash tools/fetch_sources.sh
hf download Qwen/Qwen3-VL-2B-Instruct --local-dir weights/Qwen3-VL-2B-Instruct
```

1. 从 DaSSP-Net README 下载与你使用的数据域、网络配置和尺寸匹配的权重，设置 `configs/hot.yaml` 中 `dassp.repo/yaml/checkpoint`。官方仓库包含按数据集发布的 ZIP 版本；如果根目录实现和所选权重不匹配，解压对应版本并指向它，不允许 `strict=False` 掩盖不匹配。上游的额外环境依赖按对应源码版本安装。检查其许可证。脚本记录 Git commit，不能代替权重版本核对。
2. 准备训练/验证/测试 manifest（见下一节），确保数据划分与论文协议一致。HOT2020/2022/2023/2024/IMEC25 的目录、坐标基准、波段顺序可能不同，不自动猜测。
3. 首先执行 `tools.check_model`，确认实际权重加载、两帧 forward/backward、所有必要模块梯度与显存；建议分别 VIS、NIR、RedNIR 执行。正式模型的 BF16 支持、DaSSP 原始 CUDA 操作与依赖兼容仍需验证。若原始 DaSSP 部分算子不支持 AMP，先禁用 AMP 使用 FP32 小样本验证，再单独为 Qwen 打开 BF16。
4. 先复现官方 DaSSP 训练和测试，再使用本工程的 A0（同一骨干/Head，新的统一训练器），它不是官方完整训练协议的逐项复制。官方 CE 这里设置 keep_rate=1，避免稀疏恢复影响融合；这是有意选择，需在正式对照记录。若要恢复官方 CE，需增加 template mask/调度并验证训练与测试一致。

```bash
python -m tools.check_data --config configs/hot.yaml --train manifests/train.json --test manifests/val.json
python -m tools.check_model --config configs/hot.yaml --device cuda --domain VIS
python run.py train --config configs/hot.yaml --manifest manifests/train.json --out output/full --device cuda
python run.py test --config configs/hot.yaml --manifest manifests/val.json --checkpoint output/full/latest.pt --out output/val --device cuda
# 同一配置恢复到下一 epoch（配置需完全匹配，保存了 CPU/CUDA torch RNG）：
python run.py train --config configs/hot.yaml --manifest manifests/train.json --out output/full --checkpoint output/full/latest.pt --device cuda
```

`latest.pt` 包含完整权重、优化器、配置、epoch 与 torch RNG，文件较大；恢复时需要上游初始权重也可访问。路径统一从项目根目录解释。训练器当前仅单 GPU、单样本 batch，尚未实现 DDP、自动验证最佳 checkpoint、学习率调度和断点逐迭代恢复；正式论文需在验证集上固定这些策略，不得用测试集调参。测试输出每序列 xywh 文本和 metrics.json；默认 sequence macro、IoU 21点 strict >、DP<=20、含初始化帧。官方评价可能采用不同阈值、坐标精度、缺失帧定义；正式报告以官方评价工具为准。FPS 包含裁剪、模型和解码，不包含磁盘读图/初始化。

## 5. HOT 数据接口（明确，不猜测）

支持 HWC/CHW 原生 .npy、MAT（显式 mat_key，非 v7.3；v7.3 请先转换），二维 mosaic PNG/TIFF（显式 mosaic_size/order），以及 `HWC_RGB_HSI` / `CHW_RGB_HSI`（前3为已对齐伪彩，后续为所有原生波段）。数据必须可由显式 divisor 映射到 [0,1]，不做逐帧 min-max；若存在黑电平、辐射校正、不同伪彩与 HSI 数值尺度，先离线转换到统一范围。packed 输入适合尽量保留原 DaSSP 的伪彩生成机制。纯原生 HSI 使用指定三个索引作为起始视图；它不是官方伪彩算法的自动复现。

manifest 示例（坐标为 0-based xywh、解码后的原生 cube 像素空间）：

```json
[
  {"name":"VIS_sequence1","domain":"VIS","bands":16,
   "layout":"HWC","divisor":255,"rgb_indices":[2,7,12],
   "frames":["/data/seq1/0001.npy","/data/seq1/0002.npy"],
   "boxes":[[10,20,30,40],[11,20,30,40]],"visible":[true,true]}
]
```

索引和 divisor 仅示例，不是某 HOT 数据集的实测波长顺序。`visible` 可选，默认按有限且正宽高 GT 判断。必须提供真正的缺失帧标注（如遮挡无框）；测试仍处理这些帧，评价仅在有效 GT 帧计算。数据目录原始帧名按自然顺序排序，GT 必须严格一一对应。

```bash
python tools/build_manifest.py --root /data/HOT2020/train/VIS \
 --out manifests/vis_train.json --domain VIS --bands 16 --layout HWC \
 --divisor 255 --rgb-indices 2 7 12 --frames 'img/*.npy' --gt groundtruth.txt
```

多域 manifest 可合并 JSON 数组，路径必须有效（建议绝对路径），序列名称唯一。`--one-based` 和 `--box-scale` 用于明确坐标变换，例如原始 mosaic 像素坐标到超像素网格（仅在确实如此时使用）。mosaic order 是逐波段映射的 0-based tile index；15波段需要明确排除哪一个位置。不能猜测 RedNIR 的缺失通道。正式使用前先检查 GT 可视化和原始 loader 与本工程读出的像素一致性；本工程没有数据集官方 split 自动发现器。检查工具可识别同路径重叠但不能识别复制改名的相同序列。

## 6. 参数训练与源码位置

| 文件 | 职责 |
|---|---|
| qhst/native.py | 官方 DaSSP build_viptrack、严格加载、冻结 backbone、训练 prompt/adapter/head |
| qhst/foundation.py | 本地 Qwen 权重前缀严格加载、patch merge 顺序、原生视觉与 Decoder、DeepStack、MRoPE |
| qhst/model.py | HSVA、SCCI、IIFL，隐式 token 关系调制 |
| qhst/data.py | 采样、cube、裁剪、坐标映射 |
| qhst/loss.py | focal/L1/GIoU、CENTER map 解码 |
| qhst/engine.py | AMP、逐帧反传、梯度累积、checkpoint、连续推理、OPE |
| tests/test_core.py | 10项 CPU 自动化测试 |

初始正式方案冻结 Qwen 原权重；DaSSP 中 `prompt_hsi_blocks_new`、`prompt_hsi_norms_new`、`patch_embed_prompt_hsi` 与 CENTER head 开启训练；新增 spectral view、层次投影、光谱条件、隐式 query、历史/输出映射、关系调制参与训练。固定 Qwen 权重不是 `no_grad`：需要从 tracking loss 穿过 Qwen 到可训练 adapter。所有域共享高层参数，非当前域输入 adapter 无梯度是正常的。Qwen Decoder 原生 DeepStack 注入发生在层之后，因此默认前6层，至少4层。没有 LM head 或大词表、无 KV cache。最终归一化沿用完整预训练模型的 norm；裁剪后分布需实证验证。

## 7. 消融与风险

`configs/ablations` 由 `python tools/make_ablations.py` 生成。A0 官方骨干在统一训练器；A1 加普通隐式传播；A2 加 Vision；A3 加预训练 Decoder（无光谱条件、无递归）；A4 加光谱条件；A5 全模型；A6 关闭 DeepStack 原生注入；A7 同结构冻结随机 Decoder；A8 同结构训练随机 Decoder（可能远超显存预算，需记录参数和预算差异）。每组保持数据及训练协议统一。只对同一模型初始化/adapter预算比较可以分析冻结预训练知识贡献；训练随机对照作为补充。进一步研究 LoRA、单骨干/蒸馏、跨帧 BPTT 尚未实现；首版不把这些额外机制作为创新点。不要把当前弱监督隐式 token 称为已证实的目标身份语义。完整 24GB 可行性、HOT 实测 AUC/DP/FPS、实际参数数目都需服务器实测。

## 8. 来源与引用

- DaSSP-Net: https://github.com/hscv/DaSSP-Net ; DOI 10.1016/j.patcog.2025.111389。核对 `lib/models/vipt/ostrack_prompt.py`、`vit_ce_prompt_all.py`、`lib/models/layers/head.py`、`lib/train/data/transforms.py`、`experiments/vipt/deep_all.yaml`。
- ODTrack: https://github.com/GXNU-ZhongLab/ODTrack ; AAAI 2024, Online Dense Temporal Token Learning for Visual Tracking。参考 `lib/models/odtrack/odtrack.py` 的隐式传播与当前帧调制，独立实现。
- Qwen3-VL: https://github.com/QwenLM/Qwen3-VL ; https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct ; https://arxiv.org/abs/2511.21631 。
- Transformers: https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py 。使用其实际类，不重新实现语言 attention 或视觉 encoder。第三方源码、权重与数据遵循各自许可。
