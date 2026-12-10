# QwenHSTrack — 高光谱目标跟踪研究工程 v0.2（模型设计 v0.1）

已实施的程序分层、五个参考项目的目录/文件连接图见 [docs/framework_v02_zh.md](docs/framework_v02_zh.md)；初版 Qwen-Track 对照和本轮集成见 [docs/integration_progress_zh.md](docs/integration_progress_zh.md)；模型审查与后续设计见 [docs/architecture_review_zh.md](docs/architecture_review_zh.md)。当前源码对应的方法、模块、张量、梯度及训练测试图见 [docs/figures/28_current_code_flow.md](docs/figures/28_current_code_flow.md)。数据预检、模型诊断、profile、结果分析及配置工具的命令见 [docs/tools_zh.md](docs/tools_zh.md)。

本轮 P0 源码核对、已修改内容与验证边界见 [源码映射](docs/source_mapping.md)、[张量接口契约](docs/implementation_contracts.md)、[变更记录](docs/v0.2_changes.md)、[验证记录](docs/verification_v0.2.md)和[实验计划](docs/experiment_plan.md)。CENTER 训练监督现使用 DaSSP 原生预测峰值框与尺度相关 Gaussian heatmap；HOT2023 三域各一帧的 HSI/伪彩解码已与 DaSSP 公式逐元素一致。其他数据版本、完整模型数值等价性及官方评价仍待验证。

## 项目入口与目录

对照同类工程，`tracking/train.py` 与 `tracking/test.py` 是直接可执行的训练和测试入口；`lib/config`、`lib/models`、`lib/train`、`lib/test` 提供按职责划分的接口。算法与数据处理的唯一实现仍在 `qhst/`，`lib/` 通过导入共用它们，避免两份模型、采样器或评测指标逐渐偏离。`experiments/qwenhstrack/` 中的 smoke、hot 和 ablations 均链接到 `configs/` 原配置。

```text
tracking/train.py → lib/config/qwenhstrack → lib/train/trainers
                     → qhst/training → qhst/data + qhst/model + qhst/loss
tracking/test.py  → lib/test/parameter → lib/test/evaluation
                     → qhst/evaluation → qhst/model + qhst/protocols
```

先执行 `python tools/make_demo.py` 生成 smoke manifest，再在项目根目录运行：

```bash
python tracking/train.py --config experiments/qwenhstrack/smoke.yaml --manifest demo/train.json --val-manifest demo/test.json --out demo/run --device cpu
python tracking/test.py --config experiments/qwenhstrack/smoke.yaml --manifest demo/test.json --checkpoint demo/run/best.pt --out demo/results --device cpu
```

也可使用 `python -m tracking.train` / `python -m tracking.test`，安装后使用 `qhst-train` / `qhst-test`。原 `python run.py train|test ...` 和 `qhst` 命令保持可用。详细文件职责和数据流见 [框架说明](docs/framework_v02_zh.md)。

## 1. 状态与边界

本工程是依据 DaSSP-Net + Qwen3-VL + ODTrack 最新讨论独立编写的研究原型。正式模式使用已复制到 `lib/` 的 DaSSP/ViPT 骨干与 CENTER Head、Transformers 4.57.3 原生 Qwen3-VL 模块和本地权重；ODTrack 式帧间隐式传播由本工程独立实现。当前 `weights/dassp_local_derivative.pth` 是**本地衍生 checkpoint，不是 DaSSP-Net 作者权重**；来源和 SHA256 见 [本地资源说明](docs/local_assets_zh.md)。已验证 CPU smoke、真实 HOT2023 三域的首两帧正式模型在线前向，以及 VIS 真实样本的两搜索帧反传；完整真实序列精度、GPU/AMP 与作者基线仍待验证。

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
# 也可在单独安装匹配 CUDA 的 PyTorch 后执行 pip install -e '.[test]'
python tools/make_demo.py
OMP_NUM_THREADS=1 python -m pytest -q
OMP_NUM_THREADS=1 python -m tools.check_data --config configs/smoke.yaml --train demo/train.json --test demo/test.json
OMP_NUM_THREADS=1 python -m tools.check_model --config configs/smoke.yaml --device cpu
OMP_NUM_THREADS=1 python run.py train --config configs/smoke.yaml --manifest demo/train.json --val-manifest demo/test.json --out demo/run --device cpu
OMP_NUM_THREADS=1 python run.py test --config configs/smoke.yaml --manifest demo/test.json --checkpoint demo/run/best.pt --out demo/results --device cpu
```

smoke 使用明确标记的随机轻量网络，不依赖 Qwen、DaSSP 权重。三域各10帧合成数据。输出仅用于验证程序，不能作为论文对照。训练默认 batch size=1，梯度累积支持最后不完整批次；避免不同波段域在同一个 batch 堆叠。

## 4. 正式模式（待服务器联调）

```bash
# 推荐独立的 Python >=3.10 环境；根据 GPU/驱动选择对应 PyTorch wheel
# 例如支持 cu128 的机器：
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-official.txt
```

1. 本地工作区已包含 `lib/models/vipt`、`lib/models/layers`、`lib/config/vipt`、Qwen3-VL-2B 权重和一个可严格加载的本地衍生 DaSSP checkpoint，`configs/hot.yaml` 已指向这些文件。复制到其他机器时，`weights/` 不随 wheel 或 Git 交付，需单独准备并设置路径。若做作者基线对照，仍须取得与源码/域匹配的作者发布 checkpoint，不能以本地衍生权重冒充。
2. 准备训练/验证/测试 manifest（见下一节），确保数据划分与论文协议一致。HOT2020/2022/2023/2024/IMEC25 的目录、坐标基准、波段顺序可能不同，不自动猜测。
3. 执行 `tools.check_model` 检查梯度与显存；本机已在 CPU 完成 VIS 两帧前后向，并完成 NIR/RedNIR DaSSP 前向。GPU、AMP 及三域完整训练仍需联调。若 DaSSP 算子不支持 AMP，先用 FP32 小样本验证。
4. 先复现官方 DaSSP 训练和测试，再使用本工程的 A0（同一骨干/Head，新的统一训练器），它不是官方完整训练协议的逐项复制。官方 CE 这里设置 keep_rate=1，避免稀疏恢复影响融合；这是有意选择，需在正式对照记录。若要恢复官方 CE，需增加 template mask/调度并验证训练与测试一致。

```bash
python -m tools.check_data --config configs/hot.yaml --train manifests/train.json --test manifests/val.json
python -m tools.check_model --config configs/hot.yaml --device cuda --domain VIS
python -m tools.check_qwen_processor --weights weights/Qwen3-VL-2B-Instruct
python run.py train --config configs/hot.yaml --manifest manifests/train.json --val-manifest manifests/val.json --out output/full --device cuda
python run.py test --config configs/hot.yaml --manifest manifests/val.json --checkpoint output/full/best.pt --out output/val --device cuda
# 同一配置恢复到下一 epoch（配置需完全匹配，保存了 CPU/CUDA torch RNG）：
python run.py train --config configs/hot.yaml --manifest manifests/train.json --out output/full --checkpoint output/full/latest.pt --device cuda
```

`latest.pt` 包含完整权重、优化器、配置、epoch、manifest 指纹与各进程 PyTorch/Python/NumPy RNG；提供验证集时另保存验证 AUC 最优的 `best.pt`，并写入 `history.jsonl` 与 `validation/epoch_*.json`。可选 `train.scheduler: {type: step, step_size: 10, gamma: 0.5}`；不配置时保留原学习率行为。`torchrun --nproc-per-node=2 run.py train ...` 可启用 DDP，仍限定每进程 batch size=1，已通过 CPU 双进程 smoke，正式 GPU 需验收。checkpoint 为 epoch 粒度恢复，恢复时需保持配置和 manifest 不变。路径统一从运行工作目录解释。测试输出每序列 xywh 文本和 metrics.json；内部 `qhst_ope_v1` 采用 sequence macro、IoU 21 点 `>=`、DP<=20、默认含初始化帧。它尚未与各官方评测工具逐项校准，正式报告以官方工具为准。FPS 包含裁剪、模型和解码（CUDA 测量前后同步），不包含磁盘读图/初始化。

## 5. HOT 数据接口（明确，不猜测）

支持 HWC/CHW 原生 .npy、MAT（显式 mat_key，非 v7.3；v7.3 请先转换），二维 mosaic PNG/TIFF（显式 mosaic_size/order），以及 `HWC_RGB_HSI` / `CHW_RGB_HSI`（前3为已对齐伪彩，后续为所有原生波段）。若伪彩与 HSI 分存在不同文件，manifest 可提供与 `frames` 等长的 `rgb_frames` 和 `rgb_divisor`；加载时会校验尺寸并拼成前3通道伪彩加原生波段，split 审计同时检查两类路径。默认 `normalization: divisor`，由显式 divisor 映射到 [0,1]，保留跨帧辐射比例。可显式设置 `normalization: frame_band_minmax_uint8`：每帧每波段 min-max 后量化为 uint8，与本机 DaSSP `hsi3d.X2Cube` 的 HSI 强度处理对应；独立或 packed 伪彩通道仍分别按 `rgb_divisor` 或 `divisor` 处理。两个模式不能混用同一实验；后者会丢失跨帧/波段绝对强度信息。若存在黑电平、辐射校正或伪彩与 HSI 不同数值尺度，先验证或离线转换。纯原生 HSI 使用指定三个索引作为起始视图；它不是官方伪彩算法的自动复现。

manifest 示例（坐标为 0-based xywh、解码后的原生 cube 像素空间）：

```json
[
  {"name":"VIS_sequence1","domain":"VIS","bands":16,
   "layout":"HWC","divisor":255,"normalization":"divisor","rgb_indices":[2,7,12],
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

若需复核 DaSSP 的 HOT mosaic 数值处理，显式加 `--normalization frame_band_minmax_uint8`、`--layout mosaic --mosaic-size 4 --mosaic-order ...`。HOT2023 中本机所见的 HSI-VIS PNG 为 4×4 mosaic，伪彩 JPG 位于平行目录且尺寸为解码后 HSI 的 1/4 宽高；可再加 `--rgb-root /path/to/HSI-VIS-FalseColor --rgb-frames '*.jpg' --rgb-divisor 255`。生成器按同名序列、同名帧 stem 配对，不猜测缺失帧；对含 `&` 等字符的序列名生成安全结果名。带末尾制表符的四列 HOT 标注可直接用 `--delimiter tab`。有逐帧可见性文件时加 `--visible visible.txt`（每帧一行 0/1）；导入器检查其长度并将其写入 manifest。数值预处理和 GT 坐标是否与目标基准一致仍须逐像素/逐框对照。

多域 manifest 可合并 JSON 数组，路径必须有效（建议绝对路径），序列名称唯一。`--one-based` 和 `--box-scale` 用于明确坐标变换，例如原始 mosaic 像素坐标到超像素网格（仅在确实如此时使用）。mosaic order 是逐波段映射的 0-based tile index；15波段需要明确排除哪一个位置。不能猜测 RedNIR 的缺失通道。正式使用前先检查 GT 可视化和原始 loader 与本工程读出的像素一致性；本工程没有数据集官方 split 自动发现器。检查工具可识别同路径重叠但不能识别复制改名的相同序列。

IMEC25 已核对的局部协议是 5×5 TIFF mosaic、25 个原生波段、独立 `HSI-FalseColor/*.jpg`，框在原 mosaic 像素标注，需逐项 `floor(raw_gt/5)`。构建该协议清单时显式加 `--frames 'imgs/*.tif' --rgb-frames 'HSI-FalseColor/*.jpg' --layout mosaic --mosaic-size 5 --mosaic-order 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 --bands 25 --normalization frame_band_minmax_uint8 --box-scale 0.2 --floor-box-after-scale --delimiter auto`，并设置 `--rgb-root`；同一序列内的 TIFF/JPG stem 必须一一对应。仅训练集中存在末尾未标注帧时使用 `--truncate-unlabelled-tail`。本机训练目录 55 序列的清单和首帧解码已通过，真实两搜索帧 CPU 梯度审计已通过；测试目录 `airplane1` 伪彩数量不一致、`boat8` 第101帧原始框越界，正式使用前仍须核实数据来源与官方 split。

```bash
python tools/build_manifest.py --root /data/IMEC25Dataset/train \
  --rgb-root /data/IMEC25Dataset/train --out manifests/imec25_train.json \
  --domain IMEC25 --bands 25 --layout mosaic --mosaic-size 5 \
  --mosaic-order 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 \
  --divisor 255 --normalization frame_band_minmax_uint8 --rgb-indices 0 12 24 \
  --frames 'imgs/*.tif' --rgb-frames 'HSI-FalseColor/*.jpg' \
  --gt groundtruth_rect.txt --delimiter auto --box-scale 0.2 \
  --floor-box-after-scale --truncate-unlabelled-tail
python -m tools.check_data --config configs/hot.yaml \
  --train manifests/imec25_train.json --max-frames 1
```

## 6. 参数训练与源码位置

| 文件 | 职责 |
|---|---|
| qhst/native.py | 官方 DaSSP build_viptrack、严格加载、冻结 backbone、训练 prompt/adapter/head |
| qhst/foundation.py | 本地 Qwen 权重前缀严格加载、patch merge 顺序、原生视觉与 Decoder、DeepStack、MRoPE |
| qhst/model.py | HSVA、SCCI、IIFL，隐式 token 关系调制；算法保持原位 |
| qhst/protocols/ | manifest、cube 解码、裁剪几何、split 指纹与重叠检查 |
| qhst/data/ | 有序片段采样和同域 batch 合并；保留 `qhst.data` 导入 |
| qhst/training/ | 逐帧反传、优化器/调度、checkpoint、验证选模、可选 DDP |
| qhst/evaluation/ | 在线状态、内部 OPE 指标和序列测试输出 |
| qhst/config.py, qhst/cli.py | 配置校验与 CLI；`run.py`、`qhst.engine` 保留旧入口兼容 |
| qhst/loss.py | focal/L1/GIoU、CENTER map 解码 |
| tests/ | 核心与训练/验证/测试集成检查 |

初始正式方案冻结 Qwen 原权重；DaSSP 中 `prompt_hsi_blocks_new`、`prompt_hsi_norms_new`、`patch_embed_prompt_hsi` 与 CENTER head 开启训练；新增 spectral view、层次投影、光谱条件、隐式 query、历史/输出映射、关系调制参与训练。固定 Qwen 权重不是 `no_grad`：需要从 tracking loss 穿过 Qwen 到可训练 adapter。所有域共享高层参数，非当前域输入 adapter 无梯度是正常的。Qwen Decoder 原生 DeepStack 注入发生在层之后，因此默认前6层，至少4层。没有 LM head 或大词表、无 KV cache。裁剪前6层时跳过完整28层模型末端 RMSNorm，使输出对应原生第6层中间状态；跟踪投影使用自身可训练 LayerNorm。真实权重的6层/7层前缀数值对照已通过。

## 7. 消融与风险

`configs/ablations` 由 `python tools/make_ablations.py` 生成。A0 官方骨干在统一训练器；A1 加普通隐式传播；A2 加 Vision；A3 加预训练 Decoder（无光谱条件、无递归）；A4 加光谱条件；A5 全模型；A6 关闭 DeepStack 原生注入；A7 同结构冻结随机 Decoder；A8 同结构训练随机 Decoder（可能远超显存预算，需记录参数和预算差异）；A9 保持 A5 结构但令 `spectral_condition_source: native`，比较融合前 DaSSP 条件与 A5 默认融合后条件。每组保持数据及训练协议统一。只对同一模型初始化/adapter预算比较可以分析冻结预训练知识贡献；训练随机对照作为补充。进一步研究 LoRA、单骨干/蒸馏、跨帧 BPTT 尚未实现；首版不把这些额外机制作为创新点。不要把当前弱监督隐式 token 称为已证实的目标身份语义。完整 24GB 可行性、HOT 实测 AUC/DP/FPS、实际参数数目都需服务器实测。

## 8. 来源与引用

- DaSSP-Net: https://github.com/hscv/DaSSP-Net ; DOI 10.1016/j.patcog.2025.111389。核对 `lib/models/vipt/ostrack_prompt.py`、`vit_ce_prompt_all.py`、`lib/models/layers/head.py`、`lib/train/data/transforms.py`、`experiments/vipt/deep_all.yaml`。
- ODTrack: https://github.com/GXNU-ZhongLab/ODTrack ; AAAI 2024, Online Dense Temporal Token Learning for Visual Tracking。参考 `lib/models/odtrack/odtrack.py` 的隐式传播与当前帧调制，独立实现。
- Qwen3-VL: https://github.com/QwenLM/Qwen3-VL ; https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct ; https://arxiv.org/abs/2511.21631 。
- Transformers: https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py 。使用其实际类，不重新实现语言 attention 或视觉 encoder。第三方源码、权重与数据遵循各自许可。
