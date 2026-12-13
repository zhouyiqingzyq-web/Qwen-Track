# QwenHSTrack — 高光谱目标跟踪研究工程 v0.2（模型设计 v0.1）

已实施的程序分层、五个参考项目的目录/文件连接图见 [docs/framework_v02_zh.md](docs/framework_v02_zh.md)；初版 Qwen-Track 对照和本轮集成见 [docs/integration_progress_zh.md](docs/integration_progress_zh.md)；模型审查与后续设计见 [docs/architecture_review_zh.md](docs/architecture_review_zh.md)。当前源码对应的方法、模块、张量、梯度及训练测试图见 [docs/figures/28_current_code_flow.md](docs/figures/28_current_code_flow.md)。数据预检、模型诊断、profile、结果分析及配置工具的命令见 [docs/tools_zh.md](docs/tools_zh.md)。

本轮 P0 源码核对、已修改内容与验证边界见 [源码映射](docs/source_mapping.md)、[张量接口契约](docs/implementation_contracts.md)、[变更记录](docs/v0.2_changes.md)、[验证记录](docs/verification_v0.2.md)、[HOT2023 训练前验收](docs/HOT2023_pretrain_verification.md)和[实验计划](docs/experiment_plan.md)。CENTER 训练监督现使用 DaSSP 原生预测峰值框与尺度相关 Gaussian heatmap；HOT2023 三域局部 HSI/伪彩解码已与 DaSSP 公式逐元素一致，61,977 帧全量解码通过。宿主机 CUDA 三域梯度及固定片段过拟合已通过；训练/官方测试之间的 71 帧相同输入已记录，按用户确定的官方完整划分继续实验并披露该限制。

**S3_B8 独立实验：**三搜索帧、Batch 8、逐 Epoch 不可变权重、标准化训练日志和独立测试 Watcher 的配置、已执行验收与命令见 [HOT2023 S3_B8 运行记录](docs/HOT2023_S3_B8_run.md)。原 S2 配置及第 1–5 轮权重保留；S3 从相同 DaSSP clean-init 重新开始，不从 S2 权重续训。S3 正式第 1 轮的 6000 样本训练已完成，已从该轮权重独立恢复第 2–30 轮；Watcher 在单独会话中监控权重，等待训练结束后使用 GPU 2 补测，测试不阻塞训练。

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

本工程使用已复制到 `lib/` 的 DaSSP/ViPT 骨干与 CENTER Head、Transformers 4.57.3 原生 Qwen3-VL 模块和本地权重；ODTrack 式帧间隐式传播由本工程实现。正式 HOT2023 配置使用从用户指定 `ViPT_all.tar` 逐键审计生成的 `weights/dassp_vipt_clean_init.pth`；[初始化记录](docs/dassp_vipt_initialization.md)列明继承和新建参数。旧 `dassp_local_derivative.pth` 仅用于历史联调。三域 clean-init CUDA/BF16 梯度及 Batch 1/2/4/8 实测已通过；完整 Epoch 和最终测试状态见 [HOT2023 验收记录](docs/HOT2023_pretrain_verification.md)。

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

smoke 使用明确标记的随机轻量网络，不依赖 Qwen、DaSSP 权重。三域各10帧合成数据。输出仅用于验证程序，不能作为论文对照。同域 Batch Sampler 按域、RGB 索引、波段数和布局分组，不跨波段域堆叠；最后不完整批次按真实样本数归一化。

## 4. HOT2023 正式模式（SSTtrack_newenv）

本机统一使用 `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`、Transformers 4.57.3 和 GPU 2。`CUDA_VISIBLE_DEVICES=2` 后，程序内部的 `--device` 应为 `cuda` 或 `cuda:0`。不要使用官方 `validation` 参与梯度更新、学习率调整或权重选择；它是官方测试集。训练使用完整原始 `manifests/hot2023_train.json`（109 序列、33,547 帧）。已知 `VIS/car5` 与测试 `VIS/pedestrain` 有 71 帧相同场景输入、不同跟踪目标；根据本轮实验决定保留官方划分并披露审计，不改写原始清单。

原始 `ViPT_all.tar` 的同名同形 242 项迁移到 DaSSP，254 项 HSI 分支按种子 17 新建并训练，旧域分支的 330 项不映射。初始化的逐键记录见 [DaSSP 审计](docs/dassp_vipt_initialization.md)。正式训练配置 `configs/hot2023_full.yaml` 指向该完整初始化 checkpoint，绝不读取旧本地衍生权重。Qwen 的 Vision、Merger、DeepStack、6 层 Decoder 在 CPU 加载并按冻结精度迁移。当前推荐 Batch 8 / Accum 1 的依据及后续长程状态见 [验收记录](docs/HOT2023_pretrain_verification.md)和 [GPU 实测](docs/hot2023_batch_profile.json)。

```bash
cd /data/zhouyiqing/tmp/QwenHSTrack_v0.1/QwenHSTrack
export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH=.
PY=/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python

# 可重建、审计并严格回载 DaSSP 初始化
$PY tools/init_dassp_vipt.py \
  --source /data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net/pretrained_model/ViPT_all.tar \
  --out weights/dassp_vipt_clean_init.pth --report docs/dassp_vipt_init_audit.json
$PY -m tools.check_data --config configs/hot2023_full.yaml \
  --train manifests/hot2023_train.json --test manifests/hot2023_test.json
for domain in VIS RedNIR NIR; do
  $PY -m tools.check_model --config configs/hot2023_full.yaml --device cuda \
    --domain "$domain" --manifest manifests/hot2023_train.json
done

# 同一 30 轮配置先只执行第 1 轮，保存 latest.pt 后审查
$PY run.py train --config configs/hot2023_full.yaml \
  --manifest manifests/hot2023_train.json \
  --out output/HOT2023_QwenHSTrack_clean_init --device cuda --stop-after-epoch 1
# 第 1 轮验收通过后，严格恢复同一配置、优化器、调度器和随机状态继续至 30 轮
$PY run.py train --config configs/hot2023_full.yaml \
  --manifest manifests/hot2023_train.json \
  --out output/HOT2023_QwenHSTrack_clean_init \
  --checkpoint output/HOT2023_QwenHSTrack_clean_init/latest.pt --device cuda
# 最终 Epoch 权重一次性在官方测试集上逐帧在线跟踪
$PY run.py test --config configs/hot2023_full.yaml \
  --manifest manifests/hot2023_test.json \
  --checkpoint output/HOT2023_QwenHSTrack_clean_init/final.pt \
  --out output/HOT2023_QwenHSTrack_clean_init_test --device cuda
$PY -m tools.verify_hot2023_predictions \
  --manifest manifests/hot2023_test.json \
  --results output/HOT2023_QwenHSTrack_clean_init_test \
  --report output/HOT2023_QwenHSTrack_clean_init_test/file_audit.json
```

`latest.pt` 包含模型、优化器、StepLR、配置、manifest 指纹与 Python/NumPy/PyTorch RNG；每 5 轮及最终轮另存权重。`--stop-after-epoch` 只控制本次进程停止点，不修改 checkpoint 中的 30 轮配置。官方测试集不会生成 `best.pt`。`history.jsonl` 记录真实样本数、损失、耗时和 PyTorch CUDA allocated/reserved 峰值。测试输出逐序列 xywh 文件和 `qhst_ope_v1` 内部 OPE 汇总；此协议尚未与 HOT2023 官方评价程序完全核对，不能直接作为论文中的官方 AUC/DP@20。A0 DaSSP Dense 与原始 CE 基线须使用相同 ViPT 来源初始化，原始 CE 的独立对照安排见 [说明](experiments/dassp_original_ce/README.md)。

上面是保留的 **S2** 命令。新的 **S3_B8** 使用独立配置和输出目录；第 1 轮权重已保存，当前可用以下脚本分别恢复训练和监控测试队列。运行前先按 [S3 记录](docs/HOT2023_S3_B8_run.md)核对进度，避免重复启动：

```bash
bash tools/continue_s3_after_epoch1.sh
# 或分别在独立 tmux 会话运行 train_hot2023_s3.sh --resume 与 watch_hot2023_s3.sh 2
```

S3 每轮只写一次 `checkpoints/QwenHSTrack_epXXXX.pth.tar` 和对应 `.ready`，`latest.pt`/`final.pt` 是硬链接；训练 JSONL/CSV、TensorBoard 和逐轮内部 OPE 汇总分别位于 `logs/`、`tensorboard/` 和 `evaluation/`。官方测试集用于记录演化，不自动选择 `best.pt`。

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
