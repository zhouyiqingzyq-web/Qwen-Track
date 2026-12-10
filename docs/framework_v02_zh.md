# QwenHSTrack v0.2：对照工程结构与已落地的程序架构

本文件关注**算法模型以外**的源码组织和执行链。模型与损失的本轮 P0 修正见 [v0.2_changes.md](v0.2_changes.md)，当前模型接口见 [implementation_contracts.md](implementation_contracts.md)；[architecture_review_zh.md](architecture_review_zh.md) 是历史 v0.1 审查记录。审查来源为本机 CSSTrack-IMEC25、DaSSP-Net、SSTtrack-master、HyperTrack-main 以及 GitHub `supertyd/hotmoe` main `ed43b0dd03fd1643d5fd136d6c1f95aeb5b27d04`。源码目录是功能证据，不能从文件名推断某项论文机制已在每个配置中启用。

## 一、参考工程的公共程序链

```text
tracking/train.py
  → experiments/<tracker>/*.yaml → lib/config/<tracker>/config.py
  → lib/train/train_script*.py → lib/train/base_functions.py
  → lib/train/dataset/* → lib/train/data/{image_loader,sampler,processing,transforms}.py
  → lib/train/actors/<tracker>.py → lib/models/<tracker>/* + lib/models/layers/*
  → lib/train/trainers/{base_trainer,ltr_trainer}.py → output/train/checkpoints

tracking/test*.py
  → lib/test/parameter/<tracker>.py → lib/test/tracker/<tracker>.py
  → lib/test/evaluation/{datasets,running,tracker,...}.py
  → lib/test/analysis/* → 结果文件/曲线
```

`train_script` 组装模型、数据、损失和优化器；`actor` 定义单批次模型调用及损失；`trainer` 管理 epoch、优化、恢复和日志。测试 `tracker` 保存模板与历史状态；`evaluation` 管理数据集协议及运行，`analysis` 只消费结果。五个项目共享这一骨架，但具体实现有差异，尤其是 HOT 域的实际读图和官方评测协议。

## 二、逐项目主要目录和关键文件

### CSSTrack（本机 `../CSSTrack/CSSTrack-IMEC25`）

| 目录/文件 | 程序职责与连接 |
|---|---|
| `tracking/train.py`、`experiments/csstrack/*.yaml`、`lib/config/csstrack/config.py` | 启动并选实验，配置网络、裁剪、数据和训练周期 |
| `lib/train/dataset/hsi3d.py`、`lib/train/data/{image_loader,sampler,processing,transforms}.py` | 读取高光谱序列，采模板/搜索帧，裁剪并产生训练张量 |
| `lib/train/train_script.py`、`base_functions.py`、`actors/csstrack.py`、`trainers/*` | 构建模型/优化器；actor 计算目标跟踪损失；trainer 驱动训练与保存 |
| `lib/models/csstrack/{csstrack.py,hivit.py}`、`lib/models/layers/{transformer_dec.py,head.py}` | 模型总体、光谱选组/骨干、时序解码和预测头 |
| `lib/test/parameter/csstrack.py`、`tracker/csstrack.py`、`evaluation/imec25dataset.py` | 测试参数、逐帧状态机和 IMEC25 序列加载；`tgt_all` 在 tracker 内跨帧维护 |
| `lib/test/analysis/*`、`lib/utils/*` | 指标绘图与框/热图/CE 等共享工具 |

### DaSSP-Net（本机 `../Qwen-DasspNet/upstream/DaSSP-Net`）

| 目录/文件 | 程序职责与连接 |
|---|---|
| `tracking/train.py`、`experiments/vipt/deep_all.yaml`、`lib/config/vipt/config.py` | 启动 ViPT/DaSSP 训练和解析域、backbone、head 参数 |
| `lib/train/dataset/hsi3d.py`、`lib/train/data/{sampler,processing,transforms}.py` | 高光谱序列加载、模板/搜索采样及数据处理 |
| `lib/train/base_functions.py`、`train_script.py`、`actors/vipt.py`、`trainers/*` | 数据装配、参数冻结/优化器/学习率调度、损失和 checkpoint |
| `lib/models/vipt/{ostrack_prompt.py,vit_ce_prompt_all.py,domain_adapter.py,QRN3D.py}`、`lib/models/layers/head.py` | 构建跟踪网络，域相关 HSI prompt/adapter、候选淘汰和 CENTER head；QwenHSTrack 的 `native.py` 包装这里的 `build_viptrack` |
| `tracking/test_hsi_mgpus_all.py`、`lib/test/tracker/vipt.py`、`lib/test/evaluation/*` | 多域测试脚本、在线裁剪/解码与评测运行 |

官方 README 说明了阶段训练与域 adapter 微调；源代码/ZIP/权重需要匹配。QwenHSTrack 的统一采样器、CE keep rate 与训练器均不等于官方完整协议，不能把 A0 叫作官方复现。

### SSTtrack（本机 `../SSTrack/SSTtrack-master`）

| 目录/文件 | 程序职责与连接 |
|---|---|
| `tracking/train.py`、`experiments/ssttrack/*.yaml`、`lib/config/ssttrack/config.py` | 启动与配置 |
| `lib/train/dataset/hsi.py`、`lib/train/data/{sampler,processing,transforms}.py` | HSI 序列、时序片段与裁剪 |
| `lib/train/train_script.py`、`actors/ssttrack.py`、`trainers/*` | 训练组装、模型输出到损失的映射、epoch/checkpoint |
| `lib/models/ssttrack/{ssttrack.py,hivit.py}`、`lib/models/layers/{adapter.py,transformer_dec.py,head.py}` | 光谱/空间骨干、adapter、时序 query 和 CENTER head |
| `lib/test/tracker/ssttrack.py`、`parameter/ssttrack.py`、`evaluation/*` | 首帧初始化、历史 `tgt_all` 状态、逐帧预测和评测 |

### HyperTrack（本机 `../HyperTrack/HyperTrack-main`）

| 目录/文件 | 程序职责与连接 |
|---|---|
| `tracking/train.py`、`experiments/hypertrack_{vis,nir,rednir,hsi3d}/*.yaml`、`lib/config/hypertrack_*/config.py` | 域别实验入口和配置 |
| `lib/train/dataset/hsi3d.py`、`lib/train/data/{sampler,processing}.py` | HSI 数据和训练片段 |
| `lib/train/train_script_HHTrack.py`、`actors/hhtrack.py`、`trainers/*` | 模型组装、训练损失与 checkpoint |
| `lib/models/HyperTrack/{HyperTrack_online.py,score_decoder.py,head.py}` | 双路特征、波段门控、`set_online/forward_test` 模板缓存、评分和框输出 |
| `lib/test/tracker/hypertrack.py`、`parameter/hypertrack_*.py`、`evaluation/{imec16dataset,imec25dataset}.py` | 模板更新状态、逐域测试参数及 IMEC 数据集协议 |

### HotMoE（GitHub `supertyd/hotmoe`）

| 目录/文件 | 程序职责与连接 |
|---|---|
| `tracking/train.py`、`experiments/hotmoe/*.yaml`、`lib/config/hotmoe/config.py` | 训练入口与配置 |
| `lib/train/dataset/hsi3d.py`、`lib/train/data/{sampler,processing}.py` | HOT 数据、模板/搜索处理 |
| `lib/train/train_script.py`、`train_script_distill.py`、`actors/{hotmoe,hotmoe_distillation}.py`、`trainers/*` | 常规和蒸馏训练、损失及 trainer |
| `lib/models/hotmoe/{ostrack_prompt.py,vit_prompt.py,vit_ce_prompt_all.py,utils.py}`、`lib/models/layers/head.py` | 模型构建、不同 ViT 变体与 head；`vit_prompt.py` 含 top-1 专家路由，`utils.py` 含 top-2 dispatch 工具 |
| `lib/test/tracker/hotmoe.py`、`parameter/hotmoe*.py`、`evaluation/whisperdataset.py` | 在线跟踪、参数和测试数据集加载 |

这些工程的 `lib/train/admin/*` 多用于环境路径、日志、统计和多卡设置，`lib/utils/*` 是几何、热图、张量及 CE 通用函数；与模型类的职责分开。其大量 RGB 数据集类、旧环境脚本、实验输出和硬编码设备语句不应照搬到本工程。

## 三、QwenHSTrack 已落地的对应层

当前增加同类工程常用的 `tracking/`、`lib/` 与 `experiments/qwenhstrack/`。它们是公开的工程接口，`qhst/` 是唯一算法与运行实现；因此下面的箭头经过 `lib`，不会出现两套独立的训练或评测逻辑。

```text
tracking/train.py
  → lib/config/qwenhstrack/config.py → experiments/qwenhstrack/*.yaml
  → lib/train/trainers/qwenhstrack.py → qhst/training/trainer.py
      ├─ qhst/protocols/manifest.py + qhst/data/sampler.py
      ├─ qhst/training/{actor,optimizer,checkpoint,distributed}.py
      └─ qhst/model.py

tracking/test.py
  → lib/test/parameter/qwenhstrack.py → lib/config
  → lib/test/evaluation/{dataset,running,metrics}.py → qhst/evaluation/runner.py
      └─ qhst/evaluation/{online,metrics}.py + qhst/protocols
lib/test/analysis.load_summary → metrics.json
```

`lib/train/{dataset,data,actors,admin}`、`lib/models/qwenhstrack` 和 `lib/test/{tracker,evaluation,analysis}` 各自暴露对应 `qhst` 实现，供单独导入和后续协议适配使用。当前 `qhst/training/trainer.py` 内部仍直接导入 `qhst.data`、`qhst.model` 等实现模块；`lib` 不复制训练循环。`lib/test/analysis.load_summary` 读取并检查已完成评测的 `metrics.json`。`experiments/qwenhstrack` 的 smoke、hot 和 ablations 链接共享 `configs/` 原文件，确保新旧入口的参数一致。消融 YAML 可通过 `experiments/qwenhstrack/ablations/` 或 `configs/ablations/` 路径传给 `--config`。

DaSSP/ViPT 所需源码现已复制到当前 `lib/config/vipt`、`lib/models/vipt`、`lib/models/layers`、`lib/utils`；`qhst/native.py` 直接读取这些文件。配置使用 `repo: bundled`，明确锁定这一份源码，避免多个顶层 `lib` 包混用。来源、checkpoint 性质和核验结果见 [local_assets_zh.md](local_assets_zh.md)。

根目录可直接执行 `python tracking/train.py ...`、`python tracking/test.py ...`，也可 `python -m tracking.train ...`、`python -m tracking.test ...`；安装后有 `qhst-train`、`qhst-test`。两者参数沿用原入口：`--config --manifest --out --device`；训练可加 `--val-manifest --checkpoint`（恢复），测试必须指定 `--checkpoint`（待测权重）。

```text
run.py → qhst/cli.py → qhst/config.py
  ├─ train → qhst/training/trainer.py
  │    ├─ qhst/protocols/{manifest,spectral,geometry}.py
  │    ├─ qhst/data/sampler.py → qhst/training/actor.py → qhst/model.py + qhst/loss.py
  │    ├─ qhst/training/{optimizer,distributed,checkpoint}.py
  │    └─ qhst/evaluation/runner.py（可选验证）→ best.pt
  └─ test → qhst/evaluation/runner.py → online.py → model.py + protocols
                              └─ metrics.py → 序列文本/metrics.json
```

| 当前文件 | 对标参考工程职责 | 本轮改动 |
|---|---|---|
| `qhst/config.py`、`cli.py`、`pyproject.toml` | `tracking` + `experiments/config` | 校验配置；提供 `python run.py` 和安装后的 `qhst` 命令 |
| `qhst/protocols/manifest.py` | dataset/evaluation 的协议定义 | 域校验、train/val 重叠检查和 SHA256 manifest 指纹 |
| `qhst/protocols/spectral.py`、`geometry.py` | image loader/processing | 集中 cube 解码、裁剪、坐标反变换；训练和测试共用 |
| `qhst/data/sampler.py` | train/data/sampler | 维持原稀疏有序片段采样和单域 batch |
| `qhst/training/actor.py` | train/actors | 单片段逐帧 loss/backward，隐状态按原算法 detach |
| `qhst/training/optimizer.py` | base_functions | 原 AdamW 默认行为；可选参数组倍率与 StepLR |
| `qhst/training/distributed.py`、`checkpoint.py`、`trainer.py` | train/trainers/admin | 可选 `torchrun` DDP、epoch 恢复、各 rank RNG、可选验证选模、日志 |
| `qhst/evaluation/online.py`、`metrics.py`、`runner.py` | test/tracker/evaluation | 首帧状态、闭环预测、独立内部指标和结果导出 |
| `qhst/engine.py` | 旧入口兼容 | 仅重导出原 API；新代码直接使用上述模块 |
| `tools/check_data.py` | 数据协议审计 | 输出域/帧数与 manifest 指纹，可写 JSON 报告 |
| `tests/test_framework.py` | 集成验收 | 覆盖 split 审计、训练验证、best checkpoint 与独立测试一致性 |

本轮修正了内部 AUC 在完美框上只有 20/21 的边界问题：`qhst_ope_v1` 用 21 个阈值的 `IoU >= threshold`，并在 `metrics.json` 写出定义。**这仍是内部 OPE**；不同 HOT 官方工具的初始化帧、坐标和阈值实现需逐项对照。

## 四、运行与可复核产物

```bash
# 根目录；先安装系统匹配的 PyTorch，然后安装 requirements.txt 或 pip install -e '.[test]'
python tools/make_demo.py
python tools/check_data.py --config configs/smoke.yaml --train demo/train.json --test demo/test.json --report demo/split_report.json
python run.py train --config configs/smoke.yaml --manifest demo/train.json --val-manifest demo/test.json --out demo/run --device cpu
python run.py test --config configs/smoke.yaml --manifest demo/test.json --checkpoint demo/run/best.pt --out demo/results --device cpu

# 双进程训练；正式数据应使用独立验证集，测试集只用于最终报告
torchrun --standalone --nproc-per-node=2 run.py train --config configs/hot.yaml --manifest manifests/train.json --val-manifest manifests/val.json --out output/full --device cuda
```

训练产物：`latest.pt`、提供验证集时的 `best.pt`、`history.jsonl`、`validation/epoch_*.json`。测试产物：逐序列 `xywh` 文本和 `metrics.json`。checkpoint 记录配置、epoch、优化器/调度状态、manifest 指纹及每个训练 rank 的 PyTorch/Python/NumPy RNG；目前按 epoch 恢复，并要求相同进程数、配置与 manifest。DDP 使用标准 `DistributedSampler`，当样本数不能整除进程数时会补齐末尾样本；报告训练预算时要记录 world size。

本机验收：`OMP_NUM_THREADS=1 PYTHONPATH=/tmp/qhst-test-deps python -m pytest -q tests` 为 **14 passed**；新 `tracking` 入口的单进程 CPU smoke 训练、验证与测试通过，且与旧评测接口的 AUC/DP 一致；原入口的 epoch 恢复与此前双进程 CPU `torchrun` 训练、验证、checkpoint 恢复及独立测试通过。在 `SSTtrack_newenv` 中又完成了本地 DaSSP/Qwen 权重严格加载、完整模型 VIS 前向和两帧梯度，以及 NIR/RedNIR DaSSP 前向。GPU DDP、作者 DaSSP 权重、真实 HOT 数据与官方评测仍待验证。

## 五、剩余的非模型架构工作

| 工作 | 下一步验收依据 |
|---|---|
| HOT2020/22/23/24/IMEC25 官方读图与坐标协议 | 每个域提供真实帧 fixture；与对应官方 loader 逐像素、逐框对齐；记录 split 来源和版本 |
| 官方评测工具适配 | 将本工程逐序列文本喂入官方脚本；逐序列对比 AUC/DP，明确初始化帧和遮挡处理 |
| 数据增强与闭环训练采样 | 先记录目前 GT 裁剪基线，再以独立验证集证明新增采样策略有效；属于训练方案改动，不在本轮直接加入 |
| 正式模式端到端验收 | DaSSP/Qwen 权重与源码版本匹配、VIS/NIR/RedNIR 梯度和 AMP、单 GPU/多 GPU 显存与时延 |
| 逐迭代容错恢复、自动化实验登记 | 在需要长作业中断恢复时增加 sampler 进度和 worker 状态；记录权重哈希、源码 commit 与真实配置 |

上述事项依赖真实数据、官方工具或 GPU；目前框架为它们提供了独立入口和明确的接入位置，没有伪造预设域的波段/伪彩规则。
