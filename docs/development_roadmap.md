# 源码构建、部署及 Codex 开发任务

## 1. 上游项目

| 项目 | 链接 | 用途 |
|---|---|---|
| DaSSP-Net | https://github.com/hscv/DaSSP-Net | 主原生模型及官方数据/训练评估参考 |
| ODTrack | https://github.com/GXNU-ZhongLab/ODTrack | 隐式特征传播、逐帧监督与空间调制参考 |
| Qwen3-VL | https://github.com/QwenLM/Qwen3-VL | 原始模型、配置、预训练权重 |
| Transformers | https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/qwen3_vl | 固定版本原生底层实现 |
| Qwen3-VL-2B-Instruct | https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct | 首版权重 |
| ViPT | https://github.com/jiawen-zhu/ViPT | prompt tracking 工程参考 |
| CSSTrack | https://github.com/hscv/CSSTrack | 高光谱时序训练与评估参考 |
| SSTtrack | https://github.com/YZCU/SSTtrack | 光谱时序跟踪参考 |
| HyperVision | https://github.com/lronkitty/HyperVision | 原生高光谱预训练对照 |

DaSSP 论文：Multi-domain Universal Representation Learning for Hyperspectral Object Tracking，DOI 10.1016/j.patcog.2025.111389。ODTrack：Online Dense Temporal Token Learning for Visual Tracking，AAAI 2024，https://arxiv.org/abs/2401.01686。Qwen3-VL report：https://arxiv.org/abs/2511.21631。辅助项目链接和发表状态在正式使用时重新核实。

上游仓库记录 git commit、许可证、版本、权重来源及下载日期。不要未经许可复制第三方权重或数据到本仓库；通过脚本获取。现有工程直接调用 DaSSP 原生模型/Head 与 Transformers 原生 Qwen 类；ODTrack 为机制独立实现，不是整个原始 backbone 的移植。

## 2. 源码映射

| 本工程 | 重点核查 |
|---|---|
| qhst/native.py | DaSSP lib/models/vipt/ostrack_prompt.py、vit_ce_prompt_all.py、base_backbone.py、lib/models/layers/head.py、deep_all.yaml |
| qhst/foundation.py | Qwen3VLVisionModel、Qwen3VLTextModel、PatchEmbed、PatchMerger、DecoderLayer、RotaryEmbedding；权重前缀和原生 processor |
| qhst/model.py | HSVA/SCCI/IIFL；ODTrack lib/models/odtrack/{odtrack,vit,base_backbone}.py |
| qhst/data.py | sampler/processing；原始光谱域、mosaic、真值坐标 |
| qhst/loss.py | CENTER 分类及边界框监督 |
| qhst/engine.py | train/test、detach、crop feedback、checkpoint、metrics |
| tools/check_model.py, tests/test_core.py | 参数、梯度、因果、重置及空间位置检查 |
| configs/hot.yaml, configs/ablations | 正式和消融实验 |
| docs/verification.md | 已实测和未验证范围 |

## 3. 开发环境

原始 DaSSP 复现环境与新模型环境分开，防止老 timm、torchvision、CUDA 扩展及新 Transformers 依赖冲突。建议起点 Python3.11、PyTorch2.8.0、TorchVision0.23.0、Transformers4.57.3、按服务器驱动选择 CUDA wheel（cu128 仅为起点）、SDPA、BF16。不是已经验证的联合安装组合。完整依赖见 requirements*.txt。

```bash
git clone https://github.com/zhouyiqingzyq-web/Qwen-Track.git
cd Qwen-Track
# 按 README 配置环境与官方权重
bash tools/fetch_sources.sh
hf download Qwen/Qwen3-VL-2B-Instruct --local-dir weights/Qwen3-VL-2B-Instruct
python tools/make_demo.py
OMP_NUM_THREADS=1 python -m pytest -q
python run.py train --config configs/smoke.yaml --manifest demo/train.json --out demo/run --device cpu
python run.py test --config configs/smoke.yaml --manifest demo/test.json --checkpoint demo/run/latest.pt --out demo/results --device cpu
```

正式权重需使用对应官方 all-domain DaSSP checkpoint 配置。真实数据 manifest 由 tools/build_manifest.py 和 README 指定，使用 tools/check_data.py 检查。不要将 smoke checkpoint 当成真实模型权重。

```bash
python -m tools.check_model --config configs/hot.yaml --device cuda --domain VIS
python -m tools.check_model --config configs/hot.yaml --device cuda --domain NIR
python -m tools.check_model --config configs/hot.yaml --device cuda --domain RedNIR
python run.py train --config configs/hot.yaml --manifest manifests/train.json --out output/qwenhstrack --device cuda
python run.py test --config configs/hot.yaml --manifest manifests/test.json --checkpoint output/qwenhstrack/latest.pt --out output/results --device cuda
```

离线部署：在联网机器预先下载所需 Python wheel、官方仓库固定 commit 与模型 safetensors/config/preprocessor_config；传入离线服务器后安装，不在训练运行时调用互联网模型 API。不要提交密钥、权重、数据集、生成日志或缓存。24GB GPU 只是目标资源条件，尚无真实训练显存实测。

## 4. 直接交给 Codex 的任务

以 QwenHSTrack v0.1 为基础，全面读取 README、verification.md、qhst/{native,foundation,model,data,loss,engine}.py 与实际本地上游官方源码。先确认工程契约，再修改；每一阶段记录实际命令、环境、错误、修复、测试输出与 commit。

必须保留 HSVA、SCCI、IIFL 主线；原生波段及密集定位旁路；冻结预训练初始策略；常规非连续抽帧/当前GT裁剪训练与连续上一预测框裁剪测试；隐式特征传递与学习。禁止 frame gap 输入、显式运动/轨迹、可靠性阈值、手工语义 Token、额外 mask 或语言标注、未来帧泄漏。不要重新引入其他项目的记忆或扩散模块。

优先任务：
1. 核查 DaSSP 官方 all-domain 源码真实导入、配置全局状态、域名称（含 IMEC25）、原始输入通道/归一化及严格权重兼容；记录 ce_keep_rate=1 改动，复现原始 baseline。
2. 对照完整 Qwen 官方模型验证原生视觉输入预处理、patch分组、层输出、Merger、DeepStack 注入、Decoder 前缀裁剪及 4-plane positions；对真实 checkpoint 检查每个参数。
3. 检查 frozen 模块输入梯度、参数分组、活动域、逐帧 backward、累积尾批、AMP、模板缓存、梯度检查点；禁止静默 fallback。
4. 真实 HOT 数据适配；检查多域传感器、波段映射、原图坐标、有效帧与标注格式、划分泄漏、序列初始化。
5. 小样本过拟合、历史扰动与因果测试、GPU 显存、真实连续在线推理。
6. 完善日志、学习率调度、验证集最佳权重、断点恢复、数据异常处理、可视化、复杂度；视需要增加 DDP 和 LoRA/TBPTT（当前未实现）。
7. 按 experiment_plan.md 执行公平消融，保留原始结果和失败记录，严格区分 CPU smoke 与真实性能。

不要仅凭 Loss 下降就宣称正确；不要生成虚假 AUC/DP/FPS，或用 mock 权重替代正式预训练。真实数据及 GPU 验收前，不宣称超越 SOTA。

## 5. 已知限制及后续风险

v0.1 仅 CPU smoke 已测试；真实 Qwen/DaSSP 权重和 GPU 尚未验证。原始报告记录10项测试通过、合成三光谱域训练与测试成功。正式参数、真实精度、实际效率未知。原生 DaSSP 全候选保留会改变官方基线；Qwen 双骨干成本、伪彩色域偏移、截断前层能力和长期漂移均需评估。文件写入前后应保护私有仓库和科研资料。
