# 本地引入的 DaSSP/ViPT 源码与模型文件

本次将当前机器的 DaSSP/ViPT 依赖复制到 QwenHSTrack，不再要求正式模式运行时从兄弟项目导入源码。具体来源与验证如下。

| 当前项目位置 | 本机来源 | 用途 |
|---|---|---|
| `lib/models/vipt/`、`lib/models/layers/`、`lib/config/vipt/config.py`、`lib/utils/` | `/data/zhouyiqing/tmp/Qwen-DasspNet/upstream/DaSSP-Net/` 对应目录 | `build_viptrack`、HSI prompt、ViT、CENTER head、配置与工具依赖 |
| `lib/config/vipt/deep_all.yaml` | 上述项目 `experiments/vipt/deep_all.yaml` | 当前 128/256、all-domain、CENTER 配置；`experiments/vipt/deep_all.yaml` 指向这一份文件 |
| `weights/dassp_local_derivative.pth` | `/data/zhouyiqing/tmp/Qwen-DasspNet/outputs/derivative_core.pth` | 当前 `configs/hot.yaml` 默认加载的严格兼容权重 |
| `weights/ViPT_all_init.tar` | `/data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net/pretrained_model/ViPT_all.tar` | 原始 ViPT 初始化参考；**不能**直接作为当前 DaSSP 模型的严格 checkpoint |
| `weights/Qwen3-VL-2B-Instruct/{config.json,preprocessor_config.json,model.safetensors}` | `/data/zhouyiqing/tmp/Qwen-DasspNet/weights/Qwen3-VL-2B-Instruct/` | 原生 Qwen3-VL-2B 视觉模块及前 6 层文本 Decoder 的本地权重 |

DaSSP 源码来自 `hscv/DaSSP-Net` 本地 checkout `dd78e70e9abd1b3f340d442819927bef8a26c593`；复制的是本地工作树，其中 `vit_ce_prompt_all.py` 相对 commit 仅去掉了两条尺寸调试打印。该上游 checkout 未找到 LICENSE 文件；公开再分发前须核实授权。`weights/` 已在 `.gitignore` 中排除，也不会进入 Python wheel。

## 权重来源与兼容性

`dassp_local_derivative.pth` 内部记录 `provenance = "local derivative, not author DaSSP-Net"`，其来源是 HyperDasspSMP 的本地时序实验 checkpoint，抽取后仅保留了 496 个当前 DaSSP/ViPT 网络参数。它已在复制的 `build_viptrack` 模型上通过 `strict=True` 装载。因此它可用于**程序联调起点**，不能标为 DaSSP-Net 作者发布的 HOT 基线或正式论文复现权重。若获取作者权重，应核对源码版本、域和参数键，再改 `configs/hot.yaml` 的 `model.dassp.checkpoint`。

2026-12-10 进一步核对：该权重的 `source` 元数据指向 `HyperDasspSMP/DaSSP-Net/output/output_spm_query_tmoe_rgb_ep07_init_3t4s_in2_noacc/.../all_ViPTrack_ep0014.pth.tar`。其 YAML 使用 `HSI_train_all`，本地 `hsi_dir` 指向 HOT2023 `training`，但该实验又从 epoch 7 模型 warm start，后者再使用 `pretrained_model/odtrack_direct_rgb_3t2s_ep0020.pth.tar`。最早初始化和历史配置尚未逐级审计；且已在原始 `training/VIS/car5` 与官方测试 `validation/VIS/pedestrain` 之间确认 71 帧输入完全相同。**因此这条已知使用原始 training 的权重链不能用作无测试污染初始化**。HOT2023 `validation` 在本任务中是官方测试集，不得用于训练期选模。

`ViPT_all_init.tar` 也含 `net`，但与当前 DaSSP 模型相比，缺少 254 个键、额外包含 330 个键，主要差异在 HSI prompt/patch 参数；故未把它配置为默认 checkpoint。

| 文件 | SHA256 |
|---|---|
| `weights/dassp_local_derivative.pth` | `2cdc8b5d9c1b105b702050a84424241a745ed44c0f66f3fd439a33ada21242e6` |
| `weights/ViPT_all_init.tar` | `9bbc343b7df1e3e0da779932131cdab6885795646d3b9bc70fa1f36c5bb14b30` |
| `weights/Qwen3-VL-2B-Instruct/model.safetensors` | `7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0` |

三个目标文件与各自来源文件的 SHA256 均一致。

## 环境与已验证链路

`SSTtrack_newenv` 已安装 `transformers==4.57.3`，并成功导入 `Qwen3VLConfig`、`Qwen3VLVisionModel`、`Qwen3VLTextModel`。该环境是 Python 3.9、PyTorch 2.7.0、timm 1.0.15、NumPy 2.0.2；本项目打包声明 Python ≥3.10、timm 0.6.13 和 NumPy <2，因此它是本机直接运行的联调环境，不代表锁定的正式环境已经满足。

在这个环境中已验证：DaSSP 严格加载 496 键；Qwen 严格加载视觉 315 张量及前 6 层 Decoder 的 66 张量（裁剪后跳过只属于完整 28 层末端的 RMSNorm）；完整 `TrackerNet` 构建和 VIS 前向；VIS 两帧梯度检查；NIR/RedNIR DaSSP 前向。6 层 Decoder 输出与真实权重 7 层原生模型的第 6 层输出逐元素一致；完整多模态模型的所有视觉层与最终输出仍需验证。真实 HOT 序列精度、GPU/AMP、官方 DaSSP 对照均未完成。

从项目根目录运行相同的 CPU 检查：

```bash
OMP_NUM_THREADS=1 /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -m tools.check_model --config configs/hot.yaml --device cpu --domain VIS
```
