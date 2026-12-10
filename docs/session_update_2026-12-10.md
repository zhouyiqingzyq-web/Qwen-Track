# HOT2023 正式训练会话执行摘要（2026-12-10）

本页整理本轮会话的实际执行结果与交付文件。研究源码仓库为私有仓库；本次同步只包含源码、配置、测试和审计文档，不包含权重、HOT 原始数据、Manifest、训练输出或逐帧预测。

## 已完成并验证

- 使用用户指定的 `ViPT_all.tar` 建立来源明确的 DaSSP clean-init。原文件 SHA256 为 `9bbc343b7df1e3e0da779932131cdab6885795646d3b9bc70fa1f36c5bb14b30`；初始化和键映射审计见 [dassp_vipt_initialization.md](dassp_vipt_initialization.md) 与 [dassp_vipt_init_audit.json](dassp_vipt_init_audit.json)。生成的权重留在服务器。
- 建立 VIS、RedNIR、NIR 同域 Batch Sampler；真实 GPU 上检查 1×8、2×4、4×2、8×1 的有效 Batch 8 组合，分别验证三个光谱域，并完成批内视觉与历史特征隔离检查。实测记录见 [hot2023_batch_profile.json](hot2023_batch_profile.json) 与各域隔离报告。
- 在 `SSTtrack_newenv` 中通过 42 项测试。此前完成三域真实梯度审计、100 步真实样本过拟合、200 样本 pilot 和 61,977 帧全量数据解码检查；详细证据及限制见 [HOT2023_pretrain_verification.md](HOT2023_pretrain_verification.md)。
- 使用完整官方 training 清单开展正式训练；官方 validation 仅用于最终测试。完整 Epoch 1 为 6000 样本、平均 loss `0.9216117811`、795.64 秒；从 `latest.pt` 恢复后的 Epoch 2 为 6000 样本、平均 loss `0.8419498134`、791.65 秒。按 2026-12-10 20:39 中国标准时间的只读检查，Epoch 3 已完成，平均 loss `0.8124181066`、773.96 秒，后续训练仍在服务器运行。以上是训练日志记录，不是模型精度。

## 主要交付文件

- 训练批次与恢复：`qhst/data/sampler.py`、`qhst/config.py`、`qhst/training/trainer.py`、`qhst/training/checkpoint.py`、`qhst/cli.py`。
- 初始化及验收工具：`tools/init_dassp_vipt.py`、`tools/profile_batches.py`、`tools/check_batch_isolation.py`、`tools/verify_hot2023_predictions.py`、`tools/continue_hot2023_full.sh`。
- 配置与基线：`configs/hot2023_full.yaml`、`configs/hot2023_clean_pilot.yaml`、`experiments/dassp_original_ce/`。
- 实现说明、实测审计和命令：`README.md`、[HOT2023_pretrain_verification.md](HOT2023_pretrain_verification.md) 及本目录相关报告。

## 尚未完成

- 30 轮训练尚在进行，尚无最终 Epoch 权重和 HOT2023 官方测试结果。
- 官方 HOT2023 评价工具的精确协议仍需核实；现有 OPE 输出必须标注为内部 `qhst_ope_v1`，不得作为官方论文指标。
- 本页是会话执行摘要；完整逐帧日志、模型权重和原始数据只保存在服务器中。
