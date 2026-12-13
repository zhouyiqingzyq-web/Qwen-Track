# HOT2023 S3_B8 独立训练与逐轮测试

本页记录 2026-12-10 的真实执行状态。S3 是独立实验，保留 S2 的 `configs/hot2023_full.yaml`、第 1–5 轮权重和日志，不从 S2 Checkpoint 迁移或续训。S2 的 `tmux` 训练在第 5 轮完整保存后按任务要求停止，旧脚本没有启动 `final.pt` 测试；`pipeline_status.txt` 的 `failed` 是原脚本对 Ctrl-C 的通用 trap，后面已追加人工停止说明。

## 固定协议

- 配置：[hot2023_s3_b8.yaml](../configs/hot2023_s3_b8.yaml)：1 模板、3 个按真实时间排序的搜索帧、Batch 8、累积 1、4 隐式 Token、前 6 层 Qwen Decoder、128/256 裁剪、最大采样间隔 200、6000 样本/轮、30 轮、BF16、AdamW `1e-4`、weight decay `1e-4`、StepLR 每 10 轮乘 0.5。
- DaSSP 从 `weights/dassp_vipt_clean_init.pth` 同一 clean-init 重新开始；原始 `ViPT_all.tar` 的 SHA256 为 `9bbc343b7df1e3e0da779932131cdab6885795646d3b9bc70fa1f36c5bb14b30`。S3 不读取 S2 权重。
- 全量官方 training：109 序列、33,547 帧；官方 validation 即测试：87 序列、28,430 帧。测试集不参与更新、调度、提前停止、结构调整或自动选模。已知的 71 帧跨划分相同输入仍按用户决定保留并披露。
- `SparseHOT` 的 109 条训练序列在 3 搜索帧、间隔 200 下全部可采；有效模板锚点 VIS 18,711、RedNIR 6,344、NIR 8,056。种子 17 的首轮 6000 次抽样为 VIS 2,891、RedNIR 854、NIR 2,255，组成 751 个同域 Batch，不补齐波段。

## 已执行验收

| 检查 | 实际结果 |
|---|---|
| `PYTHONPATH=/tmp/qhst_pytest:. SSTtrack_newenv/bin/python -m pytest -q` | 2026-12-10 修正独立 Watcher 排队逻辑后重新运行，**47 项通过**；严格加载、三帧反传、Epoch 原子权重、断点恢复、Watcher 补测、失败锁与训练完成前不启动评估测试包括在内。 |
| 三域真实 CUDA/BF16 `tools/check_model.py --config configs/hot2023_s3_b8.yaml --manifest manifests/hot2023_train.json` | VIS、RedNIR、NIR 均为 3 搜索帧；活动 Domain Adapter、Prompt、CENTER Head 和新增模块有梯度并更新，冻结权重不变。单样本峰值 allocated 分别约 2.563、2.557、2.625 GiB。报告位于 `output/HOT2023_QwenHSTrack_S3_B8/verification/gradient_*.json`。 |
| 200 样本 GPU 2 pilot | `configs/hot2023_s3_b8_pilot.yaml`，25 次更新，平均 total loss `1.2098507261`、训练 IoU `0.7579630458`；PyTorch 峰值 allocated `7,798,250,496 B`、reserved `8,747,220,992 B`。权重 `1,976,200,779 B`，`.ready` SHA256 校验通过；`latest.pt` 和 `final.pt` 是同一 inode 的硬链接。pilot 的训练 IoU 不是测试集精度。 |
| Watcher 训练序列联调 | 对 `VIS_train_bus` 前 5 帧使用 pilot 权重在 GPU 2 做连续在线跟踪，完整导出逐帧框、序列指标、曲线、`test_complete.json` 和汇总。该 5 帧内部 `qhst_ope_v1` 指标只验证机制，不是正式测试结果。 |
| GPU 2 同卡并行探针 | 第 1 轮官方测试期间，独立进程用真实 VIS 做 4 次 S3 Batch 8 更新，32 样本耗时 10.05 秒、`3.183` 样本/秒，训练进程自身峰值 allocated `7,281,579,520 B`、reserved `7,740,588,032 B`，未 OOM。相比独立 pilot 的约 `5.17` 样本/秒下降约 38%；测试进程同时占约 2.4 GiB。探针较短，结论用于资源调度，不是严谨的长期性能基准。 |
| 三域三帧样本隔离 | 修改 Batch 中另一个视频的模板、首帧搜索及传播状态，被检视频三帧 `score/size/offset/pred_boxes/implicit` 均逐元素零差。BF16 的 Batch 2 与 Batch 1 分别计算时，隐式张量差可随递归放大；本次 VIS 最大绝对差 `1.78125`，但预测框最大差 `0.0009765625`。这属于需继续观察的训练/在线精度差异，不能据此宣称完全数值一致。原始报告在 `output/HOT2023_QwenHSTrack_S3_B8/verification/isolation_*.json`。 |

**2026-12-10 22:28（Asia/Shanghai）状态：**正式 S3 第 1 轮已完成 6000 样本、751 个同域 Batch，训练 total loss `0.9127223755`、训练 IoU `0.7830898591`、训练耗时 `1085.02 s`；PyTorch allocated 峰值 `7,801,396,224 B`、reserved 峰值 `8,503,951,360 B`。`checkpoints/QwenHSTrack_ep0001.pth.tar`（`1,976,200,779 B`）及 `.ready` 已保存，`latest.pt` 为同 inode 硬链接。以上是训练结果，不是连续跟踪测试精度。独立 Watcher 正在 GPU 2 上测试官方 validation；记录时仅发布到临时目录的部分序列，**尚无 87 序列完整测试结果或第 2–30 轮训练结果**。其他 GPU 有用户进程，本轮未占用。磁盘剩余约 145 GB。

**2026-12-10 22:39 用户修正后的调度：**取消等待第 1 轮测试完成的训练门槛。旧 Watcher 在临时目录完成 15 个序列时停止；没有发布完整测试结果，已有 `epoch_0001.tmp/` 仅是未完成的中间结果，补测时会重建。`tools/continue_s3_after_epoch1.sh` 已校验 Epoch 1 权重 SHA256 与 `latest.pt` 硬链接，随后在 `qhst_hot2023_s3_train` 独立会话从第 2 轮严格恢复训练，在 `qhst_hot2023_s3_test` 独立会话启动 Watcher。Watcher 监控 `.ready` 并排队，直到 `training_complete.json` 出现才在 GPU 2 上做推理评估；训练主流程不调用测试，也不等待测试。启动状态写入 `output/HOT2023_QwenHSTrack_S3_B8/gate_status.txt`。此时只有训练进程占用 GPU 2；其他 GPU 有现存任务，未占用。**尚无完整官方 validation 测试指标，也不能据启动状态宣称第 2 轮已经完成。**

**22:43 实测：**训练日志已输出 `[train: 2, 100 / 751]`，第 2 轮实际完成前 100 个 Batch；训练进程与 Watcher 进程分别存在，没有 `tools.evaluate_epoch` 进程。GPU 2 的 `nvidia-smi` 时点占用为 `8777 MiB`，来自训练，Watcher 只持有监控进程。第 2 轮尚未保存 Epoch 权重。

## 训练、测试与恢复

在项目根目录使用指定环境，`CUDA_VISIBLE_DEVICES=2` 后程序内部设备为 `cuda`：

```bash
# 首轮验收；配置仍为完整 30 轮，进程在第 1 轮保存后停止
tmux new-session -d -s qhst_hot2023_s3_train \
  'bash tools/train_hot2023_s3.sh --stop-after-epoch 1'

# 第 1 轮已保存；脚本先核对权重，再启动独立训练会话和只排队的 Watcher 会话
bash tools/continue_s3_after_epoch1.sh

# 若需分别重启，请先检查 tmux 中是否已有同名会话
tmux new-session -d -s qhst_hot2023_s3_train \
  'bash tools/train_hot2023_s3.sh --resume'
tmux new-session -d -s qhst_hot2023_s3_test \
  'bash tools/watch_hot2023_s3.sh 2'

# 前台查看状态；停止时分别发送 Ctrl-C，保留已完整发布的文件
tmux attach -t qhst_hot2023_s3_train
tmux attach -t qhst_hot2023_s3_test
tmux send-keys -t qhst_hot2023_s3_test:0 C-c
```

训练写入 `output/HOT2023_QwenHSTrack_S3_B8/`：`config.yaml`、`logs/train.log`、Batch/Epoch 的 JSONL/CSV、TensorBoard、`history.jsonl`、`checkpoints/QwenHSTrack_epXXXX.pth.tar` 及其 `.ready`。每个完整 Epoch 只写一次权重；`latest.pt` 和最终 `final.pt` 使用同文件系统硬链接原子更新。`.ready` 含 Epoch、大小、SHA256、训练清单与 clean-init 来源指纹。断点恢复严格比较完整配置和训练清单指纹。

Watcher 独立运行，使用文件锁防止两个实例处理同一目录；按编号扫描所有 `.ready`，失败在 `evaluation/failures.jsonl` 记录 Traceback 并最多重试 3 次，进程重启自动补测。每轮结果先写 `tracking_results/epoch_XXXX.tmp/`，完整校验后原子发布为 `epoch_XXXX/`。完成标识包含权重和测试清单 SHA256、序列与帧数、内部协议和指标。`evaluation/epoch_metrics.csv`/`.jsonl` 只汇总实际完成轮次；不会生成 `best.pt`。第 30 轮已由 Watcher 完成时，不再重复做最终测试。当前只有 GPU 2 可用于本实验，`watch_hot2023_s3.sh` 使用 `--serial-after-epoch 0`，在训练完成前只排队、不加载模型或占用 GPU 进行推理；训练结束后按 Epoch 顺序自动补测 1–30 轮。若后续有获准使用的独立空闲 GPU，可在该 GPU 上重启 Watcher 并去掉串行参数，训练配置与结果目录无需改动。

当前评价为明确标识的内部 `qhst_ope_v1`，AUC/DP@20 均使用 0–1 比例，逐序列框保存为逗号分隔、六位小数的原图坐标 `xywh`。官方 HOT2023 工具与本协议的细节尚未逐项核实，不能把内部数值作为官方论文结果。逐帧结果保留，后续可用核实后的官方工具重新计算。

本轮 GPU 2 同卡探针显示明显吞吐下降，故采用训练结束后自动补测 Epoch 1–30 的串行模式；训练不依赖测试结果。不要占用其他用户正在使用的 GPU。
