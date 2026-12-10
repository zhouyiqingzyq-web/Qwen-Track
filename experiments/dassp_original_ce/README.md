# DaSSP Original CE 对照（独立工程）

本目录记录原始候选消除对照的执行契约；它不能通过 `run.py` 的 A0 配置运行。`configs/ablations/A0_dassp.yaml` 是 **DaSSP Dense**：`qhst/native.py` 强制 `ce_keep_rate=1.0`，使 CENTER Head 接收完整 16×16 搜索网格。两者应分别报告。

原始 CE 使用 DaSSP-Net HOT2023 工程的 `tracking/train.py`、`lib/train/actors/vipt.py`、`lib/utils/ce_utils.py`、`lib/models/vipt/vit_ce_prompt_all.py`、`experiments/vipt/deep_all.yaml`。本机参考 checkout 为 `dd78e70e9abd1b3f340d442819927bef8a26c593`，路径 `/data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net`；本项目的 `lib/config/vipt/deep_all.yaml` 与该 checkout 的 YAML SHA256 同为 `fbdb3fe019e46ff04c1c6352c66ae38e0ffcb0b52e048171f25ac843a79eeaf0`。

该 YAML 的 `CE_LOC=[3,6,9]`、`CE_KEEP_RATIO=[0.7,0.7,0.7]`、`CE_START_EPOCH=1`、`CE_WARM_EPOCH=4`；原始 Actor 根据模板 GT 构造 CE mask 并调度 keep rate。本目录的 `deep_all_clean_ce.yaml` 是原 YAML 的副本，只将 `PRETRAIN_FILE` 改为本轮用户指定的 `ViPT_all.tar`，并显式设置 `TRAIN_FROM_SCRATCH: true`，使其走原项目中只迁移 ViPT backbone/Head、随机初始化 HSI 分支的 fresh-run 路径。该文件尚未在独立工程运行。运行前须核对 `lib/train/admin/local.py` 的 `hsi_dir` 只指向 HOT2023 training。`weights/dassp_local_derivative.pth` 是本地 HOT2023 实验衍生权重，不能用作本轮 E0 初始化。

在上述数据、初始化和 CUDA 条件均核实后，先将本目录的 `deep_all_clean_ce.yaml` 放入独立 DaSSP 工程的 `experiments/vipt/`；再从该工程根目录运行：

```bash
CUDA_VISIBLE_DEVICES=2 /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tracking/train.py \
  --script vipt --config deep_all_clean_ce --mode single --save_dir ./output/official_ce_hot2023
```

本轮未执行该命令，也未取得可核实的作者发布权重。因此此处是独立的对照准备记录，**不代表官方 CE 基线已复现**。正式比较必须同时记录初始化、训练划分、裁剪、搜索帧数、监督、评价脚本及实际结果。
