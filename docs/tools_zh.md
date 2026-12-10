# 工具目录

`tools/` 对应同类高光谱跟踪工程常见的数据预读、模型 profile、结果分析与实验配置脚本。所有工具调用本工程的 `qhst` 接口；训练和在线测试入口仍为 `tracking/train.py`、`tracking/test.py`。下面的命令从项目根目录运行。报告里的内部指标遵循 `qhst_ope_v1`，不替代各数据集官方评测。

| 工具 | 用途 | 主要输入与输出 |
|---|---|---|
| `build_manifest.py` | 从显式 HOT 域/分割目录生成 manifest | 原始序列、波段/布局/归一化/GT 参数 → JSON |
| `build_hot2023_manifests.py` | 按 HOT2023 training/官方 test（磁盘 validation）三域协议构建完整清单 | HOT2023 根目录 → `hot2023_train.json`、`hot2023_test.json` |
| `merge_manifests.py` | 合并同一分割的多域 manifest，转换相对帧路径为绝对路径 | 多个 JSON → 一个 JSON |
| `check_data.py` | 解码抽检、GT 中心与尺寸、域波段、分割交叉检查 | 一个或多个 manifest → JSON 审计报告 |
| `audit_split_content.py` | 按大小筛选候选并以 SHA256 查找跨训练/测试划分的完全相同 HSI 与伪彩文件 | train/test manifest → JSON 重复文件报告 |
| `exclude_overlap_sequences.py` | 根据精确重复报告排除整条受污染训练序列，不覆盖原始清单 | train/test manifest + 报告 → 候选训练 manifest |
| `visualize_data.py` | 显示已解码伪彩帧与可见 GT 框，供人工核对坐标和伪彩 | manifest → PNG |
| `make_demo.py` | 生成三域合成序列供 smoke 测试 | `--out` → 帧和 train/test manifest |
| `check_model.py` | 两帧反传及 AdamW 更新，检查活动模块梯度和冻结参数；可选真实 manifest | config/domain/manifest → JSON 梯度报告 |
| `overfit_real.py` | 固定真实训练片段 100–300 次优化器更新，记录子损失、IoU 和中心误差 | 训练 manifest、domain → JSONL |
| `profile_model.py` | 合成输入模型前向耗时与参数占用 | config/domain → JSON profile |
| `analyze_results.py` | 对同一协议、同一 manifest 的评测结果按 AUC 排序 | 多个 `metrics.json` → 对照报告 |
| `make_ablations.py` | 从 hot 基础配置生成或验证十组消融配置 | hot YAML → ablations YAML |
| `check_qwen_processor.py` | 本地 Qwen 图像 patch 入口与官方处理器数值对照 | 本地 Qwen 权重 → 误差打印 |
| `check_qwen_vision.py` | 真实权重下官方 Vision 第5/11/17层、Merger、DeepStack 与二维 token 排列对照 | 本地 Qwen 权重 → 层级最大误差 |
| `check_qwen_decoder_prefix.py` | 真实权重下6层 Decoder 与7层模型第6层中间输出数值对照 | 本地 Qwen 权重 → 最大/平均误差 |
| `check_dassp_pixels.py` | HOT2023 mosaic/伪彩与 DaSSP `X2Cube` 公式逐像素对照；可指定 IMEC25 TIFF/JPG 对 | 数据根目录或显式帧对 → 形状与误差 |
| `fetch_sources.sh` | 显示内置源码状态；显式请求时下载可选上游快照 | 无参数仅审计，`--clone` 才访问网络 |

```bash
python -m tools.make_demo --out /tmp/qhst-demo
python -m tools.merge_manifests manifests/vis_train.json manifests/nir_train.json \
  --config configs/hot.yaml --out manifests/train.json
python -m tools.check_data --config configs/smoke.yaml \
  --train /tmp/qhst-demo/train.json --test /tmp/qhst-demo/test.json \
  --max-frames 3 --report /tmp/qhst-data-audit.json
python -m tools.audit_split_content --train manifests/hot2023_train.json \
  --test manifests/hot2023_test.json --report /tmp/qhst-hot2023-overlap.json
python -m tools.exclude_overlap_sequences --train manifests/hot2023_train.json \
  --test manifests/hot2023_test.json --overlap-report /tmp/qhst-hot2023-overlap.json \
  --out manifests/hot2023_train_decontaminated.json
python -m tools.visualize_data --manifest /tmp/qhst-demo/test.json \
  --out /tmp/qhst-preview --frames-per-sequence 3
python -m tools.check_model --config configs/smoke.yaml --device cpu --domain VIS \
  --report /tmp/qhst-gradient.json
python -m tools.check_model --config configs/hot.yaml --device cpu --domain VIS \
  --manifest /tmp/hot2023-vis-train.json --report /tmp/qhst-real-gradient.json
python -m tools.profile_model --config configs/smoke.yaml --device cpu --domain VIS \
  --warmup 2 --repeat 5 --report /tmp/qhst-profile.json
python -m tools.make_ablations --check
python -m tools.analyze_results baseline=output/baseline/metrics.json \
  proposed=output/proposed/metrics.json --out output/comparison.json
```

`check_data.py` 接受 `--train`、`--val`、`--test` 中任意非空组合，对提供的分割逐对检查名称和帧路径重叠。默认解码全部帧；`--max-frames N` 对每个序列均匀抽检首尾和中间帧。无论抽检数量多少，都检查每个可见 GT 的中心坐标及全部帧的 manifest 声明。抽检无法证明未解码帧的像素和形状正确；正式实验应运行完整解码。`audit_split_content.py` 检查复制改名但字节完全相同的跨划分文件；它无法证明不存在近似重复、同源不同裁剪或语义相同的视频片段。当前 HOT2023 已发现 71 对重复伪彩帧，对应 HSI 输入也完全相同。`exclude_overlap_sequences.py` 生成排除整个受污染序列的候选清单；是否将其用于正式实验需要先确定并记录协议，不能悄然替换官方全量 training。

`merge_manifests.py` 只合并同一 split 的域清单；输入间名称和帧路径必须互不重叠。输出已存在且内容不一致时需显式 `--force`。`visualize_data.py` 默认渲染前三个序列的首、中、尾帧；`--sequence NAME` 可重复指定序列。无框帧仍显示图像，不画红框。图像只是对坐标与伪彩顺序的人工检查辅助，不替代与官方 loader 的逐像素对照。

`make_demo.py` 在目标已有生成文件时拒绝覆盖；明确需要重建时使用 `--force`。`make_ablations.py` 默认以脚本所在项目目录定位配置，`--check` 只核对现有配置而不写入；可用 `--base` 和 `--out` 指定其他位置。`profile_model.py` 只测合成输入的模型前向，不包含裁剪、读图或预测框解码，不输出未经校准的 FLOPs；实际在线 FPS 查看 `tracking/test.py` 的结果。`analyze_results.py` 仅比较协议字符串、manifest 指纹、域和序列集合完全一致的结果；AUC/DP20/FPS 保持原结果中的序列宏平均值。

IMEC25 清单需明确指定 `--frames 'imgs/*.tif' --rgb-frames 'HSI-FalseColor/*.jpg' --layout mosaic --mosaic-size 5 --mosaic-order 0 ... 24 --bands 25 --box-scale 0.2 --floor-box-after-scale --delimiter auto`。本机训练目录混用逗号和制表符，`auto` 按行解析两种分隔符；只有训练 split 确有未标注末尾帧时才加 `--truncate-unlabelled-tail`。本机测试集 `airplane1` 伪彩图有两套命名，工具按帧数和 stem 拒绝自动配对；`boat8` 第101帧的原始框越界，均需先由数据来源核实。
