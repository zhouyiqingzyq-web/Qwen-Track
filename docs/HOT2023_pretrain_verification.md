# HOT2023 正式训练前验收（2026-12-10）

## 结论

**当前状态：S2 的 clean-init、同域 Batch 8、200 样本 pilot 与前 5 个完整 Epoch 已保存，S2 按新任务要求停止；独立 S3_B8 已通过三域三帧梯度、200 样本 pilot 和 Watcher 训练序列联调，正式第 1 轮 6000 样本训练已完成。已从 Epoch 1 权重恢复 S3 后续训练；独立 Watcher 在训练完成前仅监控排队，不阻塞训练或占用 GPU 推理，完整测试指标尚未产生。** S3 过程见 [独立运行记录](HOT2023_S3_B8_run.md)。三域真实 CUDA/BF16 梯度、VIS 固定片段 100 次更新、旧版 200 样本 pilot 与训练视频连续在线联调已执行；训练/官方测试合计 **61,977 帧全量解码通过**。内容审计发现 **71 帧训练/官方测试输入完全相同，但跟踪目标不同**。用户本轮决定保留 HOT2023 原始官方划分并完整披露，不使用去重清单。该划分有已知场景重叠，不能称为输入严格无泄漏。未公开源码、数据或权重。

本次验收基于本地工作目录 `/data/zhouyiqing/tmp/QwenHSTrack_v0.1/QwenHSTrack`；用户给出的远端审查点为 `775bc3a0e1c3e864b1ef9c495d4ee6ea6af94394`。该工作目录没有 `.git`，本次本地修改尚未产生新的 Git 提交。

## 2026-12-10 最新正式训练验收进度

用户确认继续使用原始 `manifests/hot2023_train.json` 全量 training，不使用 `hot2023_train_decontaminated.json`，也不修改官方测试清单。`validation` 只在最终权重训练完成后用于连续在线测试；不传给训练器的 `--val-manifest`。这项实验按原始官方划分具有可比性，但必须在论文和结果报告中注明已知的 71 帧相同场景输入。

权重初始化使用用户指定的 DaSSP 原项目 `pretrained_model/ViPT_all.tar`，SHA256 为 `9bbc343b7df1e3e0da779932131cdab6885795646d3b9bc70fa1f36c5bb14b30`。真实源码的 fresh-run 路径只迁移同名的 ViPT backbone 和 CENTER Head，HSI 分支新初始化并可训练。逐键审计继承 242 项、新建 HSI 254 项、舍弃旧域专用 330 项、形状冲突 0；生成 `weights/dassp_vipt_clean_init.pth` 并 `strict=True` 回载。输出 SHA256 和全部键/形状见 [初始化记录](dassp_vipt_initialization.md)与 [JSON 审计](dassp_vipt_init_audit.json)。旧 `dassp_local_derivative.pth` 未用于本轮正式配置。

使用 `CUDA_VISIBLE_DEVICES=2` 时，模型内部使用 `cuda`。同一 `SSTtrack_newenv` 解释器执行 `tools.check_model`，真实三域、两搜索帧、BF16 前向反向及 AdamW 更新均通过：

| 域 | 两帧损失 | CUDA allocated 峰值 | 活动 DaSSP/QwenHSTrack 梯度及更新 | 冻结参数 |
|---|---:|---:|---|---|
| VIS | 0.3560 / 0.2913 | 2,748,150,784 B | 通过 | 不变 |
| RedNIR | 0.4640 / 0.8304 | 2,742,717,440 B | 通过 | 不变 |
| NIR | 0.0725 / 0.1436 | 2,808,623,104 B | 通过 | 不变 |

完整报告为 `docs/hot2023_clean_init_{vis,rednir,nir}_gradient.json`；活动域 Domain Adapter、Spectral Prompt、Patch Prompt、CENTER Head 与新增模块均有非零梯度和实际更新，非活动域无梯度，Qwen/ViPT 冻结参数版本不变。测试环境缺少 pytest，故只将 `pytest==8.4.2` 及纯 Python 依赖安装到 `/tmp/qhst_pytest`，未修改虚拟环境或核心依赖；用该解释器及临时 `PYTHONPATH` 运行全套测试：**42 passed，8.39 秒**，包括 strict loader、同域采样、批内状态隔离，以及两轮同域 Batch 训练的部分尾批次和严格断点恢复。

GPU 2 实测四种相同有效批次（各域各 2 次真实 AdamW 更新；每组 16 个训练样本、32 个搜索帧）：

| 实际 Batch × 累积 | 三域平均样本/秒 | 最大 allocated | 最大 reserved | 最大 nvidia-smi 快照 |
|---|---:|---:|---:|---:|
| 1×8 | 1.282 | 2.75 GiB | 2.80 GiB | 3,371 MiB |
| 2×4 | 2.375 | 3.39 GiB | 3.49 GiB | 4,083 MiB |
| 4×2 | 3.605 | 4.67 GiB | 4.93 GiB | 5,551 MiB |
| 8×1 | 3.991 | 7.21 GiB | 7.96 GiB | 8,657 MiB |

全部 12 项损失与梯度范数有限，均执行优化器更新，无 OOM；各域详细迭代时间、DataLoader 时间、GPU 利用率时点快照和原始字节数见 [完整实测 JSON](hot2023_batch_profile.json)。这里的 GPU 利用率和 nvidia-smi 显存是时点快照，不是连续采样峰值。8×1 吞吐最高且有显存余量，因此以它完成新的 200 样本 pilot：**200/200 样本、25 次更新完成，平均 loss 1.2349589354，训练 33.87 秒，allocated 峰值 7,738,867,712 B，reserved 峰值 8,642,363,392 B**；`output/HOT2023_clean_init_pilot/{latest.pt,final.pt,history.jsonl}` 已保存，`val_auc=null`。该损失是训练指标，不是测试精度。

同域 Batch Sampler 保留每个原采样索引，按域、RGB 索引、波段数与布局分组，然后随机交错各 Batch；不填充 25 波段。正式配置 Epoch 0 的 6000 次原始抽样实际落在 VIS 2891、NIR 2255、RedNIR 854，形成 748 个满 8 样本批次和 3 个域尾批次（3、6、7 样本），无丢弃或复制。尾批次按真实样本数归一化，因此少数更新的有效批次小于 8；这一处理保留了原始抽样分布。Epoch 1 的采样数为 VIS 2979、NIR 2149、RedNIR 872。

本轮实际运行命令：

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python \
  tools/profile_batches.py --config configs/hot2023_full.yaml \
  --manifest manifests/hot2023_train.json --out docs/hot2023_batch_profile.json --updates 2 --gpu-index 2
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python \
  run.py train --config configs/hot2023_clean_pilot.yaml --manifest manifests/hot2023_train.json \
  --out output/HOT2023_clean_init_pilot --device cuda
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python \
  run.py train --config configs/hot2023_full.yaml --manifest manifests/hot2023_train.json \
  --out output/HOT2023_QwenHSTrack_clean_init --device cuda --stop-after-epoch 1
```

完整 Epoch 1 已通过，详情见下一段；正式测试集尚未运行，内部 `qhst_ope_v1` 不冒充 HOT2023 官方 AUC/DP@20。

## 完整 Epoch 1 与续训准入

正式 `configs/hot2023_full.yaml` 用完整官方 training 清单、Batch 8、Accum 1、BF16、2 搜索帧和 6000 样本执行 `--stop-after-epoch 1`，进程退出码 0。`history.jsonl` 实录 Epoch 1 平均训练损失 **0.9216117811**，样本数 **6000**，训练 **795.64 秒**，CUDA allocated 峰值 **7,742,668,800 B**，reserved 峰值 **8,445,231,104 B**，学习率 `1e-4`，`val_auc=null`。`latest.pt` 约 1.9GB；严格读取检查为 `epoch=0`、总轮数 30、Batch 8、Accum 1、DaSSP clean-init 路径、训练清单 SHA256 `4d590bdec281f3ad791304bd2477ee449c14b03cd324108d8166e08854aa03e7`、`val_manifest=null`、`best_auc=null`、300 项 AdamW 状态、StepLR `last_epoch=1`、1 组 RNG 状态。它可在相同配置下从第 2 轮继续。

正式模型 Batch 2 与逐样本计算的 VIS BF16 输出存在数值舍入差异，隐式特征最大绝对差约 0.086；FP32 对照最大约 0.000148。最关键的跨样本隔离检查分别在 VIS、RedNIR、NIR BF16 通过：只改变第 2 个样本的模板、搜索图像或历史隐式特征，第 1 个样本的 score、size、offset、pred_boxes、implicit 全部逐元素**完全不变**；Batch Loss 与两个单样本 Loss 均值差分别约 0.00674、0.00583、-0.00057，处于 BF16 计算差异范围。详细数据见 `docs/hot2023_batch_isolation_{vis,rednir,nir}_bf16.json` 和 `docs/hot2023_batch_isolation_vis_fp32.json`。据此没有发现批内视频状态污染或 Loss 跨样本广播。

本轮已具备从 Epoch 1 的 `latest.pt` 继续 29 轮的工程准入条件。该判断仅基于训练稳定性、梯度、内存、checkpoint 和批次隔离，**不代表模型已取得跟踪精度，也不代表官方评估协议已核实**。 2026-12-10 20:11:30（Asia/Shanghai）在 `tmux` 会话 `qhst_hot2023_clean` 中启动 `tools/continue_hot2023_full.sh`；20:12 左右实测训练主进程存在，GPU 2 显存约 8,739 MiB、利用率时点 56%，Qwen Vision/Decoder 权重已加载。脚本从第 1 轮 `latest.pt` 恢复；训练成功并产生 `final.pt` 后才运行官方测试清单的连续在线测试。此前一次普通 `nohup` 后台启动未能保住进程、没有发生续训更新，已改用持久会话。当前**尚无第 2–30 轮完成结果或官方测试结果**，不得把启动状态写作完成。监控路径为 `output/HOT2023_QwenHSTrack_clean_init/{pipeline_status.txt,train_resume.log,history.jsonl,latest.pt}`；测试完成后检查 `output/HOT2023_QwenHSTrack_clean_init_test/{metrics.json,test.log}`。


## 恢复训练首轮验证

持久会话从 Epoch 1 的完整 checkpoint 恢复后，**Epoch 2 已真实完成**：6000 样本、平均训练损失 `0.8419498134`、训练 `791.65` 秒、PyTorch CUDA allocated 峰值 `7,738,474,496 B`、reserved 峰值 `8,631,877,632 B`、学习率 `1e-4`、`val_auc=null`。`history.jsonl` 已由 1 行增至 2 行，`latest.pt` 已在轮末更新；第 3 轮及后续训练继续运行。这验证了模型、优化器、StepLR 与随机状态的实际跨轮恢复路径，**不是 30 轮已完成**。

## 前轮验收记录：环境及数据协议

统一模型环境：`/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python`。实测 Python 3.9.0、PyTorch 2.7.0+cu126、Transformers 4.57.3、safetensors 0.5.3、timm 1.0.15、NumPy 2.0.2；宿主环境 CUDA 设备数为 4，沙箱内设备数为 0。该环境缺 `pytest`，测试时仅临时在 Python 的 `sys.path` 末尾加入本机另一个 Python 3.9 环境的纯 Python pytest 包；没有新建、删除或升级虚拟环境，也没有把其他环境置于本环境依赖之前。仓库声明 Python ≥3.10，与当前环境仍不一致。

HOT2023 本机目录只有 `training` 和 `validation`，其中 **`validation` 是官方测试集**，没有第三个官方划分。清单为 `manifests/hot2023_train.json`（109 序列、33,547 帧：VIS 54、RedNIR 15、NIR 40）和 `manifests/hot2023_test.json`（87 序列、28,430 帧：VIS 46、RedNIR 11、NIR 30），由各域的原始 HSI mosaic PNG、同 stem FalseColor JPG 和 `groundtruth_rect.txt` 生成。VIS 为 4×4/16 波段，RedNIR 为 4×4/前 15 tile，NIR 为 5×5/25 波段；采用与本机 DaSSP 对照的逐帧逐波段 min-max 后 uint8 量化。GT 按原生 cube 像素空间零基 xywh、不缩放读取。已有三域各两帧与 DaSSP `X2Cube` 的逐像素对照记录见 [v0.2 验证](verification_v0.2.md)；这不证明所有帧的波段物理波长定义。

每条清单记录显式包含 `source_split=train/test`，其中 test 的磁盘来源仍是 `HOT2023/validation`。HOT 配置要求训练只接受 `train`，测试只接受 `test`，训练器禁止向该配置传入 `--val-manifest`。这阻止将官方测试集用于梯度更新、学习率调度、提前停止或 `best.pt` 选模。

清单构建命令（生成文件含本机绝对数据路径，已由 `.gitignore` 排除）：

```bash
/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -m tools.build_hot2023_manifests \
  --root /data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023 \
  --out-dir manifests --force
```

## 前轮已执行检查（历史）

| 项目 | 实际命令或方法 | 结果 |
|---|---|---|
| 全部单元测试含 strict loader | 宿主 CUDA 环境用 `SSTtrack_newenv/bin/python` 执行 `pytest.main(['-q'])`，临时追加本机 `mamba_diffusion` 的 pytest 路径并设置 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`、`OMP_NUM_THREADS=1` | 新增内部 Precision Curve 与跨划分内容重复测试后重新执行：**39 passed、1 warning**；同一环境另用 safetensors 直接验证严格前缀装载和错误前缀拒绝 |
| 官方 Qwen 预处理排列 | `SSTtrack_newenv/bin/python -m tools.check_qwen_processor --weights weights/Qwen3-VL-2B-Instruct` | 通过；`grid=[[1,4,6]]`、`patches=(24,1536)` |
| 三域数据抽样解码 | `SSTtrack_newenv/bin/python -m tools.check_data --config configs/hot.yaml --train manifests/hot2023_train.json --test manifests/hot2023_test.json --max-frames 3` | train 109/33,547、解码 327；test 87/28,430、解码 261；通过。清单指纹分别为 `4d590bdec281f3ad791304bd2477ee449c14b03cd324108d8166e08854aa03e7`、`dd61cd466093cf3bfc21d3d5b45f6b0a04674f61c93f5c255c1c1662c9a8d4ec` |
| 六域划分全帧解码 | 以下按 train/test×VIS/RedNIR/NIR 并行执行 `tools.check_data`，每域报告为 `/tmp/qhst_full_{split}_{domain}.json`，六项均退出码 0 | **全部通过**：train VIS 18,896、RedNIR 6,412、NIR 8,239；test VIS 20,074、RedNIR 3,500、NIR 4,856。合计 61,977/61,977 帧已解码，未报尺寸、波段或可见 GT 中心越界错误。此项只证明数据读取和几何约束，不证明划分无泄漏 |
| 标注可视化 | `python -m tools.visualize_data` 分别对训练三域首个序列首/中/末 3 帧渲染到 `/tmp/qhst_hot2023_visual_*` | 每域 3 图已生成；人工查看三域首帧，框与可见目标相符；未覆盖全部标注 |
| 训练/测试内容抽样重叠 | 对各序列首/中/末 HSI 与 FalseColor 文件做 SHA256，合计 1,176 个文件 | 无跨划分完全相同内容；11 个 VIS 原始序列名跨划分重复，因此不能只靠名称或此抽样证明不存在任何片段级重叠 |
| 训练/测试全部文件精确重复 | `SSTtrack_newenv/bin/python -m tools.audit_split_content --train manifests/hot2023_train.json --test manifests/hot2023_test.json --report /tmp/qhst_hot2023_content_overlap.json`；先按文件类型与大小筛选，再对全部候选计算 SHA256 | **失败：71 对完全相同的 FalseColor 文件**，均为 training 的 `VIS/car5` 第 231–301 帧对应官方 test 的 `VIS/pedestrain` 第 1–71 帧，连续且帧号固定偏移 230；18,001 个训练候选与 14,357 个测试候选被哈希，无字节相同的 HSI mosaic 文件。对这 71 对对应 HSI mosaic 做实际 `read_cube` 后，**71/71 对完整 19 通道输入逐元素相同**，但两序列的目标框不同。这是确定的跨划分场景泄漏，抽样无重叠结论已被推翻 |
| 候选净化训练清单 | `SSTtrack_newenv/bin/python -m tools.exclude_overlap_sequences --train manifests/hot2023_train.json --test manifests/hot2023_test.json --overlap-report /tmp/qhst_hot2023_content_overlap.json --out manifests/hot2023_train_decontaminated.json`；随后 `tools.check_data --train ...decontaminated.json --test manifests/hot2023_test.json --max-frames 1` | 已在不覆盖原始清单的前提下排除整个 `VIS_train_car5`，得到 **108 序列、33,246 帧**；候选清单首帧抽检与 test 路径/名称分离检查通过。此清单只作为候选方案，尚未被批准为正式训练协议；需要记录与官方全量 training 不同，且继续检查重编码/近似重复片段 |
| 三域真实两搜索帧梯度 | `SSTtrack_newenv/bin/python -m tools.check_model --config configs/hot2023_pilot.yaml --device cpu --domain {VIS,NIR,RedNIR} --manifest manifests/hot2023/train_{domain}.json` | 三域均通过：Domain Adapter 活动域、Spectral Prompt、Patch Prompt、CENTER Head 及新增活动模块有梯度且在 `optimizer.step()` 后更新；非活动域无梯度，冻结 DaSSP/Qwen 样本参数不变，未发现非有限梯度。详细 JSON 在 `/tmp/qhst_full_{domain}.json`。此项是 **CPU FP32**，没有 GPU 显存数据 |
| 三域真实 GPU BF16 梯度 | 宿主环境 `CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 SSTtrack_newenv/bin/python -m tools.check_model --config configs/hot2023_pilot.yaml --device cuda --domain {VIS,NIR,RedNIR} --manifest manifests/hot2023_train.json --report /tmp/qhst_gpu_{domain}.json` | 三域双帧前反向、`optimizer.step()`、活动域及新增模块梯度/更新、冻结权重与无非有限梯度均通过；峰值 allocated：VIS **2,748,150,784 B**、NIR **2,808,623,104 B**、RedNIR **2,742,717,440 B**。这是该梯度审计的显存，不代表完整训练的峰值 |
| 固定真实样本过拟合 | `CUDA_VISIBLE_DEVICES=2 SSTtrack_newenv/bin/python -m tools.overfit_real --config configs/hot2023_pilot.yaml --manifest manifests/hot2023_train.json --domain VIS --device cuda --steps 100 --out output/overfit_VIS.jsonl` | **100/100 更新完成，全部有限。** 两搜索帧平均：total 0.225216→0.012922、focal 0.064103→0.000053、L1 0.005383→0.000461、GIoU loss 0.067098→0.005281、预测框 IoU 0.933180→0.994723、中心误差 1.976776→0.127261 搜索裁剪像素；peak allocated **2,891,867,136 B**。只是一个固定训练片段的过拟合，不是泛化精度 |
| DaSSP Dense 基线梯度 | 同上但 `--config configs/ablations/A0_dassp.yaml` | VIS、NIR、RedNIR 三域 CPU 真实两帧审计通过；不等于官方原始 CE 基线 |
| 连续在线链路 | 在真实 `VIS_train_automobile` 前 5 帧，用完整模型 CPU 初始化、逐帧预测并重新初始化 | 4 次逐帧预测均有限；每次当前隐式特征为 `[1,4,768]`，搜索裁剪中心使用上一预测框；新序列初始化后特征重置为 `None`。该模型尚未训练，不把框或内部 OPE 当精度结果 |
| 200 样本 pilot | 宿主 GPU 1：`CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 SSTtrack_newenv/bin/python run.py train --config configs/hot2023_pilot.yaml --manifest manifests/hot2023_train.json --out output/hot2023_pilot --device cuda` | **完成 1 轮**；200 样本、2 搜索帧、梯度累积 8，`history.jsonl` 仅 1 行，loss `0.9432148006`、`val_auc=null`，`latest.pt` 与 `final.pt` 各约 1.9 GB，未产生依赖官方测试集的 `best.pt`。此损失不表示精度 |
| pilot 完整训练显存复测 | 宿主 GPU 0：`SSTtrack_newenv/bin/python run.py train --config configs/hot2023_pilot.yaml --manifest manifests/hot2023_train.json --out output/hot2023_pilot_memory --device cuda` | 独立重跑 200 样本 1 轮完成；loss `0.9374880154`、`val_auc=null`，`history.jsonl` 记录 `peak_allocated_bytes=2,960,833,024`（约 2.76 GiB）。这是进程内 PyTorch allocated 峰值，不含其他进程显存或 CUDA 驱动保留量；两次 pilot 损失不完全相同，不能据此断言严格可复现 |
| pilot checkpoint 恢复 | 原命令加 `--checkpoint output/hot2023_pilot/latest.pt` | 成功严格恢复模型、优化器、配置、训练清单指纹和 RNG；因 `epochs=1` 已完成，不新增更新，`history.jsonl` 仍为 1 行 |
| GPU 优化器继续更新 | 用 CUDA `nn.Linear` 执行 AdamW 一步、保存项目 checkpoint、新建模型/优化器后 `resume_checkpoint` 再执行一步 | 恢复起始 epoch 为 1，AdamW 状态张量在 CUDA，续训参数有限；这是小模型机制检查，完整 HOT2023 跨 epoch 续训仍待执行 |
| pilot 权重连续训练视频测试 | 用 `evaluate_model` 在官方 training 的完整 `VIS_train_bus` 53 帧、`NIR_train_car19` 63 帧连续在线运行 | 两个逐序列 `xywh` 文件分别 53×4、63×4，首帧等于初始化 GT，后续框有限且宽高为正；跨视频重新初始化，在线代码用上一预测框裁剪并传递 4 个隐式 token。输出位于 `output/hot2023_train_online_debug/`，内部 OPE 不作为官方精度 |
| Optimizer/StepLR/恢复 | `tests/test_framework.py::test_step_scheduler_and_optimizer_resume_exactly` 及 smoke 训练/测试测试 | 分组 LR、StepLR、模型/优化器状态恢复和 manifest 不匹配拒绝通过；smoke 同时验证 `latest.pt`、指定 `epoch_0001.pt`、`final.pt` 保存 |
| 每 5 轮/Adapter 保存 | 用 `SSTtrack_newenv` 对 2 样本/轮的 smoke 配置跑 5 轮，设置 `save_every=5`、`save_adapter=true`、StepLR 每 2 轮乘 0.5 | `latest.pt`、`epoch_0005.pt`、`final.pt`、`adapter_latest.pt` 均存在；日志 LR 依次为 `1e-4、5e-5、5e-5、2.5e-5、2.5e-5`。该项是机制检查，不是 HOT2023 精度 |

数据完整解码最初以合并清单串行启动，因 145 GB 原始数据耗时较长而中止；随后按域并行运行以下等价的六项全帧解码。每项仍对本域全部帧解码、检查配对尺寸及全部 GT 中心；合并清单已完成的路径/名称分离检查由抽样审计覆盖：

```bash
pids=()
for split in train test; do
  for domain in VIS RedNIR NIR; do
    if [ "$split" = train ]; then flag=--train; else flag=--test; fi
    OMP_NUM_THREADS=1 /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python \
      -m tools.check_data --config configs/hot.yaml "$flag" "manifests/hot2023/${split}_${domain}.json" \
      --report "/tmp/qhst_full_${split}_${domain}.json" \
      > "/tmp/qhst_full_${split}_${domain}.log" 2>&1 &
    pids+=("$!")
  done
done
for pid in "${pids[@]}"; do wait "$pid" || exit 1; done
```

六项全部完成，退出码均为 0；训练集 **109 序列、33,547/33,547 帧**，官方测试集 **87 序列、28,430/28,430 帧**。可见 GT 帧分别为 33,438 与 28,417。完整读取验收通过，跨划分内容审计单独判为失败。

## 前轮已修复及配置（历史）

- `generate_heatmap` 的中心索引 clamp 到有效热图范围，并有边界目标正样本测试。
- A2 Vision-only 跳过无效模板侧 Qwen 计算；完整 SCCI 路径仍保留模板视觉特征。
- 正式 Qwen 构造要求官方 `preprocessor_config.json` 的处理器、均值、方差与 patch/merge 几何；Qwen 冻结权重在 CPU 转 BF16 后再迁移 GPU。后者尚未在真实 GPU 测量峰值。
- `tools/check_model.py` 按 Domain Adapter 活动/非活动域、Spectral Prompt、Patch Prompt、CENTER Head、其他新增模块审计梯度及实际更新。
- `configs/hot2023_pilot.yaml` 为 200 样本、1 轮、2 搜索帧、128/256 裁剪、4 隐式 token、6 层 Qwen Decoder。HOT 配置不使用官方测试集选模。`latest.pt` 每轮保存，`epoch_XXXX.pt` 默认每 5 轮及指定轮次保存，最终轮另存 `final.pt`；可选 `adapter_latest.pt` 仅保存可训练参数，不可用来恢复优化器。
- 优化器保留 AdamW、原 `lr=1e-4`、weight decay `1e-4` 和默认统一 LR；可选顶层模块倍率与按 epoch 执行的 StepLR 已经单独测试，未在缺少真实 GPU 收敛证据时批量更换超参数。
- A0 保持 DaSSP Dense；原始 CE 的独立工程、原始 CE 位置/比例和命令见 [对照准备记录](../experiments/dassp_original_ce/README.md)。原始 CE 没有被宣称复现。

## 本地 DaSSP 衍生权重来源

`weights/dassp_local_derivative.pth` SHA256 `2cdc8b5d9c1b105b702050a84424241a745ed44c0f66f3fd439a33ada21242e6`，内部明确记录 `local derivative, not author DaSSP-Net`，496 个 `net` 键。记录的来源是本机 `HyperDasspSMP/DaSSP-Net/output/output_spm_query_tmoe_rgb_ep07_init_3t4s_in2_noacc/.../all_ViPTrack_ep0014.pth.tar`；其 YAML 使用 `HSI_train_all`、验证数据集为空，本地 `hsi_dir` 指向 HOT2023 `training`。该实验又从另一本地 epoch 7 checkpoint warm start，后者再从 `pretrained_model/odtrack_direct_rgb_3t2s_ep0020.pth.tar` warm start。对这份 epoch 20 文件的 ZIP/Pickle 元数据做**不执行反序列化代码的静态检查**，可见 `epoch=20`、`hsi_dir=.../HOT2023/training`、`config_name=deep_all_odtrack_direct_rgb_ep07_init_3t2s`；对应 YAML 在当前本机源码中缺失，因此仍无法核查其全部训练/验证配置及更早 warm start。**不能完整证明整条来源链从未接触官方测试集。更关键的是，已确认原始 `training` 自身含 71 帧官方测试输入，因而这条以原始 `training` 训练的权重链即使在本轮改用净化清单，也不能视为无污染初始化。** 它仅用于程序联调，不可冒充 DaSSP 作者权重或无测试污染的公平科研基线。

## 前轮未通过门槛与历史命令（已由最新进度覆盖）

1. 三域 GPU BF16 梯度及显存已通过，若正式环境仍在沙箱内，需用宿主 CUDA 执行。复验命令：

   ```bash
   for domain in VIS RedNIR NIR; do
     OMP_NUM_THREADS=1 /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -m tools.check_model \
       --config configs/hot2023_pilot.yaml --device cuda --domain "$domain" \
       --manifest manifests/hot2023_train.json --report "output/check_${domain}.json"
   done
   ```

2. VIS 固定真实样本 100 次更新已完成；NIR/RedNIR 同类过拟合尚未执行。工具逐步记录每搜索帧 focal/L1/GIoU、总损失、预测框 IoU 和中心误差：

   ```bash
   /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -m tools.overfit_real \
     --config configs/hot2023_pilot.yaml --manifest manifests/hot2023_train.json \
     --domain VIS --device cuda --steps 100 --out output/overfit_VIS.jsonl
   ```

3. 前轮 200 样本 pilot、恢复及两段完整训练视频在线联调已执行；当时尚未运行最终协议的完整 Epoch，且旧 `hot2023_epoch1.yaml` 指向本地衍生权重。当前已按用户决定保留原始官方划分、改用 ViPT clean-init，并以最新进度和 `hot2023_full.yaml` 为准。以下旧命令仅作历史记录，不作为本轮正式实验命令：

   ```bash
   /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python run.py train \
     --config configs/hot2023_epoch1.yaml --manifest manifests/hot2023_train.json \
     --out output/hot2023_epoch1 --device cuda
   ```

   `configs/hot2023_epoch1.yaml` 只运行完整 1 轮，作为正式训练门槛；通过后再用 `configs/hot.yaml` 开展独立 30 轮实验。相同配置与 manifest 可用 `--checkpoint <out>/latest.pt` 恢复。训练不传官方 test manifest。

4. 正式训练完成后才在官方 test 运行连续在线测试：

   ```bash
   /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python run.py test \
     --config configs/hot.yaml --manifest manifests/hot2023_test.json \
     --checkpoint output/hot2023_full/final.pt --out output/hot2023_test --device cuda
   ```

   当前 `qhst_ope_v1` 是内部 OPE，现已输出 21 点 Success Curve 与 0–50 原生像素的 51 点 Precision Curve，以及 DP@20；尚未与 HOT2023 官方工具逐项核对 Success AUC、DP@20、曲线、首帧、不可见帧与 FPS 协议。已核对本机 DaSSP 测试脚本 `tracking/test_hsi_mgpus_all.py`：其 success 使用严格 `IoU > threshold`，保存制表符分隔、带模式前缀的文件名；本工程内部使用 `IoU >= threshold`、逗号分隔、直接序列名，**不能认为两者数值或文件格式等价**。另核对公开 `laisimiao/ViPT_HOT2023` 的 `tracking/test_hsi_mgpus_all.py`（GitHub blob `7d081262013675987a4cb76a7d9c82703b01405e`）：它对 `HOT23VAL` 导出逗号分隔、两位小数结果，与本机 DaSSP 脚本格式亦不同。这些项目脚本都不能冒充已核实的 HOT2023 官方评价工具。**不得把内部数值用作正式论文指标。** 正式测试命令目前仅导出逐序列 xywh 文本和内部指标，官方评价工具/格式验收尚未完成。

## 当前剩余风险与状态

- 原始官方划分中的 `training/VIS/car5` 和 `validation/VIS/pedestrain` 有 71 帧模型输入完全相同，目标标注不同。依用户本轮决定保留原始清单，以获得与同类方法相同的官方划分；报告必须披露已知场景重叠，不能声称严格无输入重叠。
- ViPT 源文件由用户指定为无污染初始权重，逐键初始化已严格核实；但该 tar 本身不含能独立证明其更早训练数据来源的元数据。旧本地衍生权重不用于本轮正式配置。
- 历史 S2 的 Epoch 1–5 已完整保存后按新任务停止；S3 从相同 clean-init 开始，正式第 1 轮 6000 样本训练已完成，Epoch 1 权重及 `.ready` 已发布。按用户修正，训练从该权重独立恢复，**不再等待任何官方 validation 测试**。独立 Watcher 先监控队列，待训练完成后依序补测 1–30 轮；被中止的第 1 轮部分测试没有完整指标。S3 尚无完整收敛曲线；官方指标协议仍未核实。自动测试输出仅采用明确标识的内部 `qhst_ope_v1` 协议。
- 当前环境 Python 3.9 与项目元数据 Python ≥3.10 不一致；pytest 临时安装在 `/tmp/qhst_pytest`，没有更改指定虚拟环境或核心依赖，长期复现时需固定该测试工具来源。
