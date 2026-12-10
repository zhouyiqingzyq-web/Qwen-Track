# v0.2 本轮验证记录（2026-12-10）

## 已执行

- 工作区 `/data/zhouyiqing/tmp/QwenHSTrack_v0.1/QwenHSTrack`；`git status` 提示不是 Git 仓库，不能记录本轮 commit。未向 GitHub 写入。
- 基础环境运行 `OMP_NUM_THREADS=1 python -m pytest -q -k 'not strict_loader'`：**30 passed，1 deselected**；5 条 PyTorch 警告。`python -m compileall -q qhst tools tracking tests` 通过，`python -m tools.make_ablations --check` 验证 10 组配置。被排除的 strict loader 项需要 `safetensors`；基础环境没有该包。`SSTtrack_newenv` 有 Transformers 4.57.3、Torch 2.7.0+cu126，但没有 `pytest`，且 `torch.cuda.is_available()` 为 False。
- CENTER 损失新单测确认：尺寸相关上游热图被使用；预测峰值移离 GT 后，size/offset 梯度仅落在预测峰值 cell；提供原生 `pred_boxes` 时以其计算回归损失。两帧 smoke 前后向、冻结参数与 optimizer.step 检查均包含于上述测试。
- 单独实例化已复制的 `CenterPredictor(inplanes=32, channel=32, feat_sz=4)`，实际返回的 score/box/size/offset 进入新损失并反传成功；一次随机输入的损失为 4.804886，输入梯度绝对和为 6.838216。这仅是接口烟测，不是性能数字。
- 在 `SSTtrack_newenv` 直接运行 `load_prefix` 的 safetensors 正反例，严格匹配 2 个张量，错误前缀按预期抛异常；该环境缺 `pytest`，所以未在那里执行完整 pytest。
- `/data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -m tools.check_qwen_processor --weights weights/Qwen3-VL-2B-Instruct`：官方处理器与本工程输入 patch 一致，`grid=[[1,4,6]]`、patch 形状 `(24,1536)`。
- 同环境运行 `python -m tools.check_qwen_vision --weights weights/Qwen3-VL-2B-Instruct`：加载原生 Vision 315 张量，用官方处理器 64×64 图像与本工程入口对照。第5/11/17层合并前 token 依二维 raster 索引重排后的最大差分别约 `3.34e-6/3.10e-6/1.24e-5`；Merger `1×4×2048` 与三组 DeepStack 均在 `atol=rtol=1e-5` 内一致。该对照使用同一原生 Vision 子模块的两次输入路径，尚非完整多模态模型端到端对照。
- 同环境运行 `python -m tools.check_qwen_decoder_prefix --weights weights/Qwen3-VL-2B-Instruct --layers 6`：真实权重加载前6层66张量与前7层78张量；在相同三组 DeepStack、4-plane 位置与视觉 mask 下，裁剪6层输出对7层模型第6层原生输出的 `max_abs=0, mean_abs=0`。这是 Decoder 前缀等价性，不代表完整图文模型已全部对齐。
- 真实 HOT2023 `training/HSI-{VIS,RedNIR,NIR}` 中各一帧与对应 FalseColor JPG：本工程 `read_cube` 与 DaSSP `hsi3d.py:X2Cube/load_frame_paths` 所用公式逐元素比较，三域结果分别为 `(272,512,19)`、`(272,512,18)`、`(248,473,28)`，最大绝对差均为 **0**。另运行 `python -m tools.check_dassp_pixels --root /data/zhouyiqing/tmp/OSTrack/OSTrack-main/data/HOT2023/training --frames-per-domain 2`，三域各两帧也均为零差。对照使用 cv2 的 `IMREAD_ANYCOLOR | IMREAD_ANYDEPTH` / BGR→RGB，并按 4×4 / 4×4 去末 band / 5×5 还原。这些检查不证明所有帧或 GT 坐标正确。
- 修正前同一对照三域最大绝对差均为 1/255；错误定位到 float32 归一化后的 uint8 截断。
- 正式模式在本轮最终模型代码下运行 `OMP_NUM_THREADS=1 /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python -m tools.check_model --config configs/hot.yaml --device cpu --domain VIS --report /tmp/qhst-official-p0-final.json`：严格加载本地 DaSSP 衍生 checkpoint、Qwen Vision/Decoder；合成两搜索帧损失有限，总参数 `813180599`、可训练参数 `18163127`。`missing_effective_groups=[]`、`invalid_gradient_parameters=[]`、`unchanged_active_groups=[]`；16 个活动顶层组在 AdamW step 后有参数变化，DaSSP 与 Qwen 抽检冻结参数均不变。输入是合成张量，不能当作真实数据过拟合或性能结果。
- 用 HOT2023 VIS `automobile` 序列前30帧及对应真值构造临时 manifest，再运行 `python -m tools.check_model --config configs/hot.yaml --device cpu --domain VIS --manifest /tmp/qhst-hot2023-vis-audit.json --report /tmp/qhst-real-vis-p0.json`：实际高光谱/伪彩读取、两帧采样裁剪、完整 DaSSP+Qwen 前后向及 AdamW step 通过。固定配置种子下两帧损失为 `0.103307/0.246107`；活动组、异常梯度、冻结样本检查均通过。数值只说明该片段计算图可执行，不是过拟合或精度指标。`--manifest` 可直接接正式构建的任意 VIS 训练清单复验。
- IMEC25 本机测试集 `airplane8` 与 `car6`：分别生成 216 帧、100 帧的显式 manifest，逐框与 `np.floor(raw_gt/5)` 比较最大差 0；首帧解码形状均为 `(216,409,28)`，全序列框均落在该空间范围内。`check_data --max-frames 3` 对各序列首、中、尾三帧完成解码和框检查。`airplane8/0001.tif` 与伪彩 JPG 按 DaSSP `X2Cube` 公式逐像素比较最大差 0。`car6` 原 GT 有末尾空行，官方测试读取器忽略；清单工具现在只忽略末尾空行，内部空行仍拒绝。整库生成在 `airplane1` 因 240 张 mosaic 与 480 张伪彩不匹配而停止，未擅自选其中一套。
- IMEC25 训练目录用显式 `--delimiter auto --truncate-unlabelled-tail` 构建：55 序列、13,585 个已标注帧；其中 6 个序列仅丢弃未标注末尾帧，分别为 `car10` 5、`car11` 30、`electriccar3` 202、`electriccar4` 235、`electriccar5` 2、`electriccar6` 1 帧。`car10` 使用制表符，其余序列首行使用逗号，故采用逐行自动分隔。全部 55 序列的框与参考解析后的 `floor(raw_gt/5)` 逐项一致；`check_data --max-frames 1` 抽验每序列首帧，55 帧均解码，且所有 13,585 个可见框中心在解码图像内。该清单只存在 `/tmp/qhst-imec25-train.json`，不是已确认的官方论文 split。
- 用该真实训练清单在 CPU 正式模式运行两搜索帧 DaSSP+Qwen 梯度审计，报告 `/tmp/qhst-imec25-real-gradient.json`：两帧损失 `1.0530868/1.6295013`，16 个活动顶层参数组在 AdamW step 后更新；`missing_effective_groups=[]`、`invalid_gradient_parameters=[]`、`unchanged_active_groups=[]`，DaSSP/Qwen 冻结样本不变。这只验证计算图与输入域贯通，不是训练收敛或精度结果。
- 除 `airplane1` 外，IMEC25 测试目录其余 79 序列、13,867 帧可生成严格对齐清单，所有框与官方测试的 `floor(raw_gt/5)` 零差。全清单 `check_data --max-frames 1` 仍在 `boat8` 第101帧报错：原始 x=4489，转换后框 `[897,92,17,4]`，超出解码宽度409；相邻原始 x 为518、483。没有改写这条原始标注，也没有将其标记不可见。

## 未通过验收或尚未执行

- DaSSP 作者发布权重与官方 CE 基线；本地现有权重是衍生 checkpoint。`ce_keep_rate=1` 只能称为 dense 基线。
- Qwen 完整图文模型端到端对应输出的逐数值等价性；Vision 子模块和 Decoder 前缀已分别对照，但真实多模态序列的联合 MRoPE/DeepStack 数值对照尚未完成。
- HOT2020/2022/2024 的波段、伪彩、标注坐标、划分和官方评价协议；HOT2023 仅抽验三域各两帧像素。IMEC25 训练目录虽已完整生成清单并抽验首帧，但未逐帧解码；测试目录有 `airplane1` 伪彩重复与 `boat8` 异常框，官方 split 与评价未通过验收。
- GPU BF16、峰值显存、24GB 可行性、真实短序列过拟合和完整训练/在线跟踪指标。当前 CUDA 不可用，不能声称完成 GPU 验证。
- `strict_loader` 未作为 pytest 在本轮执行；其同一核心加载逻辑已在含 `safetensors` 的环境直接验过。可在兼有 `pytest` 与 `safetensors` 的目标环境复跑完整测试。

下一验收门槛：作者权重与原始 CE 复现、完整 Qwen 对照、真实 HOT 多帧标注与坐标核对、GPU 两搜索帧前后向及短样本过拟合。只有这些通过才适合启动正式实验。
