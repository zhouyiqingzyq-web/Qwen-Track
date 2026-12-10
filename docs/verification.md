# 本次交付验证报告

此文件为 v0.1 的历史验证记录。v0.2 程序分层及新验证结果见 [framework_v02_zh.md](framework_v02_zh.md)。

环境：CPU PyTorch 2.10.0+cpu；CUDA unavailable；Transformers 未安装；GitHub clone 失败（DNS 不可达）。因此只运行本工程 smoke 模式，未运行正式 DaSSP-Net/Qwen 模式。

- `python -m pytest -q`：10 passed（patch 顺序和恢复、MRoPE位置构造形状、裁剪坐标回映、mosaic 解码、严格 safetensors 加载、梯度/冻结检查、历史敏感性和因果隔离、三个域的 packed 输入、指标、序列重置）。
- `tools.check_data`：三训练序列、三测试序列通过。
- `tools.check_model`：测试域 VIS 的各必要新增模块有非零梯度；冻结 mock foundation 无梯度；非活动域 adapter 可无梯度。
- 训练：6 个样本，每个2个搜索帧，1 epoch，最后保存 checkpoint。参数 546036，训练参数484084，loss=3.515723。以上是随机轻量 smoke 模型，不是正式参数量。
- 测试：3 条合成序列各10帧成功输出预测与 metrics.json。合成结果不代表真实 HOT 精度。

待实机验收：官方真实权重匹配、原生 Qwen 输出等价性（对照完整官方模型相应 hidden states）、processor 像素/patch 排列逐元素比较、DeepStack/4-plane position ids 在固定版本中的实测、两帧梯度、显存及 AMP、官方数据读取与 bbox 坐标、原始 DaSSP 基线复现、训练小样本过拟合、完整真实序列、独立验证集消融。没有验证真实 HOT 性能或宣称优于 SOTA。
