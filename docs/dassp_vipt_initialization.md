# ViPT 来源的 DaSSP 初始化审计

2026-12-10，在 `SSTtrack_newenv` 中用 `tools/init_dassp_vipt.py` 对本机 DaSSP 原始 `build_viptrack` 和当前拷贝的 all-domain 模型逐键核对。原始 `lib/models/vipt/ostrack_prompt.py` 的 fresh-run 路径只迁移同名的 `backbone.*`、`box_head.*`，要求 RGB patch、第一层 QKV 和 CENTER Head 存在；HSI patch、prompt、domain adapter 从随机初始化开始训练。当前工具执行更严格的规则：全部当前缺失键必须属于这三个新 HSI 前缀，所有同名键形状一致，组装后 `strict=True` 回载。

- 用户指定源文件：`/data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net/pretrained_model/ViPT_all.tar`
- 源 SHA256：`9bbc343b7df1e3e0da779932131cdab6885795646d3b9bc70fa1f36c5bb14b30`
- 源 `net`：572 个键；当前 all-domain DaSSP：496 个键。
- 原键同名同形继承：242；同名形状不兼容：0；当前新建 HSI 键：254；源旧 VIS/NIR/RedNIR 专用分支而当前模型不用的键：330。
- 新 HSI 参数用 PyTorch 种子 17 初始化，可训练。继承的 ViPT backbone 冻结；继承的 CENTER Head 可训练。Qwen 权重独立严格加载且冻结。
- 输出：`weights/dassp_vipt_clean_init.pth`；输出 SHA256：`44f462257bbda6e40d6937e2810f6d90007b31717997145de356949d0ce9c7ea`。
- 每一项原键、张量形状、继承/新建/舍弃类别见 [机器审计](dassp_vipt_init_audit.json)。

执行命令：

```bash
PYTHONPATH=. /data/zhouyiqing/anaconda3/envs/SSTtrack_newenv/bin/python tools/init_dassp_vipt.py \
  --source /data/zhouyiqing/tmp/HyperDasspSMP/DaSSP-Net/pretrained_model/ViPT_all.tar \
  --out weights/dassp_vipt_clean_init.pth --report docs/dassp_vipt_init_audit.json
```

原 DaSSP 的 fresh-run 机制允许随机 HSI 分支与迁移的 ViPT backbone/Head 一起训练，因此没有源码层面的强制独立预适配阶段。当前初始化尚需用完整训练曲线检验收敛。源文件由用户指定为无污染初始权重；其更早训练数据和发布方原始出处未由文件内元数据独立证明。当前研究沿 HOT2023 原始官方划分训练，已知的 71 帧跨划分同内容仍按用户决定保留并在报告中披露。
