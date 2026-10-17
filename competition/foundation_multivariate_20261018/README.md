# TiRex-2 固定版本零样本实验

[官方代码](https://github.com/NX-AI/tirex-2)、[论文](https://arxiv.org/abs/2607.01204)、[权重](https://huggingface.co/NX-AI/TiRex-2)。源码commit、权重revision与SHA256分别见source_receipt.json、checkpoint_manifest.json，禁止用动态main替代冻结版本。82.5M预训练xLSTM，属于外部模型融合分支，不是我们从随机权重训练的LSTM。

10个输入配置 × 3个分位数 =30专家。raw/asinh、单变量/217变量联合、288/576上下文，联合576还测试已知时钟协变量。DEV最佳单专家 asinh_joint_c576_clock1 q.4 比当前融合平均误差高16.225975%。62个固定单家融合拟合未产生合格模型；另行登记的跨家族融合仍给其零权重。

## 运行与兼容说明

独立Python3.12、torch2.14.1+cu130；安装固定commit 55f72c0c6094d2dca71e436bd73a071ab9f96886 的官方源码（PyPI同版本曾缺少当前safetensors接口），实际依赖记录在checkpoint_manifest.json。服务器缺少可编译融合sLSTM内核的完整C++20工具链，使用官方FlashRNN vanilla PyTorch backend在CUDA运行；未改权重。该后端已在评分前固定于protocol.json，不代表论文的最优速度。

```bash
python foundation_multivariate_20261018/download_public.py foundation_multivariate_20261018/checkpoint
python foundation_multivariate_20261018/safe_run.py dev
```

从competition目录运行。请使用safe_run.py，已冻结select会在写文件前拒绝覆盖。报告/metadata按源码、协议、权重、预测哈希验证。历史修订快照保留；不要重新运行register或record_local_checkpoint.py覆盖已共享的冻结清单。复算无需下载预训练权重。
