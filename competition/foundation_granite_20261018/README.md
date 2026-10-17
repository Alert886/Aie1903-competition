# IBM Granite PatchTST-FM-r2

官方来源：[模型卡](https://huggingface.co/ibm-granite/granite-timeseries-patchtst-fm-r2)、[代码](https://github.com/ibm-granite/granite-tsfm)、[论文](https://arxiv.org/abs/2602.06909)。固定revision与两文件SHA256在protocol.json。384,600,192参数，Conformer/重叠patch，直接使用官方ForPrediction；FP32权重与官方BF16 autocast，未改预训练权重。

raw/asinh × 上下文288/576/最多1152 × q=.3/.4/.5，共18专家。输入为217条独立单变量序列，batch4；缩放只拟合当前历史。18次DEV完整预测完成，最佳 raw_uni_c1152 q.4 比最新融合平均误差高9.734397%。跨家族联合权重仅为约1e-17数值误差，没有有效贡献；为严格逐项重建仍保留这些极小权重对应的预测。

## 运行

从competition目录，使用独立Python3.12环境。已验证torch2.11.0+cu128、granite-tsfm0.3.10、transformers4.57.6、huggingface-hub0.36.0、numpy2.5.4、pandas3.0.6、scipy1.18.1；datasets4.2.0、scikit-learn1.7.2、joblib1.5.2。版本详见environment.json和requirements.lock.txt。服务器共享挂载拒绝复制joblib的一个测试fixture，因此把完整joblib安装在服务器/root/.cache独立目录并通过.pth正常导入；算法及包源码未修改。新主机通常不需此路径安排。

```bash
python foundation_granite_20261018/download_public.py foundation_granite_20261018/checkpoint
python foundation_granite_20261018/run.py dev
```

protocol已固定，请勿再次register。预训练权重约1.54GB，GitHub只分享下载脚本与哈希；复算报告用history中的预测即可。其他历史区间仅在joint冻结后生成，不能根据它们倒调本轮参数。
