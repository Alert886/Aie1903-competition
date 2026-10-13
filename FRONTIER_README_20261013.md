# AIE1903 数据竞赛 · 小组共享工程

217 小区、5 分钟粒度，用 1,728 行训练历史预测未来 289 步。这里保留原始融合方案、从零训练的 LSTM、后续优化与失败实验，以及可复现的最新候选。

**最新历史回测结果：**原融合方案 + 历史残差 LightGBM + 三种子 LSTM，六个区间的五指标平均相对误差下降 **1.2637%**；开发三折下降 **1.1355%**，冻结配方后的确认三折下降 **1.3918%**。比较基准是同起点重建的 Chronos-2 + TimesFM + LoRA + 时刻平滑方案。

这些是已多次查看、存在窗口重叠的历史数据，不能当作独立盲测；隐藏测试集成绩未知。平均降幅不是官方综合分，也不表示每项指标均下降 1%。候选尚未自动提交比赛。

## 队友从这里开始

- [最新实验说明](competition/fusion_frontier/README.md)
- [已执行的结果 Notebook](competition/fusion_frontier/output/jupyter-notebook/frontier-results.ipynb)
- [逐区间、逐指标结果](competition/fusion_frontier/reports/fold_metrics.csv)
- [最终候选 CSV](competition/fusion_frontier/runs/cell_217_frontier_candidate.csv)
- [全部权重与预测缓存 Release](https://github.com/Alert886/Aie1903-competition/releases/tag/competition-share-20261013)
- [原 Lecture 1 分析及其复现方式](LECTURE1.md)（原始文件完整保留）

![各验证区间改善](competition/fusion_frontier/reports/improvement.png)

## 复现最新候选（CPU 即可）

使用有本私有仓库权限的 GitHub 账号；Python **3.13** 已验证。建议新建环境，根目录 `requirements.txt` 仍专用于旧 Lecture 1，不与新预测环境混用。

```bash
gh auth login
gh repo clone Alert886/Aie1903-competition
cd Aie1903-competition
python -m venv .venv
```

Windows PowerShell 激活：`.venv\Scripts\Activate.ps1`；Linux/macOS：`source .venv/bin/activate`。

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r competition/requirements-cpu.txt
python scripts/download_competition_data.py
python scripts/download_artifacts.py
python scripts/verify_share.py
cd competition/fusion_frontier
python predict_candidate.py --device cpu --out reproduced_candidate.csv
```

数据脚本从官方固定版本下载并核对 SHA-256。权重脚本下载约 **864 MB** 的 Release ZIP，核对整个包及 1,121 个文件后按项目相对路径恢复。无需重新训练，也无需下载大型基础模型；本次复现使用已核验的基础模型预测缓存。

没有 `gh` 时，也可登录 GitHub 手动下载 Release 中的 ZIP，再运行 `python scripts/download_artifacts.py --archive /path/to/competition-artifacts-20261013.zip`。脚本不会覆盖内容不同的本地文件。

最后的推理命令会写入新的 CSV，并更新该副本的 `runs/reload_cpu.json` 计时记录。CPU 与 CUDA 存在浮点数差异，脚本按登记的容差验证预测一致性；不要求 CPU 输出的 CSV 与原 CUDA CSV 逐字节相同。请先运行文件校验，再运行会更新记录的实验。

Notebook 的额外依赖：`python -m pip install -r competition/requirements-notebook.txt`。打开上方已经执行的 Notebook 即可查看结论；完整 HTML 报告位于 `competition/fusion_frontier/reports/report.html`，下载后在浏览器打开。

## 工程目录

| 目录 | 内容 |
|---|---|
| `competition/forecast/` | 原始开源预测模型融合、LoRA、时刻修正、历轮分析与引用 |
| `competition/lstm_scratch/` | 标准 LSTM、统一数据/指标/预算、训练与回测入口 |
| `competition/lstm_research/` | 第一轮加强结构及消融实验 |
| `competition/lstm_refinement/` | 损失、归一化与结构调整 |
| `competition/lstm_round4/` | 后续 LSTM 对照和诊断 |
| `competition/lstm_hybrid/` | 原方案与不同 LSTM 的组合分析 |
| `competition/lstm_robust/` | 固定更新次数、三种子 LSTM 与稳健融合 |
| `competition/fusion_frontier/` | 最新树模型/LSTM 分档融合、多算法筛选与冻结结果 |
| `scripts/` | 共享包下载、官方数据下载、完整性验证 |
| `src/`, `notebooks/`, `reports/` | 原 Lecture 1，保持原用途 |

所有项目保留同级目录关系，模型代码依赖该布局。日常修改请从 `main` 新建分支；冻结实验文件适合保留，新实验使用新输出目录。

## 训练和复现边界

LSTM 从随机权重训练，不使用预训练权重、外部数据或教师预测。最终融合在推理阶段使用原基础模型及残差树；不能将它称为纯 LSTM 的成绩。训练种子、配置、数据哈希、依赖版本和失败记录保存在各项目的 `runs/` 与配置文件中。

从头重新运行 Chronos/TimesFM/TTM 或全部 GPU 实验需要另行准备相应的官方预训练权重及兼容的 CUDA 环境；这些下载模型和 `vendor` 环境没有打入共享包。历史脚本中的服务器路径及环境依赖须按实际机器调整。完整 GPU 历史版本记录见 `competition/lstm_scratch/environment.lock.txt`，最新 CPU 复现依赖见 `competition/requirements-cpu.txt`。

本次上传保留本地可用的实验代码、配置、记录、Notebook、候选、训练权重及预测数组。重复压缩包、临时解包副本、虚拟环境、下载模型副本、课程讲义提取文本和连接凭据不上传。原始数据通过官方源获取。具体文件及少量 SSH 地址脱敏记录见 [共享清单](competition/sharing_manifest.json)；权重哈希见 [资源清单](competition/artifacts.json)。冻结的核心模型源码保持原字节，`.gitattributes` 禁止换行转换，以免破坏源码哈希验证。

## 小组与来源

当前记录成员：刘厚安（Liu Houan），GitHub `Alert886`。其他组员可在加入后补充各自贡献。仓库保持私有；队友需由仓库管理员在 **Settings → Collaborators** 添加其 GitHub 账号，分享链接本身不会授予访问权。

官方数据：[competition-data](https://github.com/AIE1903-DataCompetition-26AY/competition-data)。论文、开源项目与各算法来源见 [最新引用清单](competition/fusion_frontier/research_sources.json) 及各轮报告。保留第三方来源说明，不将标准 LSTM 或论文改编宣称为原创算法。

AI 辅助实现、调试、核验与整理。小组成员需要理解方法、审阅结果、补充个人贡献，并遵守课程要求。
