# Grid273 的 TimeGPT 运行与复现

2026-11-09 使用 Nixtla Python SDK 0.9.0，通过 `https://api.nixtla.io` 运行 `timegpt-2.1`。这两次调用使用同一份历史输入，分别做原版预测和 5 步微调。 [Nixtla 微调文档](https://www.nixtla.io/blog/intermittent-demand)

## 数据和截点

- Grid273 的 `grid_train.csv`。用截点前的均值给 273 个网格排序，再等距取 24 个网格。实际网格名和顺序保存在 `pilot_plan.json`。
- 每个序列取前 **1439 个五分钟点**，最后一个输入点为 `2024-12-05 23:40:00`。从 `2024-12-05 23:45:00` 起预测 **289 点**。输入以 `unique_id`、`ds`、`y` 三列组织，序列名按位置映射为 `series_00` 起的编号。
- 每组发送 **34,536 个历史点**，接收 **6,936 个预测点**。真实的 289 点只在本地用于历史评分。归档中的 `request_history.csv` 保留两组请求共用的输入。
- 比较基准是同窗口的 V5 和 V12。V12 用已保存的 V5 预测、R8 三个成员和固定融合系数重放。

## 两组云端调用

在本机 PowerShell 启动脚本，在终端的 `Nixtla API key (hidden)` 提示处输入密钥。脚本也可以读取当前进程的 `NIXTLA_API_KEY`。下面是两组实际调用的参数，其中 `history` 是上面的长表。

```python
from nixtla import NixtlaClient

client = NixtlaClient(base_url="https://api.nixtla.io", timeout=180, max_retries=1)
for steps in (0, 5):
    forecast = client.forecast(
        df=history,
        h=289,
        freq="5min",
        model="timegpt-2.1",
        finetune_steps=steps,
        finetune_depth=1,
        num_partitions=1,
    )
```

参数 `finetune_steps=0` 对应原版，`5` 对应调用内微调。脚本按时间戳和序列编号对齐返回的 `TimeGPT` 列，核对形状与有限性，再将负预测截为 0。两组对齐预测分别保存在 `timegpt-2.1_zero_shot.npy` 和 `timegpt-2.1_finetuned.npy`。

## 评分和融合

在相同的 289×24 矩阵上计算 MAE、RMSE、正真值上的 MAPE，以及真实流量分别达到 10,000 和 100,000 时的 Masked MAPE。对比基准、原版和微调版各自的完整五项。

按 V12 的预测值分配融合权重。预测小于等于 10,000 时使用原基准，10,000 到 100,000 之间在对数尺度上把 TimeGPT 的权重从 0 提到 0.5，达到 100,000 后维持 0.5。Grid273 的融合是两组预测跑完后加测的。归档的 `evaluation_panel.npz` 保存了两个融合数组，离线复算脚本会按同一公式重建它们。这些分数对应本次历史窗口。

## 在 Windows 上复现

下载并解压 `grid273_timegpt_pilot_20261109.zip`，在解压根目录运行以下命令。Python 版本使用 3.12。

```powershell
python -m venv .venv
$pilotPython = ".\.venv\Scripts\python.exe"
& $pilotPython -m pip install -r requirements.txt
& $pilotPython .\replay_grid273_timegpt.py
```

离线脚本会核对归档文件的 SHA256 并复算指标。若要重新请求云端，使用一份单独解压的副本，把其中两个已缓存的 `timegpt-2.1_*.npy` 移到备份目录，然后运行下面的命令。两次新请求会使用账户额度。

```powershell
& $pilotPython .\grid273_timegpt_20261109\run_pilot.py --run
```

结果保存在该赛道的 `pilot_results.json`。原始请求、返回点预测、真值、对照和复算脚本可从发布页一起下载。 [完整归档和试验报告](https://github.com/Alert886/Aie1903-competition/releases/tag/grid273-timegpt-pilot-20261109)
