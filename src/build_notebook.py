"""Build the Lecture 1 notebook; execute separately with nbconvert."""
from pathlib import Path
import nbformat as nbf

root = Path(__file__).resolve().parents[1]
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
nb = nbf.v4.new_notebook()
nb.metadata.kernelspec = dict(display_name="Python 3", language="python", name="python3")
nb.cells = [
md('''# AIE1903 Lecture 1 — Cell_177 初次探索

## Goal
完成课堂要求：一个小区、两张图、三条观察。只使用公开训练数据，不训练预测模型、不生成竞赛成绩。

## Sources & Methods
- 数据：[课程 competition-data](https://github.com/AIE1903-DataCompetition-26AY/competition-data)，版本 `3ff1092742e2b77ed0c87d0ceb1c20c1663fac28`。
- 校验代码基于[官方 starter](https://github.com/AIE1903-DataCompetition-26AY/competition-starter)，版本 `7a73b32ed3a4a0fcb8f0de50e2552959a999c699`。
- 单位：每五分钟窗口的匿名化上行流量求和计数，不能换算为 MB/Mbps。
- 时间保留采集时钟，时区未知；小区编号不提供地理位置。
- 每日叠加仅包含 2024-12-01 至 12-05 的完整自然日；不填补、不平滑、不删除峰值。
- 数据说明中的全量/测试段统计不用于本练习的计算或结论。

## Setup
从项目目录安装 requirements.txt，然后按顺序运行全部单元格。原始 CSV 仅保存在 data/，不提交 Git。
'''),
code('''from pathlib import Path
import sys, json, hashlib, platform
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter
from IPython.display import display, Markdown

ROOT = Path.cwd()
if not (ROOT / "src").is_dir():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
from competition_eda import load_train, validate_test, full_calendar_days, CELL_COLUMNS
CELL = "Cell_177"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
plt.rcParams.update({"figure.figsize": (12, 4.8), "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlepad": 16, "savefig.dpi": 160})
'''),
md('''## 1. Load & check
严格核对完整时间网格、列名、数值有限性和正整数计数。test.csv 仅核对结构和空白标签，不读取任何真实测试流量。'''),
code('''train = load_train(ROOT / "data/train.csv")
assert (ROOT / "data/test.csv").is_file()
validate_test(ROOT / "data/test.csv")
daily = full_calendar_days(train, CELL)
expected_days = list(pd.date_range("2024-12-01", "2024-12-05").date)
assert sorted(daily.Day.unique()) == expected_days
assert len(daily) == 5 * 288
checks = {
    "train_rows": len(train), "cell_columns": len(CELL_COLUMNS),
    "start": str(train.timestamp.min()), "end": str(train.timestamp.max()),
    "duplicate_timestamps": int(train.timestamp.duplicated().sum()),
    "missing_train_values": int(train[CELL_COLUMNS].isna().sum().sum()),
    "all_intervals_five_minutes": bool(train.timestamp.diff().dropna().eq(pd.Timedelta(minutes=5)).all()),
    "complete_days": [str(x) for x in expected_days],
    "unit": "anonymized uplink counts per 5-minute window", "timezone": "unspecified",
    "train_sha256": hashlib.sha256((ROOT / "data/train.csv").read_bytes()).hexdigest(),
    "test_sha256": hashlib.sha256((ROOT / "data/test.csv").read_bytes()).hexdigest(),
    "python": platform.python_version(), "numpy": np.__version__,
    "pandas": pd.__version__, "matplotlib": matplotlib.__version__
}
(REPORTS / "validation.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
display(pd.Series({k: v for k, v in checks.items() if k not in ["train_sha256", "test_sha256", "complete_days"]}, name="Result").to_frame())
'''),
md('''## 2. Full-history plot
全部 1,728 个训练时间点，按原始时间顺序绘制。纵轴 M 只表示百万计数，不是 MB。'''),
code('''fig, ax = plt.subplots(layout="constrained")
ax.plot(train.timestamp, train[CELL], color="#2463A6", linewidth=1.1)
ax.set(title=f"{CELL} | Released training history", xlabel="Recorded timestamp (timezone unspecified)",
       ylabel="Uplink count / 5 min (M = million)", ylim=(0, None))
ticks = [train.timestamp.iloc[0], *pd.date_range("2024-12-02", "2024-12-05"), train.timestamp.iloc[-1]]
ax.set_xticks(ticks)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\\n%H:%M"))
ax.set_xlim(train.timestamp.iloc[0], train.timestamp.iloc[-1])
ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1e6:g}M"))
ax.grid(axis="y", alpha=0.18)
fig.savefig(REPORTS / "Cell_177_history.png")
plt.show()
'''),
md('''## 3. Complete-day overlay
将五个完整日按一天内时刻对齐，每条线仍保留原始五分钟观测。11 月 30 日和 12 月 6 日为不完整自然日，不进入本图。'''),
code('''fig, ax = plt.subplots(layout="constrained")
colors = ["#2463A6", "#B57A16", "#BC5534", "#65783C", "#AD5480"]
styles = ["-", "--", "-.", ":", (0, (5, 2, 1, 2))]
for (day, part), color, style in zip(daily.groupby("Day"), colors, styles):
    ax.plot(part.Slot / 12, part[CELL], label=str(day), color=color, linestyle=style, linewidth=1.2)
ax.set(title=f"{CELL} | Five complete calendar days, Dec 1–5, 2024",
       xlabel="Recorded hour of day (timezone unspecified)",
       ylabel="Uplink count / 5 min (M = million)", xlim=(0, 24), ylim=(0, None))
ax.set_xticks(range(0, 25, 3))
ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1e6:g}M"))
ax.grid(axis="y", alpha=0.18)
ax.legend(ncol=3, loc="upper left", fontsize=9)
fig.savefig(REPORTS / "Cell_177_daily_overlay.png")
plt.show()
'''),
md('''## 4. Evidence for three observations
小时均值仅用于描述，不替代图中的原始五分钟观测；日均值只比较完整自然日。峰值作为待检查记录保留，不假定为错误。'''),
code('''hourly = daily.groupby(daily.timestamp.dt.hour)[CELL].mean()
stats = daily.groupby("Day")[CELL].agg(["mean", "min", "max"])
peak = train.loc[train[CELL].idxmax()]
jump = train[CELL].diff().abs()
jump_index = jump.idxmax()
low_hour, high_hour = int(hourly.idxmin()), int(hourly.idxmax())
low_day, high_day = stats["mean"].idxmin(), stats["mean"].idxmax()
observations = [
    f"日内变化：在五个完整日合并计算的小时均值中，{low_hour:02d}:00–{low_hour:02d}:55 最低（{hourly.min():,.0f}），{high_hour:02d}:00–{high_hour:02d}:55 最高（{hourly.max():,.0f}），后者是前者的 {hourly.max()/hourly.min():.2f} 倍。这描述的是短样本日内差异，不能据此确认稳定周周期。",
    f"日与日的水平变化：完整日均值最低为 {low_day}（{stats.loc[low_day, 'mean']:,.0f}），最高为 {high_day}（{stats.loc[high_day, 'mean']:,.0f}），相差 {(stats['mean'].max()/stats['mean'].min()-1)*100:.1f}%。日内时序可以比较，但各日幅度与水平并不相同；不能据此断言长期趋势或变化原因。",
    f"值得检查的波动：完整训练段最大观测出现在 {peak.timestamp}，计数 {peak[CELL]:,.0f}；最大相邻五分钟绝对变化发生于 {train.loc[jump_index, 'timestamp']}，变化 {jump.max():,.0f}。保留这些记录，可进一步检查其上下文，不能未经验证将其当成录入错误删除。"
]
display(stats.round(0))
display(Markdown("\\n\\n".join(f"{i+1}. {x}" for i,x in enumerate(observations))))
text = "# Lecture 1：Cell_177 三条观察\\n\\n" + "\\n\\n".join(f"{i+1}. {x}" for i,x in enumerate(observations))
text += "\\n\\n单位均为匿名化上行流量计数。仅使用 train.csv；时区与地理位置未知。\\n"
text += "\\n来源：课程 competition-data，commit 3ff1092742e2b77ed0c87d0ceb1c20c1663fac28。\\n"
(REPORTS / "observations.md").write_text(text, encoding="utf-8")
stats.to_json(REPORTS / "daily_summary.json", orient="index", indent=2, date_format="iso")
'''),
md('''## Checks & Next steps
- 两张图和三条观察由本 Notebook 运行产生，数据验证记录见 reports/validation.json。
- 全部单元格应能从上至下运行；可以改 CELL 探索其他小区，改动图文件名以免覆盖示例结果。
- 本练习尚未训练预测模型，也没有测试集真实标签或竞赛分数。
- 小组成员需检查图与文字，并通过分支、PR 和同伴审阅完成协作练习；不能由同一人冒充同伴审阅。
- 使用 AI 辅助编写、调试与整理本 Notebook；由学生核对、理解并按课程要求说明贡献。
- 先保存至持久存储，再考虑释放算力；关闭网页不等于释放。
''')]
nbf.validate(nb)
nbf.write(nb, root / "notebooks/01_eda.ipynb")
