# AIE1903 — Lecture 1 / Cell_177

课堂目标：一个小区、两张图、三条有证据的观察。项目不包含预测训练或测试集成绩。

仓库：https://github.com/Alert886/Aie1903-competition  
（课程建议使用 **private** 仓库；若当前为 public，请在 GitHub Settings → Danger Zone 改为 Private。）

## 成员

- 刘厚安（Liu Houan），GitHub: [Alert886](https://github.com/Alert886)。
- 其他组员与课程工作人员已在 GitHub Collaborators 中邀请；姓名与 GitHub 用户名请组员确认后补到本表。

## 查看成果

- [已运行 Notebook](notebooks/01_eda.ipynb)
- [三条观察](reports/observations.md)
- [数据校验与运行版本](reports/validation.json)
- Git demo 图：`reports/first_plot.png`
- Starter 命名图：`reports/Cell_177_time.png`、`reports/Cell_177_daily_overlay.png`

![Full training history](reports/Cell_177_history.png)
![Complete-day overlay](reports/Cell_177_daily_overlay.png)
![Git demo first plot](reports/first_plot.png)

## 重现

使用 Python 3.8 或 3.9，项目独立环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/download_data.py
python -m jupyter nbconvert --execute --to notebook --inplace notebooks/01_eda.ipynb
```

在 Mlab / Jupyter 中打开 notebooks/01_eda.ipynb，选择项目虚拟环境对应内核。
若要注册内核：

```bash
.venv/bin/python -m ipykernel install --user --name aie1903 --display-name 'AIE1903 EDA'
```

修改 Notebook 内容请直接编辑 Notebook；src/build_notebook.py 是初始生成器，重新运行会覆盖 Notebook 及已存输出。

## 方法和边界

选择课件示例 Cell_177。全历史图保留 1,728 条五分钟观测；每日叠加图只含 2024-12-01 至 12-05，共五个完整自然日。
原始训练数据检查列名、时间顺序、重复时间戳、五分钟间隔、缺失值、有限正整数；测试文件只检查格式和空标签。
计数为匿名化上行流量，不能解释为 MB/Mbps；时区和真实地理位置未知。没有填补、平滑或删除峰值。
只有约六天训练数据，不能由此确认周周期或长期趋势。说明文件的全量数据统计不作为训练段计算结果。

## 来源

- 课程讲义 Lecture 1，课堂练习页。
- [数据与数据说明](https://github.com/AIE1903-DataCompetition-26AY/competition-data/tree/3ff1092742e2b77ed0c87d0ceb1c20c1663fac28)
- [官方 starter](https://github.com/AIE1903-DataCompetition-26AY/competition-starter/tree/7a73b32ed3a4a0fcb8f0de50e2552959a999c699)，src/competition_eda.py 的校验函数源自该版本。

## 协作与数据卫生

按课程建议使用私有仓库。同组同学和课程工作人员已通过 GitHub Collaborators 邀请。
data/、.env、虚拟环境和密钥已加入 .gitignore；原始数据不提交。
成果中的图和汇总只用于本私有课程项目。

```bash
git switch main
git pull
git switch -c lecture1-wrap-up
# 修改 Notebook 或说明
git add README.md notebooks/ reports/ src/ requirements.txt .gitignore
git diff --cached --stat
git commit -m "Wrap up Lecture 1 deliverables"
git push -u origin lecture1-wrap-up
```

随后在 GitHub 发起 PR，请真实组员审阅后再合并到 `main`。同伴审阅须由被邀请的组员完成，不能由同一人冒充。

## AI 辅助说明

AI 辅助搭建环境、编写与调试代码、核验数据和整理观察。学生需亲自阅读、理解结果，补充个人贡献并遵守教师最新说明。

## 服务器

项目保存位置：`/ai/aie1903/aie1903-group-project`。GPU 为 RTX 5090，本次绘图不需要 GPU。
先保存并核对持久存储，必要时保存镜像，再通过平台 Release 释放算力。关闭浏览器不等于释放。
