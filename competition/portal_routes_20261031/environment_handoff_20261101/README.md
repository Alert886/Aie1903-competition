# 删除服务器前的环境交接（2026-11-01）

**当前竞赛项目已具备离开这台服务器的恢复资料。** 本地和GitHub均有四阶段完整实验归档，已核对字节数与SHA256；两个项目中检查的7006个文件（不含基础模型目录、Git元数据及缓存目录）均在归档覆盖范围内，包括1240个训练检查点、4523个NumPy数组。对1965个时间戳差异文件进一步比较内容哈希，全部与归档相同，没有发现未归档的项目增量。

这是一份环境配置与恢复资料包，**不是整机镜像**。没有复制两个虚拟环境的二进制目录，也没有重复打包约11GB的公开基础模型原始权重。重建环境需要联网下载固定版本依赖和基础模型。没有包含密码、SSH私钥、访问令牌、完整环境变量或shell历史。

## 实际环境

|项目|记录|
|---|---|
|系统|Ubuntu 20.04.4 LTS，Linux x86_64|
|Python|3.12.16|
|GPU|NVIDIA RTX 5090，32607 MiB，计算能力12.0|
|驱动|610.43.03|
|PyTorch运行时|2.11.0+cu130，CUDA 13.0|
|主虚拟环境|原路径 `/root/aie1903/.venv`，68个环境内安装包|
|Toto虚拟环境|原路径 `/root/aie1903/.venv_toto`，26个本环境包；通过 `base_runtime.pth` 引用主环境|
|项目|`portal_routes_20261031/` 与 `portal_cell30_20261031/` 为同级目录|

精确版本及路径见 `base.json`、`toto.json`、两个 `*.requirements.txt`。系统、GPU、编译配置在 `system.json` 和两个环境JSON中；基础模型固定仓库、revision、逐文件SHA256在 `foundation_models.json`。不能直接复制旧绝对路径的 `.pth` 到新服务器，恢复脚本会重新生成路径。

## 先恢复已有数据、权重与预测

需要私有仓库权限。在一个新的工作根目录执行，按顺序叠加四个归档：

```bash
for tag in generalization-complete-20261101 score-feedback-20261101 round05-20261101 round06-20261101; do
  gh release download "$tag" --repo Alert886/Aie1903-competition --pattern '*.tar.gz'
done
tar -xzf generalization_complete_20261101.tar.gz
tar -xzf score_feedback_20261101.tar.gz
tar -xzf round05_20261101.tar.gz
tar -xzf round06_20261101.tar.gz
gh release download environment-handoff-20261101 --repo Alert886/Aie1903-competition --pattern '*.tar.gz'
tar -xzf environment_handoff_20261101.tar.gz
```

归档文件名、大小、SHA256及GitHub地址见 `backup_verification.json`。其校验已在本地和GitHub Release分别完成。环境交接包放在同一个根目录，形成 `environment_handoff_20261101/`。

仅重算历史分数和重新导出最新CSV，无需GPU和基础模型权重：安装NumPy/Pandas后，在 `portal_routes_20261031/` 中运行 `TRACK=cell30 python round06_export.py` 及 `TRACK=grid273 python round06_export.py`。新候选和限制见项目的 `ROUND06_RESULTS_20261101.md`。

## 新服务器恢复训练环境

准备可用的5090驱动和Python 3.12.16，在新的工作根目录运行：

```bash
bash environment_handoff_20261101/restore_environments.sh "$PWD"
.venv/bin/python environment_handoff_20261101/download_foundations.py --root "$PWD"
export AIE_MODELS="$PWD/models"
```

安装使用完整的固定版本清单和 `--no-deps`，以保持已实际运行过的组合，不让解析器自行更换版本。Toto环境补充自己的包并关联主环境。`smoke_check.py` 会核验安装版本、Chronos/TimesFM/Toto导入、CUDA可用性和LSTM前向/反向/保存恢复；错误会停止流程。

两个环境的烟测已经在原服务器运行通过，记录在 `smoke_validation.json`；没有实际在另一台全新服务器执行重装，故不能将这份记录理解为完整镜像或新主机重装成功证明。

基础模型下载器固定revision，并检查每个文件的大小与SHA256：

- Chronos-2：`amazon/chronos-2`，`29ec3766d36d6f73f0696f85560a422f50e8498c`
- TimesFM-3：`google/timesfm-3.0-pytorch`，`43046b85ec22d584a13f8098c2ed39c889e129c2`
- Toto 2.5B：`Datadog/Toto-2.0-2.5B`，`51a2812bbe449437c01b79c0e425ed578f335f5b`

## 继续工作的入口

1. 看项目 `ROUND06_RESULTS_20261101.md`：Cell主候选再降0.243020%（4项、6折），Grid再降1.158506%（30单项全部改善）；尚未官网验证。
2. 看 `ROUND06_REPRODUCE_20261101.md`：新训练必须用独立输出目录，保留旧注册与真实训练源码快照；不要修改哈希来绕过检查。
3. 每个赛道使用独立进程设置 `TRACK=cell30` 或 `TRACK=grid273`。不要在同一进程中仅reload部分模块切换赛道。
4. 训练脚本需要的线程设置是 `OMP_NUM_THREADS=4`、`OPENBLAS_NUM_THREADS=4`；严格运行代码设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`、确定性算法、关闭TF32。原启动脚本和日志在 `server_records/`。

捕获时没有竞赛训练任务在运行，只有原系统Jupyter服务。本次只保存和验证资料，没有执行服务器删除。
