# 评分前环境修复

最初尝试复用 Python 3.12 Torch 环境，但 Cisco 官方包明确要求 `>=3.11,<3.12`，安装被拒绝，未运行模型。保留 `setup_initial_python_version_failure.log`。随后在独立 `env311` 安装 Python 3.11.18 和匹配的 GPU Torch，未共享不同 Python ABI、未修改原训练环境。计划仅修订环境资源说明，模型/数据/超参未变；输入在最终计划下重新打包，尚未进入模型。

官方 PyTorch CUDA 索引下载主 wheel 缓慢且中断续传。确认当前只在下载、未进入安装后，停止自己验证过 PID/cwd/cmdline 的下载进程，确认终止才开启后续安装，保留 `setup_slow_torch_download.log`。最终从官方 PyPI 下载同一版本 Linux cp311 wheel，SHA256 为 `305a61f61f35f128579f299c5bd33d475f6a01c6307336139632e30856c4854d`；解包核验内部版本 `2.14.1+cu130`、CUDA `13.0`、git `5c4886908584029761b579af026dcfb627c84070`，与预登记模型运行版本一致。经 SFTP 上传后 bootstrap 再次核哈希并安装，未运行平行 pip 实例。

`torch_distribution.json` 保存官方分发文件身份；`setup.log` 记录最终成功安装及 `CISCO_IMPORT_OK/BOOTSTRAP_COMPLETE`。CUDA 子依赖实际解析版本可能与原环境不同，以 `trained/environment.json` 的实际导入和 resolved_packages 为准；不把另一个环境的包枚举当成本次锁定版本。

所有修复发生在 Cisco 模型前向和 FIT 评分之前。两个成功模型输出后，固定 worker/PLAN/输入/检查点身份未再修改。安装时 Torch 的“NumPy 尚未安装”警告发生在 Cisco 依赖安装之前；最终 NumPy 2.3.1 已安装且实际前向成功。
