# 评分前修复

独立环境先验证复用既有 Torch 2.14.1+cu130，再安装 chronos-forecasting 2.3.2、transformers 4.57.6，导入成功。未改动基础环境、未重下 CUDA。

首次 bootstrap 在下载 model.safetensors 时因服务器 DNS 解析失败退出，只有 config 已下载。确认进程终止后，改为本机从同一 HF 固定 revision 下载；核验 477930472 字节及 SHA256 `ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42`，经 SFTP 传输。worker 在载入前再次验证所有权重文件哈希。`setup.log` 保留原故障，不把它当成模型失败。

首次 worker 已完成首个 hindcast 前向，但解析结果列时漏排除新版 `target_name` 元数据，转换 float 失败；尚未保存任何预测包、未评分。确认 PID 已退出且两个预测包均不存在，保留 `run_initial_schema_failure.log`，仅修复列筛选并校验 target_name 恰为 target，再完成预登记四次成功预测。没有根据成绩换参数、检查点或数据。

1439 输入门禁在模型执行前已补齐主方法、对角控制及相对门槛检查。此前打包数据尚未进入 worker，按最终 preparer 重新生成；成功输出、输入元数据及最终 selection 的身份一致。
