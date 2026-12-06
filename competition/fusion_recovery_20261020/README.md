# 新服务器恢复记录

2026-10-20，在用户指定的 SSH 端口 30421 恢复原工程；没有修改旧虚拟环境、源码或模型权重。

- 原工程保留，RTX 5090、32 GB 显存。新独立解释器为 Python 3.12.15。
- 原 10 个缺失文件按历史 SHA256 从服务器恢复，见 `restored_artifacts_verified.json`。其中 7 个是当前默认基准原始 NPY，绝不以重新计算的近似值替代。
- 安装到工程挂载目录第一次解包失败，错误为 Tcl 编码文件权限拒绝。改为正常安装到 `/root/aie1903-runtime-20261020`，未改旧目录权限。
- LSTM 合成前向、反向、保存与重载通过，重载最大差 0。
- Toto 旧路径对照：恢复原 F 连续输入布局、默认 SDPA、逐点非负投影后，217×9×289 输出与原缓存逐位相同，重复最大差 0。之前 C 连续布局与严格 MATH 的差异保留在失败报告中，属于执行路径对照，不能解释成数据错误或预测性能退化。
- 新 RACE 实验统一采用严格 MATH，为查询和历史库重新生成同一 c256 模型预测，不混用两种执行路径。

运行命令（工程目录 `/ai/aiaiai/aie1903-next-20261013`）：

```sh
PYTHONPATH="$PWD/.venv/lib/python3.12/site-packages" /root/aie1903-runtime-20261020/cpython-3.12.15-linux-x86_64-gnu/bin/python3.12 -B YOUR_SCRIPT.py
PYTHONPATH="$PWD/.venv-tirex2/lib/python3.12/site-packages" /root/aie1903-runtime-20261020/cpython-3.12.15-linux-x86_64-gnu/bin/python3.12 -B YOUR_TOTO_SCRIPT.py
```

第一条使用 torch 2.11.0+cu128，第二条使用 torch 2.14.1+cu130、toto-2 2.0.0。没有对任何研究候选评分。密码与私人连接工具不纳入交付。
