# 环境与上游来源

使用 [Prior Labs TabPFN v9.2.0](https://github.com/PriorLabs/TabPFN/tree/v9.2.0) 和[固定公开v2回归权重](https://huggingface.co/Prior-Labs/TabPFN-v2-reg/tree/02a44705ff7790b50cded404bc59adb94da456a1)。没有采用默认3.5、云端API或TimeGPT。上游v2许可证与归属文件随下载保留；`checkpoint.json`固定来源和摘要。

旧仓库的TabPFN云端流程缺少访问token，本地流程出现Windows socket错误，没有得到完整TabPFN成绩。本次改用Linux5090、明确本地权重和离线推理，是真正补齐未执行的模型，不重跑已完成的LightGBM当作新模型。

独立环境位于服务器`/root/aie1903/tabpfn2_20261111/env`。原CUDA Torch保持`2.14.1+cu130`。首次创建子venv时，`--system-site-packages`没有自动包含父venv的site-packages，pip开始重复下载CUDA依赖；已停止仅属于本任务的安装进程，再以`parent_training_env.pth`显式加入`/opt/aie-train/lib/python3.12/site-packages`后安装。已验证实际Torch来源为原路径，未替换原环境或原Torch。该修正发生在模型运行之前，不基于任何验证分数。

推理设置`HF_HUB_OFFLINE=1`、`TABPFN_NO_BROWSER=1`、`DO_NOT_TRACK=1`及`CUBLAS_WORKSPACE_CONFIG=:4096:8`。使用FP32、确定性算法和MATH SDPA，关闭TF32与编译；依赖版本由实际`trained/environment.json`记录。

原生均值与中位数来自TabPFN预测分布。三项百分比动作使用事前固定21分位的离散近似、逆流量权重和对应支持点阈值；它不是对未知真实标签的重构，也不声称等于连续原生分布的精确最优动作。非正支持点不计入普通MAPE，掩码无质量时回退固定参考。所有实际融合仍有相对底座的幅度限制。
