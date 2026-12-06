# 环境与评分前保存修复

两套基础模型均复用现有公开权重与已安装环境：Chronos-2使用aggregate_gls的Python3.12环境，Cisco使用原独立Python3.11.18环境。没有新下载或安装。实际版本、模型配置和源码身份在各bank的environment/source_identity及runtime_source中。

CPU风险模型使用现有本机Python3.13/LightGBM环境。首次完成571/pooled217/seed1903/MAE模型拟合后，`model.save_model` 的原生C文件接口无法写入包含中文的路径，因此退出；尚无预测包或FIT评分。`trained/environment_initial_save_failure.json`保留该次源码与环境身份。

确认进程退出、预测包不存在后，只将保存改为 Python `write_text(model.model_to_string(),encoding='utf-8',newline='\n')`，训练数据、损失、随机种子、超参均未改。随后完成40份有效模型记录。实际有**40份有效模型＋1次保存失败的评分前拟合尝试**，不能写成总共只尝试40次训练。

最终trainer身份写入每份预测元数据；模型文本SHA、模型实际树数与参数均保留。独立审查以model_str重放全部40模型，8份原始/非负投影预测精确复现，未重训。`training.log`为最终成功流程原始输出。
