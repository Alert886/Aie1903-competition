# 本机补训纯 LSTM 参赛文件

使用 RTX5070 Laptop GPU、Python3.12、PyTorch2.11.0+cu130，补齐种子1903/2026的全量训练，种子42使用已归档服务器预测。未读取基础模型预测训练，没有提交官网。

本机与原服务器训练存在数值差异，因此重新训练了两个补充种子在全部六个历史区间的预测，并以实际三种子组合重算。以下不是独立盲测或官网成绩。

## cell30
文件：cell30_PURE_LSTM_larger_250_3seeds.csv
结构：larger，250步，3种子平均。
相对重建旧纯LSTM：平均误差下降0.217652%，5/5项均值改善，5/6个区间改善；最差单折单项退步0.495358%。
符合原保留规则

SHA256：537dee1c605c1a456e6e9481b58daf064d427e05b76b62da0a307c31060c08c2

## grid273
文件：grid273_PURE_LSTM_regularized_ema_1000_3seeds.csv
结构：regularized_ema，1000步，3种子平均。
相对重建旧纯LSTM：平均误差下降0.843544%，4/5项均值改善，4/6个区间改善；最差单折单项退步2.990256%。
进取备选：未通过完整保留规则，具体变化见本段及验证JSON。
Grid的比较参考是重建版本，不可视为对10月31日原官网CSV的精确比较。
SHA256：9051d30568064057fa29347d47e092df5baf19641adc1284fe4501d0a8961cb0

两份CSV均为289行，列序/时间戳与官方模板一致，有限、非负，文件读回与三种子平均预测一致。上传时选择CSV，不上传ZIP。
当前文件只用于纯LSTM方案；完整Fusion继续使用独立的Round06候选。
代码：complete_best_initial_export.py保存导出时版本；complete_best.py增加六折复核入口；report_local.py重算结果。环境版本记录在local_requirements.txt，权重与预测在completion_local/。