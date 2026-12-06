# Trial21：等价锥规划复验，严格收敛门槛未过

用CVXPY1.9.3/Clarabel0.11.1显式绝对值辅助量及RMSE二阶锥，复验Trial20同25维、每系数±0.5、逐点9%及所有风险/窗口约束。1e6只作数值单位，四绝对损失和RMSE中完全相消；三方独立表达复算误差约1e-16。没有新模型信息或独立日期。

预登记Git `6e7b124e9e73d2a44364a87c2819d55c21ea4553` 后只运行一次primary：44步status=optimal_inaccurate。实际原口径违约仅1.26825e-10，但预登记要求optimal，因此拒绝；没有secondary、重试或fallback。FIT池化MAE改善0.407652%，另四项约0.299082%，仅相对工作日概率代理，不是Second Guarded官网改善。

三角色审查均协议通过、资格拒绝，见reviews.json。未读取1439/legacy/周日数据，0有效提升、无正式CSV、无官网提交。旧底座继承例外保留，旧L1类上界不适用此逐点约束类。原始选择、源码和结果保留，不追认状态。

复现：使用已登记独立conic环境运行`study.py select`与`study.py evaluate`，需父归档，选择拒绝覆盖。requirements.txt/环境、原始日志、四份FIT预测完整保留。官网最新目标仍为同一Second Guarded文件五项各改善1%，尚未验证。
