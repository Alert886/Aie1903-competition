# Trial22：等价数值预条件，状态及原指标可行性均失败

逐点gamma取pooled及对应window的绝对损失系数/RMSE坐标归一化的最大值。z=gamma*error、a≥|z|，绝对损失用(w/gamma)*a、RMSE用norm(z/(gamma*sqrtN*ref))；gamma完全相消，不进入预测。25维模型、数据、风险权重、9%幅度、容差和optimal要求均不变。预检零参数和冻结19control在三个风险对象上六次误差不超过舍入量级，所有风险表达系数≤1（含浮点容差）。

预登记Git `5c7e014b8f0bb630d9339422428416433dbea141` 后只一次primary：67步AlmostSolved/optimal_inaccurate；原口径违约2.642287e-7，大于1e-8约26.4倍。后端gap约1.797e-8不能替代实际指标检查。严格拒绝，没有secondary/retry/fallback。

相对工作日概率代理的FIT五项池化收益为[0.407649,0.299088,0.299061,0.299072,0.299078]%，不是官网收益。三角色审查均协议通过、性能/求解资格失败；四份预测、gamma/表达、缓存诊断和禁读路径已复核，无真实重求解。0有效提升，无1439/legacy、无正式CSV、无官网动作。

原始参数与失败状态保留，旧L1上界不适用；新模块无Sunday观察，旧底座继承例外保留。复现方式与Trial21一致，所有脚本/环境/requirements/日志在案。官网目标仍是同一Second Guarded文件五项各改善1%。
