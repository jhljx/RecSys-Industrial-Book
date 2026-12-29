# ch33 探索与利用 — 代码示例

[MOCK] 使用合成请求和点击数据。以下命令从 code/ 运行，需要 Python 3.10+ 和 NumPy。

## 目录结构

```text
code/
├── ch01_bandits/
│   └── bandits.py    §33.1–4 随机探索、置信上界和后验采样的累计遗憾对比
├── ch02_contextual/
│   └── contextual.py    §33.5.1–2 共享 LinUCB、IPS、自归一化与有效样本量
├── ch03_two_stage/
│   ├── two_stage.py    §33.5.3 固定排序器下的交叉熵、单阶段及两阶段 IPS 训练
│   └── README.md    Ma et al. (2020)
├── ch04_pipeline/
│   └── pipeline.py    §33.6 随机召回、配额、探索加分、混排及预算回退
└── verify_all.py    曝光计数、支持集、采样梯度和预算回退验证
```

## 快速运行

```bash
python3 -m pip install numpy
python3 ch01_bandits/bandits.py
python3 ch02_contextual/contextual.py
python3 ch03_two_stage/two_stage.py
python3 ch04_pipeline/pipeline.py
python3 verify_all.py
```

## 正文与实现对应

- 33.1–33.4：用相同的潜在点击表比较三种方法，每轮仅更新实际曝光项。改变随机种子，观察遗憾排序是否稳定。
- 33.5.1–33.5.2：在两类偏好相反的用户上学习共享参数，再用独立日志比较估计值与已知期望。日志概率来自独立策略，不能用 LinUCB 得分代替。
- 33.5.3：按[实验说明](ch03_two_stage/README.md)比较三种训练目标。比较最终曝光的期望点击率，不能横向比较损失绝对值。
- 33.6：跟踪合格内容如何进入探索槽位，只有实际透出才扣减预算。示例演示单请求控制，未实现跨请求强化学习或真实线上实验。
