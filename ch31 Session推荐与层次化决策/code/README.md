# ch31 Session级RL推荐与层次化决策 — 代码示例

本目录按第 31 章的四个建模主题组织。先从一条访问轨迹理解状态与终止条件，再分别运行会话内策略（8 篇）、跨会话优化（4 篇）和层次化决策（6 篇）。完整映射见 [paper-coverage.json](paper-coverage.json)，英文入口见 [README.en.md](README.en.md)。

所有示例使用 **[MOCK] 合成数据**。每篇脚本可独立训练和推理，同名说明列出论文来源、实现取舍与建议实验。模型缩小了网络和动作空间，不能据此复现论文指标。

## 目录结构

```text
code/
├── ch01_session/  §31.1 会话交互决策建模
│   └── session.py  §31.1、31.4.1、31.5 超时切分、状态前缀与跨步折扣
├── ch02_in_session/  §31.2 会话内策略优化
│   ├── deers.py  §31.2.1 DEERS：正负历史双 GRU、同类竞争项与成对 Q 差
│   ├── deers.md  DEERS 算法对应、实验与简化
│   ├── lird.py  §31.2.2 LIRD：逐槽向量、去重屏蔽和位置折扣回报
│   ├── lird.md  LIRD 算法对应、实验与简化
│   ├── deeppage.py  §31.2.3 DeepPage：历史 GRU、二维页面卷积与反卷积解码
│   ├── deeppage.md  DeepPage 算法对应、实验与简化
│   ├── slateq.py  §31.2.4 SlateQ：单选概率、无点击项和二元组合枚举
│   ├── slateq.md  SlateQ 算法对应、实验与简化
│   ├── bcd.py  §31.2.5 BCD4Rec：行为概率阈值、隐式分位数与 Huber 损失
│   ├── bcd.md  BCD4Rec 算法对应、实验与简化
│   ├── gems.py  §31.2.6 GeMS：曝光和点击联合重构、潜空间 Actor-Critic
│   ├── gems.md  GeMS 算法对应、实验与简化
│   ├── wolpertinger.py  §31.2.7 SlateWolpertinger：原型检索、近邻内组合与价值比较
│   ├── wolpertinger.md  SlateWolpertinger 算法对应、实验与简化
│   ├── recomind.py  §31.2.8 RecoMind：点击与退出模拟、三步滚动价值更新
│   └── recomind.md  RecoMind 算法对应、实验与简化
├── ch03_cross_session/  §31.3 跨会话长期收益与留存
│   ├── shpi.py  §31.3.1 SHPI：逐决策重要性加权与短视窗尾值补偿
│   ├── shpi.md  SHPI 算法对应、实验与简化
│   ├── hac.py  §31.3.2 HAC：注意力状态、超动作探索与列表逆映射
│   ├── hac.md  HAC 算法对应、实验与简化
│   ├── dt4ier.py  §31.3.3 DT4IER：双回报条件、因果掩码与下一物品预测
│   ├── dt4ier.md  DT4IER 算法对应、实验与简化
│   ├── uoep.py  §31.3.4 UOEP：尾部风险退火、多策略多样性与统一价值筛选
│   └── uoep.md  UOEP 算法对应、实验与简化
├── ch04_hierarchical/  §31.4 层次化决策与多时间尺度
│   ├── mooc.py  §31.4.2 MOOC-HRL：课程画像修正门控与逐条保留策略
│   ├── mooc.md  MOOC-HRL 算法对应、实验与简化
│   ├── mahrl.py  §31.4.3 MaHRL：分段子目标、内在奖励与两级价值更新
│   ├── mahrl.md  MaHRL 算法对应、实验与简化
│   ├── hrlrec.py  §31.4.4 HRL-Rec：频道选择、条件选品与点击监督
│   ├── hrlrec.md  HRL-Rec 算法对应、实验与简化
│   ├── nsi.py  §31.4.5 NSI-HRL：会话探索等级、局部新颖性与列表多样性
│   ├── nsi.md  NSI-HRL 算法对应、实验与简化
│   ├── prp.py  §31.4.6 HRL-PRP：目标感知聚合、访问筛选和相似度奖励
│   ├── prp.md  HRL-PRP 算法对应、实验与简化
│   ├── hifi.py  §31.4.7 HiFI：候选注意力、频道代价、动态乘子与优势加权回归
│   └── hifi.md  HiFI 算法对应、实验与简化
├── replay.py  合成日志、分位数回归、目标网络更新和独立评估
├── verify_all.py  逐篇运行正常训练与非法参数验证
├── test_mechanisms.py  超时、状态、折扣和日志一致性测试
├── requirements.txt  Python 依赖
├── paper-coverage.json  正文、引用、入口与边界命令
├── code-descriptions.en.json  英文源码说明与中文摘要
├── README.en.md  英文运行指南
└── README.md  中文运行指南
```

目录编号表示阅读顺序。§31.4.1 的高层决策周期和 §31.5 的会话生命周期共用 [session.py](ch01_session/session.py)，不单设论文目录。

## 快速运行

在 `code/` 下使用 Python 3.10+ 和 PyTorch 2.2+，CPU 即可。已有环境可直接运行最后四条命令。

```bash
python3 -m venv /tmp/ch31-venv
source /tmp/ch31-venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -B ch01_session/session.py
python3 -B ch02_in_session/slateq.py --steps 32
python3 -B verify_all.py
python3 -B -m unittest discover -s . -p 'test*.py'
```

## 正文与实现对应

| 文件 | 小节/方法与实现 | 详细说明 |
|---|---|---|
| `ch02_in_session/deers.py` | §31.2.1 DEERS：正负历史双 GRU、同类竞争项与成对 Q 差 | [DEERS](ch02_in_session/deers.md) |
| `ch02_in_session/lird.py` | §31.2.2 LIRD：逐槽向量、去重屏蔽和位置折扣回报 | [LIRD](ch02_in_session/lird.md) |
| `ch02_in_session/deeppage.py` | §31.2.3 DeepPage：历史 GRU、二维页面卷积与反卷积解码 | [DeepPage](ch02_in_session/deeppage.md) |
| `ch02_in_session/slateq.py` | §31.2.4 SlateQ：单选概率、无点击项和二元组合枚举 | [SlateQ](ch02_in_session/slateq.md) |
| `ch02_in_session/bcd.py` | §31.2.5 BCD4Rec：行为概率阈值、隐式分位数与 Huber 损失 | [BCD4Rec](ch02_in_session/bcd.md) |
| `ch02_in_session/gems.py` | §31.2.6 GeMS：曝光和点击联合重构、潜空间 Actor-Critic | [GeMS](ch02_in_session/gems.md) |
| `ch02_in_session/wolpertinger.py` | §31.2.7 SlateWolpertinger：原型检索、近邻内组合与价值比较 | [SlateWolpertinger](ch02_in_session/wolpertinger.md) |
| `ch02_in_session/recomind.py` | §31.2.8 RecoMind：点击与退出模拟、三步滚动价值更新 | [RecoMind](ch02_in_session/recomind.md) |
| `ch03_cross_session/shpi.py` | §31.3.1 SHPI：逐决策重要性加权与短视窗尾值补偿 | [SHPI](ch03_cross_session/shpi.md) |
| `ch03_cross_session/hac.py` | §31.3.2 HAC：注意力状态、超动作探索与列表逆映射 | [HAC](ch03_cross_session/hac.md) |
| `ch03_cross_session/dt4ier.py` | §31.3.3 DT4IER：双回报条件、因果掩码与下一物品预测 | [DT4IER](ch03_cross_session/dt4ier.md) |
| `ch03_cross_session/uoep.py` | §31.3.4 UOEP：尾部风险退火、多策略多样性与统一价值筛选 | [UOEP](ch03_cross_session/uoep.md) |
| `ch04_hierarchical/mooc.py` | §31.4.2 MOOC-HRL：课程画像修正门控与逐条保留策略 | [MOOC-HRL](ch04_hierarchical/mooc.md) |
| `ch04_hierarchical/mahrl.py` | §31.4.3 MaHRL：分段子目标、内在奖励与两级价值更新 | [MaHRL](ch04_hierarchical/mahrl.md) |
| `ch04_hierarchical/hrlrec.py` | §31.4.4 HRL-Rec：频道选择、条件选品与点击监督 | [HRL-Rec](ch04_hierarchical/hrlrec.md) |
| `ch04_hierarchical/nsi.py` | §31.4.5 NSI-HRL：会话探索等级、局部新颖性与列表多样性 | [NSI-HRL](ch04_hierarchical/nsi.md) |
| `ch04_hierarchical/prp.py` | §31.4.6 HRL-PRP：目标感知聚合、访问筛选和相似度奖励 | [HRL-PRP](ch04_hierarchical/prp.md) |
| `ch04_hierarchical/hifi.py` | §31.4.7 HiFI：候选注意力、频道代价、动态乘子与优势加权回归 | [HiFI](ch04_hierarchical/hifi.md) |

## 数据与预处理

`sessions` 接收按时间排序的单用户事件（秒级时间戳、动作、奖励）。相邻间隔达到 1800 秒时重开会话。用 `blocks` 将两个请求组成一次高层决策，奖励 1、−1 在折扣 0.9 下合为 0.1，非末段向下一段传递的折扣为 0.81，末段为 0。

模型演示单独使用 `replay.log`，不读取真实日志。每批 32 个用户，候选 16 个，嵌入维度 8。按有噪声的亲和度取前 4 项，以首项亲和度大于 0.28 构造正反馈。训练循环使用种子 100–107，评估使用 500。

## 输入与观察量

各模型接受正整数 `--steps`，默认 32。末行 JSON 中，`training.parameter_delta` 是训练前后参数向量的距离；`metrics.test_loss` 是独立样本上的目标值；`metrics.first_item_affinity` 是首项与用户向量的平均内积。不同模型的损失不可直接比较。

## 验证与复现边界

一键验证检查正常训练、有限指标、参数更新及非法步数。单元测试检查状态只包含过去事件、终止折扣、时间顺序与日志去重。首项亲和度不能衡量整页体验、真实留存或频道公平；这些问题需另行设计实验。
