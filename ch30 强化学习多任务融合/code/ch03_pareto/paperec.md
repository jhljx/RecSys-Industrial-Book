# PAPERec：独立算法实现

对应本书 §30.4.2，论文：*Personalized approximate pareto-efficient recommendation*。引用键 `xie2021personalized`。

源码 [ch03_pareto/paperec.py](paperec.py)，公共数据/数值函数 [common.py](../common.py)，输入说明 [README.md](../README.md)。默认数据全部为 `[MOCK]`；程序执行训练和独立测试集推理，不能解释为原论文实验复现或真实策略收益。

## 模型与算法对应

PActor、PCritic、ObjectiveValues 各有独立 ListEncoder。编码器包含 user/item context attention、history attention 和含已选 item/历史权重的 GRU。Actor 输出两个目标的 simplex 权重；ObjectiveValues 使用共享 Encoder 和两个价值 Head；PCritic 估计 Pareto 梯度奖励。

objective TD target_k=label_k+0.9*(1-list_terminal)*V_target_k(next_prefix,next_item)。共享目标网络以 sum action_k*TD_loss_k 更新。g_k=gradient(TD_loss_k,shared_objective_encoder_parameters)，逐请求 Reward=-||sum action_k*g_k||^2。PCritic 对该非正奖励做 TD；PActor 以 -Q(s,weight) 的 DDPG 形式更新。

## 完整训练与推理顺序

1. 确保训练 slate 在 click 和离散化 watch 两个目标上都已观测，长度足够；未曝光 item 不当成负样本。
2. 按列表位置构建 prefix item 和当时权重；采样位置包含最后位置以实际训练 terminal mask。
3. 更新 ObjectiveValues 后重新计算每请求、每目标对共享 Encoder 的真实梯度；不使用解析 toy quadratic 替代。
4. 由当前梯度范数奖励更新 PCritic，再通过 PCritic 更新 Actor；奖励对 Actor detach，目标网络软更新。
5. 顺序推理时每一步重新计算候选目标值/权重、剔除已选 item、更新 prefix，保证没有重复选择。

## 输入与运行

Python 3.10+；先安装根目录 requirements.txt。

```bash
python3 -B ch03_pareto/paperec.py --steps 30 --list-length 5
python3 -B ch03_pareto/paperec.py --steps 30 --seed 7 --checkpoint /tmp/paperec-seed7.pt
python3 -B ch03_pareto/paperec.py --steps 30 --data /path/train.npz --test-data /path/test.npz
python3 -B ch03_pareto/paperec.py --steps 0  # 必须拒绝并返回2
```

请求 NPZ 使用根 README 的严格 Requests schema；所有时间相关字段由上游日志预处理提供。普通训练不将未曝光候选标签当成负反馈。单文件按真实 done 边界切分；独立 train/test 文件需要上游保证用户/时间划分及 successor 一致性。
训练需要至少 list_length 个候选同时在任务0/2已观测；否则拒绝，而不是填充未曝光负样本。

## 超参数、输出与检查

公共参数：默认 steps=30（每个阶段30更新，并非总optimizer步数）、samples=256、batch_size=32、seed=42；MLP 默认两层 hidden=32，Adam lr=0.001，梯度范数裁剪10。一般 target tau=0.05；RMTL 按其原文约定 tau=0.8。具体结构以源码构造器为准，专用参数为 `--list-length 5`。

末行 JSON 的 metrics 来自本次实际训练和 heldout 评估：model_td_loss、pareto_critic_loss、actor_loss、gradient_reward、simplex_error、选择列表产生的四任务 NDCG。 training.parameter_delta 是本次模型参数的实际 L2 变化之和，必须正且有限。多阶段 training.steps 表示配置循环次数，不冒称总更新次数或收敛。checkpoint 保存 citation、seed、config 和模型 state_dict；恢复模型需按源码类与 config 构造、load_state_dict，不提供虚构的独立评估 CLI。

`test_papers.py` 检查关键数学关系、冻结/梯度路径和异常输入；`verify_all.py` 运行清单的正常/边界命令并核验实际 JSON。自动通过仅证明这些执行路径有效，不能替代语义审阅、真实数据验证与原始实验评估。

## 与原论文的差异与未实现项

- 原论文 ACM 全文抓取失败；模型与梯度奖励按本书展开，未对官方实现作等价承诺。
- PCritic 采用 signed output 替代书中 ReLU：负梯度范数奖励不适合只能输出非负值的 Critic。
- Actor 更新采用 DDPG，避免确定性 Actor 下未定义的 log-density 梯度；attention context 包含 prefix items 以保留 item 依赖。
- 两个目标为 labels 的任务0/2；watch 已离散化到 [0,1]。默认候选12->列表5，原文更大 slate 未原样复现。
- 为逐样本梯度成本将有效 minibatch 上限设8；训练覆盖位置0到最后位置。空列表的GRU初始状态由user/history投影产生，避免首项没有用户信息；该初始化是明确工程适配。

## 来源

- 本书 §30.4.2 对应算法、模型图与训练公式。
- [原论文/预印本](https://dl.acm.org/doi/10.1145/3442381.3450039)。
