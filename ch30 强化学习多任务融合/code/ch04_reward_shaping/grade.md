# GRADE：独立算法实现

对应本书 §30.5.2，论文：*GRADE: Personalized Multi-Task Fusion via Group-relative Reinforcement Learning with Adaptive Dirichlet Exploration*。引用键 `hong2026grade`。

源码 [ch04_reward_shaping/grade.py](grade.py)，公共数据/数值函数 [common.py](../common.py)，输入说明 [README.md](../README.md)。默认数据全部为 `[MOCK]`；程序执行训练和独立测试集推理，不能解释为原论文实验复现或真实策略收益。

## 模型与算法对应

三个共享 MLP Expert、四个任务 Gate 和独立 Head 构成 MMoE 式策略网络，归一化输出四任务 simplex 均值；DirichletPolicy 用 concentration*mean 构成连续 Dirichlet 分布，按组采样动作。保留监督初始化后的冻结 reference policy；没有 Critic 或离散动作表。

LambdaLoss 按真实 |delta NDCG| 加权的 pairwise logistic。concentration=5+10/2*(1+cos(2*pi*step/period))。group advantage=(reward-group_mean)/max(group_std,1e-8)。ratio=exp(logpi_current-logpi_old)。Loss=-mean min(ratio*A,clip(ratio,0.8,1.2)*A)+0.05 KL(Dir_current||Dir_reference)。复合 Reward=posterior_ndcg+0.3 prior_ndcg+0.05 gated_format_penalty。

## 完整训练与推理顺序

1. 在 observed 标签上用 LambdaLoss 监督初始化 policy，随后冻结 reference snapshot。
2. 每轮从当前连续 Dirichlet 分布采样一组动作，固定 old log-density 和 actions，计算复合奖励。
3. 按请求在组内标准化 reward；相同 reward 的组 advantage 为0。
4. 固定这批样本进行4次 clipped GRPO 更新，计算解析 Dirichlet KL；下一轮才重采样。
5. 测试使用 Dirichlet 均值作确定性融合；输出排序指标、KL、simplex 误差与浓度。

## 输入与运行

Python 3.10+；先安装根目录 requirements.txt。

```bash
python3 -B ch04_reward_shaping/grade.py --steps 30 --group-size 8 --period 20
python3 -B ch04_reward_shaping/grade.py --steps 30 --seed 7 --checkpoint /tmp/grade-seed7.pt
python3 -B ch04_reward_shaping/grade.py --steps 30 --data /path/train.npz --test-data /path/test.npz
python3 -B ch04_reward_shaping/grade.py --steps 0  # 必须拒绝并返回2
```

请求 NPZ 使用根 README 的严格 Requests schema；所有时间相关字段由上游日志预处理提供。普通训练不将未曝光候选标签当成负反馈。单文件按真实 done 边界切分；独立 train/test 文件需要上游保证用户/时间划分及 successor 一致性。

## 超参数、输出与检查

公共参数：默认 steps=30（每个阶段30更新，并非总optimizer步数）、samples=256、batch_size=32、seed=42；MLP 默认两层 hidden=32，Adam lr=0.001，梯度范数裁剪10。一般 target tau=0.05；RMTL 按其原文约定 tau=0.8。具体结构以源码构造器为准，专用参数为 `--group-size 8 --period 20`。

末行 JSON 的 metrics 来自本次实际训练和 heldout 评估：lambda_loss、grpo_loss、reference_kl、composite_reward、advantage_std、simplex_error、concentration、四任务 NDCG。 training.parameter_delta 是本次模型参数的实际 L2 变化之和，必须正且有限。多阶段 training.steps 表示配置循环次数，不冒称总更新次数或收敛。checkpoint 保存 citation、seed、config 和模型 state_dict；恢复模型需按源码类与 config 构造、load_state_dict，不提供虚构的独立评估 CLI。

`test_papers.py` 检查关键数学关系、冻结/梯度路径和异常输入；`verify_all.py` 运行清单的正常/边界命令并核验实际 JSON。自动通过仅证明这些执行路径有效，不能替代语义审阅、真实数据验证与原始实验评估。

## 与原论文的差异与未实现项

- 采用预印本 v2，对应本书 WWW2026 方法；预印本时间与正式发表年份不同。
- 默认 group_size=8，原文20可用 --group-size 20；period默认50000，验收 --period 20 仅用于实际跑过浓度周期。
- 任务3用预估 relevance 构建 GPM posterior，其余任务用已观测标签；prior 用稠密预测，不能把 prior 当观测奖励。
- 动作均值加1e-4 smoothing，log-ratio 有数值上限；format gate 按原文 tau=0.4，两个相对比例取0.5为教学设置；候选、状态、轮数缩小。
- 没有复现原始实验数据、成本口径或线上收益；这里的 continuous density 不能与旧 categorical toy 示例混为一谈。

## 来源

- 本书 §30.5.2 对应算法、模型图与训练公式。
- [原论文/预印本](https://arxiv.org/html/2510.07919v2)。
