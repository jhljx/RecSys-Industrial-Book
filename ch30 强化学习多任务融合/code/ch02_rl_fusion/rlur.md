# RLUR：独立算法实现

对应本书 §30.3.3，论文：*Reinforcing user retention in a billion scale short video recommender system*。引用键 `cai2023reinforcing`。

源码 [ch02_rl_fusion/rlur.py](rlur.py)，公共数据/数值函数 [common.py](../common.py)，输入说明 [README.md](../README.md)。默认数据全部为 `[MOCK]`；程序执行训练和独立测试集推理，不能解释为原论文实验复现或真实策略收益。

## 模型与算法对应

ActivityActors 用两个独立 MLP 区分活跃度组。两个 Critic 分别预测回访成本与即时反馈/探索价值。RND 包含冻结随机目标网络和可训练 Predictor。normalizer 预测成熟 session 的回访概率。

retention_cost = clamp(gap / max((1-p_return)*training_gap_quantile,0.01),0,5)。RND = mean squared error(predictor(history_mean),fixed_random_target)。即时奖励 = sum feedback + RND。session 内 discount=1，跨 session discount=0.95，真正 done=1 时 discount=0。Actor Loss = mean weight*(Q_retention-0.3 Q_immediate)，weight=exp(clamp(regularization*(logpi-logbehavior),0,5))。

## 完整训练与推理顺序

1. 隔离 session_end 且回访标签未成熟的样本；仅以训练集成熟 session 拟合归一化器及 gap 分位数。
2. 在当前 RND 模型上计算 novelty，构建两个不同奖励和跨 session 折扣。
3. 用两个目标 Critic 和目标活跃度策略构建 TD target，训练独立 Critic。
4. 更新所属活跃度 Actor，再训练 RND Predictor；随机 Target 始终冻结。
5. 独立测试集按 activity 选择 Actor、生成融合动作并计算排序指标及 RND 误差。

## 输入与运行

Python 3.10+；先安装根目录 requirements.txt。

```bash
python3 -B ch02_rl_fusion/rlur.py --steps 30 --regularization 0.1
python3 -B ch02_rl_fusion/rlur.py --steps 30 --seed 7 --checkpoint /tmp/rlur-seed7.pt
python3 -B ch02_rl_fusion/rlur.py --steps 30 --data /path/train.npz --test-data /path/test.npz
python3 -B ch02_rl_fusion/rlur.py --steps 0  # 必须拒绝并返回2
```

请求 NPZ 使用根 README 的严格 Requests schema；所有时间相关字段由上游日志预处理提供。普通训练不将未曝光候选标签当成负反馈。单文件按真实 done 边界切分；独立 train/test 文件需要上游保证用户/时间划分及 successor 一致性。

## 超参数、输出与检查

公共参数：默认 steps=30（每个阶段30更新，并非总optimizer步数）、samples=256、batch_size=32、seed=42；MLP 默认两层 hidden=32，Adam lr=0.001，梯度范数裁剪10。一般 target tau=0.05；RMTL 按其原文约定 tau=0.8。具体结构以源码构造器为准，专用参数为 `--regularization 0.1`。

末行 JSON 的 metrics 来自本次实际训练和 heldout 评估：retention_q、immediate_q、critic_loss、actor_loss、rnd_error、normalization_bce、training_return_quantile、regularization_weight、observed NDCG。 training.parameter_delta 是本次模型参数的实际 L2 变化之和，必须正且有限。多阶段 training.steps 表示配置循环次数，不冒称总更新次数或收敛。checkpoint 保存 citation、seed、config 和模型 state_dict；恢复模型需按源码类与 config 构造、load_state_dict，不提供虚构的独立评估 CLI。

`test_papers.py` 检查关键数学关系、冻结/梯度路径和异常输入；`verify_all.py` 运行清单的正常/边界命令并核验实际 JSON。自动通过仅证明这些执行路径有效，不能替代语义审阅、真实数据验证与原始实验评估。

## 与原论文的差异与未实现项

- 正则密度为确定性 Actor 的固定 Gaussian 扩展，behavior=N(0.5,0.15) 是 [MOCK] 假设；真实实验需替换为已记录或训练估计的行为密度。
- 按书中指数权重公式实现；对有正有负的 Actor 目标，该权重并不保证减少偏离行为策略样本的影响。
- gap 截断、分母下限和指数上限为数值稳定处理；不提供原始 billion-scale 留存效果。
- 用 history 均值及小型 MLP 替代生产序列特征；训练集分位数不读取测试数据。

## 来源

- 本书 §30.3.3 对应算法、模型图与训练公式。
- [原论文/预印本](https://ar5iv.labs.arxiv.org/html/2302.01724)。
