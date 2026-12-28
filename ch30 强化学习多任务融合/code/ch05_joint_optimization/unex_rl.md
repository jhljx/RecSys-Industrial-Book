# UNEX-RL：独立算法实现

对应本书 §30.6.1，论文：*Unex-rl: reinforcing long-term rewards in multi-stage recommender systems with unidirectional execution*。引用键 `zhang2024unex`。

源码 [ch05_joint_optimization/unex_rl.py](unex_rl.py)，公共数据/数值函数 [common.py](../common.py)，输入说明 [README.md](../README.md)。默认数据全部为 `[MOCK]`；程序执行训练和独立测试集推理，不能解释为原论文实验复现或真实策略收益。

## 模型与算法对应

默认3个独立 Actor，每阶段观察=[前阶段全部观察,前阶段动作,当前候选分数统计]。Cascade 从 root state/candidates 顺序重建所有阶段观察与动作。GlobalCritic 输入各阶段观察及联合动作，输出共享长期价值。CategoryQuantiles 提供训练集条件 reward CDF。

原文式(9)(10)：CIC 递归重建 tau 和 action；式(11)(12)：y=CQR_reward+0.9*(1-session_end)*Q_target(CIC_target(next_root))，对历史联合动作的 Q 做 TD MSE。式(13)：每个 Actor 以 -Q_global(current_CIC) 更新，其他 Actor 权重冻结但保留对输入的梯度。式(14)：CQR 使用按用户/item 组合 category 的 empirical midrank CDF。

## 完整训练与推理顺序

1. 读取根状态、候选分数和完整日志联合动作；真实数据还必须提供 stage_reward、cqr_category、next_scores。
2. 仅用训练 reward/category 拟合条件 quantile，未知 category 使用训练全局 CDF 回退。
3. Critic target 从 next root 重建 CIC，禁止直接复用历史下游 observations。
4. 逐个更新 Actor：固定其他 Actor 参数，同时保留当前动作对下游输入/动作的连续路径；--stop-gradient 明确切断间接路径。
5. 硬 top-k 逐阶段减少候选，最终候选不重复；软更新目标模型，在独立测试集上重建整条级联评估。

## 输入与运行

Python 3.10+；先安装根目录 requirements.txt。

```bash
python3 -B ch05_joint_optimization/unex_rl.py --steps 30 --stages 3
python3 -B ch05_joint_optimization/unex_rl.py --steps 30 --seed 7 --checkpoint /tmp/unex_rl-seed7.pt
python3 -B ch05_joint_optimization/unex_rl.py --steps 30 --data /path/train.npz --test-data /path/test.npz
python3 -B ch05_joint_optimization/unex_rl.py --steps 0  # 必须拒绝并返回2
```

请求 NPZ 使用根 README 的严格 Requests schema；所有时间相关字段由上游日志预处理提供。普通训练不将未曝光候选标签当成负反馈。单文件按真实 done 边界切分；独立 train/test 文件需要上游保证用户/时间划分及 successor 一致性。
额外必需字段：stage_actions [N,stages,4]，stage_reward [N]，cqr_category [N] 非负整数，next_scores [N,12,4]。常规 preparer 生成 next_scores，其余三项需来自日志，不能用最终动作伪造联合动作。
SG 分支：`python3 -B ch05_joint_optimization/unex_rl.py --steps 30 --stop-gradient`。

## 超参数、输出与检查

公共参数：默认 steps=30（每个阶段30更新，并非总optimizer步数）、samples=256、batch_size=32、seed=42；MLP 默认两层 hidden=32，Adam lr=0.001，梯度范数裁剪10。一般 target tau=0.05；RMTL 按其原文约定 tau=0.8。具体结构以源码构造器为准，专用参数为 `--stages 3`。

末行 JSON 的 metrics 来自本次实际训练和 heldout 评估：critic_loss、actor_loss、global_q、raw_reward_std、cqr_reward_std、final_candidates、四任务 NDCG。 training.parameter_delta 是本次模型参数的实际 L2 变化之和，必须正且有限。多阶段 training.steps 表示配置循环次数，不冒称总更新次数或收敛。checkpoint 保存 citation、seed、config 和模型 state_dict；恢复模型需按源码类与 config 构造、load_state_dict，不提供虚构的独立评估 CLI。

`test_papers.py` 检查关键数学关系、冻结/梯度路径和异常输入；`verify_all.py` 运行清单的正常/边界命令并核验实际 JSON。自动通过仅证明这些执行路径有效，不能替代语义审阅、真实数据验证与原始实验评估。

## 与原论文的差异与未实现项

- [MOCK] 三阶段12->8->5->3，4维动作(0,1)，共享预估分数；原文3维动作上限2、阶段独立 FM/DSSM/DeepFM 未原样重建。
- 硬 top-k 索引不可微，不伪造其梯度；CIC 是连续输入/动作路径上的分段梯度。
- CQR category 必须由真实用户与 item 组构成；默认 activity/state proxy 只用于 [MOCK] 演示，不是原始用户分群。
- 默认展示完整 CIC 梯度；--stop-gradient 为原文 SG 变体，二者均验收。
- MLP hidden32/Adam0.001/小 replay 与原文 TensorFlow 大规模训练配置不同，没有真实多阶段系统集成。

## 来源

- 本书 §30.6.1 对应算法、模型图与训练公式。
- [原论文/预印本](https://ar5iv.labs.arxiv.org/html/2401.06470)。
