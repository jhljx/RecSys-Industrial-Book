# SMORL：独立算法实现

对应本书 §30.5.1，论文：*Choosing the best of both worlds: Diverse and novel recommendations through multi-objective reinforcement learning*。引用键 `stamenkovic2022choosing`。

源码 [ch04_reward_shaping/smorl.py](smorl.py)，公共数据/数值函数 [common.py](../common.py)，输入说明 [README.md](../README.md)。默认数据全部为 `[MOCK]`；程序执行训练和独立测试集推理，不能解释为原论文实验复现或真实策略收益。

## 模型与算法对应

固定 catalog 的 item embedding + GRU 产生共享序列状态；一个 supervised logits head 用于上线推荐，三个 Q heads 分别学习 accuracy/diversity/novelty。diversity embedding 固定，不参与 Q 或监督训练。

Reward vector=[indicator(action==target),1-cos(last_item_embedding,action_embedding),indicator(action not popular)]。a_next=argmax_a sum_k weight_k*Q_target_k(next_sequence,a)，所有 Q Head 使用同一 a_next。y_k=reward_k+0.95*(1-done)*Q_target_k(next_sequence,a_next)。Loss=CE(supervised_logits,target)+rl_weight*mean(sum_k weight_k*(y_k-Q_k))^2。

## 完整训练与推理顺序

1. 仅在训练序列上统计 item 频率并确定 popular catalog，默认 top20%。
2. 正常分支用当前监督 Head 的 top prediction 构建 reward/action；--reward-action logged 提供日志动作消融。
3. 冻结目标模型产生共享 scalarized next action，构造向量 TD target。
4. 联合优化 supervised CE 和 scalarized TD；RL 梯度进入共享 GRU，不直接进入 supervised Head。
5. 服务和测试使用 supervised Head，输出 Hit@5、NDCG@5、diversity 和 novelty。

## 输入与运行

Python 3.10+；先安装根目录 requirements.txt。

```bash
python3 -B ch04_reward_shaping/smorl.py --steps 30 --rl-weight 0.1 --reward-action predicted
python3 -B ch04_reward_shaping/smorl.py --steps 30 --seed 7 --checkpoint /tmp/smorl-seed7.pt
python3 -B ch04_reward_shaping/smorl.py --steps 30 --data /path/train.npz --test-data /path/test.npz
python3 -B ch04_reward_shaping/smorl.py --steps 0  # 必须拒绝并返回2
```

序列 NPZ 字段：sequence/next_sequence [N,5]，action/target [N]，整数 item ID 0..11；done [N] 必须0/1；diversity_embedding [12,16] 必须有限、非零且 train/test 一致。单文件以真实 done 边界划分，独立文件无需人为补终止。

## 超参数、输出与检查

公共参数：默认 steps=30（每个阶段30更新，并非总optimizer步数）、samples=256、batch_size=32、seed=42；MLP 默认两层 hidden=32，Adam lr=0.001，梯度范数裁剪10。一般 target tau=0.05；RMTL 按其原文约定 tau=0.8。具体结构以源码构造器为准，专用参数为 `--rl-weight 0.1 --reward-action predicted`。

末行 JSON 的 metrics 来自本次实际训练和 heldout 评估：hit_at_5、ndcg_at_5、diversity、novelty、supervised_ce、scalarized_td、total_loss。 training.parameter_delta 是本次模型参数的实际 L2 变化之和，必须正且有限。多阶段 training.steps 表示配置循环次数，不冒称总更新次数或收敛。checkpoint 保存 citation、seed、config 和模型 state_dict；恢复模型需按源码类与 config 构造、load_state_dict，不提供虚构的独立评估 CLI。

`test_papers.py` 检查关键数学关系、冻结/梯度路径和异常输入；`verify_all.py` 运行清单的正常/边界命令并核验实际 JSON。自动通过仅证明这些执行路径有效，不能替代语义审阅、真实数据验证与原始实验评估。

## 与原论文的差异与未实现项

- [MOCK] catalog=12/history=5，固定随机 diversity embedding 替代原文单独预训练的 embedding；不声称复现原始 diversity 数值。
- 真实 NPZ 采用独立序列 schema，不能把普通 request NPZ 直接传入；train/test 必须共享同一 catalog 与固定 embedding。
- 默认预测动作和 logged-action 消融含义不同；日志动作模式不应被报告为论文默认设置。
- 权重=[1,0.3,0.3]、embedding16、GRU32、gamma0.95，均是明确教学配置。

## 来源

- 本书 §30.5.1 对应算法、模型图与训练公式。
- [原论文/预印本](https://ar5iv.labs.arxiv.org/html/2110.15097)。
