# RMTL：独立算法实现

对应本书 §30.3.2，论文：*Multi-task recommendations with reinforcement learning*。引用键 `liu2023multi`。

源码 [ch02_rl_fusion/rmtl.py](rmtl.py)，公共数据/数值函数 [common.py](../common.py)，输入说明 [README.md](../README.md)。默认数据全部为 `[MOCK]`；程序执行训练和独立测试集推理，不能解释为原论文实验复现或真实策略收益。

## 模型与算法对应

PredictionActor 将状态与当前日志 item 的 16 维特征编码为共享表示，两个独立 Tower 输出 CTR/CTCVR。TaskCritics 使用独立编码器和每任务 Q Head，输入对应任务的预测动作；输出 -softplus 保证 Q 非正。

reward_k = y_k*log(a_k)+(1-y_k)*log(1-a_k) = -BCE。target_k = reward_k + 0.95*(1-session_end)*Q_target(next_features,actor_target(next_features))。Critic 用逐样本 TD MSE。动态权重 omega_k = 1-lambda*Q_k；监督 Loss = mean sum_k omega_k*BCE(actor_k,y_k)。另以 -mean Q_target(s,actor(s)) 更新 Actor。

## 完整训练与推理顺序

1. 先用两任务 BCE 预训练 Actor，将其预测作为固定 replay 动作并计算负 BCE 奖励。
2. 冻结 Actor，在初始阶段拟合两个 Critic；使用目标网络降低更新抖动。
3. 每次交替执行 Critic TD、Actor 的 Q 梯度更新、动态加权监督 BCE 更新。
4. 按原文 beta=0.2 的约定，以 tau=0.8 更新目标网络；session_end 截断本方法的 session MDP。
5. 测试集上独立计算预测 BCE；Q 和动态权重仅是训练诊断，推理直接调用 PredictionActor。

## 输入与运行

Python 3.10+；先安装根目录 requirements.txt。

```bash
python3 -B ch02_rl_fusion/rmtl.py --steps 30 --weight-scale 0.7
python3 -B ch02_rl_fusion/rmtl.py --steps 30 --seed 7 --checkpoint /tmp/rmtl-seed7.pt
python3 -B ch02_rl_fusion/rmtl.py --steps 30 --data /path/train.npz --test-data /path/test.npz
python3 -B ch02_rl_fusion/rmtl.py --steps 0  # 必须拒绝并返回2
```

请求 NPZ 使用根 README 的严格 Requests schema；所有时间相关字段由上游日志预处理提供。普通训练不将未曝光候选标签当成负反馈。单文件按真实 done 边界切分；独立 train/test 文件需要上游保证用户/时间划分及 successor 一致性。
额外必需字段：next_selected_item [N,8]；preparer 可从明确 successor 生成。

## 超参数、输出与检查

公共参数：默认 steps=30（每个阶段30更新，并非总optimizer步数）、samples=256、batch_size=32、seed=42；MLP 默认两层 hidden=32，Adam lr=0.001，梯度范数裁剪10。一般 target tau=0.05；RMTL 按其原文约定 tau=0.8。具体结构以源码构造器为准，专用参数为 `--weight-scale 0.7`。

末行 JSON 的 metrics 来自本次实际训练和 heldout 评估：heldout_bce、pretrain_bce、critic_loss、dynamic_bce、policy_loss、weight_min/max、reward_max。 training.parameter_delta 是本次模型参数的实际 L2 变化之和，必须正且有限。多阶段 training.steps 表示配置循环次数，不冒称总更新次数或收敛。checkpoint 保存 citation、seed、config 和模型 state_dict；恢复模型需按源码类与 config 构造、load_state_dict，不提供虚构的独立评估 CLI。

`test_papers.py` 检查关键数学关系、冻结/梯度路径和异常输入；`verify_all.py` 运行清单的正常/边界命令并核验实际 JSON。自动通过仅证明这些执行路径有效，不能替代语义审阅、真实数据验证与原始实验评估。

## 与原论文的差异与未实现项

- 采用 Shared-Bottom 双 Tower 实例，不声称重现 ESMM/MMoE/PLE 三种骨干的全部实验。
- 原文部分平均 TD 梯度/Actor 符号写法存在歧义；采用稳定逐样本 TD MSE 和最大化 Q 的梯度下降目标。
- 以 -softplus 替代原实现 -ReLU，保持非正 Q 并避免负半轴死梯度。
- 预训练/冻结拟合均有明确步数预算，不能把固定步数称为 Critic 已收敛；默认 lambda=0.7。
- 真实数据必须提供 next_selected_item [N,8]；不能通过跨用户滚动数组猜测下一 item。

## 来源

- 本书 §30.3.2 对应算法、模型图与训练公式。
- [原论文/预印本](https://ar5iv.labs.arxiv.org/html/2302.03328)。
- [作者实现仓库](https://github.com/Applied-Machine-Learning-Lab/RMTL)：原文给出的来源；本目录是独立 PyTorch 教学实现，不是直接复制该仓库。
