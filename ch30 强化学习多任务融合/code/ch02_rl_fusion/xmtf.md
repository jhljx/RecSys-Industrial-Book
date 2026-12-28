# xMTF：独立算法实现

对应本书 §30.3.5，论文：*xmtf: A formula-free model for reinforcement-learning-based multi-task fusion in recommender systems*。引用键 `cao2025xmtf`。

源码 [ch02_rl_fusion/xmtf.py](xmtf.py)，公共数据/数值函数 [common.py](../common.py)，输入说明 [README.md](../README.md)。默认数据全部为 `[MOCK]`；程序执行训练和独立测试集推理，不能解释为原论文实验复现或真实策略收益。

## 模型与算法对应

四个状态条件 MFC 分别转换每任务预估值。低维外层 Actor 输出四个非负多项式系数；Critic 估计融合动作长期价值。通过 TSH 将外层策略的候选排序迁移到高维 MFC。

MFC_k(s,p_k)=sigmoid(MLP_k([s,p_k]))。内层 monotonic penalty=mean ReLU(q_i-q_j) over p_i<p_j。外层 transformation q*(1+a*q)，导数 1+2*a*q>0。Critic TD 和 DDPG 更新外层策略。迁移 Loss=pairwise softplus(student_i-student_j) 对 teacher_i<teacher_j 的关系，teacher 必须 detach。

## 完整训练与推理顺序

1. 以 observed-only LambdaLoss 和单调性惩罚对 MFC 做监督初始化。
2. TSH 阶段一固定内层表示，用 TD Critic 更新低维外层 Actor。
3. TSH 阶段二固定外层 Teacher 排序，用排序迁移与单调惩罚训练内层 MFC。
4. 软更新外层目标 Actor/Critic；Teacher 不参与学生梯度。
5. 推理同时使用 MFC 和外层 transformation 输出候选分数，评估 observed NDCG 和单调性残差。

## 输入与运行

Python 3.10+；先安装根目录 requirements.txt。

```bash
python3 -B ch02_rl_fusion/xmtf.py --steps 30 --mono-weight 0.5
python3 -B ch02_rl_fusion/xmtf.py --steps 30 --seed 7 --checkpoint /tmp/xmtf-seed7.pt
python3 -B ch02_rl_fusion/xmtf.py --steps 30 --data /path/train.npz --test-data /path/test.npz
python3 -B ch02_rl_fusion/xmtf.py --steps 0  # 必须拒绝并返回2
```

请求 NPZ 使用根 README 的严格 Requests schema；所有时间相关字段由上游日志预处理提供。普通训练不将未曝光候选标签当成负反馈。单文件按真实 done 边界切分；独立 train/test 文件需要上游保证用户/时间划分及 successor 一致性。

## 超参数、输出与检查

公共参数：默认 steps=30（每个阶段30更新，并非总optimizer步数）、samples=256、batch_size=32、seed=42；MLP 默认两层 hidden=32，Adam lr=0.001，梯度范数裁剪10。一般 target tau=0.05；RMTL 按其原文约定 tau=0.8。具体结构以源码构造器为准，专用参数为 `--mono-weight 0.5`。

末行 JSON 的 metrics 来自本次实际训练和 heldout 评估：critic_loss、actor_loss、transfer_loss、monotonic_penalty、outer_min_derivative、四任务 NDCG。 training.parameter_delta 是本次模型参数的实际 L2 变化之和，必须正且有限。多阶段 training.steps 表示配置循环次数，不冒称总更新次数或收敛。checkpoint 保存 citation、seed、config 和模型 state_dict；恢复模型需按源码类与 config 构造、load_state_dict，不提供虚构的独立评估 CLI。

`test_papers.py` 检查关键数学关系、冻结/梯度路径和异常输入；`verify_all.py` 运行清单的正常/边界命令并核验实际 JSON。自动通过仅证明这些执行路径有效，不能替代语义审阅、真实数据验证与原始实验评估。

## 与原论文的差异与未实现项

- 原论文 ACM 全文抓取失败；核心组件按本书该节展开实现，保留 DOI 供对照，未声称官方代码等价。
- 内层 MLP 单调性由 loss 鼓励，有限 penalty 不代表全局单调保证；外层导数保证仅适用于这里的非负多项式。
- 固定日志预估值、压缩状态、4 维动作、MLP hidden=32；没有复现生产训练调度、线上模型或论文全套消融。

## 来源

- 本书 §30.3.5 对应算法、模型图与训练公式。
- [原论文/预印本](https://dl.acm.org/doi/10.1145/3696410.3714959)。
