# TSCAC：独立算法实现

对应本书 §30.3.4，论文：*Two-stage constrained actor-critic for short video recommendation*。引用键 `cai2023two`。

源码 [ch02_rl_fusion/tscac.py](tscac.py)，公共数据/数值函数 [common.py](../common.py)，输入说明 [README.md](../README.md)。默认数据全部为 `[MOCK]`；程序执行训练和独立测试集推理，不能解释为原论文实验复现或真实策略收益。

## 模型与算法对应

一个主策略、三个辅助策略；每个目标有独立 Value 网络。likelihood 模式采用固定标准差 Gaussian。deterministic 模式另训练三个独立辅助 Action-Q 和主 Action-Q，使用冻结辅助策略作为 Anchor。

原文式(2)(4)对应独立 Value TD。式(8)对应辅助 Actor 的 importance*advantage*log likelihood。式(9)对应主 Actor 的 geometric_product(auxiliary_density)/behavior_density*exp(advantage/sum_dual) 加权似然。geometric_log_density = sum dual_i/sum_dual*log pi_aux_i。式(10)确定性目标 = product_i h(aux_action_i,main_action)^dual_i * Q_main(s,main_action)，h=sum exp(-(a-b)^2/2)。

## 完整训练与推理顺序

1. Stage 1：按每个辅助反馈独立训练策略；likelihood 使用修正优势梯度，deterministic 使用对应独立 Q 的策略梯度。
2. 冻结 Stage 1 的辅助策略作为 Anchors；主 Value 与 Action-Q 按主反馈训练。
3. Stage 2：likelihood 投影几何密度/优势构造的目标策略，并加显式 KL 罚项；deterministic 最大化相似度乘主 Q。
4. KL 乘子通过非负投影更新，记录实际 violation，不把有限训练解释为满足约束。
5. 测试集使用主策略均值/确定性动作融合排序；两个分支均有独立真实运行命令。

## 输入与运行

Python 3.10+；先安装根目录 requirements.txt。

```bash
python3 -B ch02_rl_fusion/tscac.py --steps 30 --actor-mode likelihood --kl-limit 0.2
python3 -B ch02_rl_fusion/tscac.py --steps 30 --seed 7 --checkpoint /tmp/tscac-seed7.pt
python3 -B ch02_rl_fusion/tscac.py --steps 30 --data /path/train.npz --test-data /path/test.npz
python3 -B ch02_rl_fusion/tscac.py --steps 0  # 必须拒绝并返回2
```

请求 NPZ 使用根 README 的严格 Requests schema；所有时间相关字段由上游日志预处理提供。普通训练不将未曝光候选标签当成负反馈。单文件按真实 done 边界切分；独立 train/test 文件需要上游保证用户/时间划分及 successor 一致性。
额外分支：`python3 -B ch02_rl_fusion/tscac.py --steps 30 --actor-mode deterministic`。

## 超参数、输出与检查

公共参数：默认 steps=30（每个阶段30更新，并非总optimizer步数）、samples=256、batch_size=32、seed=42；MLP 默认两层 hidden=32，Adam lr=0.001，梯度范数裁剪10。一般 target tau=0.05；RMTL 按其原文约定 tau=0.8。具体结构以源码构造器为准，专用参数为 `--actor-mode likelihood --kl-limit 0.2`。

末行 JSON 的 metrics 来自本次实际训练和 heldout 评估：value_loss、main_q_loss、actor_loss、max_auxiliary_kl、kl_violation、dual_mean、四任务 NDCG。 training.parameter_delta 是本次模型参数的实际 L2 变化之和，必须正且有限。多阶段 training.steps 表示配置循环次数，不冒称总更新次数或收敛。checkpoint 保存 citation、seed、config 和模型 state_dict；恢复模型需按源码类与 config 构造、load_state_dict，不提供虚构的独立评估 CLI。

`test_papers.py` 检查关键数学关系、冻结/梯度路径和异常输入；`verify_all.py` 运行清单的正常/边界命令并核验实际 JSON。自动通过仅证明这些执行路径有效，不能替代语义审阅、真实数据验证与原始实验评估。

## 与原论文的差异与未实现项

- 连续 4 维融合动作对应原文工业确定性扩展；不是 KuaiRand 离散 video-ID 离线实验。
- likelihood 的 Gaussian std=0.1、[MOCK] behavior std=0.15、importance clipping，以及显式 KL/动态双变量都是教学适配。
- 各目标暂用相同 gamma=0.95；session_end 作为 session MDP 的终止。
- KL 接近只提供策略限制诊断；不能声称原始累计收益下界或有限步 KL 可行性已被保证。

## 来源

- 本书 §30.3.4 对应算法、模型图与训练公式。
- [原论文/预印本](https://ar5iv.labs.arxiv.org/html/2302.01680)。
