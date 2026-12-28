# BatchRL-MTF：独立算法实现

对应本书 §30.3.1，论文：*Multi-task fusion via reinforcement learning for long-term user satisfaction in recommender systems*。引用键 `zhang2022multi`。

源码 [ch02_rl_fusion/batchrl_mtf.py](batchrl_mtf.py)，公共数据/数值函数 [common.py](../common.py)，输入说明 [README.md](../README.md)。默认数据全部为 `[MOCK]`；程序执行训练和独立测试集推理，不能解释为原论文实验复现或真实策略收益。

## 模型与算法对应

ConditionalVAE 编码状态与日志动作，输出高斯潜变量均值/方差；Decoder 重建 4 维动作。Perturbation 输出有界局部扰动。两套独立 Critic 评估状态动作。上游 PLE 使用两个共享专家、每任务一个私有专家、门控和独立 Tower。

CVAE Loss = MSE(reconstructed_action, logged_action) + 0.5 KL(q(z|s,a)||N(0,I))。扰动动作 clamp(a + rho*tanh(net(s,a)), 0.001, 0.999)。TD target = scalar_reward + 0.95*(1-done)*max_candidate min(Q1_target,Q2_target)。Actor Loss = -mean Q1(s,perturb(s,decoded_action))。融合排序分数 = sum_k action_k*log(score_k+0.01)。

## 完整训练与推理顺序

1. 以 observed 掩码训练上游 PLE 的多任务 BCE；这一步作为上游模型诊断，不替换 replay 已记录的历史分数。
2. 训练 CVAE 重建日志动作及潜变量正则。
3. 从目标 CVAE/扰动器产生 10 个候选，用双 Q 的较小值构建保守 TD target，更新两个 Critic。
4. 固定 CVAE 采样结果，通过 Q 对扰动网络求确定性策略梯度；软更新所有目标网络。
5. 独立测试集上重新生成候选动作、选择保守 Q 最大者并进行全候选排序；展示一半随机、一半局部噪声的探索分组。

## 输入与运行

Python 3.10+；先安装根目录 requirements.txt。

```bash
python3 -B ch02_rl_fusion/batchrl_mtf.py --steps 30 --rho 0.05
python3 -B ch02_rl_fusion/batchrl_mtf.py --steps 30 --seed 7 --checkpoint /tmp/batchrl_mtf-seed7.pt
python3 -B ch02_rl_fusion/batchrl_mtf.py --steps 30 --data /path/train.npz --test-data /path/test.npz
python3 -B ch02_rl_fusion/batchrl_mtf.py --steps 0  # 必须拒绝并返回2
```

请求 NPZ 使用根 README 的严格 Requests schema；所有时间相关字段由上游日志预处理提供。普通训练不将未曝光候选标签当成负反馈。单文件按真实 done 边界切分；独立 train/test 文件需要上游保证用户/时间划分及 successor 一致性。

## 超参数、输出与检查

公共参数：默认 steps=30（每个阶段30更新，并非总optimizer步数）、samples=256、batch_size=32、seed=42；MLP 默认两层 hidden=32，Adam lr=0.001，梯度范数裁剪10。一般 target tau=0.05；RMTL 按其原文约定 tau=0.8。具体结构以源码构造器为准，专用参数为 `--rho 0.05`。

末行 JSON 的 metrics 来自本次实际训练和 heldout 评估：vae_loss、critic_loss、actor_loss、ple_bce、mean_q、四任务 observed-only NDCG、exploration_mean_shift。 training.parameter_delta 是本次模型参数的实际 L2 变化之和，必须正且有限。多阶段 training.steps 表示配置循环次数，不冒称总更新次数或收敛。checkpoint 保存 citation、seed、config 和模型 state_dict；恢复模型需按源码类与 config 构造、load_state_dict，不提供虚构的独立评估 CLI。

`test_papers.py` 检查关键数学关系、冻结/梯度路径和异常输入；`verify_all.py` 运行清单的正常/边界命令并核验实际 JSON。自动通过仅证明这些执行路径有效，不能替代语义审阅、真实数据验证与原始实验评估。

## 与原论文的差异与未实现项

- 使用 [MOCK] 全反馈请求，压缩历史为 8 维状态；没有原始生产日志及原论文实验结果。
- 采用严格 min twin-Q 的保守目标；未逐项重建原文所有 min/max 混合系数和探索流量实验。
- CVAE latent=8，MLP hidden=32，候选数=10；PLE 是单层小模型。
- PLE 预估训练与历史 replay 分数分离；没有线上采集、服务接入或周期性全量重训。

## 来源

- 本书 §30.3.1 对应算法、模型图与训练公式。
- [原论文/预印本](https://ar5iv.labs.arxiv.org/html/2208.04560)。
