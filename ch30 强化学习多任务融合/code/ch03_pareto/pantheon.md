# Pantheon：独立算法实现

对应本书 §30.4.3，论文：*Pantheon: Personalized multi-objective ensemble sort via iterative pareto policy optimization*。引用键 `cao2025pantheon`。

源码 [ch03_pareto/pantheon.py](pantheon.py)，公共数据/数值函数 [common.py](../common.py)，输入说明 [README.md](../README.md)。默认数据全部为 `[MOCK]`；程序执行训练和独立测试集推理，不能解释为原论文实验复现或真实策略收益。

## 模型与算法对应

MMoE 训练任务表示与独立任务预估 Tower。EnsembleEncoder 拼接各任务 Tower embedding 和独立 extra feature embedding，再由融合 MLP 输出分数。上游表示 detach；IPPO 维护 baseline/reference 两个融合模型。

Fusion Loss=weighted observed BCE。各任务 GAUC 按已记录 user-trajectory 分组，正负分数 tie 记0.5。只有 reference 的所有任务 GAUC 严格高于 baseline 才替换 baseline；否则选择 base-reference 差距最大的任务，将其权重增加 delta=0.1/K。Calibration=(score-current_mean)/current_std*base_std+base_mean。

## 完整训练与推理顺序

1. 将训练数据再划分 fit/adapt；在 fit 上训练 MMoE。
2. 冻结 MMoE，reference 只更新融合与 extra encoder；每轮用 adapt GAUC 作 IPPO 判定。
3. 保留 baseline snapshot；采用严格全任务改善规则而不是平均指标改善。
4. 只用 adapt 拟合 current/base score moments，避免测试集泄漏。
5. 在独立测试集输出校准分数、NDCG 和按任务 GAUC，保存每轮接受/增权决定。

## 输入与运行

Python 3.10+；先安装根目录 requirements.txt。

```bash
python3 -B ch03_pareto/pantheon.py --steps 30 --rounds 3
python3 -B ch03_pareto/pantheon.py --steps 30 --seed 7 --checkpoint /tmp/pantheon-seed7.pt
python3 -B ch03_pareto/pantheon.py --steps 30 --data /path/train.npz --test-data /path/test.npz
python3 -B ch03_pareto/pantheon.py --steps 0  # 必须拒绝并返回2
```

请求 NPZ 使用根 README 的严格 Requests schema；所有时间相关字段由上游日志预处理提供。普通训练不将未曝光候选标签当成负反馈。单文件按真实 done 边界切分；独立 train/test 文件需要上游保证用户/时间划分及 successor 一致性。

## 超参数、输出与检查

公共参数：默认 steps=30（每个阶段30更新，并非总optimizer步数）、samples=256、batch_size=32、seed=42；MLP 默认两层 hidden=32，Adam lr=0.001，梯度范数裁剪10。一般 target tau=0.05；RMTL 按其原文约定 tau=0.8。具体结构以源码构造器为准，专用参数为 `--rounds 3`。

末行 JSON 的 metrics 来自本次实际训练和 heldout 评估：base_bce、fusion_bce、accepted_rounds、score_mean/std、gauc_task_0..3、ndcg_task_0..3。 training.parameter_delta 是本次模型参数的实际 L2 变化之和，必须正且有限。多阶段 training.steps 表示配置循环次数，不冒称总更新次数或收敛。checkpoint 保存 citation、seed、config 和模型 state_dict；恢复模型需按源码类与 config 构造、load_state_dict，不提供虚构的独立评估 CLI。

`test_papers.py` 检查关键数学关系、冻结/梯度路径和异常输入；`verify_all.py` 运行清单的正常/边界命令并核验实际 JSON。自动通过仅证明这些执行路径有效，不能替代语义审阅、真实数据验证与原始实验评估。

## 与原论文的差异与未实现项

- 小型单层 MMoE、4 任务、CPU minibatch 替代工业流式任务表示；没有生产 embedding 服务。
- fit/adapt 的监督请求按时间顺序切分，不训练跨切分 RL transition；GAUC 使用 done 给出的轨迹组。
- 矩校准是正仿射分数变换，通常保持候选排序，不能把它解释为新的排序增益。
- 没有声称有限 IPPO 轮数已经到达 Pareto front；测试不复用 adapt 作为最终评估。

## 来源

- 本书 §30.4.3 对应算法、模型图与训练公式。
- [原论文/预印本](https://ar5iv.labs.arxiv.org/html/2505.13894)。
