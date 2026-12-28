# ch30 强化学习多任务融合 — 代码示例

本目录为本书第30章的**逐论文算法实现**，覆盖全部10篇深入讲解论文及24个编号标题。每篇有独立模型、训练/优化、推理评估和说明文件；共用数据工具与基础机制仍保留。完整对应见 [paper-coverage.json](paper-coverage.json)，英文说明见 [README.en.md](README.en.md)。

默认实验全部使用 **[MOCK] 合成数据**。代码用于检查算法构成和训练路径；尚未复现原论文的原始实验指标，也没有接入线上推荐系统。网络、候选数量、训练预算及公式歧义的处理分别写在每篇说明中；自动运行通过不能作为原论文等价性的证据。

## 目录结构

```text
code/
├── ch01_reward_critic/  奖励与独立 Critic 基础（§30.1.1、30.2.2–30.2.3）
│   ├── reward_mdp.py  §30.1.1、30.2.3：奖励尺度、延迟归因、跨 Session 折扣与终止掩码
│   └── multi_critic.py  §30.2.2：独立 Critic、标量化与投影约束优化
├── ch02_rl_fusion/  强化学习融合模型（§30.3）
│   ├── batchrl_mtf.py  §30.3.1 BatchRL-MTF：条件动作 VAE、BCQ 扰动、双 Q 与混合探索
│   ├── batchrl_mtf.md  batchrl_mtf 逐论文算法对应、来源与复现差异
│   ├── rmtl.py  §30.3.2 RMTL：Session 回放、双任务 Actor、负 BCE Critic 与动态损失权重
│   ├── rmtl.md  rmtl 逐论文算法对应、来源与复现差异
│   ├── rlur.py  §30.3.3 RLUR：活跃度策略、成熟回访标签、独立留存 Critic 与 RND
│   ├── rlur.md  rlur 逐论文算法对应、来源与复现差异
│   ├── tscac.py  §30.3.4 TSCAC：两阶段辅助策略、独立 Critic、几何密度投影与确定性锚点
│   ├── tscac.md  tscac 逐论文算法对应、来源与复现差异
│   ├── xmtf.py  §30.3.5 xMTF：状态条件单调融合、低维外层 RL 与排序蒸馏
│   └── xmtf.md  xmtf 逐论文算法对应、来源与复现差异
├── ch03_pareto/  Pareto 优化与策略改进（§30.4）
│   ├── pareto_group.py  §30.4.1：最小范数梯度、Dirichlet 采样与基础组相对更新
│   ├── paperec.py  §30.4.2 PAPERec：列表条件 Actor、多目标网络、逐请求梯度奖励与序列推理
│   ├── paperec.md  paperec 逐论文算法对应、来源与复现差异
│   ├── pantheon.py  §30.4.3 Pantheon：冻结 MMoE 表示、全目标 IPPO 接受与训练统计校准
│   └── pantheon.md  pantheon 逐论文算法对应、来源与复现差异
├── ch04_reward_shaping/  基于策略优化的个性化融合（§30.5）
│   ├── smorl.py  §30.5.1 SMORL：GRU 序列推荐、监督预测头与准确性/多样性/新颖性 Q 正则
│   ├── smorl.md  smorl 逐论文算法对应、来源与复现差异
│   ├── grade.py  §30.5.2 GRADE：LambdaLoss 初始化、连续 Dirichlet 探索与组相对策略更新
│   └── grade.md  grade 逐论文算法对应、来源与复现差异
├── ch05_joint_optimization/  多阶段强化学习融合（§30.6）
│   ├── unex_rl.py  §30.6.1 UNEX-RL：级联观测重建、全局 Critic、下游梯度消融与类别分位奖励
│   └── unex_rl.md  unex_rl 逐论文算法对应、来源与复现差异
├── common.py  请求张量、NPZ 输入、[MOCK] 日志、目标网络、NDCG 与 LambdaLoss
├── prepare_data.py  显式终止与后继的 JSONL 预处理，拒绝截尾数据和覆盖输出
├── verify_all.py  临时副本逐论文正常/边界运行、真实 JSON 核验与单元测试
├── test_papers.py  逐论文数学关系、梯度隔离、冻结路径和输入校验
├── test_mechanisms.py  基础机制的终止、归因守恒、可行性与共同下降检查
├── requirements.txt  Python 依赖
├── paper-coverage.json  逐小节、逐论文与可运行命令映射
├── code-descriptions.en.json  英文源码说明与中文目录摘要
├── code-migrations.json  已审阅的旧公开路径迁移摘要
├── README.en.md  英文运行与输入说明
└── verification.md  历史结果和本轮目录迁移验证记录
```

目录编号是代码阅读顺序，真实正文位置以目录说明和下面的对应表为准。公共数据、预处理与验证工具放在根目录；论文说明与模型放在同一主题目录。所有命令从 `code/` 执行。

## 快速运行

```bash
python3 -m venv /tmp/ch30-venv
source /tmp/ch30-venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -B ch02_rl_fusion/batchrl_mtf.py --steps 30
python3 -B verify_all.py --report /tmp/ch30-verification.json
python3 -B -m unittest discover -s . -p 'test*.py'
```

Python 3.10+、NumPy 1.24+、PyTorch 2.2+，CPU 即可运行。不下载数据、模型或调用外部服务。进入本 code 目录后执行命令；逐论文脚本不依赖私有书稿或仓库根目录。

## 正文与实现对应

| 文件 | 小节/方法与实现 | 详细说明 |
|---|---|---|
| `ch02_rl_fusion/batchrl_mtf.py` | §30.3.1 BatchRL-MTF：条件动作 VAE、BCQ 扰动、双 Q 与混合探索 | [BatchRL-MTF](ch02_rl_fusion/batchrl_mtf.md) |
| `ch02_rl_fusion/rmtl.py` | §30.3.2 RMTL：Session 回放、双任务 Actor、负 BCE Critic 与动态损失权重 | [RMTL](ch02_rl_fusion/rmtl.md) |
| `ch02_rl_fusion/rlur.py` | §30.3.3 RLUR：活跃度策略、成熟回访标签、独立留存 Critic 与 RND | [RLUR](ch02_rl_fusion/rlur.md) |
| `ch02_rl_fusion/tscac.py` | §30.3.4 TSCAC：两阶段辅助策略、独立 Critic、几何密度投影与确定性锚点 | [TSCAC](ch02_rl_fusion/tscac.md) |
| `ch02_rl_fusion/xmtf.py` | §30.3.5 xMTF：状态条件单调融合、低维外层 RL 与排序蒸馏 | [xMTF](ch02_rl_fusion/xmtf.md) |
| `ch03_pareto/paperec.py` | §30.4.2 PAPERec：列表条件 Actor、多目标网络、逐请求梯度奖励与序列推理 | [PAPERec](ch03_pareto/paperec.md) |
| `ch03_pareto/pantheon.py` | §30.4.3 Pantheon：冻结 MMoE 表示、全目标 IPPO 接受与训练统计校准 | [Pantheon](ch03_pareto/pantheon.md) |
| `ch04_reward_shaping/smorl.py` | §30.5.1 SMORL：GRU 序列推荐、监督预测头与准确性/多样性/新颖性 Q 正则 | [SMORL](ch04_reward_shaping/smorl.md) |
| `ch04_reward_shaping/grade.py` | §30.5.2 GRADE：LambdaLoss 初始化、连续 Dirichlet 探索与组相对策略更新 | [GRADE](ch04_reward_shaping/grade.md) |
| `ch05_joint_optimization/unex_rl.py` | §30.6.1 UNEX-RL：级联观测重建、全局 Critic、下游梯度消融与类别分位奖励 | [UNEX-RL](ch05_joint_optimization/unex_rl.md) |

每个脚本都先训练，再在独立 heldout 数据上推理/评估，末行返回实际 JSON。普通参数：`--steps 30 --samples 256 --batch-size 32 --seed 42`；`--steps` 表示每个阶段的循环次数，多阶段总 optimizer 更新更多。增加步数可以扩展训练预算，不能据此声称收敛。

```bash
python3 -B ch02_rl_fusion/rmtl.py --steps 30 --weight-scale 0.7
python3 -B ch02_rl_fusion/rlur.py --steps 30 --regularization 0.1
python3 -B ch02_rl_fusion/tscac.py --steps 30 --actor-mode likelihood
python3 -B ch02_rl_fusion/tscac.py --steps 30 --actor-mode deterministic
python3 -B ch02_rl_fusion/xmtf.py --steps 30 --mono-weight 0.5
python3 -B ch03_pareto/paperec.py --steps 30 --list-length 5
python3 -B ch03_pareto/pantheon.py --steps 30 --rounds 3
python3 -B ch04_reward_shaping/smorl.py --steps 30 --reward-action predicted
python3 -B ch04_reward_shaping/smorl.py --steps 30 --reward-action logged
python3 -B ch04_reward_shaping/grade.py --steps 30 --group-size 20 --period 20
python3 -B ch05_joint_optimization/unex_rl.py --steps 30
python3 -B ch05_joint_optimization/unex_rl.py --steps 30 --stop-gradient
```

GRADE 默认浓度周期50000；这里缩短到20只为验收时跨过浓度变化，不是原始完整训练配置。旧 `ch03_pareto/pareto_group.py` 的离散 toy 更新只是基础辅助，不能代替 GRADE 的连续 Dirichlet 密度优化。

## 数据与预处理

`common.py` 定义不可缺字段的 Requests schema。默认维度 state=8、candidate=12、task=4、item_feature=8、history=5；扩展维度需同步修改模型与数据契约。真实数据使用无 pickle 的 NPZ，所有数值必须有限：

| 字段 | Shape | 含义/校验 |
|---|---|---|
| state / next_state | [N,8] | 当前/后继请求状态；next_state 必须来自明确后继 |
| scores | [N,12,4] | 已记录预估值，严格在(0,1) |
| labels | [N,12,4] | 各任务候选反馈，在[0,1]；只按 observed 使用 |
| observed | [N,12,4] | 0/1曝光可观测掩码，不补未曝光负样本 |
| items | [N,12,8] | 当前候选特征 |
| history | [N,5,8] | 历史特征 |
| action | [N,4] | 日志融合动作，严格在(0,1)；RMTL另构造预测动作 |
| feedback | [N,4] | 日志动作产生的请求级反馈；任务语义须与方法对齐 |
| done | [N] | 0/1真实轨迹终止，不能由文件结束推断 |
| session_end / mature | [N] | 0/1 Session结束、回访标签成熟度 |
| gap | [N] | 非负回访间隔，归一化仅拟合训练集 |
| activity | [N] | 活跃度组0/1整数 |
| chosen | [N] | 日志选择item的0..11整数；该item所有任务需可观测 |

单文件 `--data logs.npz` 沿显式 done 边界切分；独立 `--data train.npz --test-data test.npz` 使用上游预划分文件。上游须保证按用户/时间隔离、状态与后继一致、任务/模型版本一致，不能用相邻行冒充跨用户后继。

RMTL 额外需要 `next_selected_item [N,8]`；UNEX-RL 需要 `next_scores [N,12,4]`、`stage_actions [N,stages,4]`、`stage_reward [N]`、`cqr_category [N]`。preparer 生成明确后继的前两种上下文，联合阶段动作/reward/category 必须来自真实日志；缺少时拒绝执行。

SMORL 使用不同的 item-ID 序列 NPZ：`sequence/next_sequence [N,5]`、`action/target/done [N]`、`diversity_embedding [12,16]`。ID 必须为0..11整数，done必须0/1，固定 diversity embedding 在训练和测试一致。它不接受普通 Requests NPZ。

PAPERec 训练 slate 的任务0/2至少有 list_length 个已观测候选；未达要求拒绝。普通 request 演示的任务轴是可交换教学代理：RMTL取labels0/1作CTR/CTCVR，PAPERec取0/2作click/离散watch，TSCAC取feedback0作连续watch主目标；真实数据必须按方法预处理，不能把合成代理解释为统一的业务标签。

```bash
python3 -B prepare_data.py --mock --samples 256 --output /tmp/ch30-train.npz
python3 -B prepare_data.py --input /path/requests.jsonl --output /path/new-logs.npz
python3 -B ch02_rl_fusion/rmtl.py --data /path/train.npz --test-data /path/test.npz --steps 30
```

JSONL 每行包含 `user_id/session_id/timestamp/terminated` 与上表除自动后继字段外的请求数据；`terminated` 必须显式 boolean，可提供 `return_mature`。按 user/timestamp 排序，非终止样本必须有同用户严格更晚的后继；不完整尾部拒绝。`next_state/done/session_end/mature/gap/next_selected_item/next_scores` 由preparer构造。输出已存在时拒绝覆盖。NPZ也可由上游直接生成。

## 基础机制与验证文件

| 文件 | 作用 |
|---|---|
| common.py | 严格请求张量、NPZ输入、[MOCK]日志、目标网络、NDCG与LambdaLoss |
| prepare_data.py | 显式终止/后继的JSONL预处理，拒绝截尾数据与覆盖输出 |
| `ch01_reward_critic/reward_mdp.py` | §30.1.1、30.2.3：奖励尺度、延迟归因、跨 Session 折扣与终止掩码 | 基础：Reward尺度、延迟归因、跨Session折扣与终止掩码 |
| `ch01_reward_critic/multi_critic.py` | §30.2.2：独立 Critic、标量化与投影约束优化 | 基础：独立表格Critic、标量化、有限策略约束与投影双变量 |
| `ch03_pareto/pareto_group.py` | §30.4.1：最小范数梯度、Dirichlet 采样与基础组相对更新 | 基础：最小范数梯度协调、Dirichlet采样与离散组相对更新 |
| test_papers.py | 逐论文数学关系、梯度/冻结路径、数据校验与边界测试 |
| test_mechanisms.py | 基础机制的终止、归因、可行性与共同下降测试 |
| verify_all.py | 在临时目录执行全部论文正常/边界分支、真实JSON核验与单元测试 |

§30.1.1、30.2.3对应Reward/MDP基础；§30.2.2对应独立Critic与标量化；§30.4.1对应Pareto梯度协调。概述章节由子节论文实现承担，§30.7工业讨论和§30.8小结明确按discussion说明，不伪造业务集成。重复引用映射到全部出现小节。

`paper-coverage.json` 包含每个标题与引用的精确对应、各论文四类源码角色、差异、正常和拒绝命令。`verify_all.py` 在临时代码副本中执行当前代码，核验有限metrics、正训练步数及正parameter_delta，随后运行数学/梯度测试；不复用旧成功报告。每条论文命令最多120秒。

`--checkpoint /tmp/model.pt` 可保存本次config和模型state_dict；按对应模型类/配置恢复，不包含独立推理CLI。目标网络、归一化器和训练统计的恢复应按具体方法补齐后用于后续实验；目前checkpoint仅用于模型参数检查，不承诺完整断点续训或真实部署。

## 输入与观察量

逐论文入口输出当前训练的末行 JSON：`metrics` 是独立留出数据上的有限评估量，`training.steps` 与 `training.parameter_delta` 表示实际更新；基础脚本输出终止掩码、标量化/约束或共同下降诊断。默认均为 `[MOCK]`，这些量只用于检查运行路径，不用于论文效果排名。

## 验证与复现边界

每篇说明列出公式对应、训练顺序和未实现项。xMTF/PAPERec的ACM原始全文抓取失败，算法以本书对应节为依据，来源保留DOI；其余可获取预印本用于交叉核对。不声称已审查所有作者源码。

重点检查：负BCE与Q符号、RLUR回访成熟度/跨Session折扣、TSCAC辅助Anchor与KL残差、xMTF单调loss与外层导数、PAPERec当前模型逐请求梯度、Pantheon全部目标严格改善、SMORL共同next action、GRADE真实连续密度与固定old policy样本、UNEX从root重建下游和明确SG路径。

当前工程选择是有界CPU教学运行：Adam、梯度裁剪、有限超时、明确输入拒绝和JSON诊断。真实数据集、原论文完整超参数、行为策略密度、业务奖励与原始指标仍需实验侧提供；代码不替代生产容量/延迟评估或因果OPE。所有默认数据标记[MOCK]。

本次本地运行记录见 [verification.md](verification.md)：13条正常分支、10条拒绝分支、最终源码45项测试，以及逐篇参数变化和评估诊断。
