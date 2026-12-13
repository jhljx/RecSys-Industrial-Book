# ch21 多目标与多场景建模 — 代码示例

本目录按第 21 章的五个大节组织，包含 **30 个方法脚本、36 个方法/变体**。各方法的模型类或算法函数在同名脚本中直接定义；根目录共用合成数据、通用层、训练和验证工具。所有特征、ID、场景、行为、候选集与标签均为 `[MOCK]`，小型 PyTorch 示例用于观察方法机制，不是论文完整复现。

本书依据为已校对的中文《第二十一章-多目标与多场景建模》独立 PDF，共 **111 页**。本文和清单中的页码都是该中文 PDF 从 1 开始的页序，不是全书印刷页码，也不是英文 PDF 页码。逐方法输入、机制、简化、运行方式与边界见 [METHODS.md](METHODS.md)，机读映射见 [method_manifest.json](method_manifest.json)。

## 目录结构

```text
code/
├── ch01_multitask/  §21.1 多目标建模
│   ├── snr.py  Hard Concrete重参数化、非零连接概率L0、Trans逐连接矩阵/Aver非归一化和
│   ├── esmm.py  共享输入映射、CTR×CVR、曝光空间CTR/CTCVR损失
│   ├── escm2.py  曝光分母IPS、DR插补加加权残差、插补平方辅助
│   ├── dcmt.py  宽深事实/镜像双塔、双空间SNIPS、L1互补约束、CTR×事实CVR
│   ├── adatt.py  两层任务本地线性融合加所有专家动态门控、可选共享融合单元
│   ├── stem.py  共享/专属Embedding表、全前向/任务专属反向、专属加共享门控输入
│   └── home.py  类别/全局元表示、层次访问掩码、独立BN+Swish、FeaLoRA门控、Self-gate残差
├── ch02_task_relations/  §21.2 任务关系建模
│   ├── dmt.py  三路独立Transformer encoder/target decoder、MMoE、训练偏置Logit与排序效用分离
│   ├── aitm.py  递归前序融合表示、各输入自身Q/K评分、两路Value融合、概率单侧校准
│   ├── resflow.py  逐对应层有向残差、可选最终非正残差Logit
│   └── task_attention.py  MMoE任务塔Token、三头任务轴自注意力、任务专属Logit残差
├── ch03_multiscenario/  §21.3 多场景建模
│   ├── hmoe.py  IMMoE共享专家、场景塔概率堆叠、外域塔停止梯度
│   ├── star.py  PN共享×专属gamma/共享+专属beta、独立域统计、星形逐层参数、辅助Logit
│   ├── aft.py  目标域掩码、跨域Transformer、双级ConvE、离散负例排重、策略奖励、负MMD
│   ├── sass.py  双侧ML-SAT reset/update门、场景偏置融合、跨场景NT-Xent预训练、场景/全局成对微调
│   ├── hierrec.py  显式条件生成全矩阵、场景生成字段多头权重、加权拼接隐式条件、显式后隐式变换
│   ├── mlora.py  共享主干预训练后冻结、逐层BA低秩增量、B零/A高斯初始化
│   ├── multilora.py  两划分缩放/偏置低秩、Query主干/Key低维/Value恒等、组合域DomNorm、阶段冻结
│   └── ads.py  PSRG共享矩阵×私有Sigmoid、PCRG chunk私有查询加共享目标、多头对应位置QK/dA
├── ch04_joint_modeling/  §21.4 多目标与多场景联合建模
│   ├── m2m.py  两序列Transformer、专家视角/任务锚点、场景知识生成元注意力/残差塔参数、Poisson正率
│   ├── aesm2.py  场景后任务专家层、跨身份Softmax、onehot/uniform KL选择、TopK并集、辅助KL
│   ├── hinet.py  共享/专属SEI、由当前场景身份生成SAN、[全局,本域,外域]拼接、域内独立CGC
│   ├── m3oe.py  域Hadamard变换+无关分支、共享/域/任务专家、beta自身与外部平均、alpha二级融合、交替权重优化
│   └── mmfi.py  字段交互强度、场景任务乘积、full/partial/specific三级注意力、一阶二阶共同加权、硬/软稀疏
├── ch05_optimization/  §21.5 多目标优化
│   ├── uncertainty.py  分类exp(-s)L+0.5s、回归0.5exp(-s)L+0.5s
│   ├── gradnorm.py  共享层任务梯度范数、初始损失比例/逆速度、固定目标L1、仅更新权重、sum(w)=T
│   ├── famo.py  xi Softmax、正损失归一化z/L、同批更新前后log差、Softmax Jacobian更新与xi衰减
│   ├── mgda.py  两任务解析式/多任务Gram成对修正Frank-Wolfe、表示空间UB、共享协调而任务头原始梯度
│   ├── pcgrad.py  随机顺序、当前修正梯度对其他原始梯度投影、共享平均/任务头独立
│   └── cagrad.py  平均梯度信赖球、凸任务单纯形对偶、平均加半径方向修正、c=0退化
├── synthetic_data.py       合成批次、标签、场景和行为
├── model_utils.py          通用层与损失
├── gradient_utils.py       梯度矩阵和通用调度
├── train_examples.py       训练与多阶段流程
├── verify_all.py           30 个脚本的独立进程入口
├── test_mechanisms.py      机制断言
├── requirements.txt
├── METHODS.md / method_manifest.json  方法导航
└── VERIFICATION.md         验证状态与历史记录
```

SNR、ESCM2、AdaTT、ResFlow、MMFI、MGDA 的脚本各运行两个变体，其余各运行一个。ADS 的 PSRG、PCRG、目标注意力分别对应 §21.3.8.1–21.3.8.3；§21.5.1、§21.5.2 下的六个算法各有独立脚本。章节小结和参考文献不计为额外算法。

## 快速运行

Python 3.10+、PyTorch 2.7+，CPU；依赖见 [requirements.txt](requirements.txt)。在 `code/` 目录执行，不下载数据，不访问网络或内部服务：

```bash
python3 -m pip install -r requirements.txt
python3 verify_all.py --smoke
python3 -m unittest discover -s . -p 'test*.py'
```

逐方法短训练入口如下；去掉 `--smoke` 使用默认训练步数：

```bash
# §21.1 多目标建模
python3 ch01_multitask/snr.py --smoke
python3 ch01_multitask/esmm.py --smoke
python3 ch01_multitask/escm2.py --smoke
python3 ch01_multitask/dcmt.py --smoke
python3 ch01_multitask/adatt.py --smoke
python3 ch01_multitask/stem.py --smoke
python3 ch01_multitask/home.py --smoke

# §21.2 任务关系建模
python3 ch02_task_relations/dmt.py --smoke
python3 ch02_task_relations/aitm.py --smoke
python3 ch02_task_relations/resflow.py --smoke
python3 ch02_task_relations/task_attention.py --smoke

# §21.3 多场景建模
python3 ch03_multiscenario/hmoe.py --smoke
python3 ch03_multiscenario/star.py --smoke
python3 ch03_multiscenario/aft.py --smoke
python3 ch03_multiscenario/sass.py --smoke
python3 ch03_multiscenario/hierrec.py --smoke
python3 ch03_multiscenario/mlora.py --smoke
python3 ch03_multiscenario/multilora.py --smoke
python3 ch03_multiscenario/ads.py --smoke

# §21.4 多目标与多场景联合建模
python3 ch04_joint_modeling/m2m.py --smoke
python3 ch04_joint_modeling/aesm2.py --smoke
python3 ch04_joint_modeling/hinet.py --smoke
python3 ch04_joint_modeling/m3oe.py --smoke
python3 ch04_joint_modeling/mmfi.py --smoke

# §21.5 多目标优化
python3 ch05_optimization/uncertainty.py --smoke
python3 ch05_optimization/gradnorm.py --smoke
python3 ch05_optimization/famo.py --smoke
python3 ch05_optimization/mgda.py --smoke
python3 ch05_optimization/pcgrad.py --smoke
python3 ch05_optimization/cagrad.py --smoke

```

递归语法检查：

```bash
PYTHONPYCACHEPREFIX=/tmp/recsys-ch21-cache python3 - <<'PYCODE'
from pathlib import Path
import py_compile
for source in Path('.').rglob('*.py'):
    py_compile.compile(str(source), doraise=True)
PYCODE
```

`verify_all.py` 用独立进程运行各方法脚本；`test_mechanisms.py` 检查概率恒等式、梯度隔离、零残差、冻结阶段及算法数学。**重构后的34项机制测试、36个源码语法检查以及30个独立脚本的36变体smoke/20步训练均已通过**，完整真实结果记录在 [VERIFICATION.md](VERIFICATION.md)。目录数量、旧版本测试通过或语法通过均不能代替新脚本主路径验证。

## 输入与观察量

[synthetic_data.py](synthetic_data.py) 生成固定种子的合成小批次：72 条样本、12 维稠密特征、3 个场景、3 个嵌套任务、3 路各 6 位置的行为序列、64 种合成 ID 和 2 种辅助域。普通预测示例另生成独立种子的合成留出批次。短训练反复使用同一小批次；目标值不代表论文指标，也不能用于方法排名。

| 示例 | 输入 | 模型输出 / 主要观察量 |
| --- | --- | --- |
| 多任务共享、AITM、ResFlow、TaskAttention | 稠密特征 `[B,12]`；STEM 为三字段整数 ID | 三任务 Logit `[B,3]`；训练目标、更新参数数量、留出 BCE |
| ESMM、ESCM2、DCMT | 特征、点击与实际联合转化标签 | CTR/CVR/CTCVR 概率；`oracle_cvr_bce`，DCMT 的 `complement_error` |
| DMT | 特征、三路历史及掩码、目标向量、偏置特征 | 训练 Logit 与去偏置排序 Logit |
| HMoE、STAR、HierRec、MLoRA、MultiLoRA、ADS | 特征与场景；MultiLoRA 加辅助域，ADS 加历史/目标 | 单任务 Logit；留出 BCE、适配阶段更新量或注意力权重 |
| AFT、SASS | 跨域历史/候选，或已聚合用户/物品向量 | AFT 的 D/G/MMD 与章节展示式；SASS 的预训练/微调目标 |
| 联合建模 | 特征与场景；M2M 加两路序列 | 三任务 Logit；M2M 为正 Poisson 率、Poisson 目标与最小率 |
| 损失平衡、梯度协调 | 真实小网络的任务损失与共享梯度 | 权重、FAMO 的 `xi`、协调方向 `norm`，MGDA/CAGrad 的 `gap` |

转化标签为 `click × potential`。非点击样本的潜在 CVR 只用于合成 `oracle_cvr_bce`，不能作为训练监督；DCMT 镜像标签是方法先验。缺失任务标签由掩码处理，全缺失任务返回可微零；梯度优化使用时应将全缺失任务移出参与集合。模型与算法的精确签名以对应脚本为准。

## 逐方法覆盖清单

| 正文位置 | 方法及中文 PDF 页序 | 脚本 | 实际演示的机制 |
| --- | --- | --- | --- |
| §21.1.1 | SNR，2–5 | `ch01_multitask/snr.py` | Hard Concrete重参数化、非零连接概率L0、Trans逐连接矩阵/Aver非归一化和。 |
| §21.1.2 | ESMM，5–7 | `ch01_multitask/esmm.py` | 共享输入映射、CTR×CVR、曝光空间CTR/CTCVR损失。 |
| §21.1.3 | ESCM2，7–12 | `ch01_multitask/escm2.py` | 曝光分母IPS、DR插补加加权残差、插补平方辅助。 |
| §21.1.4 | DCMT，12–18 | `ch01_multitask/dcmt.py` | 宽深事实/镜像双塔、双空间SNIPS、L1互补约束、CTR×事实CVR。 |
| §21.1.5 | AdaTT，18–21 | `ch01_multitask/adatt.py` | 两层任务本地线性融合加所有专家动态门控、可选共享融合单元。 |
| §21.1.6 | STEM，21–24 | `ch01_multitask/stem.py` | 共享/专属Embedding表、全前向/任务专属反向、专属加共享门控输入。 |
| §21.1.7 | HoME，24–28 | `ch01_multitask/home.py` | 类别/全局元表示、层次访问掩码、独立BN+Swish、FeaLoRA门控、Self-gate残差。 |
| §21.2.1 | DMT，28–32 | `ch02_task_relations/dmt.py` | 三路独立Transformer encoder/target decoder、MMoE、训练偏置Logit与排序效用分离。 |
| §21.2.2 | AITM，32–35 | `ch02_task_relations/aitm.py` | 递归前序融合表示、各输入自身Q/K评分、两路Value融合、概率单侧校准。 |
| §21.2.3 | ResFlow，35–37 | `ch02_task_relations/resflow.py` | 逐对应层有向残差、可选最终非正残差Logit。 |
| §21.2.4 | TaskAttention，37–38 | `ch02_task_relations/task_attention.py` | MMoE任务塔Token、三头任务轴自注意力、任务专属Logit残差。 |
| §21.3.1 | HMoE，40–43 | `ch03_multiscenario/hmoe.py` | IMMoE共享专家、场景塔概率堆叠、外域塔停止梯度。 |
| §21.3.2 | STAR，43–47 | `ch03_multiscenario/star.py` | PN共享×专属gamma/共享+专属beta、独立域统计、星形逐层参数、辅助Logit。 |
| §21.3.3 | AFT，47–52 | `ch03_multiscenario/aft.py` | 目标域掩码、跨域Transformer、双级ConvE、离散负例排重、策略奖励、负MMD。 |
| §21.3.4 | SASS，52–57 | `ch03_multiscenario/sass.py` | 双侧ML-SAT reset/update门、场景偏置融合、跨场景NT-Xent预训练、场景/全局成对微调。 |
| §21.3.5 | HierRec，57–60 | `ch03_multiscenario/hierrec.py` | 显式条件生成全矩阵、场景生成字段多头权重、加权拼接隐式条件、显式后隐式变换。 |
| §21.3.6 | MLoRA，60–64 | `ch03_multiscenario/mlora.py` | 共享主干预训练后冻结、逐层BA低秩增量、B零/A高斯初始化。 |
| §21.3.7 | MultiLoRA，64–68 | `ch03_multiscenario/multilora.py` | 两划分缩放/偏置低秩、Query主干/Key低维/Value恒等、组合域DomNorm、阶段冻结。 |
| §21.3.8 | ADS，68–73 | `ch03_multiscenario/ads.py` | PSRG共享矩阵×私有Sigmoid、PCRG chunk私有查询加共享目标、多头对应位置QK/dA。 |
| §21.4.1 | M2M，73–78 | `ch04_joint_modeling/m2m.py` | 两序列Transformer、专家视角/任务锚点、场景知识生成元注意力/残差塔参数、Poisson正率。 |
| §21.4.2 | AESM2，78–83 | `ch04_joint_modeling/aesm2.py` | 场景后任务专家层、跨身份Softmax、onehot/uniform KL选择、TopK并集、辅助KL。 |
| §21.4.3 | HiNet，83–87 | `ch04_joint_modeling/hinet.py` | 共享/专属SEI、由当前场景身份生成SAN、[全局,本域,外域]拼接、域内独立CGC。 |
| §21.4.4 | M3oE，87–91 | `ch04_joint_modeling/m3oe.py` | 域Hadamard变换+无关分支、共享/域/任务专家、beta自身与外部平均、alpha二级融合、交替权重优化。 |
| §21.4.5 | MMFI，91–94 | `ch04_joint_modeling/mmfi.py` | 字段交互强度、场景任务乘积、full/partial/specific三级注意力、一阶二阶共同加权、硬/软稀疏。 |
| §21.5.1.1 | Uncertainty，95–97 | `ch05_optimization/uncertainty.py` | 分类exp(-s)L+0.5s、回归0.5exp(-s)L+0.5s。 |
| §21.5.1.2 | GradNorm，97–99 | `ch05_optimization/gradnorm.py` | 共享层任务梯度范数、初始损失比例/逆速度、固定目标L1、仅更新权重、sum(w)=T。 |
| §21.5.1.3 | FAMO，99–102 | `ch05_optimization/famo.py` | xi Softmax、正损失归一化z/L、同批更新前后log差、Softmax Jacobian更新与xi衰减。 |
| §21.5.2.1 | MGDA，102–106 | `ch05_optimization/mgda.py` | 两任务解析式/多任务Gram成对修正Frank-Wolfe、表示空间UB、共享协调而任务头原始梯度。 |
| §21.5.2.2 | PCGrad，106–107 | `ch05_optimization/pcgrad.py` | 随机顺序、当前修正梯度对其他原始梯度投影、共享平均/任务头独立。 |
| §21.5.2.3 | CAGrad，107–108 | `ch05_optimization/cagrad.py` | 平均梯度信赖球、凸任务单纯形对偶、平均加半径方向修正、c=0退化。 |

## 方法机制区别

### §21.1 多目标建模

SNR 学习随机稀疏连接并对非零连接概率做 L0 正则，Trans 为逐连接变换，Aver 为非归一化相加。AdaTT 用本地线性融合加全专家门控，比较专属单元与共享单元变体。STEM 的外任务专属表示参与前向但停止反向；HoME 通过人工类别与全局元专家限定访问范围，并加入 Feature-gate、Self-gate。

ESMM 在全曝光空间监督 CTR 和 `CTCVR=CTR×CVR`。ESCM2 增加 IPS 或 DR 风险，默认冻结倾向分数；DR 预测项与插补项分别冻结目标。DCMT 使用事实/镜像双空间 SNIPS 与互补约束。三者的监督范围和风险构成不同；倾向裁剪、镜像先验不会自动带来无偏估计或 CVR 改善。

### §21.2 任务关系建模

DMT 用独立序列编码与目标解码，再区分训练偏置和排序效用。AITM 递归融合前序任务表示，概率校准是软约束。ResFlow 按对应层传递有向残差，只有最终非正 Logit 残差变体约束概率单调。TaskAttention 在任务轴上做三头注意力，再加任务专属 Logit 残差；残差零初始化等于原 MMoE 基线，首步注意力梯度为零，残差映射更新后才被唤醒。

### §21.3 多场景建模

HMoE 混合场景塔概率，外场景塔停止梯度。STAR 用共享/专属参数 Hadamard 组合和分域归一化统计。HierRec 显式生成完整变换矩阵，再由场景生成字段权重与隐式条件；ADS 则以 PSRG、分块 PCRG 和逐位置目标注意力建模条件，注意力缩放为 `QK/d_A`。

MLoRA 先预训练主干再冻结，训练 `BA` 低秩增量；MultiLoRA 分别适配自然域和辅助域，再冻结适配器训练融合。MultiLoRA 零增量等价只在 DomNorm 前成立。AFT 交替训练生成器/判别器，使用离散负例与负 MMD；SASS 用双侧 ML-SAT，先跨场景对比预训练，再场景/全局成对微调。

### §21.4 联合建模

M2M 以场景知识生成元注意力与残差塔参数，输出正 Poisson 率。AESM2 根据跨身份 Softmax 的 onehot/uniform KL 选择专家 Top-K 并集。HiNet 聚合全局、本域、外域表示，并为各域使用独立 CGC。M3oE 融合共享/域/任务三视角，交替更新网络与融合标量。MMFI 对一阶和二阶字段交互均使用 full/partial/specific 注意力，比较硬稀疏与软温度权重。

### §21.5 多目标优化

Uncertainty 学习对数方差，区分分类与回归系数。GradNorm 按初始损失相对速度设置梯度范数目标，辅助目标只更新权重，并恢复 `sum(w)=T`。FAMO 用同批更新前后 log 损失差调整 `xi`，不构造逐任务梯度。

MGDA 在单纯形上求最小范数凸组合，UB 在共享表示空间求权重。PCGrad 将当前修正梯度投影到其他任务原始梯度的法平面。CAGrad 在平均梯度的信赖球内协调方向，通过有限迭代凸对偶报告 gap。三者只协调共享参数；任务头保留自己的原始梯度。驻点、有限 gap 或两任务投影都不能证明所有任务收益。

## 实现边界与阅读顺序

工程决策是使用小 Tensor、固定种子、单线程 CPU 和显式训练阶段。SNR 没有真正剪枝矩阵；HoME 的任务类别人为给定，训练批次少于 2 会拒绝。STAR 的单样本场景回退运行统计，未知场景 ID 拒绝。动态矩阵与小批次可能明显过拟合。

AFT 的冻结合成候选集只有 16 项，用精确 Top-K 替代 FAISS，仅排除当前合成正例。默认归一化 Categorical REINFORCE 与独立 `chapter_expected_reward` 展示式不是同一目标；有限核 MMD 平方也区别于章节核空间 L1 形式。SASS 输入已聚合，并保留 `log1p(sigmoid(negative-positive))`。M2M 没有 MAML 内循环；AESM2 只有一个场景层；M3oE 交替更新不是精确双层优化；MMFI 省略真实字段预处理。梯度算法均为本地有限规模求解，gap 大时需增加迭代或重新检查问题。

建议先读 ESMM 与 SNR，再比较任务关系和 STAR，随后看适配器冻结流程与联合模型，最后阅读损失权重和梯度协调。待业务确认包括真实任务顺序、标签成熟与缺失规则、场景/辅助域划分、点击正值性与场景权重；本目录没有这些真实数据验证。

## 代码维护入口

仓库根目录的标准入口为 `python3 scripts/chapter_code.py generate --chapter 21`、`sync --chapter 21` 和 `release --chapter 21`。`generate` 拒绝覆盖已存在的 `code/`，现有目录按当前模式直接扩展。`sync` 默认仅预览；在已校对 PDF 和章节映射就绪、检查差异后才使用 `--apply`。`release` 在目录缺失时生成，否则预览或同步已有代码。本次文档修改未执行这些命令。
