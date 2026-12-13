# 第21章方法机制与实现边界

所有数据、输入预处理、场景与候选均为 `[MOCK]`。以下说明是代码导航，不是正文摘录；页码为已校对的 **111 页中文独立 PDF 页序**，不适用于全书印刷页码或英文 PDF。每个脚本直接定义对应模型或算法；不声称完整论文复现。新目录主路径的验证状态见 [VERIFICATION.md](VERIFICATION.md)。

所有脚本依赖 Python 3.10+、PyTorch 2.7+ 与标准库，并共用根目录数据/训练工具。以下命令均从 `code/` 运行；`--smoke` 为短训练，去掉后用默认步数。SNR、ESCM2、AdaTT、ResFlow、MMFI、MGDA 的一个脚本分别执行两个变体。

## 逐方法位置

| 正文位置 | 方法 | 中文 PDF 页序 | 脚本 | 变体 |
| --- | --- | --- | --- | --- |
| §21.1.1 | SNR | 2–5 | [ch01_multitask/snr.py](ch01_multitask/snr.py) | snr_trans, snr_aver |
| §21.1.2 | ESMM | 5–7 | [ch01_multitask/esmm.py](ch01_multitask/esmm.py) | esmm |
| §21.1.3 | ESCM2 | 7–12 | [ch01_multitask/escm2.py](ch01_multitask/escm2.py) | escm2_ips, escm2_dr |
| §21.1.4 | DCMT | 12–18 | [ch01_multitask/dcmt.py](ch01_multitask/dcmt.py) | dcmt |
| §21.1.5 | AdaTT | 18–21 | [ch01_multitask/adatt.py](ch01_multitask/adatt.py) | adatt_sp, adatt |
| §21.1.6 | STEM | 21–24 | [ch01_multitask/stem.py](ch01_multitask/stem.py) | stem |
| §21.1.7 | HoME | 24–28 | [ch01_multitask/home.py](ch01_multitask/home.py) | home |
| §21.2.1 | DMT | 28–32 | [ch02_task_relations/dmt.py](ch02_task_relations/dmt.py) | dmt |
| §21.2.2 | AITM | 32–35 | [ch02_task_relations/aitm.py](ch02_task_relations/aitm.py) | aitm |
| §21.2.3 | ResFlow | 35–37 | [ch02_task_relations/resflow.py](ch02_task_relations/resflow.py) | resflow, resflow_monotonic |
| §21.2.4 | TaskAttention | 37–38 | [ch02_task_relations/task_attention.py](ch02_task_relations/task_attention.py) | task_attention |
| §21.3.1 | HMoE | 40–43 | [ch03_multiscenario/hmoe.py](ch03_multiscenario/hmoe.py) | hmoe |
| §21.3.2 | STAR | 43–47 | [ch03_multiscenario/star.py](ch03_multiscenario/star.py) | star |
| §21.3.3 | AFT | 47–52 | [ch03_multiscenario/aft.py](ch03_multiscenario/aft.py) | aft |
| §21.3.4 | SASS | 52–57 | [ch03_multiscenario/sass.py](ch03_multiscenario/sass.py) | sass |
| §21.3.5 | HierRec | 57–60 | [ch03_multiscenario/hierrec.py](ch03_multiscenario/hierrec.py) | hierrec |
| §21.3.6 | MLoRA | 60–64 | [ch03_multiscenario/mlora.py](ch03_multiscenario/mlora.py) | mlora |
| §21.3.7 | MultiLoRA | 64–68 | [ch03_multiscenario/multilora.py](ch03_multiscenario/multilora.py) | multilora |
| §21.3.8 | ADS | 68–73 | [ch03_multiscenario/ads.py](ch03_multiscenario/ads.py) | ads |
| §21.4.1 | M2M | 73–78 | [ch04_joint_modeling/m2m.py](ch04_joint_modeling/m2m.py) | m2m |
| §21.4.2 | AESM2 | 78–83 | [ch04_joint_modeling/aesm2.py](ch04_joint_modeling/aesm2.py) | aesm2 |
| §21.4.3 | HiNet | 83–87 | [ch04_joint_modeling/hinet.py](ch04_joint_modeling/hinet.py) | hinet |
| §21.4.4 | M3oE | 87–91 | [ch04_joint_modeling/m3oe.py](ch04_joint_modeling/m3oe.py) | m3oe |
| §21.4.5 | MMFI | 91–94 | [ch04_joint_modeling/mmfi.py](ch04_joint_modeling/mmfi.py) | mmfi, mmfi_hard |
| §21.5.1.1 | Uncertainty | 95–97 | [ch05_optimization/uncertainty.py](ch05_optimization/uncertainty.py) | uncertainty |
| §21.5.1.2 | GradNorm | 97–99 | [ch05_optimization/gradnorm.py](ch05_optimization/gradnorm.py) | gradnorm |
| §21.5.1.3 | FAMO | 99–102 | [ch05_optimization/famo.py](ch05_optimization/famo.py) | famo |
| §21.5.2.1 | MGDA | 102–106 | [ch05_optimization/mgda.py](ch05_optimization/mgda.py) | mgda, mgda_ub |
| §21.5.2.2 | PCGrad | 106–107 | [ch05_optimization/pcgrad.py](ch05_optimization/pcgrad.py) | pcgrad |
| §21.5.2.3 | CAGrad | 107–108 | [ch05_optimization/cagrad.py](ch05_optimization/cagrad.py) | cagrad |

## 逐方法机制与实践

### SNR — §21.1.1，PDF 2–5

输入/输出：`x[B,12] → Logit[B,3]`；训练目标需加入 `regularization()`。

保留：Hard Concrete重参数化、非零连接概率L0、Trans逐连接矩阵/Aver非归一化和。

简化：仅一组底层模块到任务塔的路由层；无实际稀疏矩阵剪枝。

观察与边界：强L0可能断开共享；确定性推理不采样。运行 `python3 ch01_multitask/snr.py --smoke`。比较两种路由的训练目标和非零连接概率；概率并非真实剪枝后运行时间。

### ESMM — §21.1.2，PDF 5–7

输入/输出：`x[B,12] → {ctr,cvr,ctcvr}`；`loss(x,click,observed_conversion)` 返回联合目标。

保留：共享输入映射、CTR×CVR、曝光空间CTR/CTCVR损失。

简化：稠密映射代替生产稀疏Embedding；不含延迟反馈。

观察与边界：低CTR使CVR梯度弱；不保证无偏。运行 `python3 ch01_multitask/esmm.py --smoke`。检查 CTCVR 乘积恒等式、训练目标和 `oracle_cvr_bce`；oracle 标签仅用于合成评估。

### ESCM2 — §21.1.3，PDF 7–12

输入/输出：接口沿用 ESMM；IPS/DR 由变体选择，DR 另训练插补网络。

保留：曝光分母IPS、DR插补加加权残差、插补平方辅助。

简化：倾向分数默认停止梯度；DR按预测/插补职责分别停止梯度；倾向裁剪0.02。

观察与边界：裁剪引入偏差；因果可识别性和正值性不是网络自动保证。运行 `python3 ch01_multitask/escm2.py --smoke`。比较 IPS/DR 目标和 `oracle_cvr_bce`；用极端倾向与全点击/全不点击检查有限值。

### DCMT — §21.1.4，PDF 12–18

输入/输出：接口沿用 ESMM，另输出 `cf_cvr`；损失包括两空间 SNIPS 与互补约束。

保留：宽深事实/镜像双塔、双空间SNIPS、L1互补约束、CTR×事实CVR。

简化：镜像标签是模型先验；空空间贡献零；统一小批次归一化。

观察与边界：非点击伪标签不是真实反事实；互补约束可降低预测质量。运行 `python3 ch01_multitask/dcmt.py --smoke`。观察 `oracle_cvr_bce` 与 `complement_error`；互补误差小不代表 CVR 更准。

### AdaTT — §21.1.5，PDF 18–21

输入/输出：`x[B,12] → Logit[B,3]`；脚本比较专属单元和共享单元变体。

保留：两层任务本地线性融合加所有专家动态门控、可选共享融合单元。

简化：每组两个专家，固定小宽度；最终共享融合输出不参与预测。

观察与边界：共享程度过大可负迁移；本地线性系数不受概率约束。运行 `python3 ch01_multitask/adatt.py --smoke`。比较两个变体的更新量，检查本地线性路径；总目标不能证明共享收益。

### STEM — §21.1.6，PDF 21–24

输入/输出：三字段合成整数 `ids[B,3] → Logit[B,3]`。

保留：共享/专属Embedding表、全前向/任务专属反向、专属加共享门控输入。

简化：64合成ID、三个字段、每组两个专家、单层融合。

观察与边界：其他任务专属输出detach；共享表仍接收全部任务梯度。运行 `python3 ch01_multitask/stem.py --smoke`。检查外任务专属表/专家无非零梯度、共享表仍有梯度；三任务输出应有限。

### HoME — §21.1.7，PDF 24–28

输入/输出：`x[B,12] → Logit[B,3]`；人工任务类别在构造时给定。

保留：类别/全局元表示、层次访问掩码、独立BN+Swish、FeaLoRA门控、Self-gate残差。

简化：两个人工任务类别；一层元专家/一层任务专家；小批次BN。

观察与边界：训练批次少于2拒绝；稀疏任务或BN统计不稳需独立验证。运行 `python3 ch01_multitask/home.py --smoke`。观察更新量与留出 BCE，检查类别访问掩码；训练单样本应拒绝。

### DMT — §21.2.1，PDF 28–32

输入/输出：`x, histories[B,3,6,12], masks[B,3,6], target[B,12], bias_features[B,3] → Logit[B,3]`；`ranking=True` 去掉偏置项。

保留：三路独立Transformer encoder/target decoder、MMoE、训练偏置Logit与排序效用分离。

简化：每路6位置、一个Encoder层；偏置输入为三个合成数值。

观察与边界：Bias分离不证明可识别；空历史返回零兴趣；无真实偏差日志。运行 `python3 ch02_task_relations/dmt.py --smoke`。检查训练与排序输出的差等于偏置项，空历史兴趣为零；观察留出 BCE。

### AITM — §21.2.2，PDF 32–35

输入/输出：`x[B,12] → Logit[B,3]`；训练另加 `calibration(logits)`。

保留：递归前序融合表示、各输入自身Q/K评分、两路Value融合、概率单侧校准。

简化：稠密输入替代Embedding、三个端到端嵌套任务。

观察与边界：软校准不保证严格单调；非嵌套业务目标不应套用。运行 `python3 ch02_task_relations/aitm.py --smoke`。观察校准项和任务概率；软惩罚并不保证严格链路单调。

### ResFlow — §21.2.3，PDF 35–37

输入/输出：`x[B,12] → Logit[B,3]`；脚本运行普通与最终非正残差变体。

保留：逐对应层有向残差、可选最终非正残差Logit。

简化：统一三层MLP、固定任务链路；无自动学习边连接。

观察与边界：仅最终Logit约束单调；中间特征不截断；不适合任意任务顺序。运行 `python3 ch02_task_relations/resflow.py --smoke`。检查后续原生分支置零后的前序等价；非正最终残差变体应满足概率单调。

### TaskAttention — §21.2.4，PDF 37–38

输入/输出：`x[B,12] → Logit[B,3]`；`return_base=True` 返回最终、基线、残差三元组。

保留：MMoE任务塔Token、三头任务轴自注意力、任务专属Logit残差。

简化：小模型、无额外辅助损失；残差输出零初始化。

观察与边界：零初始化首步Attention梯度为零、次步唤醒；不保证概率单调。运行 `python3 ch02_task_relations/task_attention.py --smoke`。观察 `residual_norm`，检查零残差逐元素基线等价及首步/次步注意力梯度。

### HMoE — §21.3.1，PDF 40–43

输入/输出：`x[B,12], scenario[B] → Logit[B,1]`。

保留：IMMoE共享专家、场景塔概率堆叠、外域塔停止梯度。

简化：只演示CTR，未额外组合CTR/CVR链路。

观察与边界：概率混合与Logit混合不同；外域前向仍影响当前预测。运行 `python3 ch03_multiscenario/hmoe.py --smoke`。检查外域塔梯度隔离与概率堆叠，观察单任务留出 BCE。

### STAR — §21.3.2，PDF 43–47

输入/输出：`x[B,12], scenario[B] → Logit[B,1]`；运行统计保存在 `state_dict`。

保留：PN共享×专属gamma/共享+专属beta、独立域统计、星形逐层参数、辅助Logit。

简化：混合批次分域计算；单样本域使用运行统计；无稀疏Embedding。

观察与边界：新域无统计回退初始0/1；禁止非法域ID；稀疏域须校准。运行 `python3 ch03_multiscenario/star.py --smoke`。检查分域统计、单样本回退和状态恢复，观察逐场景留出 BCE。

### AFT — §21.3.3，PDF 47–52

输入/输出：合成跨域历史、目标域身份与当前正例 ID；判别器输出候选分数，生成器返回策略目标与 MMD 项。

保留：目标域掩码、跨域Transformer、双级ConvE、离散负例排重、策略奖励、负MMD。

简化：16固定合成候选；精确TopK替代FAISS；归一化Categorical REINFORCE与章节展示式两种模式；有限核MMD平方。

观察与边界：生成器对抗波动；不得反向穿过TopK；仅排除当前合成正例，不代表完整历史点击ID排除；MMD平方与原式L1差异明确。运行 `python3 ch03_multiscenario/aft.py --smoke`。观察 `first_D_G_MMD`、`last_D_G_MMD`、`chapter_formula_loss`；对抗目标允许波动。

### SASS — §21.3.4，PDF 52–57

输入/输出：已聚合 `user[B,12], item[B,12], scenario[B] → cosine[B]`；训练使用成对输入或跨场景同实体视图。

保留：双侧ML-SAT reset/update门、场景偏置融合、跨场景NT-Xent预训练、场景/全局成对微调。

简化：已聚合稠密用户/物品输入替代行为池化；两层门控；本地相似度替代ANN。

观察与边界：保留log1p(sigmoid差值)；对比批次至少2实体。运行 `python3 ch03_multiscenario/sass.py --smoke`。分别读 `pretrain`、`finetune` 和 `mean_positive_cosine`；两阶段目标不能直接相减。

### HierRec — §21.3.5，PDF 57–60

输入/输出：`x[B,12], scenario[B] → Logit[B,1]`，三个等宽字段用于条件生成。

保留：显式条件生成全矩阵、场景生成字段多头权重、加权拼接隐式条件、显式后隐式变换。

简化：三个等宽稠密字段；一层条件生成线性变换，省略条件网络BN/Dropout。

观察与边界：不是传统QKV字段注意力；动态参数O(d²)；过拟合可明显。运行 `python3 ch03_multiscenario/hierrec.py --smoke`。检查字段权重与生成矩阵形状，观察留出 BCE；小批次动态参数可能过拟合。

### MLoRA — §21.3.6，PDF 60–64

输入/输出：`x[B,12], scenario[B] → Logit[B,1]`；`set_stage(pretrain/adapt)` 控制主干与适配器冻结。

保留：共享主干预训练后冻结、逐层BA低秩增量、B零/A高斯初始化。

简化：两层稠密主干，无Embedding层；rank=floor(out/temperature)，最终层rank1。

观察与边界：初始A梯度为零/B非零；低秩容量限制。运行 `python3 ch03_multiscenario/mlora.py --smoke`。分别读 `pretrain` 与适配阶段更新量；检查 B 零初始化和主干冻结。

### MultiLoRA — §21.3.7，PDF 64–68

输入/输出：`x[B,12], scenario[B], auxiliary_domain[B] → Logit[B,1]`；`set_stage` 区分预训练、自然/辅助适配、融合。

保留：两划分缩放/偏置低秩、Query主干/Key低维/Value恒等、组合域DomNorm、阶段冻结。

简化：两层MLP交互，辅助域二分；分别训练自然/辅助分支后冻结并融合。

观察与边界：零增量等价只在归一化前成立；组合域统计稀疏；不修改输出层。运行 `python3 ch03_multiscenario/multilora.py --smoke`。逐个阅读 `stages` 的目标和更新量；检查融合阶段冻结适配器以及归一化前零增量等价。

### ADS — §21.3.8，PDF 68–73

输入/输出：`x, scenario, history[B,6,12], mask[B,6], target[B,12] → Logit[B,1]`。

保留：PSRG共享矩阵×私有Sigmoid、PCRG chunk私有查询加共享目标、多头对应位置QK/dA。

简化：6位置/3块，等长分块、3头；稠密显隐条件。

观察与边界：不同长度需配置；空历史零兴趣；分块内查询相同；不是L×L注意力。运行 `python3 ch03_multiscenario/ads.py --smoke`。检查块内查询一致、逐位置 QK/d_A 和空历史零权重，观察单任务留出 BCE。

### M2M — §21.4.1，PDF 73–78

输入/输出：`x, scenario, behavior[B,6,12], performance[B,6,12], mask[B,6] → rate[B,3]`；计数目标使用 Poisson 损失。

保留：两序列Transformer、专家视角/任务锚点、场景知识生成元注意力/残差塔参数、Poisson正率。

简化：稠密合成序列替代数值离散化；固定6时间步、两层元塔。

观察与边界：Poisson拟合非负量；连续消耗只作拟似然；不演示MAML内循环。运行 `python3 ch04_joint_modeling/m2m.py --smoke`。观察 `heldout_poisson_nll` 与 `min_rate`；省略 Poisson 常数后目标可为负。

### AESM2 — §21.4.2，PDF 78–83

输入/输出：`x[B,12], scenario[B] → Logit[B,3]`，同时产生需加入目标的 `auxiliary`。

保留：场景后任务专家层、跨身份Softmax、onehot/uniform KL选择、TopK并集、辅助KL。

简化：一个场景层、两个共享参数任务层；4专家、K1、小高斯噪声。

观察与边界：TopK离散；并集允许重叠；无多级业务场景树。运行 `python3 ch04_joint_modeling/aesm2.py --smoke`。检查跨身份分布、KL 与 Top-K 并集，并观察联合训练目标；离散选择不对索引反传。

### HiNet — §21.4.3，PDF 83–87

输入/输出：`x[B,12], scenario[B] → Logit[B,3]`；`scene_loss` 消费场景比例与任务监督掩码。

保留：共享/专属SEI、由当前场景身份生成SAN、[全局,本域,外域]拼接、域内独立CGC。

简化：三个场景三个任务；每组两个子专家；单场景SAN零回退。

观察与边界：任务层不跨域共享；损失按1/p场景权重；跨域关系非样本QKV。运行 `python3 ch04_joint_modeling/hinet.py --smoke`。检查域内 CGC 独立性与任务标签掩码，观察逐场景留出 BCE。

### M3oE — §21.4.4，PDF 87–91

输入/输出：`x[B,12], scenario[B] → Logit[B,3]`；`fusion_parameters()` 区分网络与融合标量。

保留：域Hadamard变换+无关分支、共享/域/任务专家、beta自身与外部平均、alpha二级融合、交替权重优化。

简化：一次模型更新阶段后一次融合标量阶段，无超梯度/验证集外层。

观察与边界：不是精确双层最优解；单域/单任务去掉D-1/T-1分母。运行 `python3 ch04_joint_modeling/m3oe.py --smoke`。分别读网络训练与 `fusion_update`；检查单域/单任务回退。

### MMFI — §21.4.5，PDF 91–94

输入/输出：`x[B,12], scenario[B] → Logit[B,3]`，三字段已归一化；脚本比较软/硬稀疏。

保留：字段交互强度、场景任务乘积、full/partial/specific三级注意力、一阶二阶共同加权、硬/软稀疏。

简化：三个已归一化等宽稠密字段代替原始类别/数值预处理。

观察与边界：硬稀疏全零时仍由一阶/偏置预测；softmax低温不是严格稀疏。运行 `python3 ch04_joint_modeling/mmfi.py --smoke`。比较两种稀疏函数和交互权重；硬权重全零时模型仍可由一阶/偏置输出。

### Uncertainty — §21.5.1.1，PDF 95–97

输入/输出：任务损失向量 `[T] → scalar`；示例为两个分类和一个回归任务。

保留：分类exp(-s)L+0.5s、回归0.5exp(-s)L+0.5s。

简化：两个分类和一个合成连续任务；分类似然使用章节近似。

观察与边界：不是输入相关不确定性；分类近似非精确温度似然；零损失可使s漂移。运行 `python3 ch05_optimization/uncertainty.py --smoke`。观察 `weights` 与各原始任务损失；第三任务 MSE 不应与分类 BCE 横向比较。

### GradNorm — §21.5.1.2，PDF 97–99

输入/输出：任务损失向量与所选共享参数 → 权重辅助目标；归一化后用于模型加权损失。

保留：共享层任务梯度范数、初始损失比例/逆速度、固定目标L1、仅更新权重、sum(w)=T。

简化：参考整个小共享MLP；权重负值保护1e-6。

观察与边界：真实大模型应选最后共享层；空任务不应参与初值校准。运行 `python3 ch05_optimization/gradnorm.py --smoke`。观察 `weights`、权重和 T、目标停止梯度与辅助仅更新权重。

### FAMO — §21.5.1.3，PDF 99–102

输入/输出：正任务损失向量 → 归一化权重；同批更新前后损失驱动 `xi` 更新。

保留：xi Softmax、正损失归一化z/L、同批更新前后log差、Softmax Jacobian更新与xi衰减。

简化：已知下界0加epsilon；固定同批测量；不构造每任务梯度。

观察与边界：负损失需声明下界平移；跨批次噪声会污染改善率。运行 `python3 ch05_optimization/famo.py --smoke`。观察 `weights`、`xi`，检查 log 改善率与 Softmax Jacobian 更新；零损失由 epsilon 保护。

### MGDA — §21.5.2.1，PDF 102–106

输入/输出：`g[T,P] → direction[P], weights[T], gap`；UB 在共享表示梯度上求权重，再协调共享参数。

保留：两任务解析式/多任务Gram成对修正Frank-Wolfe、表示空间UB、共享协调而任务头原始梯度。

简化：CPU双精度有限迭代；UB不等价参数空间；报告FW gap。

观察与边界：驻点不等于Pareto最优；缺失任务应移出优化集。运行 `python3 ch05_optimization/mgda.py --smoke`。观察 `norm`、权重和 `gap`，核对两任务解析式及 UB/参数空间区别。

### PCGrad — §21.5.2.2，PDF 106–107

输入/输出：`g[T,P] → direction[P], corrected[T,P]`；共享调度保留任务头原始梯度。

保留：随机顺序、当前修正梯度对其他原始梯度投影、共享平均/任务头独立。

简化：固定种子21，CPU梯度矩阵，无分布式聚合。

观察与边界：多任务连续投影不保证最终两两无冲突；零梯度跳过。运行 `python3 ch05_optimization/pcgrad.py --smoke`。观察方向范数，核对两任务投影、原始参考梯度和零梯度跳过。

### CAGrad — §21.5.2.3，PDF 107–108

输入/输出：`g[T,P], c → direction[P], weights[T], gap`；要求 `0≤c<1`。

保留：平均梯度信赖球、凸任务单纯形对偶、平均加半径方向修正、c=0退化。

简化：双精度投影梯度/回溯、1e-12范数平滑、有限迭代/原对偶gap。

观察与边界：c必须[0,1)；非精确求解不保证每任务下降；无子集采样。运行 `python3 ch05_optimization/cagrad.py --smoke`。观察 `norm`、权重和 `gap`，检查信赖球、c=0 与零平均梯度回退。
