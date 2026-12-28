# 本地验证记录

以下数字是本次实际运行结果，默认输入均为 `[MOCK]`。它们证明执行、数值与梯度路径有效，不代表原论文实验或生产收益。没有使用真实业务数据。

## 逐论文训练与推理

| 方法 | 30步参数变化L2 | 实际评估诊断 |
|---|---:|---|
| batchrl_mtf | 5.521318 | ndcg_task_0=0.847234 |
| rmtl | 4.167352 | heldout_bce=0.659849 |
| rlur | 3.867748 | ndcg_task_0=0.848858 |
| tscac | 3.926262 | ndcg_task_0=0.850511 |
| xmtf | 4.825005 | ndcg_task_0=0.843087 |
| paperec | 2.371716 | ndcg_task_0=0.814137 |
| Pantheon | 4.390747 | ndcg_task_0=0.870698 |
| Choosing the best of both worlds | 1.583027 | hit_at_5=0.968750 |
| GRADE | 2.599580 | ndcg_task_0=0.855176 |
| Unex-rl | 2.320225 | ndcg_task_0=0.831961 |

正常配置覆盖13条训练/评估分支（含TSCAC确定性、SMORL日志动作、UNEX-SG），10条零步拒绝分支。PAPERec首项初始化改进后另跑30步，表中使用该最终实现结果。

数学/梯度/数据校验：最终源码45项测试通过。独立训练/测试NPZ序列化输入及checkpoint写入：10篇通过；这是合成fixture的输入通路验收，不是真实数据实验。preparer运行了JSONL正常路径与合成导出。

关键语义检查包括：CVAE/局部扰动/保守Q；负BCE与动态权重；RND冻结和session折扣；辅助Anchor与双变量；单调惩罚/多项式导数；逐请求实际目标梯度与首项user/history输入；全目标严格IPPO；共同next action；连续Dirichlet密度/固定old样本；CIC重建/SG/CQR。

章节工作流 `chapter_code.py verify --chapter 30` 也已对最终算法源码重新执行全部逐论文门禁，全部通过。

## 复现范围

原始训练数据、完整工业超参、作者官方代码等价性及论文指标未验证。xMTF/PAPERec的原始ACM全文抓取失败，按本书详细公式实现并保留来源和差异。KL残差、单调性残差和有限IPPO运行不能证明理论约束或Pareto最优。

重新验证请运行 `python3 -B verify_all.py`；该命令执行当前文件，不读取本记录判定成功。
