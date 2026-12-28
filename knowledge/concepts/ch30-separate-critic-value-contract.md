---
id: ch30-separate-critic-value-contract
title: 分目标Critic与加权价值的条件
chapter: 30
prerequisites: [ch30-primary-auxiliary-constraints, ch30-reward-value-alignment]
---

## 定义

将反馈尺度、密度不同的目标分开估计价值，再在明确的策略和折扣语义下组合。

## 核心判断

同一策略、相同折扣和终止条件、固定线性奖励权重下，真实价值具有线性可加性；函数近似后的多个Critic与单Critic仍可能产生不同误差。

## 工程检查

- 检查策略、折扣、终止和奖励权重是否满足可加条件。
- 分别报告各Critic的校准、TD方差和稀疏目标样本量，再与单Critic同预算对照。

## 本书依据

《第三十章-强化学习多任务融合.pdf》，PDF 第 18–19 页（30.3.4 节）。

## 扩展说明

多Critic不会自动增加稀疏反馈样本；状态相关奖励权重也不能直接套用固定权重的价值分解。
