---
id: ch30-rmtl-task-critic-weighting
title: 任务Critic驱动的动态训练权重
chapter: 30
prerequisites: [ch30-rl-assisted-model-training]
---

## 定义

在Session顺序数据上估计各预测任务的价值，并将价值转换为该任务的BCE训练权重。

## 核心判断

RMTL的Actor输出任务预测值，Critic提供动态损失权重；权重调整发生在训练过程。日志下一条样本的转移与线上融合动作改变用户环境是不同语义。

## 工程检查

- 按Session与原始时间戳构造下一状态，核对标签口径及终止样本。
- 检查Q到损失权重的符号、数值范围和梯度边界；消融任务Critic并比较校准、分任务收益。

## 本书依据

《第三十章-强化学习多任务融合.pdf》，PDF 第 11–15 页（30.3.2 节）。

## 扩展说明

应针对实际实现核验权重映射和更新公式；不能仅因采用Actor-Critic就宣称获得真实长期用户价值。
