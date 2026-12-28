---
id: ch30-unex-gradient-reward-variance
title: 级联前向、梯度截断与分位奖励
chapter: 30
prerequisites: [ch30-cascade-policy-cooperation, ch30-reward-value-alignment]
---

## 定义

在保留级联前向执行的同时截断指定下游策略梯度，并按相似用户物品群体重缩放奖励。

## 核心判断

UNEX-RL的SG只改变反向路径，CQR改变奖励尺度；两者分别控制梯度和奖励方差，不能混称为完整级联因果归因。

## 工程检查

- 检查SG前后前向候选与动作一致，记录各Actor收到的梯度及方差。
- 冻结或版本化分群与分位统计，检查小群样本量、奖励范围与真实收益，分别消融SG和CQR。

## 本书依据

《第三十章-强化学习多任务融合.pdf》，PDF 第 42–43 页（30.6.1 节）。

## 扩展说明

条件分位变换不能保证保留原始累计奖励的跨群体偏好，近似均匀性也依赖分布与估计质量。
