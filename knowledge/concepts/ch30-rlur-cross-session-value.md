---
id: ch30-rlur-cross-session-value
title: 跨Session留存与即时反馈双价值建模
chapter: 30
prerequisites: [ch30-sequential-fusion-decisions, ch30-reward-horizon-contract]
---

## 定义

以请求为决策步骤，分别估计回访时间成本与即时反馈价值，并在Session边界接续未来价值。

## 核心判断

RLUR希望缩短离开到再次返回的时间；Session内折扣为1，跨Session才折扣。留存Critic与即时Critic分开，避免把时间成本和行为收益混成同方向奖励。

## 工程检查

- 追踪最后请求到下次首请求的连接，检查缺失回访和时间成本的最小化方向。
- 逐步核对边界折扣，并按活跃用户分组评估回访与即时反馈的权衡。

## 本书依据

《第三十章-强化学习多任务融合.pdf》，PDF 第 15–17 页（30.3.3 节）。

## 扩展说明

尚未回访的样本并非已知的无限时间或零时间；训练窗口、截尾和延迟回补需另行设计。
