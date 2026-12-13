---
id: ch21-stem-forward-backward
title: STEM前向共享与反向隔离
chapter: 21
prerequisites: [multi-task-experts]
---

## 定义

共享与任务专属Embedding配合专家网络；All Forward Task-specific Backward允许读取其他任务专属专家输出，并截断回到这些专家的跨任务梯度。

## 核心判断

允许信息进入当前预测与允许当前损失改写信息源，是两个不同权限。Stop Gradient隔离后者，共享专家仍接受各任务监督。

## 工程检查

用单任务损失反传核查本任务Embedding、其他任务专属专家和共享专家的梯度；前向确认被隔离的输出仍参与融合；对照共享Embedding、专属Embedding及梯度截断的独立消融和内存占用。

## 本书依据
《第二十一章-多目标与多场景建模.pdf》，PDF 第 21–24 页（21.1.6 节）。

## 扩展说明

参数隔离要落到优化器参数组和梯度图，不能只依据模块名称判断；大词表时专属Embedding的成本可能主导选型。
