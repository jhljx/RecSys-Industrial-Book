---
id: feature-crossing-deep-ranking
title: Feature Crosses and Deep Representation Fusion
chapter: 12
prerequisites: [ranking]
lang: en
---

## Definition
Feature crossing and deep representation fusion combine explicit feature combinations with higher-order representations learned by neural networks in one ranking model.

## Key judgment
Ranking uses both low-order combinations with business meaning and nonlinear relationships learned by deep networks. Wide & Deep combines manually designed crosses and a DNN in parallel. DeepFM learns second-order interactions with FM and shares embeddings with a DNN. DLRM explicitly computes embedding interactions before its top network. Their interaction locations, parameter sharing, and costs differ, so model names alone are not sufficient grounds for replacement.

## Engineering checks
Fix the features and training samples and compare linear/FM, pure DNN, and fusion models. Check the temporal boundaries of ID and statistical features, cross-feature coverage, embedding dimensions, sparse parameter count, and inference time. Ablate explicit crosses and deep branches separately, then compare prediction metrics and online gains at equal latency budgets.

## Book evidence
English preview: `ch12.pdf`, PDF pages 7–22. Original Chinese edition: `第十二章-精排模型.pdf`, PDF pages 8–30. [English PDF](../../../../editions/en/ch12.pdf#page=7); [Chinese PDF](../../../../ch12%20精排模型/第十二章-精排模型.pdf#page=8).

## Extended guidance
When serving budgets are tight, first select high-value crosses or compress embeddings. More elaborate interaction structures do not guarantee incremental gains over an existing feature system.
