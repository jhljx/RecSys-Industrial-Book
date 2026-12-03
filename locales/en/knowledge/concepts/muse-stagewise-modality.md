---
id: muse-stagewise-modality
title: MUSE Stage-Specific Modality Fusion
chapter: 20
prerequisites: [multimodal-sim-search]
lang: en
---

## Definition
Multimodal GSU retrieval and fine-grained ESU fusion serve different roles.

## Key judgment
Place complex fusion where experiments show benefits.

## Engineering checks
Ablate ID/modality signals in GSU and ESU separately; measure missing modalities, repeated retrieval, throughput, and tails.

## Book evidence
English preview: `ch20.pdf`, PDF pages 56–59. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 74–77. [English PDF](../../../../editions/en/ch20.pdf#page=56); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=74).

## Extended guidance
Complexity should follow measured stage-specific benefit.
