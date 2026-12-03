---
id: sequence-attention-overview
title: Target Attention and Interest Evolution
chapter: 20
prerequisites: [sequential-recall]
lang: en
---

## Definition
Target attention extracts candidate-related interests; temporal structures model their evolution.

## Key judgment
DIN, DIEN, DSIN, BST, and TIN differ in history organization and temporal modeling. Account jointly for candidate count and sequence complexity.

## Engineering checks
Bucket by candidate count, history length, and abrupt recent-interest changes; check masks, attention concentration, and P99.

## Book evidence
English preview: `ch20.pdf`, PDF pages 10–18. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 13–23. [English PDF](../../../../editions/en/ch20.pdf#page=10); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=13).

## Extended guidance
This card navigates the model family; paper-specific cards explain individual mechanisms.
