---
id: sequence-contrast-overview
title: Contrastive Feedback Sequence Modeling
chapter: 20
prerequisites: [sequential-recall]
lang: en
---

## Definition
Sequence views and feedback define positive/negative pairs for discriminative interests.

## Key judgment
InfoNCE, SimCLR, MoCo, and SimSiam differ in negatives and gradient paths; augmentation must preserve intent.

## Engineering checks
Verify feedback semantics, augmentation, auxiliary gradient scope, and main-task weights.

## Book evidence
English preview: `ch20.pdf`, PDF pages 1–10. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 1–12. [English PDF](../../../../editions/en/ch20.pdf#page=1); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=1).

## Extended guidance
Individual method cards remain attached to paper nodes; this is family navigation.
