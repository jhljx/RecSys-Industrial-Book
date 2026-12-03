---
id: simclr-views
title: SimCLR Augmented Views
chapter: 20
prerequisites: [infonce-density-ratio]
lang: en
---

## Definition
Two augmentations of one sample form positives; other batch samples form negatives.

## Key judgment
Recommendation augmentation must preserve target-relevant semantics.

## Engineering checks
Ablate augmentation, projection heads, and batch size; verify labels remain meaningful.

## Book evidence
English preview: `ch20.pdf`, PDF pages 4–5. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 5–6. [English PDF](../../../../editions/en/ch20.pdf#page=4); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=5).

## Extended guidance
Preserve user-intent semantics through augmentation.
