---
id: din-local-activation
title: DIN Target-Conditioned Local Activation
chapter: 20
prerequisites: [target-attention-ranking]
lang: en
---

## Definition
DIN dynamically weights historical events for each target instead of uniform pooling.

## Key judgment
It still reads relevant history for every candidate.

## Engineering checks
Compare mean pooling and target activation on identical candidates/history; report multi-interest gains and P99 as candidates grow.

## Book evidence
English preview: `ch20.pdf`, PDF pages 11–12. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 13–15. [English PDF](../../../../editions/en/ch20.pdf#page=11); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=13).

## Extended guidance
Target conditioning still incurs candidate-specific historical processing.
