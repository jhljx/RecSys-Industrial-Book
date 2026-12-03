---
id: simsiam-stop-gradient
title: SimSiam Stop-Gradient
chapter: 20
prerequisites: [simclr-views]
lang: en
---

## Definition
Positive views can train representations, with prediction heads and stop-gradient helping prevent collapse.

## Key judgment
Do not merely remove negatives from an unchanged loss.

## Engineering checks
Check representation variance and collapse; ablate predictor, stop-gradient, and augmentation strength.

## Book evidence
English preview: `ch20.pdf`, PDF pages 6–8. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 8–9. [English PDF](../../../../editions/en/ch20.pdf#page=6); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=8).

## Extended guidance
Removing negatives requires a compatible objective and architecture.
