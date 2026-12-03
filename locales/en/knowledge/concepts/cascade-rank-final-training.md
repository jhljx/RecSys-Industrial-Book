---
id: cascade-rank-final-training
title: Dual-Objective Rank/Final Training
chapter: 22
prerequisites: [cascade-selection-bias, pre-ranking-chain-consistency]
lang: en
---

## Definition
Rank uses ranking Top-K positives; Final uses final re-ranking Top-K positives. They share cascade candidates but allow different labels for the same item.

## Key judgment
Very high training AUC may indicate easy negatives. Design Hard Negatives, sharing depth, Focal Loss, and positive-position weights together.

## Engineering checks
Count Top/Bottom/intermediate and pre-ranking-rejected negatives per request. Compare task gradients, source-specific AUC, downstream retention, and online gains; verify position weights affect only losses.

## Book evidence
English preview: `ch22.pdf`, PDF pages 23–27; 29. Original Chinese edition: `第二十二章-链路一致性建模.pdf`, PDF pages 30–35; 37. [English PDF](../../../../editions/en/ch22.pdf#page=23); [Chinese PDF](../../../../ch22%20链路一致性建模/第二十二章-链路一致性建模.pdf#page=30).

## Extended guidance
Consistency is an intermediate objective for candidate transfer. Continually increasing its weight can restrict pre-ranking interest discovery.
