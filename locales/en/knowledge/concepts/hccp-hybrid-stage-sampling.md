---
id: hccp-hybrid-stage-sampling
title: HCCP Hierarchical Cross-Stage Sampling
chapter: 22
prerequisites: [cascade-selection-bias, ranktower-cross-tower-interaction]
lang: en
---

## Definition
HCCP combines exposures, downstream candidates, retrieval tails, other requests, and global pools with global/local ranking and contrastive objectives.

## Key judgment
Negative sources differ in difficulty and business meaning. Local supervision requires feedback; unexposed pool items are not observed negative feedback.

## Engineering checks
Verify N1–N5 counts, provenance, and deduplication. Check sample masks and gradients for global ListMLE, local ListMLE/BCE, and Margin InfoNCE.

## Book evidence
English preview: `ch22.pdf`, PDF pages 14–17. Original Chinese edition: `第二十二章-链路一致性建模.pdf`, PDF pages 18–22. [English PDF](../../../../editions/en/ch22.pdf#page=14); [Chinese PDF](../../../../ch22%20链路一致性建模/第二十二章-链路一致性建模.pdf#page=18).

## Extended guidance
Real retrieval-tail and global-pool sampling need traceable data services; chapter request logs are [MOCK].
