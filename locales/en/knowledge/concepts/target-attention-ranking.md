---
id: target-attention-ranking
title: Target Attention in Ranking
chapter: 12
prerequisites: [feature-crossing-deep-ranking, sequential-recall]
lang: en
---

## Definition
Target attention uses the current candidate item to weight a user’s behavior history and aggregate interests relevant to that item.

## Key judgment
Target attention extracts candidate-relevant interests, whereas self-attention models dependencies among behaviors. They address different problems and cannot be compared solely by layer count.

## Engineering checks
Align history windows, candidate counts, and latency budgets. Ablate candidate-conditioned aggregation and interactions within the history; check event order, masks, cache freshness, and P99 latency.

## Book evidence
English preview: `ch12.pdf`, PDF pages 31–34. Original Chinese edition: `第十二章-精排模型.pdf`, PDF pages 42–46. [English PDF](../../../../editions/en/ch12.pdf#page=31); [Chinese PDF](../../../../ch12%20精排模型/第十二章-精排模型.pdf#page=42).

## Extended guidance
Computing history attention separately for every candidate can multiply request cost. Measure it with realistic candidate counts and provide a fallback.
