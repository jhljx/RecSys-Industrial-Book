---
id: lcn-cross-domain-lifetime
title: LCN Cross-Domain Lifelong Behavior
chapter: 20
prerequisites: [long-sequence-retrieval]
lang: en
---

## Definition
Cross Representation Production and Lifelong Attention Pyramid transform source-domain history into target-domain interests.

## Key judgment
Disjoint source and target items require aligned representations before selecting useful source history.

## Engineering checks
Check user identity alignment, source-domain permissions and event times, representation gaps, negative transfer, and serving costs.

## Book evidence
English preview: `ch20.pdf`, PDF pages 36–38. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 48–51. [English PDF](../../../../editions/en/ch20.pdf#page=36); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=48).

## Extended guidance
Shared users do not ensure aligned item semantics; separately rule out negative transfer.
