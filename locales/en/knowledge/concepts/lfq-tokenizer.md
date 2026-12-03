---
lang: en
id: lfq-tokenizer
title: LFQ Lookup-Free Quantization
chapter: 9
prerequisites: [semantic-id]
---

## Definition
LFQ combines multidimensional binary variables into discrete indices without nearest-neighbor lookup over learned code vectors.

## Core judgment
A large vocabulary avoids large code-vector lookups, but binary-combination utilization and training objectives still need constraints.

## Engineering checks
Monitor bit distributions, token entropy, invalid combinations, downstream recommendation metrics, and the contribution of entropy regularization.

## Book evidence
English preview: `ch09.pdf`, PDF pages 8–10. [English PDF](../../../../editions/en/ch09.pdf).

Original Chinese edition: `第九章-生成式推荐模块.pdf`, PDF pages 8–9. [Chinese PDF](../../../../ch09%20生成式推荐模块/第九章-生成式推荐模块.pdf).

## Extended guidance
Lookup-free quantization still requires evaluation of information loss.
