---
lang: en
id: generative-recsys
title: Generative Recommendation
chapter: 9
prerequisites: [ranking]
---

## Definition
Generative recommendation uses sequence-generation models to progressively produce candidate identifiers or recommendation results.

## Core judgment
It unifies candidate modeling through sequence generation while retaining requirements for serving latency, constraints, and fallback.

## Engineering checks
Validate token and semantic-ID stability, decoding constraints, candidate validity, and inference cost.

## Book evidence
English preview: `ch09.pdf`, PDF pages 1–4, 24–26. [English PDF](../../../../editions/en/ch09.pdf).

Original Chinese edition: `第九章-生成式推荐模块.pdf`, PDF pages 20. [Chinese PDF](../../../../ch09%20生成式推荐模块/第九章-生成式推荐模块.pdf).

## Extended guidance
Retain the traditional pipeline during controlled rollout and as a failure fallback.
