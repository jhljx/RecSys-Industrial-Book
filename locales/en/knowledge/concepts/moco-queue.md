---
id: moco-queue
title: MoCo Momentum Queue
chapter: 20
prerequisites: [infonce-density-ratio]
lang: en
---

## Definition
A momentum encoder produces keys; a FIFO queue maintains negatives across batches.

## Key judgment
Momentum stabilizes cross-batch representations, with historical representation lag as a tradeoff.

## Engineering checks
Track queue age, momentum, and representation versions; compare larger batches and queues under equal budgets.

## Book evidence
English preview: `ch20.pdf`, PDF pages 5–6. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 6–8. [English PDF](../../../../editions/en/ch20.pdf#page=5); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=6).

## Extended guidance
Old keys can become inconsistent with the current encoder.
