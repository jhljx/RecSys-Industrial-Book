---
id: pinsage-neighbor-sampling
title: PinSage Important-Neighbor Sampling
chapter: 10
prerequisites: [collaborative-filtering-recall]
lang: en
---

## Definition
PinSage combines random-walk neighbor importance with sampled graph convolution on large item graphs.

## Core judgment
The neighbor budget controls both scale and retrieval quality; frequent inclusion of popular nodes can overwhelm long-tail signals.

## Engineering checks
Check sampling distributions, batch throughput, node-cache hits, and delays in updating neighbors for new items.

## Book evidence
English preview: `ch10.pdf`, PDF pages 37–40. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 46–49. [English PDF](../../../../editions/en/ch10.pdf#page=37); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=46). Pagination is independent between editions.

## Extended guidance
Evaluate method gains at equal candidate budgets, with the same available features and measured online resource costs.
