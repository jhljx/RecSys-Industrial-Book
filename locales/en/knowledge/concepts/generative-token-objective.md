---
lang: en
id: generative-token-objective
title: Generative Recommendation Sequence Objective
chapter: 9
prerequisites: [generative-recsys, semantic-id]
---

## Definition
The sequence objective trains a model to predict subsequent tokens from historical user behavior and discrete item representations.

## Core judgment
An autoregressive model learns the next-token conditional distribution. Token prediction alone does not establish valid item generation or business value.

## Engineering checks
Check behavior truncation, semantic-ID level order, training objectives, and online decoding conventions. Measure illegal tokens, prediction quality, and position-dependent bias.

## Book evidence
English preview: `ch09.pdf`, PDF pages 10–12. [English PDF](../../../../editions/en/ch09.pdf).

Original Chinese edition: `第九章-生成式推荐模块.pdf`, PDF pages 10–12. [Chinese PDF](../../../../ch09%20生成式推荐模块/第九章-生成式推荐模块.pdf).

## Extended guidance
Evaluate exposure bias and business constraints separately; training loss cannot replace online validation.
