---
id: learnable-global-fusion
title: Learnable Global Fusion Parameters
chapter: 25
prerequisites: [value-fusion-compensation]
lang: en
---

## Definition
Make global weights of a fixed formula trainable from ranking supervision while retaining one shared vector across requests.

## Key judgment
Learned weights reduce manual search but cannot represent different trade-offs across users, items, and contexts.

## Engineering checks
Compare with fixed weights using identical inputs and labels; inspect ranges, task outcomes, and training--online objective alignment.

## Book evidence
English preview: `ch25.pdf`, PDF pages 5–6. Original Chinese edition: `第二十五章-多任务融合.pdf`, PDF pages 6–7. [English PDF](../../../../editions/en/ch25.pdf#page=5); [Chinese PDF](../../../../ch25%20多任务融合/第二十五章-多任务融合.pdf#page=6).

## Extended guidance
Manually constructed utility labels transfer their business-weight assumptions into learned results.
