---
id: hybrid-value-rank-fusion
title: Hybrid Value–Rank Fusion
chapter: 25
prerequisites: [value-fusion-compensation, rank-fusion-robustness]
lang: en
---

## Definition
Transform predicted values and their request-level ranks, then combine them into a final score.

## Key judgment
Values retain prediction gaps and ranks retain relative ordering; hybridization requires complementary information.

## Engineering checks
Compare Value, Rank, and Hybrid on the same candidates; test calibration shifts, candidate counts, and request-sorting P99.

## Book evidence
English preview: `ch25.pdf`, PDF pages 3. Original Chinese edition: `第二十五章-多任务融合.pdf`, PDF pages 3–4. [English PDF](../../../../editions/en/ch25.pdf#page=3); [Chinese PDF](../../../../ch25%20多任务融合/第二十五章-多任务融合.pdf#page=3).

## Extended guidance
When calibrated values already suffice and ranks add no gain, hybridization adds maintenance cost.
