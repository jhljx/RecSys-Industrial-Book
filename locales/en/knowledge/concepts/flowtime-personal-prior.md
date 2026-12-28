---
id: flowtime-personal-prior
title: FlowTime Personalized Flow Priors
chapter: 23
prerequisites: [duration-distribution]
lang: en
---

## Definition
FlowTime expresses continuous watch-time distributions with personalized priors and flow transformations.

## Key judgment
Greater flexibility needs calibration and tail-probability validation; point MSE alone does not demonstrate value.

## Engineering checks
Compare quantile coverage, long-tail log likelihood, and distribution-inference latency.

## Book evidence
English preview: `ch23.pdf`, PDF pages 30–32. Original Chinese edition: `第二十三章-时长预估建模.pdf`, PDF pages 41–43. [English PDF](../../../../editions/en/ch23.pdf#page=30); [Chinese PDF](../../../../editions/en/ch23.pdf#page=30).

Corresponding sections: 23.5.2.

## Extended guidance
Verify gains at equal candidate budgets alongside feature availability and actual serving cost.
