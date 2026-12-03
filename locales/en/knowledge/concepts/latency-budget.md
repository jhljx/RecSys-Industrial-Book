---
id: latency-budget
title: Latency Budget
chapter: 17
prerequisites: [online-serving]
lang: en
---

## Definition
The time available to an online recommendation request, divided among stages and RPCs, including transport and response assembly.

## Key judgment
Allocate end-to-end time across stages and reserve network, scheduling, and assembly headroom. Each dependency cannot independently consume the whole request budget.

## Engineering checks
Set request, module, and RPC deadlines; verify that fallback completes under P99 conditions.

## Book evidence
English preview: `ch17.pdf`, PDF pages 3. Original Chinese edition: `第十七章-推荐系统在线服务.pdf`, PDF pages 4. [English PDF](../../../../editions/en/ch17.pdf#page=3); [Chinese PDF](../../../../ch17%20推荐系统在线服务/第十七章-推荐系统在线服务.pdf#page=4).

## Extended guidance
Determine actual budgets from representative load tests.
