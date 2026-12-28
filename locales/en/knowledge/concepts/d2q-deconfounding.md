---
id: d2q-deconfounding
title: D2Q Duration Deconfounding
chapter: 23
prerequisites: [duration-distribution]
lang: en
---

## Definition
D2Q distinguishes viewing differences associated with physical content duration from those associated with user interest, reducing watch-time label bias.

## Key judgment
Aggregate error improvements can hide unfair ordering between long and short videos unless evaluated by physical-duration bucket.

## Engineering checks
Check prediction calibration, ordering, and average exposure across physical-duration buckets.

## Book evidence
English preview: `ch23.pdf`, PDF pages 17–19. Original Chinese edition: `第二十三章-时长预估建模.pdf`, PDF pages 22–25. [English PDF](../../../../editions/en/ch23.pdf#page=17); [Chinese PDF](../../../../editions/en/ch23.pdf#page=17).

Corresponding sections: 23.4.1.

## Extended guidance
Verify gains at equal candidate budgets alongside feature availability and actual serving cost.
