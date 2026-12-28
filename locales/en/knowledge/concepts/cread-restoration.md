---
id: cread-restoration
title: CREAD Classification and Time Restoration
chapter: 23
prerequisites: [duration-distribution]
lang: en
---

## Definition
Use adaptive discretization for duration classification, then restore a continuous prediction.

## Key judgment
Bucket classification helps long-tail training, but coarse restoration can lose accuracy.

## Engineering checks
Check bin boundaries, restoration errors within bins, and long-time tail calibration.

## Book evidence
English preview: `ch23.pdf`, PDF pages 23–25. Original Chinese edition: `第二十三章-时长预估建模.pdf`, PDF pages 30–32. [English PDF](../../../../editions/en/ch23.pdf#page=23); [Chinese PDF](../../../../editions/en/ch23.pdf#page=23).

Corresponding sections: 23.4.5.

## Extended guidance
Verify gains at equal candidate budgets alongside feature availability and actual serving cost.
