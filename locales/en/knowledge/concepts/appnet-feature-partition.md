---
id: appnet-feature-partition
title: APPNet Feature Partitioning and Parameter Gates
chapter: 24
prerequisites: [personalized-network-parameters, pepnet-gate-nu, apg-conditional-parameters]
lang: en
---

## Definition
APPNet learns field- or embedding-dimension gradient allocation through AFP, STE, and stop-gradient, and combines PPNet-style hidden gates with joint click-conversion training over exposures.

## Key judgment
Both branches retain full forward features; masks control gradients. Bit-wise allocation is finer but has more parameters. The joint target constrains exposure conversion through CTR times CVR, without treating unclicked exposures as observed CVR negatives.

## Engineering checks
Compare manual priors, field-wise AFP, and bit-wise AFP. Monitor mask density, STE gradients, gate saturation, cohort CTR/joint-conversion calibration, and tail latency.

## Book evidence
English preview: `ch24.pdf`, PDF pages 13–14, 14–15, 15. Original Chinese edition: `第二十四章-个性化网络参数.pdf`, PDF pages 14–16, 16–17, 16–17. [English PDF](../../../../editions/en/ch24.pdf#page=13); [Chinese PDF](../../../../ch24%20个性化网络参数/第二十四章-个性化网络参数.pdf#page=14).

## Extended guidance
Check stability of thresholds and binary approximations. A zero joint label does not imply an observed post-click CVR outcome.
