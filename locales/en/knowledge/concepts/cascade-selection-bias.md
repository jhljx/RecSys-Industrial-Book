---
id: cascade-selection-bias
title: Sample Selection Bias in Cascade Pre-Ranking
chapter: 22
prerequisites: [pre-ranking, sample-selection-bias]
lang: en
---

## Definition
Pre-ranking candidates greatly outnumber exposures. Training only on exposure feedback treats a downstream-selected distribution as the complete pre-ranking input distribution.

## Key judgment
Earlier stages should identify user feedback and retain downstream-preferred candidates. Downstream rejection is not observed negative feedback.

## Engineering checks
Record candidate IDs and selection rates for retrieval, pre-ranking, ranking, and display by request. Check observable-label windows and compare exposure-only training with unexposed-candidate inclusion.

## Book evidence
English preview: `ch22.pdf`, PDF pages 1–3. Original Chinese edition: `第二十二章-链路一致性建模.pdf`, PDF pages 2–3. [English PDF](../../../../editions/en/ch22.pdf#page=1); [Chinese PDF](../../../../ch22%20链路一致性建模/第二十二章-链路一致性建模.pdf#page=2).

## Extended guidance
Cross-stage samples may add selection bias and negative-label noise; preserve sources for stratified evaluation.
