---
id: contextual-fusion-weights
title: Contextual Dynamic Fusion Weights
chapter: 25
prerequisites: [learnable-global-fusion]
lang: en
---

## Definition
Generate task weights from users, items, or request contexts so objective contributions vary across scenarios or candidates.

## Key judgment
Conditioning features must be real and available at serving time. Extra freedom is worthwhile only with stable cohort gains.

## Engineering checks
Inspect user- and scenario-level weights and ranking gains; verify feature parity, missing-input fallback, and inference P99.

## Book evidence
English preview: `ch25.pdf`, PDF pages 6–7. Original Chinese edition: `第二十五章-多任务融合.pdf`, PDF pages 7–8. [English PDF](../../../../editions/en/ch25.pdf#page=6); [Chinese PDF](../../../../ch25%20多任务融合/第二十五章-多任务融合.pdf#page=7).

## Extended guidance
Weight visualizations support diagnosis but do not prove causal dependence on a preference.
