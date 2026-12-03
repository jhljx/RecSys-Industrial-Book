---
id: fibinet-bilinear
title: Bilinear Interactions in FiBiNet
chapter: 15
prerequisites: [feature-crossing-deep-ranking, lhuc-hidden-unit-adaptation]
lang: en
---

## Definition
FiBiNet combines field-importance estimation with bilinear functions to strengthen pairwise field interactions.

## Key judgment
Field importance and pairwise interaction are distinct signals and require separate ablations. LHUC modulates hidden-unit contributions; FiBiNet’s SE branch modulates fields. Both relate to dynamic contributions and reweighting, but they are not the same architecture.

## Engineering checks
Disable importance and bilinear modules separately and measure combinatorial costs as field counts increase.

## Book evidence
English preview: `ch15.pdf`, PDF pages 11–13, 24–25. Original Chinese edition: `第十五章-特征工程.pdf`, PDF pages 16–18, 32–33. [English PDF](../../../../editions/en/ch15.pdf#page=11); [Chinese PDF](../../../../ch15%20特征工程/第十五章-特征工程.pdf#page=16).

## Extended guidance
Validate gains at equal candidate budgets, with actual feature availability and online resource costs.
