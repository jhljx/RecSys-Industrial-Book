---
lang: en
id: pre-ranking-set-optimization
title: Candidate-Set Optimization in Pre-Ranking
chapter: 5
prerequisites: [pre-ranking, quota-truncation]
---

## Definition

Set optimization selects a collection for downstream processing as a whole, rather than simply scoring items independently and taking the top subset.

## Core judgment

Reasonable individual scores can still produce a redundant Top-K. When downstream quality depends on coverage and combinations, optimize the set rather than only truncating individual scores.

## Engineering checks

At fixed candidate counts and costs, compare itemwise Top-K with set selection on coverage, redundancy, downstream Top-K retention, and online increments. Distinguish this selection from final display re-ranking.

## Book evidence

English preview: `ch05.pdf`, PDF pages 14–15. Original Chinese edition: `第五章-粗排模块.pdf`, PDF pages 15–17. [English PDF](../../../../editions/en/ch05.pdf).

## Extended guidance

Do not sacrifice valuable candidates under the name of diversity. Preserve direct-truncation fallback when supply is insufficient.
