---
id: ltr-fusion-supervision
title: LTR Fusion Inputs and Supervision
chapter: 25
prerequisites: [hybrid-value-rank-fusion, ranking-ltr-choice]
lang: en
---

## Definition
Feed predictions, optional ranks, and context to a ranking model; train a shared score from actual feedback or combined utility.

## Key judgment
Upstream pxtr is an input rather than real supervision. Pointwise, Pairwise, or Listwise choices depend on label and request-group quality.

## Engineering checks
Group exposures and feedback by request; verify delayed attribution, unexposed candidates, prediction versions, and task/list metrics.

## Book evidence
English preview: `ch25.pdf`, PDF pages 8–9. Original Chinese edition: `第二十五章-多任务融合.pdf`, PDF pages 10–11. [English PDF](../../../../editions/en/ch25.pdf#page=8); [Chinese PDF](../../../../ch25%20多任务融合/第二十五章-多任务融合.pdf#page=10).

## Extended guidance
Utility labels and multi-task losses encode trade-offs; LTR does not automatically resolve conflicts.
