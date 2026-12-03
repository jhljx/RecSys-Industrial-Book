---
id: intel-intent-aware-ensemble
title: IntEL Intention-Aware Item-Level Fusion
chapter: 25
prerequisites: [contextual-fusion-weights, ltr-fusion-supervision]
lang: en
---

## Definition
Predict joint category and behavior intentions from Session history, item history, and current context; combine them with list scores and categories to generate item-specific base-model weights.

## Key judgment
IntEL learns heterogeneous ranking ensembles from ranking loss, ambiguity, and intention supervision. EA bounds require weight conditions and do not guarantee arbitrary ensembles beat base models.

## Engineering checks
Verify candidate unions and missing base scores in request-level matrices; ablate intentions, categories, self-attention, and ambiguity, and inspect weight constraints and P99.

## Book evidence
English preview: `ch25.pdf`, PDF pages 9–13. Original Chinese edition: `第二十五章-多任务融合.pdf`, PDF pages 12–16. [English PDF](../../../../editions/en/ch25.pdf#page=9); [Chinese PDF](../../../../ch25%20多任务融合/第二十五章-多任务融合.pdf#page=12).

## Extended guidance
Behavior priorities and intention labels are business-defined. Base models remain fixed during fusion training.
