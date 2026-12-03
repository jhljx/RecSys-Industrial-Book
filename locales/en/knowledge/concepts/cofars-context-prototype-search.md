---
id: cofars-context-prototype-search
title: CoFARS Context-Prototype Selection
chapter: 20
prerequisites: [context-temporal-prototypes]
lang: en
---

## Definition
CoFARS learns preference prototypes, aggregates context transitions in a temporal graph, and selects history by target context.

## Key judgment
Candidate-independent selection suits requests whose candidates share a context.

## Engineering checks
Compare prototype matching, context cold start, graph updates, and P99 as candidate counts vary.

## Book evidence
English preview: `ch20.pdf`, PDF pages 62–64. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 81–84. [English PDF](../../../../editions/en/ch20.pdf#page=62); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=81).

## Extended guidance
Shared selection amortizes costs, but scene changes and new contexts can degrade matching.
