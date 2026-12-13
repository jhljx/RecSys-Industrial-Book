---
lang: en
id: mixed-sequence-generation
title: Cross-Business Sequence Generation
chapter: 8
prerequisites: [mixed-ranking, score-calibration]
---

## Definition
Cross-business sequence generation constructs candidate combined lists under business and display constraints.

## Core judgment
Position and supply rules constrain combinations. Pre-auction reduces participation upstream; full auction lets more candidates compete. Compare global value loss against online computation cost.

## Engineering checks
Align candidate interfaces and position/gap constraints. Compare feasible list counts, filtered high-value candidates, P99, and violation rates for pre-auction and full auction. This concerns cross-business combinations, distinct from single-business reranking search in Chapter 7.

## Book evidence
English preview: `ch08.pdf`, PDF pages 6–10. [English PDF](../../../../editions/en/ch08.pdf).

Original Chinese edition: `第八章-混排模块.pdf`, PDF pages 7–12, section 8.3. [Chinese PDF](../../../../editions/en/ch08.pdf#page=6).

## Extended guidance
Specify constraint priorities and fallback when no feasible list exists. Auction implementation depends on business contracts rather than a universal template.
