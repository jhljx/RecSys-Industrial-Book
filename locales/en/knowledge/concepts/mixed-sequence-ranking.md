---
lang: en
id: mixed-sequence-ranking
title: Ranking Cross-Business Candidate Sequences
chapter: 8
prerequisites: [mixed-sequence-generation]
---

## Definition
Candidate-sequence ranking compares combined lists across businesses using a common evaluation signal.

## Core judgment
Generation establishes feasibility; ranking compares whole-list value. Simply summing item scores introduces length and position effects and does not equal joint user, platform, and ecosystem benefit.

## Engineering checks
Check length, position discounts, value weights, and constraint satisfaction. Detect double-counting between source scores and list scores and record why a list wins.

## Book evidence
English preview: `ch08.pdf`, PDF pages 10–12. [English PDF](../../../../editions/en/ch08.pdf).

Original Chinese edition: `第八章-混排模块.pdf`, PDF pages 13–14, section 8.4 and sequence-length bias. [Chinese PDF](../../../../editions/en/ch08.pdf#page=10).

## Extended guidance
Analyze value-weight sensitivity. This card compares candidate lists; long-term metrics belong to value evaluation.
