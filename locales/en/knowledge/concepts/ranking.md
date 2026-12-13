---
lang: en
id: ranking
title: Fine Ranking
chapter: 6
prerequisites: [pre-ranking]
---

## Definition
Fine ranking applies richer features and models to candidates selected by earlier stages, producing personalized ranking signals.

## Core judgment
Fine ranking performs expensive personalized scoring on a smaller candidate set and is the main stage for modeling multi-objective effectiveness.

## Engineering checks
Check feature timestamps, calibration, score definitions, and the cost of online batch inference.

## Book evidence
Original Chinese edition: `第六章-精排模块.pdf`, PDF page 1. English preview: `ch06.pdf`, PDF pages 1–2. [English PDF](../../../../editions/en/ch06.pdf); [Chinese PDF](../../../../editions/en/ch06.pdf#page=1).

## Extended guidance
Validate offline metric improvements through online experiments.
