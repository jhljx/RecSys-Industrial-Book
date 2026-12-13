---
lang: en
id: mixed-ranking
title: Mixed Ranking
chapter: 8
prerequisites: [reranking]
---

## Definition
Mixed ranking organizes candidates from different businesses or content sources into one display list and determines their relative positions.

## Core judgment
It allocates display positions across businesses and content types, requiring a common value scale and experience constraints.

## Engineering checks
Monitor exposure, reward, negative feedback, and position distributions by source.

## Book evidence
English preview: `ch08.pdf`, PDF pages 1–2. [English PDF](../../../../editions/en/ch08.pdf).

Original Chinese edition: `第八章-混排模块.pdf`, PDF page 1. [Chinese PDF](../../../../editions/en/ch08.pdf#page=1).

## Extended guidance
Cross-business scores are generally not directly comparable; use calibration or policy-level fusion.
