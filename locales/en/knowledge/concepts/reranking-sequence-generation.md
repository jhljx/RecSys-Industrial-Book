---
lang: en
id: reranking-sequence-generation
title: Candidate List Generation for Reranking
chapter: 7
prerequisites: [reranking]
---

## Definition
Candidate list generation constructs several display orderings from a candidate set and position conditions for subsequent evaluation.

## Core judgment
The search space grows rapidly with positions and candidate count. Weight perturbation, incremental construction, and beam search should generate enough distinct, comparable lists rather than simply increase search width.

## Engineering checks
Bound candidate count, sequence length, and beam width. Record unique feasible lists, generation time, coverage, and list gains over a simple score-sorting baseline.

## Book evidence
Original Chinese edition: `第七章-重排模块.pdf`, PDF pages 3–7, section 7.3. English preview: `ch07.pdf`, PDF pages 3–7. [English PDF](../../../../editions/en/ch07.pdf); [Chinese PDF](../../../../editions/en/ch07.pdf#page=3).

## Extended guidance
Use deterministic seeds to reproduce experiments. This card concerns generation within one business, not bidding across businesses.
