---
lang: en
id: reranking-sequence-evaluation
title: Evaluating Reranked List Value
chapter: 7
prerequisites: [reranking-sequence-generation]
---

## Definition
List evaluation scores a complete candidate ordering so that different display sequences can be compared.

## Core judgment
Choose the final display using whole-list value rather than the highest individual score. A sum of pointwise scores that ignores positions and interactions cannot capture reranking benefits.

## Engineering checks
Define sequence length, positional weights, and interaction terms. Compare offline list metrics, online experience, and evaluator latency.

## Book evidence
Original Chinese edition: `第七章-重排模块.pdf`, PDF pages 8–9, section 7.4 and the transition to 7.5. English preview: `ch07.pdf`, PDF pages 7–8. [English PDF](../../../../editions/en/ch07.pdf); [Chinese PDF](../../../../editions/en/ch07.pdf#page=7).

## Extended guidance
Guard against exposure bias in evaluator training and online strategies. Normalizing value across businesses is addressed by mixed ranking in Chapter 8.
