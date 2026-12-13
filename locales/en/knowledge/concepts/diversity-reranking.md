---
lang: en
id: diversity-reranking
title: Choosing MMR, DPP, and SSD for Diversification
chapter: 7
prerequisites: [diversity]
---

## Definition
MMR, DPP, and SSD construct low-redundancy reranked lists through incremental item selection, subset modeling, or vector-space processing.

## Core judgment
Compare algorithms after fixing objectives and similarity. MMR incrementally balances relevance and redundancy; DPP models repulsion at the set level; SSD uses vector orthogonalization. Candidate scale, interpretability, and compute budget determine the choice. This card does not redefine diversity metrics.

## Engineering checks
Use identical candidates and relevance guardrails to compare coverage, adjacent repetition, request computation time, and parameter sensitivity. Record quality fluctuations from approximation.

## Book evidence
Original Chinese edition: `第七章-重排模块.pdf`, PDF pages 10–18, sections 7.5.1–7.5.3. English preview: `ch07.pdf`, PDF pages 9–17. [English PDF](../../../../editions/en/ch07.pdf); [Chinese PDF](../../../../editions/en/ch07.pdf#page=9).

## Extended guidance
Establish benefits against a simple diversification baseline, then use actual P99 and candidate counts to decide whether a more expensive algorithm is justified.
