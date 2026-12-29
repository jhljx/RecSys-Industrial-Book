---
id: ch33-quota
title: Exploration quotas in pre-ranking
chapter: 33
prerequisites: [ch33-retrieval]
lang: en
---

## Definition

Reserve a limited number of places at truncation.

## Key judgment

An added item may displace a high scorer at fixed capacity.

## Engineering checks

- Sweep quotas and track displaced scores, survival and measured costs.

## Book evidence

English preview: `ch33.pdf`, PDF pages 8–9 (Section 33.6.2).

## Extended guidance

Return unused slots to the baseline.
