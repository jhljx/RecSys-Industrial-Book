---
id: ch33-logging
title: Replayable exploration logs
chapter: 33
prerequisites: [ch33-support]
lang: en
---

## Definition

Preserve candidates, policy, selection probability and feedback times.

## Key judgment

Logging only the random branch misses other routes to the same action.

## Engineering checks

- Recompute final probabilities and check deduplication, reranking and label maturity.

## Book evidence

English preview: `ch33.pdf`, PDF pages 9–10 (Section 33.6.5).

## Extended guidance

Keep historical configurations after policy changes.
