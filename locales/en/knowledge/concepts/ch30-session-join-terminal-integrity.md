---
id: ch30-session-join-terminal-integrity
title: Session Join Completeness and False Termination
chapter: 30
prerequisites: [ch30-stable-fusion-operations]
lang: en
---

## Definition

Distinguish actual session endings from next requests that are not yet joined or fail association, making transition termination semantics trustworthy.

## Key judgment

Join failures increase the final-sample rate, change value targets, and drive action-distribution drift. The terminal-sample rate is a training-data quality signal.

## Engineering checks

- Monitor join completeness, delay, and final-sample rates by time, activity cohort, and sample version.
- Inject late next requests and join failures; verify that isolation, backfill, or suspended updates prevent false terminations from entering training.

## Book evidence

English preview: `ch30.pdf`, PDF pages 39–40 (Section 30.7).

## Extended guidance

Waiting windows, late backfill, and error thresholds are engineering choices. A missing next request in logs does not establish that the user has left.
