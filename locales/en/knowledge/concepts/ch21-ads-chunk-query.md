---
id: ch21-ads-chunk-query
title: ADS PCRG multiple queries and chunk budgets
chapter: 21
prerequisites: [ch21-ads-sequence-transform]
---

## Definition

PCRG combines candidate-item and scenario features to generate position-private queries and adds a candidate-shared representation. For long sequences, positions within each contiguous chunk can reuse a query.

## Core judgment

Chunking reduces the output size from T×d_Q to G×d_Q, saving generation cost at the expense of position differences. Candidate-dependent queries cannot be treated as request-independent historical precomputation.

## Engineering checks

Check chunk boundaries, expansion of the final chunk, and the shared-query residual. Compare a single query, per-position queries, and chunked queries with different G values. Record time, memory, and gains as candidate count and sequence length vary; verify padding-position handling.

## Book evidence

English edition: `ch21.pdf`, PDF pages 76–78 (Section 21.3.8.2); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 70–72 (Section 21.3.8; focus: Section 21.3.8.2). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Chunk size depends on local behavioral continuity and the online candidate budget. Candidate cache keys must include the item and conditioning-version identifiers.
