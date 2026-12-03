---
id: two-tower
title: Two-Tower Retrieval
chapter: 10
prerequisites: [multi-recall]
lang: en
---

## Definition
Encode users and items separately and retrieve items by their match in a shared representation space.

## Core judgment
Independent item encoding enables offline embedding computation and online ANN search.

## Engineering checks
Inspect sample construction, embedding versions, retrieval metrics, and online candidate contribution.

## Applicability and trade-offs
Consider two-tower ANN when a large catalog requires fast retrieval and item embeddings can be precomputed. Separate encoders support efficient indexing, but complex user–item interactions cannot be applied to every item at retrieval time. Validate richer interactions after candidate generation. Two-tower retrieval commonly runs alongside collaborative, graph, and sequence channels.

## Validation
Compare offline retrieval quality, latency, coverage, and incremental contributions using the same candidate population and index version. Check popularity bias in in-batch negatives. When changing sampling or temperature, compare training distributions and retrieval outcomes; a lower loss alone does not establish online gains.

## Common misinterpretations
If an offline improvement yields no online candidate gain, distinguish sampling bias, inconsistent embedding/index versions, and changed contributions after multi-route deduplication. Replacing the model without checking the retrieval pipeline cannot locate the cause.

## Book evidence
English preview: `ch10.pdf`, PDF pages 45–49. Original Chinese edition: `第十章-召回模型.pdf`, PDF pages 58–61. [English PDF](../../../../editions/en/ch10.pdf#page=45); [Chinese PDF](../../../../ch10%20召回模型/第十章-召回模型.pdf#page=58). Pagination is independent between editions.

## Extended guidance
Two-tower retrieval trades interaction expressiveness for efficiency. Verify model, embedding, and index versions as one pipeline. Equal-population comparisons and incremental attribution are engineering validation suggestions, not fixed acceptance thresholds prescribed by the book.
