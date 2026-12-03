---
id: hnsw
title: HNSW
chapter: 18
prerequisites: [ann-index]
lang: en
---

## Definition
A layered nearest-neighbor graph navigated from sparse upper levels to a complete bottom level.

## Key judgment
Hierarchical navigation offers high retrieval quality at additional memory and construction cost.

## Engineering checks
Tune graph degree, construction search width, and query search width together.

## Book evidence
English preview: `ch18.pdf`, PDF pages 34–38. Original Chinese edition: `第十八章-向量检索系统.pdf`, PDF pages 42. [English PDF](../../../../editions/en/ch18.pdf#page=34); [Chinese PDF](../../../../ch18%20向量检索系统/第十八章-向量检索系统.pdf#page=42).

## Extended guidance
Measure parameter benefits on the target hardware.
