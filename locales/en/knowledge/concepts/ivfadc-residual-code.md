---
id: ivfadc-residual-code
title: IVFADC Residual Quantization
chapter: 18
prerequisites: [quantization]
lang: en
---

## Definition
Use coarse clustering to narrow the search, then product-quantize residuals relative to cluster centers.

## Key judgment
More probed lists may not compensate for quantization error; tune encoding error and search coverage together.

## Engineering checks
Sweep nprobe and code length under the same memory budget; record recall, index size, and P99.

## Book evidence
English preview: `ch18.pdf`, PDF pages 32–34. Original Chinese edition: `第十八章-向量检索系统.pdf`, PDF pages 35–38. [English PDF](../../../../editions/en/ch18.pdf#page=32); [Chinese PDF](../../../../ch18%20向量检索系统/第十八章-向量检索系统.pdf#page=35).

## Extended guidance
Revalidate distance-ranking errors when codebook-training distributions drift.
