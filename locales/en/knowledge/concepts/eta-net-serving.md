---
id: eta-net-serving
title: ETA-Net Long-Sequence Serving
chapter: 20
prerequisites: [eta-simhash-retrieval]
lang: en
---

## Definition
Hash history retrieval joins the CTR backbone for retrieve-then-predict serving.

## Key judgment
Benefits depend on feature storage and the serving computation path.

## Engineering checks
Check retrieval/model versions, batched candidate inference, cache hits, and failure fallback.

## Book evidence
English preview: `ch20.pdf`, PDF pages 47–48. Original Chinese edition: `第二十章-用户兴趣与序列建模.pdf`, PDF pages 62–64. [English PDF](../../../../editions/en/ch20.pdf#page=47); [Chinese PDF](../../../../ch20%20用户兴趣与序列建模/第二十章-用户兴趣与序列建模.pdf#page=62).

## Extended guidance
Preencoding and reliable services matter; hash failures require fallback.
