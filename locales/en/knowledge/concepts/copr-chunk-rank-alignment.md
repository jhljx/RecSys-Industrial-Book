---
id: copr-chunk-rank-alignment
title: COPR Chunk Sampling and Rank Alignment
chapter: 22
prerequisites: [pre-ranking-chain-consistency]
lang: en
---

## Definition
COPR samples chunks of the ranking order, uses a plug-in alignment module to learn pre-ranking/ranking ECPM order, and weights ranking loss by ΔNDCG.

## Key judgment
Full-list alignment is costly and can be dominated by easy examples. Chunks and ranking-gain weights emphasize pairs affecting downstream order.

## Engineering checks
Build chunks within the same request and downstream order. Check CTR, bid, and calibration conventions in ECPM; compare chunk counts, pair counts, ΔNDCG weights, and online latency.

## Book evidence
English preview: `ch22.pdf`, PDF pages 7–9. Original Chinese edition: `第二十二章-链路一致性建模.pdf`, PDF pages 9–12. [English PDF](../../../../editions/en/ch22.pdf#page=7); [Chinese PDF](../../../../ch22%20链路一致性建模/第二十二章-链路一致性建模.pdf#page=9).

## Extended guidance
Reassess alignment when downstream teacher ordering changes; teaching bids and feedback are [MOCK].
