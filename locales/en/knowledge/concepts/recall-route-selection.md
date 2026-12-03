---
lang: en
id: recall-route-selection
title: Selecting Retrieval Technologies
chapter: 4
prerequisites: [multi-recall]
---

## Definition

Retrieval technology selection chooses candidate-generation channels and their applications based on available interaction, content, embedding, or graph signals.

## Core judgment

Collaborative filtering exploits co-occurrence; content and rule channels offer controllable supply; embeddings capture interests in representation space; graphs expose higher-order relationships. Choose channels for their signals and incremental candidate value rather than applying one model everywhere.

## Engineering checks

Compare cold-start coverage, update frequency, index-maintenance costs, overlap with existing channels, and effective downstream exposures. Establish source identifiers before adding channels.

## Book evidence

English preview: `ch04.pdf`, PDF pages 4–7, section 4.3. Original Chinese edition: `第四章-召回与过滤模块.pdf`, PDF pages 5–8. [English PDF](../../../../editions/en/ch04.pdf#page=4).

## Extended guidance

Before launch, compare marginal benefit under equal resource budgets. This card does not cover deduplication or quotas; see retrieval fusion.
