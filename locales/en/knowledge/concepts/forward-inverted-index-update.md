---
id: forward-inverted-index-update
title: Coordinated Forward and Inverted Index Updates
chapter: 16
prerequisites: [offline-pipeline]
lang: en
---

## Definition
Update item-ID attribute records and attribute-to-item candidate records to reflect the same changed state.

## Key judgment
Updating only one side creates unresolved candidates or stale attributes. Full and incremental updates share input versions and visibility boundaries.

## Engineering checks
Record full-build cutoffs, shard completion, and output versions; switch after validation. Incremental updates reread current documents by Item ID, remove old tags, insert new ones, delete removed items, and check that inverted IDs resolve in the forward index.

## Book evidence
English preview: `ch16.pdf`, PDF pages 55–59. Original Chinese edition: `第十六章-推荐系统离线服务.pdf`, PDF pages 60–62; 63–65. [English PDF](../../../../editions/en/ch16.pdf#page=55); [Chinese PDF](../../../../ch16%20推荐系统离线服务/第十六章-推荐系统离线服务.pdf#page=60).

## Extended guidance
Cross-storage atomicity and replay recovery depend on real infrastructure. Teaching examples do not establish production transaction guarantees.
