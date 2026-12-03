---
lang: en
id: offline-online-architecture
title: The Delivery Boundary Between Offline Production and Online Requests
chapter: 2
prerequisites: [recsys-funnel]
---

## Definition

This boundary connects published batch-computed features, models, and indexes to their use in real-time requests.

## Core judgment

Offline production generates samples, features, models, and indexes; online requests obtain the latest available user and item information. Before choosing publication frequency, distinguish signals requiring real-time updates from those that can be published periodically.

## Engineering checks

List update schedules and versions for models, user features, item forward-index features, and retrieval indexes. Compare request-time data with training-sample time semantics and inspect missing-data and delay paths.

## Book evidence

English translation preview: `ch02.pdf`, PDF pages 4–7. English and Chinese pagination are independent. [English PDF](../../../../editions/en/ch02.pdf).

Original Chinese edition: `第二章-推荐系统架构.pdf`, PDF pages 5–8, Section 2.3. [Chinese source](../../../../ch02%20推荐系统架构/第二章-推荐系统架构.pdf#page=5); [English preview](../../../../editions/en/ch02.pdf).

## Extended guidance

Version snapshots and rollback drills reduce cross-service mixing of old and new data. This card addresses delivery boundaries rather than the full design of online failure handling.
