---
lang: en
id: multi-recall
title: Multi-Channel Retrieval
chapter: 4
prerequisites: [recsys-funnel]
---

## Definition

Multi-channel retrieval uses several candidate-generation channels in parallel or in combination to collect items from different sources for a request.

## Core judgment

Different interest signals and content sources expand coverage. Complementarity matters more than channel count alone.

## Engineering checks

Monitor candidate counts, overlap, valid exposure rates, and contributions to subsequent ranking separately for each channel.

## Book evidence

English preview: `ch04.pdf`, PDF pages 2–3. Original Chinese edition: `第四章-召回与过滤模块.pdf`, PDF page 3. [English PDF](../../../../editions/en/ch04.pdf#page=2).

## Extended guidance

A new channel must demonstrate incremental contribution in an experiment; offline hits alone are insufficient.
