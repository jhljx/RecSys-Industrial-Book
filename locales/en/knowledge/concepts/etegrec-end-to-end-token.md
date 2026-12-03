---
lang: en
id: etegrec-end-to-end-token
title: ETEGRec End-to-End Item Tokens
chapter: 9
prerequisites: [one-stage-generative-alignment]
---

## Definition
ETEGRec jointly learns discrete item tokens and generative recommendation so downstream objectives constrain token construction.

## Core judgment
Joint objectives promote alignment, but encoding updates affect historical behavior tokens and reverse item mappings.

## Engineering checks
Validate history compatibility after encoding updates, token utilization, recommendation gains, and training cost.

## Book evidence
English preview: `ch09.pdf`, PDF pages 17–20. [English PDF](../../../../editions/en/ch09.pdf).

Original Chinese edition: `第九章-生成式推荐模块.pdf`, PDF pages 17–20. [Chinese PDF](../../../../ch09%20生成式推荐模块/第九章-生成式推荐模块.pdf).

## Extended guidance
Include tokenizer-version migration in the engineering cost of a single-stage approach.
