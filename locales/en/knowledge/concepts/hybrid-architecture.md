---
lang: en
id: hybrid-architecture
title: Hybrid Recommendation Architecture
chapter: 2
prerequisites: [recsys-funnel]
---

## Definition

A hybrid architecture lets multiple recommendation signals, algorithms, or strategies participate in candidate generation and result organization.

## Core judgment

Combining signals or strategies at candidate, score, or list level can complement coverage, accuracy, and business constraints.

## Engineering checks

Specify combination points, conflict rules, additional latency, failure isolation, and each strategy's incremental contribution.

## Book evidence

English translation preview: `ch02.pdf`, PDF pages 1–2. English and Chinese pagination are independent. [English PDF](../../../../editions/en/ch02.pdf).

Original Chinese edition: `第二章-推荐系统架构.pdf`, PDF pages 1–2. This chapter specifically discusses platform-level blending of independent business recommenders. [Chinese source](../../../../ch02%20推荐系统架构/第二章-推荐系统架构.pdf#page=1); [English preview](../../../../editions/en/ch02.pdf).

## Extended guidance

More combined strategies require unified reason codes and ablations to preserve attribution. Do not conflate platform-level blending with algorithm-level hybridization.
