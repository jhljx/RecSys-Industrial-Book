---
lang: en
id: recsys-funnel
title: Recommendation Funnel
chapter: 2
prerequisites: []
---

## Definition

The recommendation funnel progressively narrows candidates through retrieval, selection, and ranking until a display list is formed.

## Core judgment

Progressively shrinking candidate sets balances quality and latency. Later stages use heavier models on fewer items.

## Engineering checks

Record each stage's input volume, pass rate, latency, and failure fallback rather than monitoring only final metrics.

## Book evidence

English translation preview: `ch02.pdf`, PDF pages 2–3. English and Chinese pagination are independent. [English PDF](../../../../editions/en/ch02.pdf).

Original Chinese edition: `第二章-推荐系统架构.pdf`, PDF pages 3–4, Section 2.2. The original card also cites PDF page 1 for architecture context. [Chinese source](../../../../ch02%20推荐系统架构/第二章-推荐系统架构.pdf#page=3); [English preview](../../../../editions/en/ch02.pdf).

## Extended guidance

Capacity design also requires business QPS and measurements on actual hardware.
