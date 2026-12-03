---
lang: en
id: recommendation-log-contract
title: Recommendation Request and Feedback Logging Contracts
chapter: 2
prerequisites: [offline-online-architecture]
---

## Definition

A logging contract specifies how requests, impressions, interactions, and experiment records are identified, joined, and interpreted.

## Core judgment

Online decisions can reliably feed training and evaluation only when requests, exposure, feedback, and experiments are stored with joinable identifiers and time semantics. Aggregate reports cannot replace request-level facts.

## Engineering checks

Verify request, user/device, and item IDs; exposure and interaction timestamps; scene; experiment bucket; and feature/model version join keys. Distinguish streaming freshness requirements from warehouse delays, and check missing and duplicate logs.

## Book evidence

English translation preview: `ch02.pdf`, PDF pages 11–14. English and Chinese pagination are independent. [English PDF](../../../../editions/en/ch02.pdf).

Original Chinese edition: `第二章-推荐系统架构.pdf`, PDF pages 15–18, Section 2.6 and its log examples. [Chinese source](../../../../ch02%20推荐系统架构/第二章-推荐系统架构.pdf#page=15); [English preview](../../../../editions/en/ch02.pdf).

## Extended guidance

Data minimization, retention limits, and privacy requirements need additional implementation. This observation contract does not replace point-in-time feature joins.
