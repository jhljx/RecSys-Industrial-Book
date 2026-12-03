---
id: fallback
title: Degradation and Fallback
chapter: 17
prerequisites: [overload-control]
lang: en
---

## Definition
Degradation reduces pipeline functionality when dependencies time out or capacity is limited. Fallback supplies prepared alternatives when the main pipeline cannot produce results.

## Key judgment
Degradation trades some personalization for availability. Fallback must be fast, nonempty, explainable, and independent of the failing dependency.

## Engineering checks
Exercise triggers, candidate freshness, recovery, and empty-result boundaries.

## Applicability and trade-offs
For a slow downstream service or partially unavailable model, skip noncritical work, use available results, or choose a lighter policy within the remaining deadline. Use prepared fallback candidates when the main pipeline cannot return a valid list in time. Degradation can retain useful personalization; fallback preserves basic response availability.

## Validation
Exercise one-channel timeouts, complete retrieval failure, and exhausted fallback candidates. Check end-to-end latency, nonempty results, safety filtering, freshness, and recovery. Give fallback independent resources and its own deadline.

## Common misjudgments
A main-path timeout without reserved fallback time can still exceed the overall deadline. A nonempty cached popularity list does not establish content safety or current eligibility; apply required filters before returning it.

## Book evidence
English preview: `ch17.pdf`, PDF pages 2–3. Original Chinese edition: `第十七章-推荐系统在线服务.pdf`, PDF pages 3–5. [English PDF](../../../../editions/en/ch17.pdf#page=2); [Chinese PDF](../../../../ch17%20推荐系统在线服务/第十七章-推荐系统在线服务.pdf#page=3). Also see `第二章-推荐系统架构.pdf`, PDF page 10 ([Chinese PDF](../../../../ch02%20推荐系统架构/第二章-推荐系统架构.pdf#page=10)).

## Extended guidance
The three failure drills and candidate inventory checks below are engineering validation suggestions. Actual fallback order and deadlines depend on pipeline dependencies and business safety rules.
