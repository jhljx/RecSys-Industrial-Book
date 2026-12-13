---
id: ch21-esmm-product-supervision
title: ESMM product supervision and CVR label boundaries
chapter: 21
prerequisites: [multi-task-experts]
---

## Definition

Supervise CTR and CTCVR on impression samples and construct the joint probability as CTR×CVR. The CVR branch learns indirectly through the product loss.

## Core judgment

An unclicked sample can have a zero CTCVR label, but its post-click conversion outcome is unobserved. Using such samples directly as CVR negatives changes the target; training over the entire space does not automatically establish unbiased CVR.

## Engineering checks

Check event linkage and attribution windows for impressions, clicks, and conversions, including the label condition that a conversion requires a click. Compare CVR calibration in the click space, CTCVR calibration over all impressions, and low-CTR buckets. Do not replace the product computation graph with division of independent predictions.

## Book evidence

English edition: `ch21.pdf`, PDF pages 5–8 (Section 21.1.2); chapter-local physical pages.

Chinese edition: `第二十一章-多目标与多场景建模.pdf`, Chinese chapter PDF pages 5–7 (Section 21.1.2). These are 1-based physical pages in the Chinese chapter PDF, not English PDF pages.

## Extended guidance

Handle delayed feedback, impression policies, and cross-device attribution separately. Improved joint-probability fit is insufficient to identify counterfactual CVR for all unclicked samples.
