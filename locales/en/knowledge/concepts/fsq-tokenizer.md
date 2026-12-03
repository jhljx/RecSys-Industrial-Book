---
lang: en
id: fsq-tokenizer
title: FSQ Finite Scalar Quantization
chapter: 9
prerequisites: [semantic-id]
---

## Definition
FSQ maps scalars in a low-dimensional continuous representation to finite values, whose Cartesian product forms an implicit codebook.

## Core judgment
There is no conventional vector-codebook lookup; the number of levels and compressed dimensions jointly limit representation capacity.

## Engineering checks
Record per-dimension distributions, combination utilization, and quantization error. Compare downstream metrics with VQ and RQ methods.

## Book evidence
English preview: `ch09.pdf`, PDF pages 8. [English PDF](../../../../editions/en/ch09.pdf).

Original Chinese edition: `第九章-生成式推荐模块.pdf`, PDF pages 8–9. [Chinese PDF](../../../../ch09%20生成式推荐模块/第九章-生成式推荐模块.pdf).

## Extended guidance
Distinguish finite scalar quantization from the engineering effects of simply rounding vector elements.
