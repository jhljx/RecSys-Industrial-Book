# SHPI模型：短视窗末端补偿

来源：Improving Long-Term Metrics in Recommendation Systems using Short-Horizon Reinforcement Learning（mazoure2021improving），第 31.3.1 节。

## 算法对应

在截断位置接入参考策略的延续价值。真实终止和人为截断使用不同掩码。

模型见 [build 与 step](shpi.py)。build 注册 policy、baseline。step 接收在线网络 m、缓动目标 z 和一批交互，返回优化目标与推理首项。

## 复现实验

从 code 目录运行：

```bash
python3 ch03_cross_session/shpi.py --steps 32
```

[MOCK] 在 replay.py 中将偏好和物品单位化，加入噪声后取有序曝光，按首项亲和度构造反馈。Adam 在八个固定批次上循环训练，最后在独立种子上报告 test_loss 和首项亲和度 first_item_affinity。后者不能评价整张列表或真实留存。

## 建议检查

固定前缀，分别置零与保留尾值，比较动作排序。参考策略漂移会污染补偿。

## 与论文的差异

[MOCK] 16 个固定物品，32 个样本一批；合成反馈与缩小网络不复现论文指标。两步均匀日志，截断权重为 5，以固定状态收益近似参考价值。
