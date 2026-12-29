# HRL-PRP模型：地点历史去噪

来源：Hierarchical Reinforcement Learning for Point of Interest Recommendation（xiao2024hierarchical），第 31.4.6 节。

## 算法对应

以目标地点为条件修正访问记录，再聚合地点偏好。偶然到访不一定反映稳定兴趣。

模型见 [build 与 step](prp.py)。build 注册 high、low、rank、attention。step 接收在线网络 m、缓动目标 z 和一批交互，返回优化目标与推理首项。

## 复现实验

从 code 目录运行：

```bash
python3 ch04_hierarchical/prp.py --steps 32
```

[MOCK] 在 replay.py 中将偏好和物品单位化，加入噪声后取有序曝光，按首项亲和度构造反馈。Adam 在八个固定批次上循环训练，最后在独立种子上报告 test_loss 和首项亲和度 first_item_affinity。后者不能评价整张列表或真实留存。

## 建议检查

注入异地访问，对比筛选掩码和排名变化。低频访问也可能是新兴趣。

## 与论文的差异

[MOCK] 16 个固定物品，32 个样本一批；合成反馈与缩小网络不复现论文指标。六条历史、单轨迹采样，预热后联合更新而非多轮交替。
