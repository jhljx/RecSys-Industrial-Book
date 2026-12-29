# MOOC-HRL模型：课程画像修正

来源：Hierarchical Reinforcement Learning for Course Recommendation in MOOCs（zhang2019hierarchical），第 31.4.2 节。

## 算法对应

先判断是否修订历史，再对课程逐项取舍。筛选收益应相对原画像衡量。

模型见 [build 与 step](mooc.py)。build 注册 high、low、rank。step 接收在线网络 m、缓动目标 z 和一批交互，返回优化目标与推理首项。

## 复现实验

从 code 目录运行：

```bash
python3 ch04_hierarchical/mooc.py --steps 32
```

[MOCK] 在 replay.py 中将偏好和物品单位化，加入噪声后取有序曝光，按首项亲和度构造反馈。Adam 在八个固定批次上循环训练，最后在独立种子上报告 test_loss 和首项亲和度 first_item_affinity。后者不能评价整张列表或真实留存。

## 建议检查

比较筛选前后目标课程对数似然。空画像要有兜底。

## 与论文的差异

[MOCK] 16 个固定物品，32 个样本一批；合成反馈与缩小网络不复现论文指标。用目标点积注意力和一次采样估计筛选收益，不使用完整课程序列网络。
