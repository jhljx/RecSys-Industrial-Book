# HRL-Rec模型：频道条件下的选品

来源：Hierarchical Reinforcement Learning for Integrated Recommendation（xie2021hierarchical），第 31.4.4 节。

## 算法对应

先选内容来源，再在可用物品中兼顾准确性和多样性。频道偏好不能替代物品相关性。

模型见 [build 与 step](hrlrec.py)。build 注册 channel、item、ctr。step 接收在线网络 m、缓动目标 z 和一批交互，返回优化目标与推理首项。

## 复现实验

从 code 目录运行：

```bash
python3 ch04_hierarchical/hrlrec.py --steps 32
```

[MOCK] 在 replay.py 中将偏好和物品单位化，加入噪声后取有序曝光，按首项亲和度构造反馈。Adam 在八个固定批次上循环训练，最后在独立种子上报告 test_loss 和首项亲和度 first_item_affinity。后者不能评价整张列表或真实留存。

## 建议检查

固定频道序列测量重复率和新颖性。供给不足可能使条件动作无效。

## 与论文的差异

[MOCK] 16 个固定物品，32 个样本一批；合成反馈与缩小网络不复现论文指标。单步策略梯度和行为交叉熵代替多步价值学习与相似度惩罚。
