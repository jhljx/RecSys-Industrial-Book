# NSI-HRL模型：分层新颖性意图

来源：Hierarchical Reinforcement Learning for Modeling User Novelty-Seeking Intent in Recommender Systems（li2023hierarchical），第 31.4.5 节。

## 算法对应

以会话级探索方向指导交互级新颖性选择。单项冷门不等于整单多样。

模型见 [build 与 step](nsi.py)。build 注册 high、low、baseline。step 接收在线网络 m、缓动目标 z 和一批交互，返回优化目标与推理首项。

## 复现实验

从 code 目录运行：

```bash
python3 ch04_hierarchical/nsi.py --steps 32
```

[MOCK] 在 replay.py 中将偏好和物品单位化，加入噪声后取有序曝光，按首项亲和度构造反馈。Adam 在八个固定批次上循环训练，最后在独立种子上报告 test_loss 和首项亲和度 first_item_affinity。后者不能评价整张列表或真实留存。

## 建议检查

并列报告平均评分、列表内距离和局部新颖性。探索意愿随访问场景变化。

## 与论文的差异

[MOCK] 16 个固定物品，32 个样本一批；合成反馈与缩小网络不复现论文指标。三个离散探索等级与四步合成评分，使用策略梯度。
