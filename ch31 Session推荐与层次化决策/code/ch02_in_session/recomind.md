# RecoMind模型：模拟器的多步误差

来源：RecoMind: A Reinforcement Learning Framework for Optimizing In-Session User Satisfaction in Recommendation Systems（ayed2025recomind），第 31.2.8 节。

## 算法对应

借助反馈模拟器滚动交互并训练价值网络。策略会主动放大模拟器高估的动作。

模型见 [build 与 step](recomind.py)。build 注册 sim、q。step 接收在线网络 m、缓动目标 z 和一批交互，返回优化目标与推理首项。

## 复现实验

从 code 目录运行：

```bash
python3 ch02_in_session/recomind.py --steps 32
```

[MOCK] 在 replay.py 中将偏好和物品单位化，加入噪声后取有序曝光，按首项亲和度构造反馈。Adam 在八个固定批次上循环训练，最后在独立种子上报告 test_loss 和首项亲和度 first_item_affinity。后者不能评价整张列表或真实留存。

## 建议检查

按步长核对留出轨迹的退出率和奖励误差。模拟收益不能当作线上增益。

## 与论文的差异

[MOCK] 16 个固定物品，32 个样本一批；合成反馈与缩小网络不复现论文指标。单机三步期望反馈代替分布式采样与生产模拟器。
