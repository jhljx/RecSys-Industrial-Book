# MaHRL模型：多目标抽象与内在奖励

来源：MaHRL: Multi-goals Abstraction Based Deep Hierarchical Reinforcement Learning for Recommendations（zhao2020mahrl），第 31.4.3 节。

## 算法对应

高层生成多目标，低层用目标匹配与环境反馈学习。内在奖励可能挤占真实收益。

模型见 [build 与 step](mahrl.py)。build 注册 high、low、hq、lq。step 接收在线网络 m、缓动目标 z 和一批交互，返回优化目标与推理首项。

## 复现实验

从 code 目录运行：

```bash
python3 ch04_hierarchical/mahrl.py --steps 32
```

[MOCK] 在 replay.py 中将偏好和物品单位化，加入噪声后取有序曝光，按首项亲和度构造反馈。Adam 在八个固定批次上循环训练，最后在独立种子上报告 test_loss 和首项亲和度 first_item_affinity。后者不能评价整张列表或真实留存。

## 建议检查

分别回放目标切换和低层选品，核查两套经验。目标坍缩会削弱分层。

## 与论文的差异

[MOCK] 16 个固定物品，32 个样本一批；合成反馈与缩小网络不复现论文指标。用日志分段均值近似历史子目标，共用离线批次。
