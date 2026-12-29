# UOEP模型：分位风险与多策略探索

来源：Reinforcing Long-Term Performance in Recommender Systems with User-Oriented Exploration Policy（zhang2024reinforcing），第 31.3.4 节。

## 算法对应

不同策略关注回报分布的不同部分，由统一价值模型选动作。低收益群体的改善会被总均值遮盖。

模型见 [build 与 step](uoep.py)。build 注册 phi、enc、actors。step 接收在线网络 m、缓动目标 z 和一批交互，返回优化目标与推理首项。

## 复现实验

从 code 目录运行：

```bash
python3 ch03_cross_session/uoep.py --steps 32
```

[MOCK] 在 replay.py 中将偏好和物品单位化，加入噪声后取有序曝光，按首项亲和度构造反馈。Adam 在八个固定批次上循环训练，最后在独立种子上报告 test_loss 和首项亲和度 first_item_affinity。后者不能评价整张列表或真实留存。

## 建议检查

逐策略记录候选入选率和尾部回报。分位估计不准时风险排序不稳。

## 与论文的差异

[MOCK] 16 个固定物品，32 个样本一批；合成反馈与缩小网络不复现论文指标。三个风险水平、离散物品策略、固定离线回放，省略在线采集。
