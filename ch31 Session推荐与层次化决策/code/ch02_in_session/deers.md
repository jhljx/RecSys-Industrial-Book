# DEERS模型：双路反馈与成对价值

来源：Recommendations with Negative Feedback via Pairwise Deep Reinforcement Learning（zhao2018recommendations），第 31.2.1 节。

## 算法对应

分别编码正负历史，用同类竞争物品比较动作价值。成对差异补充单条时序差分信号。

模型见 [build 与 step](deers.py)。build 注册 pos、neg、q。step 接收在线网络 m、缓动目标 z 和一批交互，返回优化目标与推理首项。

## 复现实验

从 code 目录运行：

```bash
python3 ch02_in_session/deers.py --steps 32
```

[MOCK] 在 replay.py 中将偏好和物品单位化，加入噪声后取有序曝光，按首项亲和度构造反馈。Adam 在八个固定批次上循环训练，最后在独立种子上报告 test_loss 和首项亲和度 first_item_affinity。后者不能评价整张列表或真实留存。

## 建议检查

检查跳过后只有负序列移动，并消融竞争项。不同类目不宜随意配对。

## 与论文的差异

[MOCK] 16 个固定物品，32 个样本一批；合成反馈与缩小网络不复现论文指标。用正负掩码 GRU 和近邻异反馈代替真实同类竞争日志。
