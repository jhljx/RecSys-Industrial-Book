# SlateQ模型：条件选择价值分解

来源：SlateQ: A Tractable Decomposition for Reinforcement Learning with Recommendation Sets（ie2019slateq），第 31.2.4 节。

## 算法对应

按选择概率聚合被选物品的长期价值。加入竞争项会改变原物品的选择概率。

模型见 [build 与 step](slateq.py)。build 注册 q、choice。step 接收在线网络 m、缓动目标 z 和一批交互，返回优化目标与推理首项。

## 复现实验

从 code 目录运行：

```bash
python3 ch02_in_session/slateq.py --steps 32
```

[MOCK] 在 replay.py 中将偏好和物品单位化，加入噪声后取有序曝光，按首项亲和度构造反馈。Adam 在八个固定批次上循环训练，最后在独立种子上报告 test_loss 和首项亲和度 first_item_affinity。后者不能评价整张列表或真实留存。

## 建议检查

枚举小列表并把无选择纳入概率和。一次消费多项时需重审分解。

## 与论文的差异

[MOCK] 16 个固定物品，32 个样本一批；合成反馈与缩小网络不复现论文指标。枚举二元集合，不选择价值固定为零；合成日志只标第一项点击。
