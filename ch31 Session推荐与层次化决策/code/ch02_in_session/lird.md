# LIRD模型：逐位置权重生成

来源：Deep Reinforcement Learning for List-wise Recommendations（zhao2017deep），第 31.2.2 节。

## 算法对应

策略输出多组向量，依次检索未选物品。首位选择会改变后续可用集合。

模型见 [build 与 step](lird.py)。build 注册 actor、critic。step 接收在线网络 m、缓动目标 z 和一批交互，返回优化目标与推理首项。

## 复现实验

从 code 目录运行：

```bash
python3 ch02_in_session/lird.py --steps 32
```

[MOCK] 在 replay.py 中将偏好和物品单位化，加入噪声后取有序曝光，按首项亲和度构造反馈。Adam 在八个固定批次上循环训练，最后在独立种子上报告 test_loss 和首项亲和度 first_item_affinity。后者不能评价整张列表或真实留存。

## 建议检查

制造两个槽位最高分相同的样本，验证去重和位置折扣。连续向量接近不表示生成列表一致。

## 与论文的差异

[MOCK] 16 个固定物品，32 个样本一批；合成反馈与缩小网络不复现论文指标。使用直通梯度近似离散去重，按位置折扣合成效用替代行为模拟器。
