# HiFI模型：曝光约束与动态乘子

来源：HiFI: Hierarchical Fairness-aware Integrated Ranking with Constrained Reinforcement Learning（liu2024hifi），第 31.4.7 节。

## 算法对应

频道层以代价约束调整优势，物品层优化点击。约束违背时增大代价权重。

模型见 [build 与 step](hifi.py)。build 注册 gal、cr、ir、cq、cost、iq、dual。step 接收在线网络 m、缓动目标 z 和一批交互，返回优化目标与推理首项。

## 复现实验

从 code 目录运行：

```bash
python3 ch04_hierarchical/hifi.py --steps 32
```

[MOCK] 在 replay.py 中将偏好和物品单位化，加入噪声后取有序曝光，按首项亲和度构造反馈。Adam 在八个固定批次上循环训练，最后在独立种子上报告 test_loss 和首项亲和度 first_item_affinity。后者不能评价整张列表或真实留存。

## 建议检查

收紧预算，跟踪乘子、曝光偏差和点击损失。不可行预算无法靠增大乘子解决。

## 与论文的差异

[MOCK] 16 个固定物品，32 个样本一批；合成反馈与缩小网络不复现论文指标。四频道固定供给，以列表内同频道占比作代价，省略真实配额和曝光历史。
