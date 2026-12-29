# HAC模型：潜在动作与实际列表对齐

来源：Exploration and Regularization of the Latent Action Space in Recommendation（liu2023exploration），第 31.3.2 节。

## 算法对应

共享价值网络比较超动作与列表逆映射。离散选择可能丢失连续策略变化。

模型见 [build 与 step](hac.py)。build 注册 attention、actor、inverse、critic。step 接收在线网络 m、缓动目标 z 和一批交互，返回优化目标与推理首项。

## 复现实验

从 code 目录运行：

```bash
python3 ch03_cross_session/hac.py --steps 32
```

[MOCK] 在 replay.py 中将偏好和物品单位化，加入噪声后取有序曝光，按首项亲和度构造反馈。Adam 在八个固定批次上循环训练，最后在独立种子上报告 test_loss 和首项亲和度 first_item_affinity。后者不能评价整张列表或真实留存。

## 建议检查

同时记录重构误差和换位率，分别扰动两种动作。平均池化可能抹去顺序。

## 与论文的差异

[MOCK] 16 个固定物品，32 个样本一批；合成反馈与缩小网络不复现论文指标。单层注意力与均值逆映射；目标分支使用简化状态。
