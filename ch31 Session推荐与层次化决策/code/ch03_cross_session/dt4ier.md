# DT4IER模型：双回报条件序列

来源：Sequential Recommendation for Optimizing Both Immediate Feedback and Long-term Retention（liu2024sequential），第 31.3.3 节。

## 算法对应

用即时反馈与留存目标共同条件化下一动作。两个高目标可能在日志中从未同时出现。

模型见 [build 与 step](dt4ier.py)。build 注册 returns、decoder、dropout、head。step 接收在线网络 m、缓动目标 z 和一批交互，返回优化目标与推理首项。

## 复现实验

从 code 目录运行：

```bash
python3 ch03_cross_session/dt4ier.py --steps 32
```

[MOCK] 在 replay.py 中将偏好和物品单位化，加入噪声后取有序曝光，按首项亲和度构造反馈。Adam 在八个固定批次上循环训练，最后在独立种子上报告 test_loss 和首项亲和度 first_item_affinity。后者不能评价整张列表或真实留存。

## 建议检查

固定历史扫描二维目标，核查联合支持。高目标不是收益承诺。

## 与论文的差异

[MOCK] 16 个固定物品，32 个样本一批；合成反馈与缩小网络不复现论文指标。把四个位置视作短轨迹，以非终止代理留存，仅为因果掩码示例。
