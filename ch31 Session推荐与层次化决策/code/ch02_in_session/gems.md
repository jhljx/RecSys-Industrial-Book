# GeMS模型：生成式列表解码

来源：Generative Slate Recommendation with Reinforcement Learning（deffayet2023generative），第 31.2.6 节。

## 算法对应

用曝光和点击预训练变分模型，再在潜空间优化策略。冻结解码器限定了策略可达的组合。

模型见 [build 与 step](gems.py)。build 注册 encoder、decoder、actor、critic。step 接收在线网络 m、缓动目标 z 和一批交互，返回优化目标与推理首项。

## 复现实验

从 code 目录运行：

```bash
python3 ch02_in_session/gems.py --steps 32
```

[MOCK] 在 replay.py 中将偏好和物品单位化，加入噪声后取有序曝光，按首项亲和度构造反馈。Adam 在八个固定批次上循环训练，最后在独立种子上报告 test_loss 和首项亲和度 first_item_affinity。后者不能评价整张列表或真实留存。

## 建议检查

分开测重构正确率和新列表覆盖率。重构好不保证可控。

## 与论文的差异

[MOCK] 16 个固定物品，32 个样本一批；合成反馈与缩小网络不复现论文指标。先训练列表和点击重构，再用后验均值做离线 TD，省略在线采样。
