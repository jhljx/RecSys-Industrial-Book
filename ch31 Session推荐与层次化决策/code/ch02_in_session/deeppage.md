# DeepPage模型：页面空间关联

来源：Deep Reinforcement Learning for Page-wise Recommendations（zhao2018deep），第 31.2.3 节。

## 算法对应

用二维卷积汇聚相邻格子，并由策略生成页面表示。交换布局可能改变整体价值。

模型见 [build 与 step](deeppage.py)。build 注册 history、cnn、advance、decoder、critic。step 接收在线网络 m、缓动目标 z 和一批交互，返回优化目标与推理首项。

## 复现实验

从 code 目录运行：

```bash
python3 ch02_in_session/deeppage.py --steps 32
```

[MOCK] 在 replay.py 中将偏好和物品单位化，加入噪声后取有序曝光，按首项亲和度构造反馈。Adam 在八个固定批次上循环训练，最后在独立种子上报告 test_loss 和首项亲和度 first_item_affinity。后者不能评价整张列表或真实留存。

## 建议检查

固定物品集合，只交换行列后比较估值。跨设备需先统一坐标。

## 与论文的差异

[MOCK] 16 个固定物品，32 个样本一批；合成反馈与缩小网络不复现论文指标。只保留 2×2 布局、单步页面更新与首格检索，不模拟滚动。
