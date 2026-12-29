# SlateWolpertinger模型：原型动作近邻搜索

来源：Scalable Deep Q-Learning for Session-Based Slate Recommendation（singha2023scalable），第 31.2.7 节。

## 算法对应

围绕连续原型找近邻，再用选择概率和价值构造列表。索引召回决定精排上限。

模型见 [build 与 step](wolpertinger.py)。build 注册 actor、choice、q。step 接收在线网络 m、缓动目标 z 和一批交互，返回优化目标与推理首项。

## 复现实验

从 code 目录运行：

```bash
python3 ch02_in_session/wolpertinger.py --steps 32
```

[MOCK] 在 replay.py 中将偏好和物品单位化，加入噪声后取有序曝光，按首项亲和度构造反馈。Adam 在八个固定批次上循环训练，最后在独立种子上报告 test_loss 和首项亲和度 first_item_affinity。后者不能评价整张列表或真实留存。

## 建议检查

比较近邻集和全库最优集合的价值差。向量换版需要重建索引。

## 与论文的差异

[MOCK] 16 个固定物品，32 个样本一批；合成反馈与缩小网络不复现论文指标。精确取六近邻，用高价值组合质心监督原型。
