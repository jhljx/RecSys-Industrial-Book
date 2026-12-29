# 核心知识卡目录

本目录是独立撰写的导航层，不替代发布版 PDF。每张卡必须区分 `本书依据` 与 `扩展说明`，并以 PDF 页码作为公开引用坐标。

| ID | 主题 | 主要章节 | 前置知识 |
|---|---|---:|---|
| industrial-recsys-scope | 工业推荐系统全链路 | 0 | 无 |
| cold-start | 冷启动 | 1 | recsys-funnel |
| feedback-loop | 推荐反馈闭环 | 1 | industrial-recsys-scope |
| creator-side-recommendation | 作者侧推荐与供给曝光 | 2 | hybrid-architecture |
| hybrid-architecture | 混合推荐架构 | 2 | recsys-funnel |
| offline-online-architecture | 离线生产与在线请求的交付边界 | 2 | recsys-funnel |
| recommendation-log-contract | 推荐请求日志与反馈数据契约 | 2 | offline-online-architecture |
| recsys-funnel | 推荐漏斗 | 2 | 无 |
| ab-experiment | A/B 实验 | 3 | offline-online-evaluation |
| offline-online-evaluation | 离线与在线评价 | 3 | feedback-loop |
| ranking-evaluation-metrics | 全局区分与列表头部评价 | 3 | offline-online-evaluation |
| filtering | 过滤 | 4 | multi-recall |
| multi-recall | 多路召回 | 4 | recsys-funnel |
| recall-concurrency-isolation | 并行召回的超时与空路隔离 | 4 | multi-recall |
| recall-fusion | 召回融合 | 4 | multi-recall |
| recall-route-selection | 召回技术路线选择 | 4 | multi-recall |
| pre-ranking | 粗排 | 5 | recsys-funnel |
| pre-ranking-chain-consistency | 粗排与精排链路一致性 | 5 | pre-ranking |
| pre-ranking-objective-fusion | 粗排多目标值融合与序融合 | 5 | pre-ranking |
| pre-ranking-set-optimization | 粗排候选集集合优化 | 5 | pre-ranking, quota-truncation |
| quota-truncation | Quota 与候选截断 | 5 | pre-ranking |
| multi-objective | 多目标建模 | 6 | ranking |
| ranking | 精排 | 6 | pre-ranking |
| ranking-formula | 多目标排序公式 | 6 | multi-objective |
| ranking-ltr-choice | 行为预估与 LTR 目标选型 | 6 | ranking |
| ranking-traffic-control | 精排流量调控与强约束 | 6 | ranking-formula |
| diversity | 列表多样性的目标与相似度口径 | 7 | reranking |
| diversity-reranking | MMR、DPP 与 SSD 多样性算法选型 | 7 | diversity |
| reranking | 重排 | 7 | ranking |
| reranking-postprocessing | 重排末端硬约束后处理 | 7 | reranking |
| reranking-sequence-evaluation | 重排序列价值评估 | 7 | reranking-sequence-generation |
| reranking-sequence-generation | 重排候选序列生成 | 7 | reranking |
| load-pid-control | 混排 Load 与 PID 流量调控 | 8 | mixed-ranking, score-calibration |
| mixed-ranking | 混排 | 8 | reranking |
| mixed-sequence-generation | 跨业务混排序列生成 | 8 | mixed-ranking, score-calibration |
| mixed-sequence-ranking | 混排候选序列排序 | 8 | mixed-sequence-generation |
| mixed-value-evaluation | 混排用户平台生态价值评估 | 8 | mixed-sequence-ranking |
| score-calibration | 分数校准 | 8 | mixed-ranking |
| diger-differentiable-id | DIGER 可微语义 ID | 9 | one-stage-generative-alignment |
| etegrec-end-to-end-token | ETEGRec 端到端物品 Token | 9 | one-stage-generative-alignment |
| fsq-tokenizer | FSQ 有限标量量化 | 9 | semantic-id |
| generated-item-lookup | 生成语义 ID 到可服务物品检索 | 9 | semantic-id, generative-token-objective |
| generative-recsys | 生成式推荐 | 9 | ranking |
| generative-token-objective | 生成式推荐序列目标 | 9 | generative-recsys, semantic-id |
| lfq-tokenizer | LFQ 无查找表量化 | 9 | semantic-id |
| one-stage-generative-alignment | 一阶段生成中编码与推荐目标对齐 | 9 | semantic-id, generative-token-objective |
| pq-semantic-tokenizer | PQ 分组向量量化 | 9 | semantic-id |
| rq-kmeans-tokenizer | RQ-KMeans 残差聚类编码 | 9 | semantic-id |
| rq-vae-quantization | RQ-VAE 残差量化 | 9 | semantic-id |
| semantic-id | 语义 ID | 9 | generative-recsys |
| unisid-joint-embedding | UniSID 语义 ID 与内容表示联合生成 | 9 | one-stage-generative-alignment |
| bert4rec-masked-items | BERT4Rec双向掩码建模 | 10 | collaborative-filtering-recall |
| collaborative-filtering-recall | 协同过滤召回 | 10 | multi-recall |
| eges-side-information | EGES侧信息融合 | 10 | collaborative-filtering-recall |
| graph-recall | 图结构召回 | 10 | collaborative-filtering-recall |
| graph-walk-bias | 图随机游走采样 | 10 | collaborative-filtering-recall |
| hard-negative | 困难负样本 | 10 | negative-sampling |
| lightgcn-propagation | LightGCN邻居传播 | 10 | collaborative-filtering-recall |
| mind-dynamic-routing | MIND动态路由兴趣胶囊 | 10 | collaborative-filtering-recall |
| multi-interest-recall | 多兴趣召回 | 10 | sequential-recall |
| negative-sampling | 负采样 | 10 | two-tower |
| neural-cf-interaction | Neural CF非线性交互 | 10 | collaborative-filtering-recall |
| pdn-path-matching | PDN路径匹配召回 | 10 | collaborative-filtering-recall |
| pinsage-neighbor-sampling | PinSage重要邻居采样 | 10 | collaborative-filtering-recall |
| sasrec-causal-attention | SASRec因果序列注意力 | 10 | collaborative-filtering-recall |
| sdm-long-short-interest | SDM长短期兴趣融合 | 10 | collaborative-filtering-recall |
| semantic-item-embedding | 预训练语义向量召回 | 10 | collaborative-filtering-recall |
| sequence-contrast-augmentation | 序列对比视图增强 | 10 | collaborative-filtering-recall |
| sequential-recall | 序列召回 | 10 | two-tower |
| structured-candidate-search | 结构化候选搜索 | 10 | multi-recall |
| swing-common-user-penalty | Swing共同用户去噪 | 10 | collaborative-filtering-recall |
| tdm-tree-search | TDM树状候选搜索 | 10 | collaborative-filtering-recall |
| two-tower | 双塔召回 | 10 | multi-recall |
| dat-dual-augmentation | DAT双重增强双塔 | 11 | pre-ranking-two-tower |
| delayed-feedback-multitower | 延迟反馈标签成熟窗口 | 11 | pre-ranking-two-tower |
| fscd-feature-cost | FSCD可学习特征选择 | 11 | pre-ranking-two-tower |
| inttower-interaction | IntTower塔间交互效率 | 11 | pre-ranking-two-tower |
| lightweight-dnn-pre-ranking | 轻量 DNN 粗排的特征与计算预算 | 11 | pre-ranking-two-tower |
| model-distillation | 粗排模型蒸馏 | 11 | pre-ranking |
| multi-interest-pre-ranking | 粗排多兴趣表示与候选匹配 | 11 | pre-ranking-two-tower |
| multi-tower-pre-ranking | 粗排多塔建模 | 11 | pre-ranking-two-tower |
| mvke-interest-kernels | MVKE多兴趣虚拟核专家 | 11 | pre-ranking-two-tower |
| pre-ranking-two-tower | 粗排双塔与交互取舍 | 11 | pre-ranking, two-tower |
| privileged-feature-distillation | PFD特权特征蒸馏 | 11 | pre-ranking-two-tower |
| rocket-launching-training | Rocket Launching联合训练 | 11 | pre-ranking-two-tower |
| tdssm-temporal-tower | TDSSM长短期双塔兴趣 | 11 | pre-ranking-two-tower |
| dlrm-dot-interaction | DLRM点积交互 | 12 | feature-crossing-deep-ranking |
| feature-crossing-deep-ranking | 精排特征交叉与深层表征融合 | 12 | ranking |
| flashattention-io | FlashAttention访存优化 | 12 | feature-crossing-deep-ranking |
| listwise-ranking-loss | Listwise 排序损失 | 12 | ranking |
| mmoe-task-gates | MMoE任务门控专家 | 12 | feature-crossing-deep-ranking |
| multi-task-experts | 多任务专家模型 | 12 | multi-objective |
| ple-progressive-separation | PLE渐进共享与专属专家 | 12 | feature-crossing-deep-ranking |
| pnn-product-interaction | PNN显式乘积交互 | 12 | feature-crossing-deep-ranking |
| ranking-loss-selection | 精排损失与概率校准 | 12 | ranking, listwise-ranking-loss |
| target-attention-ranking | 精排目标注意力 | 12 | feature-crossing-deep-ranking, sequential-recall |
| xdeepfm-cin | xDeepFM显式高阶交互 | 12 | feature-crossing-deep-ranking |
| afn-adaptive-order | AFN自适应交互阶数 | 15 | feature-crossing-deep-ranking |
| autoint-field-attention | AutoInt特征域注意力 | 15 | feature-crossing-deep-ranking |
| can-coaction | CAN特征协同作用 | 15 | feature-crossing-deep-ranking |
| data-leakage | 样本穿越 | 15 | feature-engineering |
| dcn-v2-cross | DCN-V2显式交叉矩阵 | 15 | feature-crossing-deep-ranking |
| feature-engineering | 特征工程 | 15 | recsys-funnel |
| feature-freshness | 特征时效性 | 15 | feature-engineering |
| feature-governance | 特征治理 | 15 | feature-engineering |
| feature-interaction-models | 特征交互模型选型 | 15 | feature-engineering |
| feature-pruning | 冗余特征分组剪枝 | 15 | feature-engineering |
| fibinet-bilinear | FiBiNet双线性交互 | 15 | feature-crossing-deep-ranking, lhuc-hidden-unit-adaptation |
| gdcn-gated-cross | GDCN门控深层交叉 | 15 | feature-crossing-deep-ranking |
| lhuc-hidden-unit-adaptation | LHUC隐藏单元贡献自适应 | 15 | feature-engineering |
| forward-inverted-index-update | 正排与倒排索引协同更新 | 16 | offline-pipeline |
| late-feedback-labels | 迟到反馈的 Label 合并与样本等待 | 16 | offline-pipeline |
| model-release | 模型原子发布 | 16 | offline-pipeline |
| offline-pipeline | 推荐系统离线链路 | 16 | feature-engineering |
| point-in-time-join | Point-in-time Join | 16 | data-leakage |
| embedding-server | Embedding Server | 17 | two-tower |
| fallback | 降级与兜底 | 17 | overload-control |
| latency-budget | 延迟预算 | 17 | online-serving |
| observability | 推荐可观测性 | 17 | online-serving |
| online-serving | 推荐系统在线服务 | 17 | recsys-funnel |
| overload-control | 过载控制 | 17 | latency-budget |
| version-consistency | 模型与数据版本一致性 | 17 | embedding-server |
| ann-index | ANN 索引选择 | 18 | vector-retrieval |
| ann-index-lifecycle | ANN 索引换代与一致性 | 18 | ann-index |
| hnsw | HNSW | 18 | ann-index |
| hnsw-search-budget | HNSW分层图搜索预算 | 18 | hnsw |
| ivfadc-residual-code | IVFADC残差量化 | 18 | quantization |
| kd-tree-pruning | KD树空间剪枝 | 18 | ann-index |
| lsh-retrieval | 局部敏感哈希检索 | 18 | ann-index |
| minhash-jaccard | MinHash集合相似检索 | 18 | lsh-retrieval |
| quantization | 向量量化 | 18 | ann-index |
| simhash-hamming | SimHash汉明近邻 | 18 | lsh-retrieval |
| vector-retrieval | 向量检索 | 18 | two-tower |
| exposure-bias | 曝光偏差 | 19 | offline-pipeline |
| position-bias | 位置偏差 | 19 | exposure-bias |
| position-debiasing | 位置偏差校正 | 19 | position-bias |
| sample-selection-bias | 样本选择偏差与级联漏样 | 19 | exposure-bias |
| user-group-bias | 用户群体偏差 | 19 | exposure-bias |
| attention-polarization | De-Anchor 注意力极化 | 20 | din-local-activation |
| augmented-behavior-contrast | 增广行为序列对比 | 20 | positive-negative-sequence |
| behavior-feedback-contrast | 行为反馈对比目标 | 20 | target-attention-ranking |
| bst-self-attention | BST 行为自注意力 | 20 | din-local-activation |
| cain-context-aware-history | CAIN 邻域上下文兴趣 | 20 | lcn-cross-domain-lifetime |
| cofars-context-prototype-search | CoFARS 上下文原型筛选 | 20 | context-temporal-prototypes |
| context-temporal-prototypes | 上下文时序图与兴趣原型 | 20 | long-sequence-retrieval |
| dien-interest-evolution | DIEN 兴趣演化 | 20 | din-local-activation |
| din-local-activation | DIN 目标局部激活 | 20 | target-attention-ranking |
| disenctr-dynamic-interest-graph | DisenCTR 动态兴趣图 | 20 | context-temporal-prototypes |
| dsin-session-interest | DSIN Session 兴趣 | 20 | dien-interest-evolution |
| eta-net-serving | ETA-Net 长序列部署 | 20 | eta-simhash-retrieval |
| eta-simhash-retrieval | ETA SimHash 行为检索 | 20 | sequence-hash-aggregation |
| fim-frequency-interest | FIM 频域多视角兴趣 | 20 | mirrn-multigranularity |
| infonce-density-ratio | InfoNCE 与密度比 | 20 | behavior-feedback-contrast |
| lcn-cross-domain-lifetime | LCN 跨域终身行为 | 20 | long-sequence-retrieval |
| lmn-shared-memory | LMN 跨用户共享记忆 | 20 | mimn-user-memory |
| long-history-interest-modeling | 长历史兴趣检索与压缩 | 20 | sequential-recall |
| long-sequence-retrieval | 长行为序列的目标检索 | 20 | target-attention-ranking |
| mimn-user-memory | MIMN 用户兴趣记忆 | 20 | dien-interest-evolution |
| mirrn-multigranularity | MIRRN 多粒度检索 | 20 | sim-two-stage-search |
| miss-multimodal-tree | MISS 多模态树检索 | 20 | multimodal-sim-search |
| moco-queue | MoCo 动量队列 | 20 | infonce-density-ratio |
| multimodal-interest-modeling | 多模态兴趣与语义融合 | 20 | sequential-recall |
| multimodal-sim-search | 多模态 SIM 检索 | 20 | sim-two-stage-search |
| muse-stagewise-modality | MUSE 分阶段模态融合 | 20 | multimodal-sim-search |
| positive-negative-sequence | 正负反馈序列分离 | 20 | behavior-feedback-contrast |
| psrq-semantic-codebooks | PSRQ 语义残差量化 | 20 | multimodal-sim-search |
| reformer-lsh-attention | Reformer LSH 注意力 | 20 | sequence-hash-aggregation |
| sdim-collision-aggregation | SDIM 碰撞聚合 | 20 | eta-simhash-retrieval |
| sequence-attention-overview | 目标注意力与兴趣演化建模 | 20 | sequential-recall |
| sequence-contrast-overview | 对比学习与反馈序列建模 | 20 | sequential-recall |
| sequence-hash-aggregation | 序列哈希检索与聚合 | 20 | long-sequence-retrieval |
| sequence-memory-overview | 长期兴趣记忆建模 | 20 | sequential-recall |
| sim-two-stage-search | SIM 两阶段行为检索 | 20 | long-sequence-retrieval |
| simclr-views | SimCLR 增广视图 | 20 | infonce-density-ratio |
| simsiam-stop-gradient | SimSiam 停止梯度 | 20 | simclr-views |
| tin-temporal-correlation | TIN 语义时间相关 | 20 | din-local-activation |
| twin-search-consistency | TWIN 两阶段一致性 | 20 | sim-two-stage-search |
| twin-v2-lifetime-compression | TWIN-V2 终身压缩 | 20 | twin-search-consistency |
| ch21-adatt-local-fusion | AdaTT跨任务融合与本地专家路径 | 21 | multi-task-experts |
| ch21-ads-aligned-attention | ADS逐位置匹配与CTR监督 | 21 | ch21-ads-chunk-query |
| ch21-ads-chunk-query | ADS的PCRG多查询与分块预算 | 21 | ch21-ads-sequence-transform |
| ch21-ads-sequence-transform | ADS的PSRG场景序列变换 | 21 | target-attention-ranking |
| ch21-aesm2-expert-selection | AESM²专属与共享专家自动选择 | 21 | multi-task-experts |
| ch21-aft-adversarial-transfer | AFT跨域偏好转换与对抗负样本 | 21 | target-attention-ranking |
| ch21-aitm-stage-transfer | AITM阶段向量传递与预期校准 | 21 | multi-task-experts |
| ch21-cagrad-average-trust-region | CAGrad平均梯度附近的冲突规避 | 21 | ch21-mgda-common-descent |
| ch21-dcmt-mirror-prior | DCMT镜像反事实与互补先验 | 21 | ch21-escm2-risk-correction |
| ch21-dmt-utility-bias | DMT多行为兴趣与效用偏差分离 | 21 | target-attention-ranking |
| ch21-escm2-risk-correction | ESCM²的IPS与DR风险校正 | 21 | ch21-esmm-product-supervision |
| ch21-esmm-product-supervision | ESMM乘积监督与CVR标签边界 | 21 | multi-task-experts |
| ch21-famo-relative-improvement | FAMO相对损失改善与低成本权重更新 | 21 | multi-objective |
| ch21-gradnorm-training-rate | GradNorm梯度规模与训练速度平衡 | 21 | multi-objective |
| ch21-hierrec-implicit-scenario | HierRec显式与隐式场景参数生成 | 21 | feature-crossing-deep-ranking |
| ch21-hinet-hierarchical-extraction | HiNet先场景后任务的信息提取 | 21 | multi-task-experts |
| ch21-hmoe-label-space | HMoE标签空间融合与场景梯度约束 | 21 | multi-task-experts |
| ch21-home-hierarchical-experts | HoME任务层次与专家有效训练 | 21 | multi-task-experts |
| ch21-m2m-scenario-meta | M2M场景元参数与广告主目标 | 21 | multi-task-experts |
| ch21-m3oe-three-views | M³oE共享域任务三视角融合 | 21 | multi-task-experts |
| ch21-mgda-common-descent | MGDA最小范数梯度组合 | 21 | multi-objective |
| ch21-mlora-frozen-backbone | MLoRA冻结共享主干与域低秩增量 | 21 | feature-crossing-deep-ranking |
| ch21-mmfi-interaction-attention | MMFI场景任务感知特征交互 | 21 | feature-crossing-deep-ranking |
| ch21-multi-scenario-modeling | 多场景建模 | 21 | ch21-multi-task-modeling |
| ch21-multi-task-modeling | 多目标与多任务建模 | 21 | multi-task-experts |
| ch21-multi-task-optimization | 多任务优化与梯度冲突 | 21 | ch21-multi-task-modeling |
| ch21-multilora-partition-fusion | MultiLoRA自然域与辅助域融合 | 21 | ch21-mlora-frozen-backbone |
| ch21-pcgrad-pairwise-projection | PCGrad负内积梯度投影 | 21 | multi-objective |
| ch21-resflow-directed-residual | ResFlow有向残差与Logit单调约束 | 21 | ch21-aitm-stage-transfer |
| ch21-sass-scenario-vectors | SASS跨场景对比与专属向量库 | 21 | two-tower |
| ch21-scenario-task-joint-modeling | 多场景与多任务联合建模 | 21 | ch21-multi-task-modeling, ch21-multi-scenario-modeling |
| ch21-snr-routing | SNR稀疏子网络路由 | 21 | multi-task-experts |
| ch21-star-domain-state | STAR参数组合与分区归一化 | 21 | multi-task-experts |
| ch21-stem-forward-backward | STEM前向共享与反向隔离 | 21 | multi-task-experts |
| ch21-task-relationship-modeling | 多目标感知与任务关系建模 | 21 | ch21-multi-task-modeling |
| ch21-task-token-attention | 任务Token注意力与预测残差 | 21 | multi-task-experts |
| ch21-uncertainty-loss-weight | 同方差不确定性任务权重 | 21 | multi-objective |
| asmol-all-scenario-learning | ASMOL 全场景目标与选择性蒸馏 | 22 | cascade-selection-bias |
| cascade-rank-final-training | 粗排 Rank/Final 双目标训练 | 22 | cascade-selection-bias, pre-ranking-chain-consistency |
| cascade-recall-serving | 级联召回的双塔复用与版本约束 | 22 | cascade-rank-final-training, vector-retrieval, version-consistency |
| cascade-selection-bias | 级联粗排的样本选择偏差 | 22 | pre-ranking, sample-selection-bias |
| ch22-cross-stage-targets | 粗排目标重构与跨阶段样本建模 | 22 | cascade-selection-bias |
| ch22-downstream-preference-alignment | 下游排序偏好一致性 | 22 | ch22-cross-stage-targets |
| ch22-model-sample-coordination | 跨阶段模型与样本协同 | 22 | ch22-cross-stage-targets |
| ch22-online-joint-coordination | 在线能力协同与多阶段联合优化 | 22 | ch22-downstream-preference-alignment |
| consistency-modeling | 链路一致性建模 | 22 | version-consistency |
| copr-chunk-rank-alignment | COPR 分块采样与排序对齐 | 22 | pre-ranking-chain-consistency |
| cs3-online-capability-synergy | CS3 在线双塔能力协同 | 22 | pre-ranking-two-tower, version-consistency |
| ecmm-entire-chain-domains | ECMM 全链路跨域建模 | 22 | cascade-selection-bias |
| grace-topk-generalization | GRACE 多阈值一致性与长尾泛化 | 22 | pre-ranking-chain-consistency |
| hccp-hybrid-stage-sampling | HCCP 跨阶段分层采样 | 22 | cascade-selection-bias, ranktower-cross-tower-interaction |
| ranktower-cross-tower-interaction | RankTower 双向跨塔交互 | 22 | pre-ranking-two-tower, cascade-selection-bias |
| unirec-cross-stage-preference | UniRec 跨阶段多任务偏好优化 | 22 | pre-ranking-chain-consistency, multi-objective |
| cread-restoration | CREAD分类恢复时长 | 23 | duration-distribution |
| d2co-noise | D2Co有偏噪声时长信号 | 23 | duration-distribution |
| d2q-deconfounding | D2Q时长偏差解耦 | 23 | duration-distribution |
| duration-bucket-modeling | 时长分桶建模 | 23 | duration-modeling |
| duration-distribution | 时长分布建模 | 23 | duration-modeling |
| duration-modeling | 时长预估 | 23 | multi-objective |
| duration-threshold-labels | 时长阈值标签 | 23 | duration-modeling |
| flowtime-personal-prior | FlowTime个性化流先验 | 23 | duration-distribution |
| generative-duration-estimation | 生成式时长预估 | 23 | duration-modeling |
| tpm-progressive-regression | TPM树状渐进回归 | 23 | duration-distribution |
| weighted-lr-duration | Weighted LR 时长反解 | 23 | duration-modeling |
| apg-conditional-parameters | APG条件参数生成 | 24 | personalized-network-parameters |
| appnet-feature-partition | APPNet自动特征划分与参数门控 | 24 | personalized-network-parameters, pepnet-gate-nu, apg-conditional-parameters |
| ch24-conditional-weight-generation | 条件化网络权重生成 | 24 | personalized-network-parameters |
| ch24-feature-gradient-allocation | 个性化特征与梯度分工 | 24 | personalized-network-parameters |
| ch24-personalized-modulation | 个性化门控与表示调制 | 24 | personalized-network-parameters |
| pepnet-gate-nu | PEPNet先验驱动的双层门控 | 24 | personalized-network-parameters, lhuc-hidden-unit-adaptation |
| personalized-network-parameters | 个性化网络参数 | 24 | lhuc-hidden-unit-adaptation |
| poso-submergence | POSO冷启动个性化模块 | 24 | cold-start, personalized-network-parameters |
| ch25-personalized-fusion-decisions | 个性化融合决策与目标权衡 | 25 | contextual-fusion-weights |
| ch25-ranking-supervision-alignment | 多目标排序监督与优化一致性 | 25 | ltr-fusion-supervision |
| contextual-fusion-weights | 上下文动态融合权重 | 25 | learnable-global-fusion |
| dynamic-fusion-constraints | 动态权重的约束与训练 | 25 | contextual-fusion-weights |
| emer-request-ranking | EMER 请求级多目标排序 | 25 | ltr-fusion-supervision |
| fusion-bayesian-optimization | 融合参数的贝叶斯优化 | 25 | fusion-grid-random-search |
| fusion-cross-entropy-search | 交叉熵方法搜索融合参数 | 25 | fusion-grid-random-search |
| fusion-grid-random-search | 融合参数的网格与随机搜索 | 25 | value-fusion-compensation |
| fusion-search-boundaries | 自动寻参的目标与约束边界 | 25 | fusion-bayesian-optimization, fusion-cross-entropy-search |
| harmonrank-rank-consistency | HarmonRank 排序目标一致性 | 25 | ltr-fusion-supervision, dynamic-fusion-constraints |
| hybrid-value-rank-fusion | 值序混合融合 | 25 | value-fusion-compensation, rank-fusion-robustness |
| intel-intent-aware-ensemble | IntEL 意图感知物品级融合 | 25 | contextual-fusion-weights, ltr-fusion-supervision |
| learnable-global-fusion | 全局融合参数的可学习化 | 25 | value-fusion-compensation |
| ltr-fusion-supervision | LTR 融合的输入与监督 | 25 | hybrid-value-rank-fusion, ranking-ltr-choice |
| rank-fusion-robustness | 排序位置融合的分布鲁棒性 | 25 | value-fusion-compensation |
| umre-monotonic-ensemble | UMRE 单调变换与个性化融合 | 25 | contextual-fusion-weights, dynamic-fusion-constraints |
| value-fusion-compensation | 预测值融合的补偿与协同 | 25 | ranking-formula |
| exploration | 探索与利用 | 28 | cold-start |
| rl-recsys | 强化学习推荐 | 28 | exploration |
| safe-exploration | 安全探索 | 28 | exploration |
| ch30-action-collapse-release-control | 动作坍缩监控与策略更新控制 | 30 | ch30-stable-fusion-operations |
| ch30-batchrl-action-support | 离线融合策略的行为支持约束 | 30 | ch30-sequential-fusion-decisions, ch30-state-action-contract |
| ch30-batchrl-exploration-cycle | 离线策略与在线探索的数据闭环 | 30 | ch30-sequential-fusion-decisions |
| ch30-cascade-policy-cooperation | 单向候选链路的策略协作 | 30 | rl-recsys |
| ch30-critic-ranking-reliability | Critic价值排序与策略误导诊断 | 30 | ch30-stable-fusion-operations |
| ch30-grade-composite-reward | 反馈、模型先验与格式奖励分工 | 30 | ch30-sequential-fusion-decisions, ch30-reward-value-alignment |
| ch30-grade-dirichlet-exploration | 单纯形动作的Dirichlet探索 | 30 | ch30-sequential-fusion-decisions, ch30-state-action-contract |
| ch30-grade-group-relative-update | 请求内组相对优势与受限策略更新 | 30 | ch30-sequential-fusion-decisions |
| ch30-mdp-decision-horizon | 融合MDP的决策位置与时间尺度 | 30 | ch30-sequential-fusion-decisions |
| ch30-pantheon-iterative-pareto-search | 模型迭代层的正权重搜索与分数校准 | 30 | ch30-pareto-tradeoff-selection |
| ch30-pantheon-representation-fusion | 高维任务表征复用与梯度隔离 | 30 | ch30-pareto-tradeoff-selection |
| ch30-paperec-position-weights | 列表位置级个性化权重与梯度奖励 | 30 | ch30-pareto-tradeoff-selection |
| ch30-pareto-stationarity-boundary | Pareto驻点与业务最优的区别 | 30 | ch30-pareto-tradeoff-selection |
| ch30-pareto-tradeoff-selection | 冲突目标的Pareto权衡与选解 | 30 | rl-recsys |
| ch30-primary-auxiliary-constraints | 主目标优先与辅助收益约束 | 30 | rl-recsys |
| ch30-reward-horizon-contract | 即时反馈与长期回报窗口 | 30 | ch30-reward-value-alignment, ch30-mdp-decision-horizon |
| ch30-reward-scalarization-contract | 奖励尺度、标量化与约束选择 | 30 | ch30-reward-value-alignment |
| ch30-reward-value-alignment | 多目标奖励与真实用户价值对齐 | 30 | rl-recsys |
| ch30-rl-assisted-model-training | 强化学习辅助推荐模型训练 | 30 | rl-recsys |
| ch30-rlur-cross-session-value | 跨Session留存与即时反馈双价值建模 | 30 | ch30-sequential-fusion-decisions, ch30-reward-horizon-contract |
| ch30-rlur-normalization-exploration | 回访尺度归一化与状态新颖性探索 | 30 | ch30-sequential-fusion-decisions, ch30-reward-value-alignment |
| ch30-rmtl-task-critic-weighting | 任务Critic驱动的动态训练权重 | 30 | ch30-rl-assisted-model-training |
| ch30-separate-critic-value-contract | 分目标Critic与加权价值的条件 | 30 | ch30-primary-auxiliary-constraints, ch30-reward-value-alignment |
| ch30-sequential-fusion-decisions | 面向连续反馈的个性化融合决策 | 30 | rl-recsys, contextual-fusion-weights |
| ch30-session-join-terminal-integrity | Session拼接完整率与伪终止识别 | 30 | ch30-stable-fusion-operations |
| ch30-smorl-diversity-novelty-proxies | 多样性与新颖性的奖励代理 | 30 | ch30-rl-assisted-model-training, ch30-reward-value-alignment |
| ch30-smorl-training-regularizer | 多目标Q学习作为序列模型训练正则 | 30 | ch30-rl-assisted-model-training |
| ch30-sparse-credit-assignment | 稀疏延迟反馈的归因边界 | 30 | ch30-reward-value-alignment |
| ch30-stable-fusion-operations | 融合策略的数据与运行稳定性 | 30 | rl-recsys |
| ch30-state-action-contract | 融合状态可用性与动作边界 | 30 | ch30-sequential-fusion-decisions |
| ch30-tscac-auxiliary-policy-anchor | 辅助策略锚点与两阶段约束更新 | 30 | ch30-primary-auxiliary-constraints |
| ch30-unex-cascade-replay | 上游动作改变后的级联信息重建 | 30 | ch30-cascade-policy-cooperation |
| ch30-unex-gradient-reward-variance | 级联前向、梯度截断与分位奖励 | 30 | ch30-cascade-policy-cooperation, ch30-reward-value-alignment |
| ch30-xmtf-lowdim-hybrid | 低维策略搜索与高维排序知识迁移 | 30 | ch30-sequential-fusion-decisions |
| ch30-xmtf-monotonic-fusion | 可学习融合函数的单调性检查 | 30 | ch30-sequential-fusion-decisions |
| ch31-action | 推荐动作粒度 | 31 | ch31-state |
| ch31-bcd | 行为支持下的回报分布 | 31 | ch31-support |
| ch31-channel | 多频道曝光分配 | 31 | ch31-clock |
| ch31-clock | 上下层决策周期 | 31 | ch31-episode |
| ch31-deeppage | 页面空间关联 | 31 | ch31-layout |
| ch31-deers | 双路反馈与成对价值 | 31 | ch31-feedback |
| ch31-dt4ier | 双回报条件序列 | 31 | ch31-horizon |
| ch31-episode | 会话切分与累计回报 | 31 | 无 |
| ch31-explore | 策略探索与用户风险 | 31 | ch31-action |
| ch31-feedback | 会话反馈与状态更新 | 31 | ch31-state |
| ch31-gems | 生成式列表解码 | 31 | ch31-support |
| ch31-hac | 潜在动作与实际列表对齐 | 31 | ch31-explore |
| ch31-hifi | 曝光约束与动态乘子 | 31 | ch31-channel |
| ch31-horizon | 跨会话价值与留存归因 | 31 | ch31-episode |
| ch31-hrlrec | 频道条件下的选品 | 31 | ch31-channel |
| ch31-intent | 多时间尺度的意图控制 | 31 | ch31-clock |
| ch31-layout | 组合动作与展示布局 | 31 | ch31-action |
| ch31-lird | 逐位置权重生成 | 31 | ch31-layout |
| ch31-mahrl | 多目标抽象与内在奖励 | 31 | ch31-intent |
| ch31-mooc | 课程画像修正 | 31 | ch31-profile |
| ch31-nsi | 分层新颖性意图 | 31 | ch31-intent |
| ch31-profile | 目标相关的历史筛选 | 31 | ch31-clock |
| ch31-prp | 地点历史去噪 | 31 | ch31-profile |
| ch31-recomind | 模拟器的多步误差 | 31 | ch31-feedback |
| ch31-serving | 会话策略缓存生命周期 | 31 | ch31-clock |
| ch31-shpi | 短视窗末端补偿 | 31 | ch31-horizon |
| ch31-slateq | 条件选择价值分解 | 31 | ch31-layout |
| ch31-state | 部分可观测状态 | 31 | ch31-episode |
| ch31-support | 大动作空间的搜索与约束 | 31 | ch31-action |
| ch31-uoep | 分位风险与多策略探索 | 31 | ch31-explore |
| ch31-wolpertinger | 原型动作近邻搜索 | 31 | ch31-support |
| ch33-bonus | 探索加分的尺度 | 33 | ch33-personal |
| ch33-budget | 探索流量的上线边界 | 33 | ch33-horizon |
| ch33-epsilon | 随机探索的混合概率 | 33 | ch33-value |
| ch33-exposure | 跨阶段曝光决策 | 33 | ch33-support |
| ch33-feedback | 动作粒度与反馈归因 | 33 | ch33-value |
| ch33-horizon | 跨请求探索的评价周期 | 33 | ch33-feedback |
| ch33-logging | 可回放的探索日志 | 33 | ch33-support |
| ch33-personal | 个性化探索对象选择 | 33 | ch33-value |
| ch33-posterior | 后验采样与冷启动 | 33 | ch33-feedback |
| ch33-quota | 粗排探索配额 | 33 | ch33-retrieval |
| ch33-retrieval | 探索候选的入池机会 | 33 | ch33-exposure |
| ch33-sampling | 候选集合采样与梯度方差 | 33 | ch33-exposure |
| ch33-support | 离策略评估的可识别范围 | 33 | ch33-feedback |
| ch33-ucb | 置信补偿与历史有效性 | 33 | ch33-value |
| ch33-value | 探索的信息价值 | 33 | exploration |

知识图谱机器可读版本见 [`graph.json`](graph.json)。
