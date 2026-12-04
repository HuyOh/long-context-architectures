# IndexCache · 跨层复用 DSA 的 TopK 索引

Yushi Bai 等，2026。[原论文](https://arxiv.org/abs/2603.12201)

**机制。** 在部分层保留 Lightning Indexer。其后的共享层沿用最近保留层的 TopK 位置，用本层 Q、K、V 计算稀疏注意力。节省来自跳过重复索引打分和选择。免训练版本在校准集上按语言建模损失贪心选择保留层；训练版本用多个受服务层的平均注意力分布蒸馏保留的 Indexer。

**实验证据。** 在 47 层、30B DSA 模型上，作者对 768 条 200K 样本统计各层 Top-2048 位置的交集比例。相邻层约为 70%–100%，跨组边界时往往下降。热力图色块与按损失搜索得到的分组仅部分重合，少数关键 token 的差异也会影响后续层。[附录 A，Figure 4](https://arxiv.org/pdf/2603.12201#page=16)

**收益与对照。** 论文报告，30B DSA 上省去约 75% 的 Indexer 计算后仍有接近基线的质量。IndexCache 保留各层自己的历史 KV；HySparse 同时共享远程索引与 KV。二者节省缓存的机制不同。[IndexCache](https://arxiv.org/abs/2603.12201) · [HySparse](https://arxiv.org/abs/2602.03560)
