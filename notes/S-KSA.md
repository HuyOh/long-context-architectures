# S-KSA · Sparse KSA

Kwai Summary Attention V2，2026。图 4 区分用于索引的块表示和用于输出的原文 KV，表 8(b) 比较不同路由粒度。[论文 v3](https://arxiv.org/html/2610.18654v3)

- **值得记住的**　S-KSA 以已有的 Summary 作为聚合查询，从块内 token 的辅助表示构造索引键。当前文本 query 通过 Lightning Indexer 给远程块打分，选中后展开原始 token。主注意力对选中远程原文和局部原文共同做 softmax。主配置的块长为 4，远程预算 4,096 个原文 token（含 8 个固定 sink），另保留 1,024 个局部 token。
- **对我有什么用**　DSA 在单个 token 上做取舍，S-KSA 选择连续块。一个关键词被选中时，同块邻居也会占用远程预算，但块内各 token 仍能拿到不同的主注意力权重。报告在 1.9B C-KSA 骨干和相同预算下测得 128K RULER 为 65.37（DSA）、61.39（QSA，块长 4）、65.01（S-KSA，块长 4）和 57.62（S-KSA，块长 8）。这些分数来自同一骨干上的路由消融。报告在独立的推理测量中给出了部署耗时。[报告 §3.6–3.7、表 8(b)](https://arxiv.org/html/2610.18654v3) · [DSA 笔记](DSA.md)
