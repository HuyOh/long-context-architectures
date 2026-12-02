# DSA · DeepSeek-V3.2

DeepSeek-AI，2025。DeepSeek Sparse Attention 一节的图 2 和式 (1)–(2) 给出了索引器与主注意力的分工。[原始论文](https://arxiv.org/html/2512.02556)

- **值得记住的**　Lightning Indexer 对当前 query 和每个历史 token 的辅助索引键计算轻量分数，按分数取 top-k，再让主注意力读取选中位置的 KV。原文把 DSA 建在 MLA 上，因此“token 级”指选择粒度，每个 token 自身仍可采用压缩的潜在 KV 表示。
- **对我有什么用**　评估长上下文稀疏方法时，可以分别记下候选数、实际读取的原文位置数和索引耗时。KSA v2 将候选从单 token 换为连续块。块长为 4 时，远程历史的完整块数约为 token 数的四分之一，同时一次选中会带入相邻的四个位置。报告表 8(b) 在固定远程预算下给出了这项取舍的检索结果。[KSA v2 §3.7](https://arxiv.org/html/2610.18654v3)
