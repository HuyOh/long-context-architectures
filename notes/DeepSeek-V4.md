# DeepSeek-V4 的 CSA 与 HCA

DeepSeek-AI，2026。把报告中的压缩算子、滑窗分支和两个型号的超参数一起看。[技术报告](https://arxiv.org/html/2606.19348)

- **值得记住的**　Compressed Sparse Attention（CSA）在序列轴上学习池化 KV，平均每 4 个原文位置生成一个压缩条目，再用索引器从这些条目中取 top-k。Heavily Compressed Attention（HCA）每 128 个位置生成一个条目，主注意力遍历因果可见的压缩条目。两者都另读 128-token 的近期原文窗口。Flash 的 CSA 选至多 512 个条目，Pro 选至多 1,024 个。这里一个名额对应一个压缩条目。[报告 §2 与模型配置](https://arxiv.org/html/2606.19348)
- **对我有什么用**　比较两个都写着“选块”的方法，可以问选中以后究竟把什么交给主注意力。CSA 交付聚合后的远程 KV，QSA 和 S-KSA 展开被选中的块，块内各 token 的 KV 分别参与归一化。仅比较两个 indexer 的 top-k 数字，会把两种不同的读取单位混在一起。[QSA 图 3](https://arxiv.org/html/2608.30320) · [S-KSA 图 4](https://arxiv.org/html/2610.18654v3)
