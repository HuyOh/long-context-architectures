# Kimi Linear · An Expressive, Efficient Attention Architecture

Kimi Team，2025。重点看 Kimi Delta Attention（KDA）的递推更新和混合层布局。[原始论文](https://arxiv.org/html/2510.26692)

- **值得记住的**　KDA 在 Gated DeltaNet 上引入更细粒度的门控。门控控制状态中已有信息的衰减，delta 更新根据已有读出与新值的差写入关联。整模型每三层 KDA 插入一层全局 MLA。KDA 层维持固定大小的递推状态，MLA 层则保留按位置访问远处历史的通道。
- **对我有什么用**　Kimi Linear 与 KSA v2 的主配置都使用 3∶1 的层数比例。前者是三个递推层加一个全局 MLA 层，后者是三个 C-KSA 层加一个 S-KSA 层。比较模型的历史存储和远程读取能力时，应按层列出状态或 KV，再合计整网成本。[KSA v2 §2](https://arxiv.org/html/2610.18654v3)
