# QSA · Qwen Sparse Attention

Qwen 团队，2026。Qwen3.8-Next 架构报告的图 3 和 §2.1.2 说明 micro-block 选路怎样接到主注意力。[架构报告](https://arxiv.org/html/2608.30320)

- **值得记住的**　QSA 对不重叠小块内的辅助 index key 取平均，归一化后在块级加入位置信息。轻量索引器为完整块打分，选中后将索引展开回原始 token，再在这些 token 的主 KV 上做稀疏注意力。Qwen3.8-Flash-Next 的块长为 4，预算为 2,048 个 token，对应至多 512 个完整块，末尾尚未完整的块另行纳入。
- **对我有什么用**　这给出一个从 GDN + Full 改为 GDN + 稀疏原文的整网实例。续训将每四层中的全局层改成 QSA。与 DSA 对照时看索引候选从 token 变为块。与 CSA 对照时看选中后主 KV 是否回到原文。与 S-KSA 对照时看索引键由平均池化还是由 Summary 引导形成。[Qwen 报告](https://arxiv.org/html/2608.30320) · [DSA](DSA.md) · [DeepSeek-V4](DeepSeek-V4.md) · [S-KSA](S-KSA.md)
