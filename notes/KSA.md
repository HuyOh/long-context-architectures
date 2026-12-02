# KSA · Kwai Summary Attention Technical Report

KSA 首篇技术报告，2026。方法部分给出了文本、Summary 与局部滑动块之间的可见关系。[原始论文](https://arxiv.org/html/2604.24432)

- **值得记住的**　每个文本块末尾插入一个可学习的 Summary token。它从块内原文汇聚信息并跨层更新。在 KSA 层，文本 query 直接读取近处文本，也能给远处各块的 Summary 分别分配权重。固定块长 $k_s$ 时，长度为 $T$ 的历史大约贡献 $T/k_s$ 个 Summary。这是一组随历史增长的可寻址记忆。
- **对我有什么用**　读 KSA v2 时，可以顺着 Summary 在两类层里的去向读。C-KSA 将若干 Summary KV 再汇成仅供当前层读取的 Meta 条目。S-KSA 用 Summary 作查询，聚合每个候选块的辅助表示，选中后读取该块的原文 KV。前者改变远处存什么，后者改变当前 query 去哪里读。[KSA v2 §2.1–2.2](https://arxiv.org/html/2610.18654v3)
