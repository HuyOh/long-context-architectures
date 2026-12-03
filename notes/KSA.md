# KSA · Kwai Summary Attention Technical Report

KSA 首篇技术报告，2026。方法部分给出了文本、Summary 与局部滑动块之间的可见关系。[原始论文](https://arxiv.org/html/2604.24432)

- **值得记住的**　每个文本块末尾插入一个可学习的 Summary token。它从块内原文汇聚信息并跨层更新。在 KSA 层，文本 query 直接读取近处文本，也能给远处各块的 Summary 分别分配权重。固定块长 $k_s$ 时，长度为 $T$ 的历史大约贡献 $T/k_s$ 个 Summary。这是一组随历史增长的可寻址记忆。
- **对我有什么用**　读 KSA v2 时，可以顺着 Summary 在两类层里的去向读。C-KSA 将若干 Summary KV 再汇成仅供当前层读取的 Meta 条目。S-KSA 用 Summary 作查询，聚合每个候选块的辅助表示，选中后读取该块的原文 KV。前者改变远处存什么，后者改变当前 query 去哪里读。[KSA v2 §2.1–2.2](https://arxiv.org/html/2610.18654v3)

### 从头训练时，纯 KSA 和混合 KSA 差多少？

表 5 比较 1.9B 模型，从头训练 400B token，按 8K、32K、64K、128K 分阶段扩展长度。Hybrid-KSA 的配比为 3 个 KSA 层接 1 个 Full 层。下列两行 RULER 是不同长度，MMLU 为通用知识评测，数字均为百分制。[训练设置，第 10 页](https://arxiv.org/pdf/2604.24432#page=10) · [表 5，第 16 页](https://arxiv.org/pdf/2604.24432#page=16)

| 评测 | 纯 KSA | Hybrid-KSA（3∶1） | 纯 Full |
| --- | ---: | ---: | ---: |
| RULER-4K | 70.44 | 80.65 | 76.08 |
| RULER-128K | 39.29 | 65.35 | 48.75 |
| MMLU | 46.83 | 46.83 | 44.99 |

在这组 128K 对照中，混合版比纯 KSA 高 26.06 个百分点，MMLU 两者同分。报告另做了比例消融，在表 7(c) 的 4K–64K RULER 均分上，1∶1、3∶1、5∶1、8∶1 分别为 78.72、82.97、83.84、78.73。汇总长度与表 5 不同，适合在各自表内比较。全局层的比例需要根据任务取舍。[表 7(c)，第 21 页](https://arxiv.org/pdf/2604.24432#page=21)
