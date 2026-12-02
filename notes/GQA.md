# GQA · Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints

Ainslie 等，EMNLP 2023。图 2 可并排看 MHA、GQA、MQA 三种头分组。[原始论文](https://aclanthology.org/2023.emnlp-main.298/)

- **值得记住的**　将 $H_q$ 个 query 头分给 $H_{kv}$ 个 KV 头。组内共享 K/V，组间可以学习不同的表示。取 $H_{kv}=H_q$ 得到 MHA，取 $H_{kv}=1$ 得到 MQA。作者把已有 MHA checkpoint 每组的 K/V 投影权重取均值作为初始化，并研究了用原预训练算力的 5% 做续训的转换方案。[论文图 1、图 2 与 §2](https://aclanthology.org/2023.emnlp-main.298.pdf)
- **对我有什么用**　单序列、单层，若 K 和 V 的每头维度同为 $d$，每个数占 $s$ 字节，则稠密缓存的数据量是 $2T H_{kv}ds$。KSA v2 的 4B 骨干有 32 个 query 头、8 个 KV 头，每 4 个 query 头共用一组 K/V。在固定其余维度的比较中，光是头共享便能把缓存宽度降到 32 个 KV 头情形的四分之一。[KSA v2 表 2](https://arxiv.org/html/2610.18654v3)
