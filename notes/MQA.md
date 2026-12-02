# MQA · Fast Transformer Decoding: One Write-Head Is All You Need

Noam Shazeer，2019。先看增量解码的带宽分析，再看 Multi-Query Attention 如何共享 K/V 张量的头维度。[原始论文](https://arxiv.org/pdf/1911.02150)

- **值得记住的**　每个 query 头仍产生自己的查询和注意力权重，所有头读取同一份历史键和值。生成第 $t$ 个 token 时，模型只新增一组 K/V。论文关注的是逐步解码反复读取大张量的带宽成本，这和一次并行处理整个 prompt 的瓶颈可以不同。
- **对我有什么用**　固定上下文、头维度和精度，从 32 个 KV 头变成 1 个，每个位置的原始 KV 有效载荷缩为原先的 1/32。各 query 头仍可关注不同的历史位置。这个例子把缓存容量、可见位置和模型质量三个问题拆开了。
