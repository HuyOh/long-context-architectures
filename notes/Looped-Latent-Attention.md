# Looped Latent Attention · 跨轮 KV 压缩

James O’Neill、Fergal Reid，2026。全题为 *Looped Latent Attention: Cross-Loop KV Compression for Looped Transformers*。表 5 分列缓存字节数、可容纳的批量和解码吞吐。[原始论文](https://arxiv.org/abs/2607.15456) · [正文与表 5](https://arxiv.org/pdf/2607.15456)

- **值得记住的**　作者观察同一 token、同一共享层、同一头在各轮产生的 K/V，发现沿轮次方向可以用低维表示近似。方法为 K 和 V 分别存潜向量，读取时用对应轮次的映射重建。LLA 利用同一头跨轮的冗余。作为对照，MLA 将每个位置的多头 KV 信息压入低维潜向量。[MLA 笔记](MLA.md)
- **对我有什么用**　表 5 给出了容量改善与解码代价可以同时出现的例子。在单张 H200、Ouro-1.4B、上下文 4,096 的构造缓存容量测试中，21.3 倍压缩让最大 batch 从 32 增到 768。作者另报按需重建路径的峰值吞吐为 108 token/s，原模型为 748 token/s。复用这些数字时应分别标注容量测试和吞吐测试的条件。[论文表 5](https://arxiv.org/pdf/2607.15456)
