# Mixture-of-Recursions

Bae 等，NeurIPS 2025。全题为 *Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation*。图 1 画出了 token 怎样被路由到不同深度，§2.2.2 对照两种 KV 策略。[原始论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8b08bbf8b420faa6eeb4020720582ec7-Abstract-Conference.html) · [正文](https://arxiv.org/html/2507.10524)

- **值得记住的**　所有 token 都经过第一轮，轻量路由器从中选出进入后续轮次的 token。按轮缓存时，第 $r$ 轮只保存到达这一轮的 token 的 KV，后续注意力在这一集合中计算。采用首轮 KV 共享的变体时，后续轮次的 query 数量仍可变少，但它们可以读取全部首轮历史 KV。
- **对我有什么用**　假设一段输入的 100 个 token 都经过首轮，其中 25 个进入第二轮。按轮缓存时，第二轮的 Q、KV 序列长度都是 25。共享首轮缓存时，Q 长度是 25，KV 长度是 100。两者平均执行轮数完全相同，却访问了不同数量的位置。这个例子按论文定义推算，实际可见位置还受因果掩码约束。
