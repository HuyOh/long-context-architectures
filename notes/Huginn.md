# Huginn · Scaling up Test-Time Compute with Latent Reasoning

Geiping 等，NeurIPS 2025。图 1 对照不同任务随推理轮数的变化，架构图给出前段、循环核心和后段。[原始论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Abstract-Conference.html) · [论文正文](https://arxiv.org/html/2502.05171)

- **值得记住的**　3.5B 模型有 2 层前段、4 层共享核心和 2 层后段。核心执行 32 轮时，一个 token 经过 $2+4\times32+2=132$ 次层计算。训练时随机抽取轮数，推理时同一 checkpoint 可改变轮数。图 1 中，OpenBookQA 较早趋于饱和，GSM8K 能继续从额外计算中获益。
- **对我有什么用**　如果两个历史 token 在不同轮次停下，更深轮次的 query 会遇到某些位置缺少该轮 KV 的问题。作者试验了读取各位置已有的最深一轮 KV，还试验用有限数量的缓存槽循环覆盖旧轮次。读额外深度的质量收益时，也要看试验使用了哪种缓存策略。[论文 §6](https://arxiv.org/html/2502.05171)
