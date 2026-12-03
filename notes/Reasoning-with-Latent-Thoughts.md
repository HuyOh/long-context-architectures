# Reasoning with Latent Thoughts · On the Power of Looped Transformers

Saunshi、Dikkala、Li、Kumar、Reddi，2025。作者在多跳归纳、加法等任务上研究共享深度，也比较了语言模型的下游推理表现。[论文](https://arxiv.org/abs/2502.17416)

- **值得记住的**　沿用论文中的三组对照，分别是只有 $k$ 层的浅模型、把这 $k$ 层执行 $L$ 遍的共享模型、具有 $kL$ 个独立层的深模型。循环版在多项有迭代结构的任务上接近深模型，并优于浅模型。两组对照分别帮助判断额外执行深度的收益，以及共享参数带来的代价。[原论文](https://arxiv.org/abs/2502.17416)
- **对我有什么用**　给同一个参数预算加轮以后，同时检查多跳推导和随机事实记忆。若只在多跳上获益，可以进一步测试增加轮数究竟延长了几步可正确完成的推导。[Louapre 的交互对照](Looped-Transformers-Louapre.md)
