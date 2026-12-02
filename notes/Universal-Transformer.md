# Universal Transformers

Dehghani 等，2018 年预印本，ICLR 2019。图 1 展开两个连续的深度步，图 2 给出编码器和解码器各自重复执行的模块。[原始论文](https://arxiv.org/abs/1807.03819) · [论文正文](https://arxiv.org/pdf/1807.03819)

- **值得记住的**　一次深度迭代会并行更新序列中各位置的表示。每个位置先通过自注意力读取上下文，再经共享的状态更新函数得到下一轮的表示。论文把序列位置和迭代步数都编码进表示，并比较固定轮数与按位置自适应停止两种设置。
- **对我有什么用**　画计算图时，把 token 位置放在横轴，把第几次使用共享层放在纵轴。这样就能看出与 survey 里 Linear Attention 的区别。核线性注意力的状态沿前缀逐个 token 累加，Universal Transformer 则对已经存在的一组位置沿深度反复更新。[核线性注意力笔记](Linear-Attention.md)
