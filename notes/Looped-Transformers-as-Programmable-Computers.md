# Looped Transformers as Programmable Computers

Giannou 等，2023。作者研究手工编程的共享 Transformer 如何反复执行指令。[论文](https://arxiv.org/abs/2301.13196)

- **值得记住的**　输入序列同时编码指令与可读写的内存。作者构造基本运算、条件跳转和程序计数器，并用 13 层循环 Transformer 模拟小型指令集计算机。同一组权重因当前状态不同而执行不同步骤。[原论文](https://arxiv.org/abs/2301.13196)
- **对我有什么用**　把这个存在性构造与训练实验并排。前者回答给定合适权重时可以执行什么算法，后者才衡量给定数据和算力时模型能学到多长的链。[多跳训练对照](Reasoning-with-Latent-Thoughts.md)
