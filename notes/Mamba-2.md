# Mamba-2 · Transformers are SSMs

Tri Dao、Albert Gu，ICML 2024，预印本发表于 2024-05-31。论文用结构化状态空间对偶（SSD）连接状态空间模型与注意力，并据此设计 Mamba-2。[原始论文](https://arxiv.org/abs/2405.21060)

沿用 GDN 论文 Table 1 的记号，Mamba-2 的核心递推为 $S_t=\alpha_t S_{t-1}+v_t k_t^\top$。每一步先用每个头的标量门衰减已有状态，再把当前键值的外积写进去。当前 query 通过 $S_t q_t$ 读取状态。这里描述的是 SSD 核心，完整模块还包含投影和输出门等操作。[Mamba-2 原文](https://arxiv.org/html/2405.21060) · [GDN，Table 1](https://arxiv.org/pdf/2412.06464)

较早的写入在之后每一步都要乘上新的衰减系数，因此保留多少取决于沿途各步的门值。与 GDN 对照时，可以看当前写入量：Mamba-2 直接写入新值，GDN 则先估计当前 key 已经关联的值，再按误差修正。[Gated DeltaNet 阅读笔记](Gated-DeltaNet.md)
