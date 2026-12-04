# Rethinking the Role of Efficient Attention in Hybrid Architectures

Qiao 等，2026。KSA 和 GDN 的混合比例实验比较不同架构训练后的表现。这篇论文还在训练好的混合模型上分别限制高效层和 Full 层的感受野，观察远程读取能力来自哪些层。[论文](https://arxiv.org/abs/2606.15378)

- **要点**　作者将 Full 分别与三种窗口大小的 SWA、Lightning Attention、Mamba-2、GDN 按 1∶1 混合。在 S4、训练量为非嵌入参数数目 1,000 倍的检查点上，推理时把 Full 的感受野限制到约 2,048 个 token，衡量长文关键 token 预测难度的 log(LongPPL) 明显升高。限制高效层时，指标变化很小。在 16K 的 NIAH 八分类实验中，用各层末尾 query 的隐藏状态预测埋入的答案，准确率增量主要出现在中间的 Full 层。[PDF 第 6 页图 3、4](https://arxiv.org/pdf/2606.15378#page=6)
- **讨论**　训练预算有限时，SWA-2048 混合模型的 Full 检索头比小窗模型形成得晚。增加训练量后，各架构的长文指标差距缩小。作者的解释是，大局部窗已能解决许多下一词预测，剩给 Full 学远程检索的训练信号就弱了。可以在不同训练检查点重复同一组限窗干预，分清“最终可达到什么质量”和“花多少训练量才能学会”。[图 2 与 §4](https://arxiv.org/html/2606.15378#S4) · [PDF 第 7 页图 5](https://arxiv.org/pdf/2606.15378#page=7)

Full 使用精确滑窗掩码。递归层则在长度 3,072、步长 1,024 的重叠窗内重置状态，只拷回末尾一段，因此其有效感受野约为 2,049–3,072。读图 3 时应保留这一实现差异。[附录 D.1，第 16 页](https://arxiv.org/pdf/2606.15378#page=16)

迁移到稀疏原文层时，可以固定局部窗口，只屏蔽远程原文访问，再按证据距离记录准确率。这是拟议实验。原论文观察到的分工来自含 Full 的混合模型。[原文 §5](https://arxiv.org/html/2606.15378#S5)

*资料核对流程参考 Kassis 等（2026）的文献调研方法。上文的实验设置和结果来自 Qiao 等的论文与附录。[Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065)*
