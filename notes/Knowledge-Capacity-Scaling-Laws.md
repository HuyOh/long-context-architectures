# Physics of Language Models · Part 3.3, Knowledge Capacity Scaling Laws

Allen-Zhu 与 Li，2024。论文以可控的合成事实测量语言模型的知识容量。Louapre 在循环模型文章中引用它作为随机事实实验的背景。[论文](https://arxiv.org/abs/2404.05405)

- **值得记住的**　评价量是模型能提取出的事实信息量与参数数目的比值。作者在充分训练的受控设置中报告每参数约 2 比特，数据暴露和训练条件会影响这一数值。[原论文](https://arxiv.org/abs/2404.05405)
- **对我有什么用**　若想区分“多步处理已有证据”和“记住更多独立事实”，可以用随机分配的事实避免答案被推导出来，同时报告模型参数量、训练量和记住的事实数。[循环模型的随机映射实验](Looped-Transformers-Louapre.md)
