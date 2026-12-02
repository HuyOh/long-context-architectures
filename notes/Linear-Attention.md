# Linear Attention · Transformers are RNNs

Katharopoulos 等，ICML 2020。这里的 Linear 指论文中的核特征映射形式。§3.2–3.3 给出线性化和因果递推的推导。[原始论文](https://proceedings.mlr.press/v119/katharopoulos20a.html)

- **值得记住的**　把相似度写成 $\phi(q)^\top\phi(k)$ 后，因果版本只需累加 $S_t=S_{t-1}+\phi(k_t)v_t^\top$ 和 $z_t=z_{t-1}+\phi(k_t)$。当前输出为 $\phi(q_t)^\top S_t/(\phi(q_t)^\top z_t)$。这里的核定义了与标准 softmax 不同的权重。固定特征维度时，处理整段的工作量随长度线性增长，推理解码的历史状态大小保持固定。[论文 §3](https://proceedings.mlr.press/v119/katharopoulos20a/katharopoulos20a.pdf)
- **对我有什么用**　检索很早出现的名字时，模型需要从许多次写入叠加的 $S_t$ 中读出关联。SWA 用有限空间保留逐个可见的近期位置，原始 Linear Attention 用有限空间汇总整个前缀。Kimi Linear 的门控和定向更新可以沿着“新写入会怎样影响旧关联”这个问题来读。[Kimi Linear](https://arxiv.org/abs/2510.26692)
