# How to Loop Your Transformer

Chanakya Ekbote 等，2026。副标题为 *Loop Scaling, Specialization, and Parallel Inference*。论文研究从头训练的稠密 decoder-only 模型，最大规模为 1B 参数，最多测试 32 轮。[原始论文](https://arxiv.org/abs/2610.40325) · [正文与消融](https://arxiv.org/html/2610.40325v1)

- **值得记住的**　在作者测试的设置中，固定参数预算时，循环整个 Transformer 通常得到更好的质量。固定训练 FLOPs 时，只循环中间一段通常更划算。轮数继续增加后，部分设置的收益进入平台期甚至回落。作者也比较了每轮额外加少量低秩适配参数的方案，以衡量让不同轮次略有分工的价值。
- **对我有什么用**　读到“循环比堆层更好”时，先看基线固定的是参数量、训练 FLOPs 还是推理延迟。该文的并行循环还改变了信息传递方式，把前一 token 在前一轮的状态传过来；其改进版本保留当前 token 的 embedding，对两路输入分别归一化。这个结果适合解释为何相同的层调用次数仍可能对应不同的串行延迟和模型质量。
