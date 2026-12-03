# Looped Transformers · Thinking twice with the same weights

David Louapre，2026 年 11 月。交互式文章内有可切换训练运行的曲线和实验代码。组会可以先让听众预测哪种任务会受益于额外一轮，再揭晓结果。[文章与实验](https://huggingface.co/spaces/dlouapre/looped-transformers)

- **值得记住的**　沿指针追链时，每次输入都给出本题要用的边。作者分别训练共享单层核心运行 1–4 遍的模型，参数量都为 0.63M。计入首尾后，实际层计算从 3 次变为 6 次，能解的链长从 7 跳增到训练覆盖的 48 跳。作者要求该长度及所有更短长度的准确率都达到 90%。独立深层对照在 6 次层计算时也能解到 48 跳。这里比较的是一组分别训练的模型。[追链实验](https://dlouapre-looped-transformers.hf.space/?__theme=system)
- **对我有什么用**　把输入换成查询，把答案换成要从权重记起的随机映射。在另一组实验中，三个模型学同一张 100 万行的随机事实表。用 0.83M 参数的浅层和循环版，分别记住约 29.9 万和 29.4 万条。用 2.0M 独立参数的深层版约为 66.2 万条。讲“多跑几轮能做什么”时，应同时交代信息来自当前上下文还是模型权重。文章还用随机轮数另训一个模型测试推理时加轮，并比较直接传递、重复注入和门控更新。[实验和代码](https://huggingface.co/spaces/dlouapre/looped-transformers)

### 文中列出的七篇论文

| 阅读问题 | 论文 | 该看什么 |
| --- | --- | --- |
| 深度上怎样共享参数？ | [Universal Transformers](Universal-Transformer.md)、[ALBERT](ALBERT.md) | 前者提供逐轮变换及按位置停止的例子，后者提供编码器跨层参数共享的例子。 |
| 相同权重能反复执行哪些步骤？ | [Looped Transformers as Programmable Computers](Looped-Transformers-as-Programmable-Computers.md)、[Reasoning with Latent Thoughts](Reasoning-with-Latent-Thoughts.md) | 对照手工构造的可执行程序与训练出的多跳推理模型。 |
| 额外轮数怎样用于语言模型推理？ | [Huginn](Huginn.md)、[Ouro](Ouro.md) | 两篇分别考察可变计算深度与学会在不同轮次退出。 |
| 怎样衡量参数里记住了多少信息？ | [Knowledge Capacity Scaling Laws](Knowledge-Capacity-Scaling-Laws.md) | 随机事实的知识比特数，为“反复计算”和“增加独立参数”的对照提供基线。 |

读完玩具实验再看真实模型：[Inkling 2 Mini](Inkling-2-Mini.md) 为各轮保留自己的历史 KV、[GLM-5.4](GLM-5.4.md) 次轮复用首轮远程选择并更新自己的局部 KV。可变轮数的质量曲线有单独的研究检查点，固定三轮的发布模型另有模型卡。[研究检查点](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) · [官方模型卡](https://thinkingmachines.ai/model-card/inkling-2-mini/) · [Goodfire 的跨轮消息分析](https://www.goodfire.com/research/interpreting-inkling-2-mini/)
