# 资料整理 · 长上下文语言模型的 Attention

一个新 token 要用到十万步以前的信息时，模型把那段历史存成什么？当前 query 能直接读到哪些位置？这份 survey 从这两个问题出发，先读五种基础机制，再读五篇分别涉及潜在 KV、Summary、按 token 选路、按块选路和混合架构的工作。

前两组文献取自 KSA v2 第 4 节。原文先用 MHA 建立基线，再按 §4.1 Memory Compression、§4.2 Sparse Attention、§4.3 Hybrid Architectures 展开。第三组围绕 Loop Transformer，研究同一组层执行多轮时怎样分配计算和保存历史。每篇笔记附原始来源。[KSA v2 原文](https://arxiv.org/html/2610.18654v3#S4) · [通用笔记模板](notes/template.md)

## 资料清单

### 五种基础机制

| 资料名称（附链接） | 类型 | 为什么值得留 | 笔记（可选） |
| --- | --- | --- | --- |
| 多头注意力（MHA） · [Attention Is All You Need](https://arxiv.org/abs/1706.03762)（2017） | 论文 | 给每个头独立的 Q、K、V 投影。在因果全注意力中，每个头都可以对整个前缀重新分配权重。 | [MHA](notes/MHA.md) |
| 多查询注意力（MQA） · [Fast Transformer Decoding](https://arxiv.org/abs/1911.02150)（2019） | 论文 | 保留多个 query 头，所有头共用一组 K/V。它把逐 token 解码时反复从显存读取历史 KV 的成本单独揭示出来。 | [MQA](notes/MQA.md) |
| 分组查询注意力（GQA） · [Training Generalized Multi-Query Transformer Models](https://aclanthology.org/2023.emnlp-main.298/)（2023） | 论文 | 一组 query 头共享一个 KV 头。KV 头数成为可调参数，论文还给出了从已有 MHA 权重转换、续训的办法。 | [GQA](notes/GQA.md) |
| 核线性注意力（Linear Attention） · [Transformers are RNNs](https://proceedings.mlr.press/v119/katharopoulos20a.html)（2020） | 论文 | 把历史键值累加到固定大小的状态中。上下文越长，状态仍然一样大，但未来查询只能从聚合结果中取信息。 | [Linear Attention](notes/Linear-Attention.md) |
| 滑动窗口注意力（SWA） · [Mistral 7B](https://arxiv.org/abs/2310.06825)（2023） | 技术报告 | 以因果解码器为例，每层只直接读最近的窗口，窗口内仍做 softmax。Mistral 同时使用 GQA，展示了窗口长度和 KV 头数可以独立选择。 | [SWA](notes/SWA.md) |

### 五篇代表性扩展

| 资料名称（附链接） | 类型 | 为什么值得留 | 笔记（可选） |
| --- | --- | --- | --- |
| MLA · [DeepSeek-V2](https://arxiv.org/abs/2405.04434)（2024） | 技术报告 | 每个历史位置保存一个低维 KV 潜向量和一份位置键。对照 GQA，可以区分“共享 KV 头”和“压缩每个位置的表示”。 | [MLA](notes/MLA.md) |
| KSA · [Kwai Summary Attention Technical Report](https://arxiv.org/abs/2604.24432)（2026） | 技术报告 | 近处读原文，远处读每个文本块的 Summary。它给出了介于纯滑窗和单个递推状态之间的选择，远处各块仍能被分别寻址。 | [KSA](notes/KSA.md) |
| DSA · [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556)（2025） | 技术报告 | Lightning Indexer 为历史 token 打分，主注意力只读本次选中的位置。很适合拆开分析“给多少候选打分”和“最后读多少 KV”。 | [DSA](notes/DSA.md) |
| NSA · [Native Sparse Attention](https://aclanthology.org/2025.acl-long.1126/)（2025） | 论文 | 用压缩表示估计哪些原文块值得精读，同时保留压缩、选中原文和滑窗三个注意力分支。可和 DSA 的逐 token 路由对读。 | [NSA](notes/NSA.md) |
| Kimi Linear · [An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692)（2025） | 技术报告 | 每三层 Kimi Delta Attention 搭配一层全局 MLA。它给出了一个具体的混合模型，可以逐层追踪哪些历史被写进状态，哪些仍能按位置读取。 | [Kimi Linear](notes/Kimi-Linear.md) |

### Loop Transformer 与深度循环

同一组 Transformer 层可以对一个 token 的隐藏表示执行多轮计算，再输出下一个 token。设前段有 $P$ 层，共享中段有 $B$ 层，后段有 $C$ 层。中段执行 $R$ 轮时，有 $P+B+C$ 个不同的层，每个 token 实际经过 $P+RB+C$ 次层计算。各轮是否写入独立的 KV，以及不同 token 是否执行相同的轮数，是两个可以单独选择的设计。[Universal Transformers](https://arxiv.org/abs/1807.03819) · [How to Loop Your Transformer](https://arxiv.org/abs/2610.40325)

| 资料名称（附链接） | 类型 | 为什么值得留 | 笔记（可选） |
| --- | --- | --- | --- |
| [Universal Transformers](https://arxiv.org/abs/1807.03819)（2018 首发，ICLR 2019） | 论文 | 从最简单的情形读起。同一组自注意力与状态更新参数反复作用于各位置，作者还让不同位置学习何时停止更新。 | [Universal Transformer](notes/Universal-Transformer.md) |
| [How to Loop Your Transformer](https://arxiv.org/abs/2610.40325)（2026） | 预印本 | 在同一系列稠密模型中比较循环整栈和只循环中段。固定参数量与固定训练 FLOPs 得到的最优取舍不同。 | [循环位置与预算](notes/How-to-Loop-Your-Transformer.md) |
| Huginn · [Scaling up Test-Time Compute with Latent Reasoning](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Abstract-Conference.html)（2025） | 论文 | 训练时抽取循环轮数，推理时可以给同一个模型增加深度。数学题和常识题能从额外轮数中得到多大收益，可以直接对照。 | [Huginn](notes/Huginn.md) |
| [Mixture-of-Recursions](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8b08bbf8b420faa6eeb4020720582ec7-Abstract-Conference.html)（2025） | 论文 | 路由器决定哪些 token 进入下一轮。论文直接比较两种缓存策略，展示提前退出怎样影响后续 query 的可见历史。 | [Mixture-of-Recursions](notes/Mixture-of-Recursions.md) |
| Ouro · [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/abs/2510.25741)（2025 首发） | 论文 | 每一轮都预测下一个 token，训练同时学习各轮退出的概率。推理时可以用阈值调节深度，权衡准确率与平均执行轮数。 | [Ouro](notes/Ouro.md) |
| [Looped Latent Attention](https://arxiv.org/abs/2607.15456)（2026） | 预印本 | 固定历史位置、层和头，沿循环轮次压缩 K/V。作者在同一张 H200 上分别测了能容纳的批量和解码吞吐。 | [跨轮 KV 压缩](notes/Looped-Latent-Attention.md) |
| [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/)（2026-11-20） | 团队技术文章 | 主模型将中间 12 层执行三轮，每轮保留自己的缓存。另有专门训练的可变轮数版本，可以用同一套权重研究增加轮数的效果。 | [Inkling 2 Mini](notes/Inkling-2-Mini.md) |
| [GLM-5.4](https://z.ai/blog/glm-5.4?lang=en)（2026-11-23） | 团队技术文章 | 将已有模型的中间 28 层执行两轮。第二轮直接复用第一轮选中的稀疏 KV 和索引，同时为最近的 token 保留本轮表示。 | [GLM-5.4](notes/GLM-5.4.md) |

## 主题小结

**缓存宽度和可访问的历史长度可以分别计算。** 假设单序列、单层、131,072 个位置、32 个 query 头、每头 128 维，K/V 均为 BF16。按两个张量的有效数据量计算，MHA 的 32 个 KV 头占 2 GiB，GQA 的 8 个占 512 MiB，MQA 的 1 个占 64 MiB。三者都能对整个前缀做注意力。若在同一组 GQA 参数上加入 4,096 个位置的滑窗，窗口填满后的 KV 只占 16 MiB，此时单层能直接看到的历史也缩短了。[GQA 原文](https://aclanthology.org/2023.emnlp-main.298/) · [Mistral 7B 的滚动缓存](https://arxiv.org/html/2310.06825)

**同一个远处的人名，在三类机制里有三种去向。** 在 SWA 中，人名离开当前层的窗口后，窗口内的 token 仍可能携带较低层从该人名传来的信息。在核线性注意力中，人名的贡献进入持续更新的状态。在 KSA 层中，当前 query 可以直接给包含该人名的那一块 Summary 分配权重，能找回多少细节取决于 Summary 学到了什么。三者应分别考察跨层传递、状态容量和块内信息保真度。[Mistral 7B](https://arxiv.org/abs/2310.06825) · [Linear Attention](https://proceedings.mlr.press/v119/katharopoulos20a.html) · [KSA](https://arxiv.org/abs/2604.24432)

**选路的粒度会改变同一读取预算下的结果。** KSA v2 表 8(b) 在同一 1.9B C-KSA 骨干上比较路由，远程预算为 4,096 个 token（含 8 个 sink），另保留 1,024 个局部 token。DSA 逐 token 选路的 128K RULER 为 65.37，S-KSA 按 4-token 块选路为 65.01，块长增到 8 时为 57.62。这组结果展示了候选数与检索质量的取舍。表中测量的是质量，实际推理时间见报告 §3.6。[KSA v2 表 8(b) 与推理评测](https://arxiv.org/html/2610.18654v3)

**同一组权重执行第二轮时，历史 token 可以有两份不同的 KV。** 第 $r$ 轮的键由该轮隐藏表示计算，输入变了，即使键投影矩阵相同，输出也可能变化。Inkling 2 Mini 的主模型让第二轮读历史 token 的第二轮 KV。GLM-5.4 让第二轮沿用第一轮选中的稀疏历史，同时从自己的滑窗读取更新后的近邻。比较深度循环与长上下文稀疏注意力时，除了记每层读多少个 token，还要记这些 token 的 KV 来自哪一轮。[Inkling 的缓存实现](https://vllm.ai/blog/2026-11-20-inkling2-mini) · [GLM-5.4 架构说明](https://z.ai/blog/glm-5.4?lang=en)
