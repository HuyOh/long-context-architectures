# 长上下文语言模型的 Attention

一个 Agent 在很多轮工具调用后，能否找回第一份日志里第 137 个 token？Full Attention 为每个位置保留 KV，常驻缓存随长度线性增长。因果 prefill 需要计算约 $T^2/2$ 对交互，decode 的每个 query 还要遍历历史。沿着这两笔开销，本综述从**压窄每个位置的 KV** 出发，讨论**减少参与计算的历史位置**，以及如何在混合网络中保留直接查询远程原文的机会。

[社区模型架构对照](MODEL_ARCHITECTURES.md) 按检查点列出 attention 层序、窗口、主层数和 FFN。本文的文献从 KSA v2 的相关工作出发，按缓存与读出机制选取代表作。逐篇笔记沿用「值得记住的」「对我有什么用」两个问题。[KSA v2 §4](https://arxiv.org/html/2610.18654v3#S4) · [笔记模板](notes/template.md)

实验室分享长版共 47 页。第 2–6 页从 Full 的两笔开销讲到 KV 宽度和序列长度，第 7–15 页用位置相位、KSA 纯层消融、混合模型的逐层干预和 SWAX 的窗口外推说明远程信息如何丢失或保留。第 16–25 页比较 oracle 与真实索引器，并对照混合模型和跨层复用。第 26–35 页用 Louapre 的追链、随机事实和变轮数实验串起 Inkling 2 Mini 与 GLM-5.4。第 36–37 页落到一组可验证的取证实验和评价问题。前 37 页按备注讲约 51 分钟，其中 9 页标有「可选展开」，略过后约 40 分钟。另有 10 页备查，含原始图源与 Loop 文章引用的七篇论文。[下载可编辑长版 PPT](talks/long-context-attention-seminar-extended.pptx) · [预览长版 PDF](talks/long-context-attention-seminar-extended.pdf)

这场 30 分钟分享有 23 页主讲、12 页备查，演讲者备注内有逐页时间和讲稿。前 3 分 05 秒从 32K 到 1M 核算 Full 的缓存与计算。接下来 8 分 25 秒讨论滑窗、固定状态与序列压缩，用相位实验和混合线性实验分析它们的局限。再用 8 分 10 秒从 oracle top-k 走到学习式索引、真实混合层和跨层复用。最后 10 分 20 秒看 DeepSeek-V4.1-Flash、Qwen4-Max 和 Loop Transformer，以 GLM-5.4 的跨轮读取为重点。[下载 PPT](talks/long-context-attention-2026-12-03.pptx) · [预览 PDF](talks/long-context-attention-2026-12-03.pdf)

三组可复查的对照依次在主讲第 7、9、10 页。固定压缩窗口而改变步长，可以检验位置效应。给 Gated DeltaNet 加入少量 Full 层，可以单独观察召回随层比变化。冻结 C-KSA + Full 骨干并用 Full 的分数选择远程块，可以测量理想选路时的质量。可部署索引的缓存和吞吐在第 13 页单列。KVSeal 与 One-Loop Inference 作为延伸阅读放在第 32 页。[位置相位图 3](https://arxiv.org/pdf/2609.36322#page=5) · [混合线性图 2 与附录表 7](https://arxiv.org/pdf/2507.06457v2#page=7) · [KSA v2 第 21 页图 12、表 10](https://arxiv.org/pdf/2610.18654v3#page=21)

## 起点 · 全因果 MHA

原始 Transformer 为每个头分别学习 Q、K、V 投影。在自回归解码器的 **Full MHA** 中，每个历史位置有自己的 KV，每个 query 头都在整个因果前缀上计算 softmax。下文所说的「精准查询某个位置」指**主注意力能单独给该原始位置分配权重**。它描述读取粒度，检索是否成功还取决于表示质量，以及稀疏方法是否选中了目标。[Attention Is All You Need，§3.2](https://arxiv.org/abs/1706.03762) · [MHA 笔记](notes/MHA.md)

## 方向一 · 压缩 KV cache

### 每个位置存得更窄，仍可逐位置查询

| 方法与原文 | 一个位置留下什么 | 远处还能读到什么 | 笔记 |
| --- | --- | --- | --- |
| MQA · [Fast Transformer Decoding](https://arxiv.org/abs/1911.02150) | 所有 query 头共享一组 K/V | 配合 Full 时，每个头仍可给任意历史位置分配自己的权重。 | [MQA](notes/MQA.md) |
| GQA · [Grouped-Query Attention](https://aclanthology.org/2023.emnlp-main.298/) | 每组 query 头共享一组 K/V，组数决定缓存宽度 | 配合 Full 时保留全部位置。也能与滑窗或稀疏掩码组合。 | [GQA](notes/GQA.md) |
| MLA · [DeepSeek-V2](https://arxiv.org/abs/2405.04434) | 每个位置留下低维 KV 潜向量。DeepSeek-V2 另存解耦的位置键 | 位置索引完整保留。低秩表示会约束内容表达，Full MLA 仍能逐位置打分。 | [MLA](notes/MLA.md) |

**缓存宽度和可访问的历史长度可以分别计算。** 假设单序列、单层、131,072 个位置、32 个 query 头、每头 128 维，K/V 均为 BF16。按两个张量的有效数据量计算，MHA 的 32 个 KV 头占 2 GiB，GQA 的 8 个占 512 MiB，MQA 的 1 个占 64 MiB。三者都能对整个前缀做注意力。若在同一组 GQA 参数上加入 4,096 个位置的滑窗，窗口填满后的 KV 只占 16 MiB，此时单层能直接看到的历史也缩短了。[GQA 原文](https://aclanthology.org/2023.emnlp-main.298/) · [Mistral 7B 的滚动缓存](https://arxiv.org/html/2310.06825)

### 减少历史条目，远处原文的可读粒度随之改变

| 方法与原文 | 保存的历史 | 单层怎样访问远处 | 笔记 |
| --- | --- | --- | --- |
| SWA · [Mistral 7B](https://arxiv.org/abs/2310.06825) | 长度为 $W$ 的原文滑窗，滚动覆盖旧 KV | 窗口内逐位置可读。窗口外的信息可由较低层经中间 token 间接传来。 | [SWA](notes/SWA.md) |
| 核线性注意力 · [Transformers are RNNs](https://proceedings.mlr.press/v119/katharopoulos20a.html) | 将整个前缀的键值关联累加到固定维度状态，并保存归一化项 | query 从聚合状态读出关联，远处每个位置没有独立的主 KV 条目。 | [Linear Attention](notes/Linear-Attention.md) |
| Gated DeltaNet（GDN） · [Gated Delta Networks](https://arxiv.org/abs/2412.06464) | 在固定大小的状态上引入按头遗忘与 delta 写入 | 能有选择地改写键值关联。当前 query 仍从状态读取。 | [GDN](notes/Gated-DeltaNet.md) |
| Kimi Delta Attention（KDA） · [Kimi Linear](https://arxiv.org/abs/2510.26692) | 将 GDN 的遗忘门细化到特征维度 | 不同特征可以保留不同时间尺度的历史，全模型另设 Full MLA 层逐位置查询。 | [KDA](notes/Kimi-Linear.md) |
| KSA · [Kwai Summary Attention](https://arxiv.org/abs/2604.24432) | 局部原文 + 每块一个跨层更新的 Summary | 可以区分远处不同块，块内原文已汇入同一条目。 | [KSA](notes/KSA.md) |
| C-KSA · [KSA v2 §2.1](https://arxiv.org/html/2610.18654v3) | 局部原文 + 边界 Summary + 若干 Summary 汇成的本层 Meta KV | 完整远程组可逐 Meta 查询，主缓存进一步减少。 | [C-KSA](notes/C-KSA.md) |
| CSA · [DeepSeek-V4 §2.3.1](https://arxiv.org/html/2606.19348) | 局部原文 + 序列压缩后的条目，远程每 4 个位置产出一条 | 索引器筛选压缩条目，主注意力直接读取选中条目的压缩 KV。 | [CSA 与 HCA](notes/DeepSeek-V4.md) |
| HCA · [DeepSeek-V4 §2.3.2](https://arxiv.org/html/2606.19348) | 局部原文 + 更高倍率的压缩条目，远程每 128 个位置产出一条 | 主注意力可遍历全部因果可见的压缩条目，远处原文仍以聚合形式参与。 | [CSA 与 HCA](notes/DeepSeek-V4.md) |

固定头数与维度，令 $T$ 为历史长度。滑窗层最多保留 $W$ 个原文位置。递推层的状态大小与 $T$ 无关。按固定倍率 $r$ 汇聚序列的方法仍要保留约 $T/r$ 个远程条目，另计局部窗口和边界。跨位置汇聚既改变缓存增长的斜率，也改变未来 query 能读到的最小单位。[Linear Attention](https://proceedings.mlr.press/v119/katharopoulos20a.html) · [Mistral 7B](https://arxiv.org/abs/2310.06825) · [KSA v2 缓存分析](https://arxiv.org/html/2610.18654v3) · [DeepSeek-V4](https://arxiv.org/html/2606.19348)

**压缩会怎样影响召回？** 在固定头数与状态维度时，递归层每步的历史工作和状态开销可有界，但整段 prefill 要处理 $T$ 个 token。固定宽度 $W$ 的滑窗对应 $O(W)$ 的单步和 $O(TW)$ 的 prefill。每 $r$ 个位置合一则仍有约 $T/r$ 个历史条目。分块压缩还有位置效应。同样的证据落在压缩步长的不同余数位置，检索准确率就可能不同。[位置相位对照](https://arxiv.org/pdf/2609.36322#page=5)

### 哪些实验能解释混合层的远程召回？

先看从头训练的架构对照，再看已训练模型中的干预。下表每一行都在论文自己的训练和评测设置内比较。

| 证据 | 比较的条件 | 可以从中读出什么 |
| --- | --- | --- |
| [KSA v1 纯层消融](notes/KSA.md) | 1.9B 从头训练，纯 KSA、3∶1 混合、纯 Full | 128K RULER 分别为 39.29、65.35、48.75。纯 KSA 和混合版的 MMLU 同为 46.83。差距集中在哪类任务，可以直接对照原表。 |
| [Wang 等的混合线性对照](https://arxiv.org/pdf/2507.06457v2#page=15) | 1.3B、4K，改变 GDN 与 Full 的层数比 | 纯 GDN、6∶1、3∶1 的召回得分依次为 0.356、0.425、0.436。 |
| [Qiao 等的层级干预](notes/Rethinking-Efficient-Attention.md) | 在训练好的混合模型里，分别限制 Full 或高效层访问远处信息 | 限制 Full 时，长文关键 token 的预测明显变差。逐层探针还能定位哪些层增加了答案信息。 |
| [SWAX 的窗口对照](notes/Short-Window-Attention.md) | 纯 SWA、纯 xLSTM 与 SWA + xLSTM，并改变 SWAX 的局部窗口 | 两种高效层配合也能改善长程召回。保留多少远程信息、能否逐位置直接读取，是两个问题。 |
| [Jelassi 等的复制任务](notes/Repeat-After-Me.md) | 从随机字符串逐字复制，比较固定容量状态与可访问历史位置的模型 | 将固定状态下的精确复制界限，与按块缓存随序列增长的架构区分开。 |

## 方向二 · 保留逐位置 KV，稀疏读取原文

KSA v2 冻结 1.9B 的 C-KSA + Full 骨干后，在相同的 128K RULER 设置中比较 Full、token oracle 和 4-token 块 oracle，得分分别为 **66.31、66.67、66.24**。远程预算 4,096（含 8 个 sink），局部另保留 1,024，约占全部位置的 3.9%。Oracle 计算 Full 分数后再选，回答理想选路的质量问题。实际学习式检索的推理吞吐另有单卡实测。[冻结骨干对照](https://arxiv.org/pdf/2610.18654v3#page=21) · [系统实测](https://arxiv.org/pdf/2610.18654v3#page=19)

稀疏层为今后的 query 保留远处原文位置的可寻址表示。对某一次 query，只有进入候选并最终选中的原文 token 才在远程主注意力中分别获得权重。块级索引可以更省，当块内只有一个 token 有用时，读入整块也会占用预算。[DSA](https://arxiv.org/html/2512.02556) · [QSA](https://arxiv.org/html/2608.30320) · [S-KSA](https://arxiv.org/html/2610.18654v3)

| 方法与原文 | 索引器给谁打分 | 选中以后主注意力读什么 | 笔记 |
| --- | --- | --- | --- |
| DSA · [DeepSeek-V3.2](https://arxiv.org/html/2512.02556) | Lightning Indexer 给每个历史 token 打分 | 选中 token 的逐位置 MLA 表示。每个远程名额可以独立分给一个位置。 | [DSA](notes/DSA.md) |
| QSA · [Qwen3.8-Next](https://arxiv.org/html/2608.30320) | 对辅助 index key 做块内平均，按 micro-block 评分 | 展开选中的块，读取其中各 token 的主 KV。末尾未完整块也可见。 | [QSA](notes/QSA.md) |
| S-KSA · [KSA v2 §2.2](https://arxiv.org/html/2610.18654v3) | 用 Summary 作查询池化块内辅助表示，再由 Lightning Indexer 选块 | 展开选中的原文块，远程预算内保留固定 sink，再与局部原文一同做主注意力。 | [S-KSA](notes/S-KSA.md) |
| NSA · [Native Sparse Attention](https://aclanthology.org/2025.acl-long.1126/) | 用压缩分支的注意力分数估计原文块的重要性 | 选择分支读原文块。另外两个分支分别读压缩表示和滑窗，三个输出经门控合并。 | [NSA](notes/NSA.md) |

读复杂度时要标出量的是哪一步。设历史长度为 $T$、块长为 $b$、远程原文预算为 $K$。DSA 的每个 query 给约 $T$ 个 token 打索引分，QSA 和 S-KSA 的每个 query 给约 $T/b$ 个块打分。主注意力只对选中的远程原文和方法规定的局部位置计算权重。在实现保留逐位置候选 KV 时，单层历史存储仍随 $T$ 增长。上面的 $K$ 是原文 token 数，DeepSeek-V4 的 CSA 则以压缩条目计预算。[DSA §2.1](https://arxiv.org/html/2512.02556) · [QSA 图 3](https://arxiv.org/html/2608.30320) · [KSA v2 §2.2](https://arxiv.org/html/2610.18654v3) · [DeepSeek-V4 §2.3](https://arxiv.org/html/2606.19348)

## 整网 · 高效层怎样与全局层配合

| 高效层 | 提供远程读取的层 | 代表性布局 |
| --- | --- | --- |
| 近期原文滑窗 | Full GQA，遍历全部历史位置 | gpt-oss 交替 1∶1，Step-3.5-Flash 的主体周期为 3∶1，MiMo-V2-Flash 为 5∶1 且首层用全局。[gpt-oss](https://deploymentsafety.openai.com/gpt-oss/architecture) · [Step](https://arxiv.org/html/2602.10604) · [MiMo](https://arxiv.org/html/2601.02780) |
| 固定大小递推状态 | Full GQA 或 Full MLA | MiniMax-Text-01 用 7 层 Lightning Attention 配 1 层 Full GQA。Qwen3.5 用 3 层 GDN 配 1 层 Full GQA。Kimi Linear 用 3 层 KDA 配 1 层 Full MLA。[MiniMax-01](https://arxiv.org/html/2501.08313) · [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) · [Kimi Linear](https://arxiv.org/html/2510.26692) |
| 递推状态或 Summary | 稀疏读取被选中的远处原文 | Qwen3.8-Flash-Next 在续训时把 GDN + Full 里的 Full 换成 QSA。KSA v2 将 Hybrid KSA 的 3 KSA + 1 Full 改为 3 C-KSA + 1 S-KSA。[Qwen3.8-Next](https://arxiv.org/html/2608.30320) · [KSA v2](https://arxiv.org/html/2610.18654v3) |
| 轻度压缩 + 稀疏选压缩条目 | 高倍率压缩，遍历远程压缩条目 | DeepSeek-V4 在主干交错安排 CSA 与 HCA，两者都另有近期原文窗口。这种 hybrid 的远程主 KV 在两类层中都经过序列压缩。[DeepSeek-V4](https://arxiv.org/html/2606.19348) |

若各层独立生成 KV，同一块历史在各层有独立的缓存。计算整网开销时，把各层的「历史条目数 × 每条字节数」相加，再计入递推状态和辅助索引。即使只有四分之一的层保留 Full 或逐位置稀疏候选，这部分缓存仍会随上下文增长。模型采用哪种 FFN（Dense 或 MoE）可以单独查。[模型层序与检查点对照](MODEL_ARCHITECTURES.md) · [KSA v2 的缓存分析](https://arxiv.org/html/2610.18654v3)

### 跨层共享索引或 KV

| 设计 | 跨层传递什么 | 后续层的读取 |
| --- | --- | --- |
| IndexCache | 最近运行索引器的层所选的 top-k 地址 | 下游共享层沿用地址，读取本层的 KV。[论文](https://arxiv.org/abs/2603.12201) |
| YOCO | self-decoder 产生的一份全局 KV | cross-decoder 的各层用自己的 query 访问同一份前缀。[论文 §2](https://arxiv.org/html/2405.05254v2#S2) |
| HySparse | 组首 Full 层产生的选中索引和全局 KV | 同组后续稀疏层共用远程选择和 KV，局部 SWA 的 KV 由各层自己维护。[原文图 1](https://arxiv.org/pdf/2602.03560#page=4) |

DeepSeek-V4.1-Flash 的 CSA2 把主 KV、索引 K 和 top-k 的生成与复用写成三种明确的模式。Full 模式构建并选择，Reindex 使用既有缓存重新选，Reuse 直接沿用选中的地址。三者的主路都读稀疏远程位置和局部窗。[DeepSeek-V4.1 原文图 4](https://arxiv.org/pdf/2609.19969#page=10)

## 专题 · Loop Transformer 与深度循环

同一组 Transformer 层可以对一个 token 的隐藏表示执行多轮计算，再输出下一个 token。设前段有 $P$ 层，共享中段有 $B$ 层，后段有 $C$ 层。中段执行 $R$ 轮时，有 $P+B+C$ 个不同的层，每个 token 实际经过 $P+RB+C$ 次层计算。各轮是否写入独立的 KV，以及不同 token 是否执行相同的轮数，是两个可以单独选择的设计。[Universal Transformers](https://arxiv.org/abs/1807.03819) · [How to Loop Your Transformer](https://arxiv.org/abs/2610.40325)

| 资料名称（附链接） | 类型 | 为什么值得留 | 笔记（可选） |
| --- | --- | --- | --- |
| [Looped Transformers · Thinking twice with the same weights](https://huggingface.co/spaces/dlouapre/looped-transformers) | 作者交互实验 | 先猜多跑几轮对追指针链和记随机事实的影响，再看两组分别训练的模型。笔记按研究问题索引文章引用的七篇论文。 | [图解与论文导读](notes/Looped-Transformers-Louapre.md) |
| [Reasoning with Latent Thoughts](https://arxiv.org/abs/2502.17416)（2025） | 论文 | 比较浅模型、共享权重多轮模型、等执行深度的独立层模型，区分增加参数和增加执行步骤的作用。 | [多跳与循环深度](notes/Reasoning-with-Latent-Thoughts.md) |
| [Universal Transformers](https://arxiv.org/abs/1807.03819)（2018 首发，ICLR 2019） | 论文 | 从最简单的情形读起。同一组自注意力与状态更新参数反复作用于各位置，作者还让不同位置学习何时停止更新。 | [Universal Transformer](notes/Universal-Transformer.md) |
| [How to Loop Your Transformer](https://arxiv.org/abs/2610.40325)（2026） | 预印本 | 在同一系列稠密模型中比较循环整栈和只循环中段。固定参数量与固定训练 FLOPs 得到的最优取舍不同。 | [循环位置与预算](notes/How-to-Loop-Your-Transformer.md) |
| Huginn · [Scaling up Test-Time Compute with Latent Reasoning](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Abstract-Conference.html)（2025） | 论文 | 训练时抽取循环轮数，推理时可以给同一个模型增加深度。数学题和常识题能从额外轮数中得到多大收益，可以直接对照。 | [Huginn](notes/Huginn.md) |
| [Mixture-of-Recursions](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8b08bbf8b420faa6eeb4020720582ec7-Abstract-Conference.html)（2025） | 论文 | 路由器决定哪些 token 进入下一轮。论文直接比较两种缓存策略，展示提前退出怎样影响后续 query 的可见历史。 | [Mixture-of-Recursions](notes/Mixture-of-Recursions.md) |
| Ouro · [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/abs/2510.25741)（2025 首发） | 论文 | 每一轮都预测下一个 token，训练同时学习各轮退出的概率。推理时可以用阈值调节深度，权衡准确率与平均执行轮数。 | [Ouro](notes/Ouro.md) |
| [Looped Latent Attention](https://arxiv.org/abs/2607.15456)（2026） | 预印本 | 固定历史位置、层和头，沿循环轮次压缩 K/V。作者在同一张 H200 上分别测了能容纳的批量和解码吞吐。 | [跨轮 KV 压缩](notes/Looped-Latent-Attention.md) |
| [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/)（2026-11-20） | 团队技术文章 | 主模型将中间 12 层执行三轮，每轮保留自己的缓存。另有专门训练的可变轮数版本，可以用同一套权重研究增加轮数的效果。 | [Inkling 2 Mini](notes/Inkling-2-Mini.md) |
| [GLM-5.4](https://z.ai/blog/glm-5.4?lang=en)（2026-11-23） | 团队技术文章 | 将已有模型的中间 28 层执行两轮。第二轮直接复用第一轮选中的稀疏 KV 和索引，同时为最近的 token 保留本轮表示。 | [GLM-5.4](notes/GLM-5.4.md) |

**同一组权重执行第二轮时，历史 token 可以有两份不同的 KV。** 第 $r$ 轮的键由该轮隐藏表示计算，输入变了，即使键投影矩阵相同，输出也可能变化。Inkling 2 Mini 的主模型让第二轮读历史 token 的第二轮 KV。GLM-5.4 让第二轮沿用第一轮选中的稀疏历史，同时从自己的滑窗读取更新后的近邻。比较深度循环与长上下文稀疏注意力时，除了记每层读多少个 token，还要记这些 token 的 KV 来自哪一轮。[Inkling 的缓存实现](https://vllm.ai/blog/2026-11-20-inkling2-mini) · [GLM-5.4 架构说明](https://z.ai/blog/glm-5.4?lang=en)

组会中的轮数实测使用 Thinking Machines 同一个可变轮数研究检查点。在 GraphWalks BFS 的 1M 档，1、3、5 轮分别得到 5.7%、52.1%、57.8%。vLLM 另在单 GB200、TP1、4K 上下文、batch 1 测得 1、3 轮的单步前向时延为 1.51 和 3.85 毫秒。[研究模型卡 §5](https://huggingface.co/thinkingmachines/TML-d24-varloop-research#5-evaluations) · [vLLM 实测](https://vllm.ai/blog/2026-11-20-inkling2-mini#variable-loop-research-checkpoint) · [公众号延伸阅读](https://mp.weixin.qq.com/s/dRDwXf_awho-CKH4EHkvtQ)
