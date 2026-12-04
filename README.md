# 长上下文 Attention 论文索引

长上下文模型怎样存储历史，又怎样在生成时找回相关 token？这份索引按 KV 压缩、稀疏读取和跨层复用等机制整理论文与实验，并收录 Loop Transformer 在共享参数下增加计算深度的研究。

[模型架构对照](MODEL_ARCHITECTURES.md) · [演讲资料](#演讲资料)

## Full Attention 与 KV 宽度

**[Attention Is All You Need](https://arxiv.org/abs/1706.03762)**\
[MHA](notes/MHA.md) · 因果 MHA 的每个头都能给任一历史位置单独分配权重，代价是 KV 随长度线性增长，prefill 的注意力计算量呈平方增长。

**[Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)**\
[MQA](notes/MQA.md) · 所有 query 头共享一组 KV，解码时少读缓存，每个头仍能独立选择历史位置。

**[GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://aclanthology.org/2023.emnlp-main.298/)**\
[GQA](notes/GQA.md) · KV 头数决定缓存宽度。作者用约 5% 的原预训练算力，将已有 MHA 检查点适配为按组共享 KV 的模型。

**[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)**\
[MLA](notes/MLA.md) · 每个位置缓存低维 KV 潜向量和位置键，Full MLA 仍能为每个历史位置单独打分。

## 窗口、递归状态与序列压缩

**[Mistral 7B](https://arxiv.org/abs/2310.06825)**\
[SWA](notes/SWA.md) · 窗宽固定为 $W$ 时，一层每步最多读 $W$ 个位置，窗外信息需要经由多层传递。

**[Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://proceedings.mlr.press/v119/katharopoulos20a.html)**\
[Linear Attention](notes/Linear-Attention.md) · 把历史键值累加进固定大小的状态，单步解码成本与历史长度无关，整段 prefill 仍随长度线性增长。

**[Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://arxiv.org/abs/2405.21060)**\
[Mamba-2](notes/Mamba-2.md) · 每个头用一个随输入变化的标量衰减旧状态，再写入当前键值。

**[Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464)**\
[Gated DeltaNet（GDN）](notes/Gated-DeltaNet.md) · 遗忘门衰减旧记忆，delta 更新只写入当前键对应值的预测误差，有限状态可以改写已有的键值关联。

**[Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692)**\
[KDA + Full MLA](notes/Kimi-Linear.md) · KDA 按通道控制遗忘。每三层 KDA 配一层 Full MLA，远处原文仍有机会被逐位置读取。

**[Kwai Summary Attention Technical Report](https://arxiv.org/abs/2604.24432)**\
[KSA](notes/KSA.md) · 每块保留一个远程摘要。1.9B 模型的 RULER-128K 上，纯 KSA 得 39.29，三层 KSA 配一层 Full 得 65.35。

**[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)**\
[CSA、HCA](notes/DeepSeek-V4.md) · 两者都保留近邻原文。对远处历史，CSA 从 4 倍压缩条目中稀疏选取，HCA 遍历 128 倍压缩条目。

## 压缩与混合注意力的实验分析

**[Rethinking the Role of Efficient Attention in Hybrid Architectures](https://arxiv.org/abs/2606.15378)**\
[逐层限制感受野](notes/Rethinking-Efficient-Attention.md) · 在训练好的 1∶1 混合模型中，限制 Full 层读远处会明显损害长文关键 token 的预测，限制高效层的影响较小。

**[A Systematic Analysis of Hybrid Linear Attention](https://arxiv.org/abs/2507.06457)**\
[GDN 与 Full 的层数比](notes/Systematic-Analysis-Hybrid-Linear-Attention.md) · 1.3B 模型、4K 上下文下，纯 GDN 的 RULER 得分为 0.356，按 3∶1 配入 Full 后为 0.436。

**[Periodic Weak Spots: Phase Sensitivity from Chunked KV-Cache Compression](https://arxiv.org/abs/2609.36322)**\
[压缩步长与位置相位](notes/Periodic-Weak-Spots.md) · 在 8 个 KV 头的对照里，Full 与 W8/S8 压缩模型的平均检索准确率只差 1.7 个百分点，最差位置组相差 48.5 个百分点。

**[Short window attention enables long-term memorization](https://arxiv.org/abs/2509.24552)**\
[SWAX（SWA + xLSTM）](notes/Short-Window-Attention.md) · 16K 训练后外推到 131K，短窗 SWAX 的单针检索准确率约为 30%，窗宽 2,048 的版本接近零。

**[Repeat After Me: Transformers are Better than State Space Models at Copying](https://proceedings.mlr.press/v235/jelassi24a.html)**\
[固定状态与精确复制](notes/Repeat-After-Me.md) · 当可能的输入多于状态取值时，两段不同输入会留下相同状态，逐字复制由此暴露存储容量的上限。

## 稀疏读取远程原文

**[DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)**\
[DSA](notes/DSA.md) · 主注意力只读 top-k 个原文位置，Lightning Indexer 仍需对每个历史位置打分。

**[On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability](https://arxiv.org/abs/2608.30320)**\
[QSA](notes/QSA.md) · 每个微块只需一个索引分数。入选后展开整块，块内每个 token 仍有独立的注意力权重。

**[Latent Sparse Attention: Towards Subquadratic Ultra-Long Context Attention](https://arxiv.org/abs/2610.42147)**\
[LSA 与 Oracle 消融](notes/Latent-Sparse-Attention.md) · 层次索引按簇筛选远端 key。附录 A 的 Figure 8 单独检验真实 TopK 在各类 RULER 任务上能保留多少质量。

**[Kwai Summary Attention V2 Technical Report](https://arxiv.org/abs/2610.18654)**\
[C-KSA](notes/C-KSA.md) + [S-KSA](notes/S-KSA.md) · C-KSA 层合并远程摘要，S-KSA 层选块后回读原文。冻结骨干的 128K RULER 上，用 Full 分数选 4-token 块得 66.24，Full 得 66.31。

**[Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](https://aclanthology.org/2025.acl-long.1126/)**\
[NSA](notes/NSA.md) · 压缩分支既传递摘要内容，也用自己的注意力分数挑选值得回读的原文块。

## 混合模型的层序

**[MiniMax-01: Scaling Foundation Models with Lightning Attention](https://arxiv.org/abs/2501.08313)**\
Lightning Attention + Full GQA · 文本模型每七层线性注意力配一层 Full，80 层中有 10 层能直接读取全部历史位置。

**[MiMo-V2-Flash Technical Report](https://arxiv.org/abs/2601.02780)**\
SWA + Full · 主体采用 5∶1 的层序，首层单独用 Full。算整网缓存要按实际的 39 层 SWA 和 9 层 Full 计数。

**[Step 3.5 Flash: Open Frontier-Level Intelligence with 11B Active Parameters](https://arxiv.org/abs/2602.10604)**\
SWA + Full · 512-token 窗口覆盖近邻，每三层滑窗配一层 Full，加上首个 Full 层，共有 12 层可查全前缀。

## 跨层复用索引或 KV

**[IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse](https://arxiv.org/abs/2603.12201)**\
[IndexCache 论文笔记](notes/IndexCache.md) · 后续层沿用上一索引层选中的位置，再读本层的 KV，可以单独省去重复选路。

**[You Only Cache Once: Decoder-Decoder Architectures for Language Models](https://arxiv.org/abs/2405.05254)**\
YOCO，共享全局 KV · 后半段各层用自己的 query 读取同一份全局前缀 KV，全局历史只需缓存一次。

**[HySparse: A Hybrid Sparse Attention Architecture with Oracle Token Selection and KV Cache Sharing](https://arxiv.org/abs/2602.03560)**\
索引与 KV 同时复用 · 用组首 Full 层的注意力分数选远程位置，组内稀疏层复用这些索引和 KV，各自保留局部滑窗。

**[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)**\
CSA2 · Reindex 层复用 KV 后重新选位置，Reuse 层连入选位置也沿用，两种复用可以独立控制。

## Loop Transformer 与循环深度

**[Universal Transformers](https://arxiv.org/abs/1807.03819)**\
[共享层、按位置停止](notes/Universal-Transformer.md) · 同一组参数反复更新隐藏状态，每个位置可以学习自己需要多少轮计算。

**[ALBERT: A Lite BERT for Self-supervised Learning of Language Representations](https://arxiv.org/abs/1909.11942)**\
[跨层参数共享](notes/ALBERT.md) · 编码器多个深度位置可以共用注意力和前馈权重，减少参数的同时保留执行深度。

**[Looped Transformers as Programmable Computers](https://arxiv.org/abs/2301.13196)**\
[循环计算的表达能力](notes/Looped-Transformers-as-Programmable-Computers.md) · 作者构造了可执行指令和条件跳转的循环网络，展示同一组权重如何随状态执行不同步骤。

**[Reasoning with Latent Thoughts: On the Power of Looped Transformers](https://arxiv.org/abs/2502.17416)**\
[多跳推理](notes/Reasoning-with-Latent-Thoughts.md) · 在多项迭代任务中，浅模型重复执行共享层后，表现接近具有相同执行深度的独立层模型。

**[Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171)**\
[Huginn，可变轮数](notes/Huginn.md) · 同一检查点增加推理轮数时，GSM8K 继续获益，OpenBookQA 较早进入平台。

**[Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/abs/2510.25741)**\
[Ouro，自适应退出](notes/Ouro.md) · 每轮同时预测下一 token 和退出概率，推理时可用阈值调节每个 token 的执行轮数。

**[Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation](https://proceedings.neurips.cc/paper_files/paper/2025/hash/8b08bbf8b420faa6eeb4020720582ec7-Abstract-Conference.html)**\
[按 token 分配深度](notes/Mixture-of-Recursions.md) · 只让部分 token 进入下一轮时，后续 query 能读多少历史，取决于按轮存 KV 还是共享首轮 KV。

**[Looped Latent Attention: Cross-Loop KV Compression for Looped Transformers](https://arxiv.org/abs/2607.15456)**\
[LLA，跨轮 KV 压缩](notes/Looped-Latent-Attention.md) · 同一位置在不同轮次的 KV 可以压入低维表示。按需重建有额外开销，最大 batch 和实际吞吐要分别测。

**[How to Loop Your Transformer: Loop Scaling, Specialization, and Parallel Inference](https://arxiv.org/abs/2610.40325)**\
[循环整栈或中段](notes/How-to-Loop-Your-Transformer.md) · 在论文的对照中，固定参数量时循环整栈通常更好，固定训练 FLOPs 时循环中段往往更划算。

**[Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws](https://arxiv.org/abs/2404.05405)**\
[知识容量基线](notes/Knowledge-Capacity-Scaling-Laws.md) · 在充分训练的合成事实实验中，每参数可记约 2 bit，可用来衡量共享权重模型实际记住了多少信息。

### 技术文章与交互实验

**[Looped transformers: thinking twice with the same weights](https://huggingface.co/spaces/dlouapre/looped-transformers)**\
[追链与事实记忆](notes/Looped-Transformers-Louapre.md) · 固定参数量分别训练时，更深的共享模型能追更长的链。在独立的随机事实实验中，加轮对记忆容量的影响很小。

**[Introducing Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/)**\
[逐轮 KV](notes/Inkling-2-Mini.md) · 共享的中段跑三轮，每轮保留自己的历史 KV，同一历史位置可以被读出三个版本。

**[GLM-5.4: Toward Generalized Coding with Our First Loop Transformer](https://z.ai/blog/glm-5.4?lang=en)**\
[跨轮复用稀疏 KV](notes/GLM-5.4.md) · 次轮沿用首轮选中的远程 KV，另读自己的局部窗。首轮漏选的窗外位置，在该层次轮没有直接读取路径。

## 架构图解与模型图鉴

Sebastian Raschka 的三篇图解和一个模型图鉴，可以按下面的线索查阅。

- **按注意力机制找图**。对照 MHA、GQA、MLA 的 KV 表示，以及滑窗、稀疏和混合注意力的读取方式。图 19 把因果全注意力、滑窗和 DSA 的 mask 放在一起，便于比较同一个 query 能看到哪些位置。[A Visual Guide to Attention Variants in Modern LLMs](https://magazine.sebastianraschka.com/p/visual-attention-variants)
- **横向比较模型**。从 DeepSeek-V3/R1 等模型的整网结构入手，看注意力模块如何与 MoE 等组件组合。[The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)
- **追踪长上下文设计**。对照 Gemma 4 的跨层 KV 共享、Laguna XS.2 的逐层注意力预算，以及 DeepSeek-V4 的压缩注意力。[Recent Developments in LLM Architectures: KV Sharing, mHC, and Compressed Attention](https://magazine.sebastianraschka.com/p/recent-developments-in-llm-architectures)
- **按模型名称查结构图**。已知模型名时，直接进入相应的可视化模型卡，查看整网结构和组件标注。[LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/)

## 演讲资料

《长上下文建模与 Loop Transformer》从全注意力的显存与计算开销出发，比较稀疏、高效和混合注意力，最后用追链和事实记忆实验讨论循环深度。

[在线阅读幻灯片（PDF）](talks/long-context-attention-seminar-extended.pdf) · [可编辑幻灯片（PowerPoint）](talks/long-context-attention-seminar-extended.pptx) · [逐页讲稿](talks/long-context-attention-seminar-讲稿.md)
