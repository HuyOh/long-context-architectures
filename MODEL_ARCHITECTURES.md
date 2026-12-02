# 社区长上下文模型的 Attention 层序

一个远处的 token 在模型中有几次机会被当前 query 单独读到？下表按**语言主干的实际层序**比较代表性检查点。Full 表示遍历因果前缀，GQA 和 MLA 说明每个位置怎样存 KV，DSA、QSA、S-KSA 说明如何选出可读的原文。FFN 的 Dense / MoE、视觉编码器、MTP 都另外列出。核对日期为 2026-12-02。[机制与论文目录](README.md)

混合比例均按「高效层数∶全局层数」写。周期描述中间重复的模式，实际层数包含首尾例外。层数只计语言主干。有 MTP 的型号单列预测模块。Q/KV 表示 query 头数和 KV 头数。

## 逐位置保存历史 · 全局层遍历原文

| 检查点 | 主干 attention | 容量与配套结构 | 一手来源 |
| --- | --- | --- | --- |
| Qwen3-4B | 36 层 Full GQA，32 Q / 8 KV，全部位置参与 softmax。 | Dense FFN。可与下一行对照，在相同可见范围下改变 FFN 和 KV 头数。 | [模型卡](https://huggingface.co/Qwen/Qwen3-4B) · [配置](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json) |
| Qwen3-30B-A3B | 48 层 Full GQA，32 Q / 4 KV。 | MoE，每层 128 个专家选 8 个。 | [模型卡](https://huggingface.co/Qwen/Qwen3-30B-A3B) · [配置](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/config.json) |
| MiniMax-M2.5 | 62 层均为 Full GQA，48 Q / 8 KV。M2 系列报告也给出了滑窗混合消融。 | MoE，256 个专家选 8 个。此检查点启用 3 个 MTP 模块，量化配置为 FP8。 | [系列报告 §2](https://arxiv.org/html/2605.26494) · [配置](https://huggingface.co/MiniMaxAI/MiniMax-M2.5/blob/36f171c15db66576b4b40a4011eb77fe9ac770c2/config.json) |
| Kimi K2-Base | 61 层 Full MLA，每个位置单独保存潜在 KV，64 个 query 头。 | 文本 MoE，首层 Dense FFN，后续 384 个路由专家选 8 个，另有共享专家。MTP 的证据见下。 | [K2 报告](https://arxiv.org/html/2507.20534) · [配置](https://huggingface.co/moonshotai/Kimi-K2-Base/blob/ce72df012259dcc55d945e890f815fe7ef69159c/config.json) |
| Kimi K2.5 | 语言主干沿用 K2 的 61 层 Full MLA，64 个 query 头。 | 约 1T 总参数、32B 激活。MoonViT-3D 编码图像和视频，经 MLP 投影接入 K2 MoE 主干。 | [K2.5 报告 §4.2](https://arxiv.org/html/2602.02276) · [模型卡](https://huggingface.co/moonshotai/Kimi-K2.5) · [配置](https://huggingface.co/moonshotai/Kimi-K2.5/blob/94b44e57fb4797fde1c1872bed70aef3c93a07f6/config.json) |
| LongCat-Flash-Lite | 沿用 LongCat 的 shortcut block，14 个块，每块含两次 MLA，共 28 次逐位置注意力。 | 68.5B 总参数，其中 31.4B 为 N-gram embedding。MoE 含零计算专家，每 token 的激活量可变。N-gram 表扩充输入表示的容量。 | [Lite 报告 §6](https://arxiv.org/html/2601.21204) · [基础架构 §2](https://arxiv.org/html/2509.01322) · [配置](https://huggingface.co/meituan-longcat/LongCat-Flash-Lite/blob/b62b68827ead0b7fef3ba98b57f18484acaaec06/config.json) |

Kimi 团队后续在 K3 报告表 1 中把 K2 列为 1 层 MTP。公开的 K2-Base 配置则将 `num_nextn_predict_layers` 记为 0。两者分别描述架构回顾与具体发布检查点。现有一手材料不足以确定 K2 在哪个训练阶段加入 MTP。[K3 报告表 1](https://arxiv.org/html/2607.24653) · [K2-Base 发布配置](https://huggingface.co/moonshotai/Kimi-K2-Base/blob/ce72df012259dcc55d945e890f815fe7ef69159c/config.json)

## 高效层 + Full · 定期恢复全前缀读取

| 检查点 | 语言主干的层序与实际数量 | 容量与配套结构 | 一手来源 |
| --- | --- | --- | --- |
| gpt-oss-20b、gpt-oss-120b | 128-token SWA 与 Full GQA 逐层交替，均为 64 Q / 8 KV。20b 共 24 层（12 + 12），120b 共 36 层（18 + 18）。 | 两者均为 MoE，每 token 选 4 个专家。专家总数分别为 32 和 128。 | [OpenAI 架构说明](https://deploymentsafety.openai.com/gpt-oss/architecture) |
| MiMo-V2-Flash | 主周期 **5 SWA + 1 Full**，首层改用 Full。48 层实为 **39 SWA + 9 Full**。窗口 128。SWA 为 64 Q / 8 KV，Full 为 64 Q / 4 KV。 | 309B 总参数、15B 激活。首层 Dense FFN，后续 MoE。MTP 模块另用 SWA 和 Dense FFN。 | [报告图 2、表 1](https://arxiv.org/html/2601.02780) · [配置](https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash/blob/7bcd25152243a37043045e8196144c8b65e11494/config.json) |
| Step-3.5-Flash | 先 1 层 Full，再重复 11 次「3 SWA + 1 Full」，45 层共 **33 SWA + 12 Full**。窗口 512。SWA 为 96 Q / 8 KV，Full 为 64 Q / 8 KV。 | 196B 总参数、11B 激活。前 3 层用 Dense FFN，其余 42 层用 MoE，另有 MTP-3。 | [报告图 2、§2.2](https://arxiv.org/html/2602.10604) · [配置](https://huggingface.co/stepfun-ai/Step-3.5-Flash/blob/ab446a3de5e171ea341227e24bb1f090e1b771f7/config.json) |
| MiniMax-Text-01（MiniMax-01 文本版） | 每 7 层 Lightning Attention 接 1 层 Full GQA，80 层共 **70 + 10**。全局层为 64 Q / 8 KV。 | MoE，32 个专家选 2 个。这一代用周期性全局层补足线性状态的逐位置读取能力。 | [报告 §2、图 3](https://arxiv.org/html/2501.08313) · [配置](https://huggingface.co/MiniMaxAI/MiniMax-Text-01/blob/a7351bf2bee0e1253919d349f1ad304e6dac13e9/config.json) |
| Kimi Linear-48B-A3B-Instruct | 论文采用 **3 KDA + 1 Full MLA**。27 层配置实为 **20 + 7**。Full 在第 4、8、12、16、20、24、27 层。 | 48B 总参数、3B 激活，MoE。全局 MLA 层用 NoPE，KDA 层承担位置与顺序建模。 | [Kimi Linear 的层序设计](https://arxiv.org/html/2510.26692) · [配置](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/e1df551a447157d4658b573f9a695d57658590e9/config.json) |
| Qwen3.5-397B-A17B | 重复 15 次「3 GDN + 1 带输出门控的 Full GQA」，60 层共 **45 + 15**。全局层为 32 Q / 2 KV。 | 397B 总参数、17B 激活。该型号使用 MoE 和视觉编码器，配置另列 1 层 MTP。 | [官方模型卡](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) · [配置](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/8472618112abcbd45acbcdc58436aff4233c23f7/config.json) |
| Hybrid KSA（1.9B、4B） | 论文主混合配置为 **3 KSA + 1 Full**。KSA 层读取局部原文和远程 Summary，Full 层恢复全前缀逐位置读取。 | 1.9B 的基础注意力为 MHA，4B 为 GQA。报告还有 Pure KSA 和其他混合比例的消融。 | [KSA 技术报告](https://arxiv.org/html/2604.24432) · [KSA v2 配置表](https://arxiv.org/html/2610.18654v3) |

## 稀疏读原文 · 全网使用或与压缩层交替

| 检查点 | 哪些层检索远处，路由粒度是什么 | 容量与配套结构 | 一手来源 |
| --- | --- | --- | --- |
| DeepSeek-V3.2 | 61 层主干在逐位置 MLA 上使用 DSA。Lightning Indexer 给单个 token 打分，每个 query 至多选 2,048 个位置。 | MoE，前 3 层用 Dense FFN。配置另有 1 层 MTP。索引器的低精度计算和主 KV 的潜在维度是两个独立参数。 | [报告 §2.1](https://arxiv.org/html/2512.02556) · [配置](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/config.json) |
| GLM-5 | 78 层主干，在 MLA-256 上续训引入 DSA。按 token 检索，配置的 top-k 为 2,048。 | 744B MoE。训练中 3 个 MTP 步骤共享参数。 | [报告 §2.1](https://arxiv.org/html/2602.15763) · [配置](https://huggingface.co/zai-org/GLM-5/blob/c183ef8c61faee82855eca1ed9bb3a9a7ce3b0b2/config.json) |
| Qwen3.8-Flash-Next | 48 层中有 36 层 GDN 和 12 个全局层位。预训练用 Full，续训将这些层全部换成 QSA。每 4 个 token 构成一个索引块，选中后展开原文，完整块的预算为 2,048 个原文 token，尾块另计。 | MoE，采用 N-gram embedding 和 MTP。配置中的 `full_attention` 标识全局层位，是否启用 QSA 要结合 indexer 配置与训练阶段判断。 | [报告图 1、图 3](https://arxiv.org/html/2608.30320) · [配置](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json) |
| KSA v2（1.9B、4B） | **3 C-KSA + 1 S-KSA**。24 层版为 18 + 6，36 层版为 27 + 9。C-KSA 层把远程 Summary 压成 Meta。S-KSA 用 Summary 引导选块，再读块内原文。 | 两个规模主配置都用 4-token 选块，4,096 个远程位置（含 8 个 sink），另加 1,024 个局部位置。论文单列 C-KSA + Full 作为中间对照。 | [报告 §2、表 2](https://arxiv.org/html/2610.18654v3) |

## 稀疏读压缩条目 · DeepSeek-V4

| 检查点 | 主干层序 | 远程预算与配套结构 | 一手来源 |
| --- | --- | --- | --- |
| DeepSeek-V4-Flash | 43 层。先 2 层纯 SWA，随后 CSA、HCA 交替。共 2 SWA、21 CSA、20 HCA。配置值 `0` 只启用 128-token 滑窗。数组末尾的 `0` 属于额外的 MTP 层。[数组与源码对照](notes/DeepSeek-V4.md) | CSA 每 4 个位置生成一条压缩 KV，至多选 512 条。HCA 每 128 个位置生成一条并遍历可见条目。二者另读 128-token 局部原文。284B 总参数、13B 激活，MoE + MTP。 | [V4 报告 §2.3、§4.2.1](https://arxiv.org/html/2606.19348) · [配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json) |
| DeepSeek-V4-Pro | 61 层。先 2 层 HCA，随后 CSA、HCA 交替。共 30 CSA、31 HCA。 | CSA 的 top-k 提高到 1,024 个压缩条目，压缩速率和局部窗口与 Flash 相同。1.6T 总参数、49B 激活，MoE + MTP。 | [V4 报告 §2.3、§4.2.1](https://arxiv.org/html/2606.19348) · [配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/config.json) |

对比 V3.2 和 V4 时，可以拿同一个远程 token 做检验。V3.2 的索引器能选中这个位置并交付它自己的潜在 KV。在 V4 中，该位置移出近期原文窗口后，即使 CSA 命中相应条目，读回来的也是包含相邻位置的压缩表示。两种模型的 top-k 对应不同的缓存单位。[V3.2](https://arxiv.org/html/2512.02556) · [V4](https://arxiv.org/html/2606.19348)

共享层权重、执行多轮的模型还要看每轮是否保留自己的 KV。Inkling 2 Mini 和 GLM-5.4 的做法分别见两份独立笔记。[Inkling 2 Mini](notes/Inkling-2-Mini.md) · [GLM-5.4](notes/GLM-5.4.md)
