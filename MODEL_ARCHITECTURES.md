# 社区长上下文模型的 Attention 层序

一个离开滑窗的 token，在哪些层还能被单独读到？先看缓存，再看查询。**缓存粒度**决定它还剩一条自己的 KV、与邻居合成一条，还是只留下递归状态。**查询范围**决定当前 query 能读整个前缀、索引选中的 token 或块，还是只能看窗口。本文沿这两条线比较各家语言主干，核对截至 **2026-12-03**。[机制与论文目录](README.md)

Full 表示遍历整个因果前缀。GQA、MLA 描述每个位置怎样存 KV。DSA、QSA、S-KSA 描述如何选出要读的原文。混合比例按「高效层数∶全局层数」写，正文标明全局层是 Full 还是稀疏。层数按语言主干计，独立权重层、重复执行次数、MTP 模块分别列明。Q/KV 表示 query 头数和 KV 头数。

## Qwen4-Max 与 GLM-5.4

| 型号与发布日期 | 一个远处的 token 怎样被读到 | 整网结构与已披露范围 | 一手来源 |
| --- | --- | --- | --- |
| **Qwen4-Max** · 11 月 16 日 | **3 层 Gated DeltaNet（GDN）配 1 层 Qwen Sparse Attention（QSA）**。GDN 把历史写入固定大小的状态。QSA 的轻量索引器挑选原文微块，再读取块内逐位置 KV。远处 token 能在 QSA 层被单独加权。 | 2.4T 主干、每 token 激活 71B。另有 328B N-gram embedding 参数，用于第 2 层，残差有 4 条门控分支。原生视觉、1M 上下文。发布文给出了混合比例，主干总层数、Max 的块长和 top-k 尚待逐层配置确认。 | [Qwen 架构发布文](https://qwen.ai/blog?id=qwen4-max) · [阿里发布公告](https://www.alibabagroup.com/en-US/document-2060139246777270272) · [QSA 设计](https://arxiv.org/html/2608.30320) · [Qwen API 版本记录](https://docs.qwencloud.com/changelog/models) |
| **GLM-5.4** · 11 月 23 日 | **L27–54 的 28 层共享权重，执行两轮**。首轮在循环段选出的 top-2,048 位置及相应 KV 可供第二轮复用。第二轮还读取本轮 128-token 滑窗里的新 KV。两路进入同一次 softmax，同一个近邻位置可贡献两轮表示。 | 750B 量级、1M 上下文。官方图标出前 26 层、中间 28 层、后 24 层。由此可得 78 个独立层，一次前向执行 **26 + 28 × 2 + 24 = 106** 次层计算。两轮各有自己的逐 token 更新门控。 | [Z.ai 架构发布文](https://z.ai/blog/glm-5.4?lang=en) · [官方文档](https://docs.z.ai/guides/llm/glm-5.4) · [官方架构原图](https://cdn.bigmodel.cn/markdown/feishu-fbd39b457f-2.jpg) · [跨轮 KV 笔记](notes/GLM-5.4.md) |

其余模型按远程读取方式查阅。可从 [MiMo 的窗口与 Full 层](#window-and-full)、[Kimi、Step、MiniMax 等的原文稀疏层](#sparse-original)、[DeepSeek 各版的 KV 粒度](#deepseek-kv) 或 [其他厂商的架构披露](#disclosure) 进入。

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

<a id="window-and-full"></a>

## 高效层 + Full · 定期恢复全前缀读取

| 检查点 | 语言主干的层序与实际数量 | 容量与配套结构 | 一手来源 |
| --- | --- | --- | --- |
| 小米 MiMo-V2.6-Flash-MOPD / Pro-MOPD | Flash 的 48 层中有 **39 SWA + 9 Full**。Pro 的 70 层中有 **60 SWA + 10 Full**。两者滑窗均宽 128，Full 层从整个前缀读 KV。 | 多模态 MoE。Flash 为 309B 总参数、15B 激活，Pro 为 1.02T、42B 激活。计数取语言主干的 `hybrid_layer_pattern`。 | [Flash 模型卡](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/blob/a4e75e0c97f418be3bca40d6371c3a09638c0b94/README.md) · [Flash 配置](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/blob/a4e75e0c97f418be3bca40d6371c3a09638c0b94/config.json) · [Pro 模型卡](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-MOPD/blob/e94b6b4e3b4fb80f7093c87a4c4e26b093dfc66a/README.md) · [Pro 配置](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-MOPD/blob/e94b6b4e3b4fb80f7093c87a4c4e26b093dfc66a/config.json) |
| 月之暗面 Kimi K3 | 93 层中 **69 KDA + 24 Full Gated MLA**。第 4、8、…、92 层以及末尾第 93 层可以读全部原文位置（层号从 1 起）。 | 2.8T 总参数、104B 激活。下文 K3.1 Pro 沿用这 24 个位置，改变了每次查询的可见范围。 | [K3 报告表 1](https://arxiv.org/html/2607.24653) · [配置](https://huggingface.co/moonshotai/Kimi-K3/blob/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b/config.json) |
| 阿里 Qwen3.8-2.4T-A95B | 92 层中 **69 GDN + 23 Full Gated Attention**，全局层使用 GQA（64 Q / 4 KV）。与下文 Qwen3.8-Flash-Next、上文 Qwen4-Max 对读，可看出同为 3∶1 的模型如何改变全局层。 | 开放权重的 2.4T 版本，激活 95B。 | [模型卡](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/4f885e51d6bbfee5866446d56d3f96f336c39723/README.md) · [配置](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/4f885e51d6bbfee5866446d56d3f96f336c39723/config.json) |
| 蚂蚁 Ling-3.2-air | 42 层中 **35 KDA + 7 Full Gated MLA**。每 5 层 KDA 后用 1 层 MLA 恢复全前缀逐位置读取。 | 原生多模态 MoE，124B 总参数、5.5B 激活，262,144 上下文。 | [模型卡](https://huggingface.co/inclusionAI/Ling-3.2-air/blob/ff099487f6f57165e6fa9386ad61fddfafc78b76/README.md) · [配置](https://huggingface.co/inclusionAI/Ling-3.2-air/blob/ff099487f6f57165e6fa9386ad61fddfafc78b76/config.json) |
| Google Gemma 4 31B IT | 60 层中 **50 SWA + 10 Full**，每 5 层 1,024-token 滑窗后接 1 层全局 attention。 | 31B Dense 开放权重检查点。层数按 `text_config.layer_types` 统计。 | [模型卡](https://huggingface.co/google/gemma-4-31B-it/blob/842da3794eaa0b77d5f08bae87a17459d91ff475/README.md) · [配置](https://huggingface.co/google/gemma-4-31B-it/blob/842da3794eaa0b77d5f08bae87a17459d91ff475/config.json) |
| NVIDIA Nemotron 3.5 Super VL 120B-A12B | 语言主干列出 **40 个 Mamba-2、8 个全局 GQA、40 个 MoE 子层**。Mamba 保留递归状态，8 个 attention 子层有 32 Q / 2 KV，可读全前缀。 | 120B 总参数、12B 激活，1M 上下文。配置把 MoE 单列为子层。MTP 的 1 个 attention 和 1 个 MoE 另计。 | [NVIDIA 架构说明](https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b/modelcard) · [配置](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/blob/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/config.json) |
| Thinking Machines Inkling 2 Mini | 24 个独立层按 5 SWA（宽 1,024）+ 1 Full 排列，共 20 SWA、4 Full。中间 12 层执行 3 轮，有效深度为 **6 + 12 × 3 + 6 = 48**。各轮保留各自的 KV。 | 与 GLM-5.4 对照，两个模型都增加执行深度，对跨轮缓存采取了不同设计。 | [团队发布文](https://thinkingmachines.ai/news/inkling-2-mini/) · [配置](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/config.json) · [循环层笔记](notes/Inkling-2-Mini.md) |
| gpt-oss-20b、gpt-oss-120b | 128-token SWA 与 Full GQA 逐层交替，均为 64 Q / 8 KV。20b 共 24 层（12 + 12），120b 共 36 层（18 + 18）。 | 两者均为 MoE，每 token 选 4 个专家。专家总数分别为 32 和 128。 | [OpenAI 架构说明](https://deploymentsafety.openai.com/gpt-oss/architecture) |
| MiMo-V2-Flash | 主周期 **5 SWA + 1 Full**，首层改用 Full。48 层实为 **39 SWA + 9 Full**。窗口 128。SWA 为 64 Q / 8 KV，Full 为 64 Q / 4 KV。 | 309B 总参数、15B 激活。首层 Dense FFN，后续 MoE。MTP 模块另用 SWA 和 Dense FFN。 | [报告图 2、表 1](https://arxiv.org/html/2601.02780) · [配置](https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash/blob/7bcd25152243a37043045e8196144c8b65e11494/config.json) |
| Step-3.5-Flash | 先 1 层 Full，再重复 11 次「3 SWA + 1 Full」，45 层共 **33 SWA + 12 Full**。窗口 512。SWA 为 96 Q / 8 KV，Full 为 64 Q / 8 KV。 | 196B 总参数、11B 激活。前 3 层用 Dense FFN，其余 42 层用 MoE，另有 MTP-3。 | [报告图 2、§2.2](https://arxiv.org/html/2602.10604) · [配置](https://huggingface.co/stepfun-ai/Step-3.5-Flash/blob/ab446a3de5e171ea341227e24bb1f090e1b771f7/config.json) |
| MiniMax-Text-01（MiniMax-01 文本版） | 每 7 层 Lightning Attention 接 1 层 Full GQA，80 层共 **70 + 10**。全局层为 64 Q / 8 KV。 | MoE，32 个专家选 2 个。这一代用周期性全局层补足线性状态的逐位置读取能力。 | [报告 §2、图 3](https://arxiv.org/html/2501.08313) · [配置](https://huggingface.co/MiniMaxAI/MiniMax-Text-01/blob/a7351bf2bee0e1253919d349f1ad304e6dac13e9/config.json) |
| Kimi Linear-48B-A3B-Instruct | 论文采用 **3 KDA + 1 Full MLA**。27 层配置实为 **20 + 7**。Full 在第 4、8、12、16、20、24、27 层。 | 48B 总参数、3B 激活，MoE。全局 MLA 层用 NoPE，KDA 层承担位置与顺序建模。 | [Kimi Linear 的层序设计](https://arxiv.org/html/2510.26692) · [配置](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/e1df551a447157d4658b573f9a695d57658590e9/config.json) |
| Qwen3.5-397B-A17B | 重复 15 次「3 GDN + 1 带输出门控的 Full GQA」，60 层共 **45 + 15**。全局层为 32 Q / 2 KV。 | 397B 总参数、17B 激活。该型号使用 MoE 和视觉编码器，配置另列 1 层 MTP。 | [官方模型卡](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) · [配置](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/8472618112abcbd45acbcdc58436aff4233c23f7/config.json) |
| Hybrid KSA（1.9B、4B） | 论文主混合配置为 **3 KSA + 1 Full**。KSA 层读取局部原文和远程 Summary，Full 层恢复全前缀逐位置读取。 | 1.9B 的基础注意力为 MHA，4B 为 GQA。报告还有 Pure KSA 和其他混合比例的消融。 | [KSA 技术报告](https://arxiv.org/html/2604.24432) · [KSA v2 配置表](https://arxiv.org/html/2610.18654v3) |

<a id="稀疏读原文--全网使用或与压缩层交替"></a>
<a id="sparse-original"></a>

## 原文稀疏注意力 · 全网使用或与高效层交替

| 检查点 | 哪些层检索远处，路由粒度是什么 | 容量与配套结构 | 一手来源 |
| --- | --- | --- | --- |
| 月之暗面 Kimi K3.1 Pro | **69 KDA + 24 Gated DSA**。K3 的全部 24 个 Full MLA 层换成 DSA，每次至多选 **2,048 个原文位置**。 | 93 层，1M 上下文。`linear_attn_config.full_attn_layers` 沿用旧字段名，这 24 个层号全部出现在 `dsa_config.dsa_layers`。 | [模型卡与替换说明](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/README.md) · [配置](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/config.json) |
| 阶跃星辰 Step-5-Preview | **69 SWA + 23 Sparse GQA**，循环比例 3∶1。局部窗口为 512。稀疏层用每 8 个 token 的索引摘要打分，每个 KV 组至多选 512 个已完成块，再读取块内原文，也读当前未完成的块。 | 92 个主干层，600B 总参数、27B 激活，1M。配置的 `full_attention` 层通过 `sparse_config` 启用 `sparse_gqa`。末尾 3 个 MTP 模块另计。 | [Step 团队架构图 2](https://platform.stepfun.ai/blog/inside-step-5-preview) · [配置](https://huggingface.co/stepfun-ai/Step-5-Preview/blob/364b3b03fed2477aa0953fe855a2c4c8c48ee3cc/config.json) |
| 智谱 GLM-5.3 | 78 层使用 MLA + DSA，每次至多选 2,048 个原文位置。21 层重算索引，57 层复用索引。 | `indexer_types` 中的 `full` 表示该层执行完整索引流程。主 attention 仍在选出的原文 KV 上计算。 | [模型卡](https://huggingface.co/zai-org/GLM-5.3/blob/ba32f8c19c8738e2c57c71798c601d477a7bf844/README.md) · [配置](https://huggingface.co/zai-org/GLM-5.3/blob/ba32f8c19c8738e2c57c71798c601d477a7bf844/config.json) |
| 智谱 GLM-5.3-Flash | **34 KDA + 11 块稀疏层**。索引器把每 4 个 token 池化成一个索引项，选 512 个块，再展开读取原文 KV。配置还保留尾部未完成块。 | 45 个主干层。与下文 DeepSeek-V4 的 CSA 对读，同样有 4∶1 压缩，GLM 压在索引侧，CSA 的主 KV 也按 4 个位置合并。 | [模型卡](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/README.md) · [配置](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/config.json) · [GLM-5.3-Flash 选块实验 §5.5](https://arxiv.org/html/2603.28458v5) |
| 腾讯 Hy4 | **78 层 Gated DSA**，用 MLA 存逐位置 KV，每次至多选 2,048 个 token。21 层计算索引，57 层用 IndexCache 复用索引。 | 770B 语言主干、49B 激活，1M。另配 5 层 DFly2 drafter。 | [模型卡](https://huggingface.co/tencent/Hy4/blob/d5189e504c89ca3bcf58a2d1b58e5a9f2ecdbe3d/README.md) · [配置](https://huggingface.co/tencent/Hy4/blob/d5189e504c89ca3bcf58a2d1b58e5a9f2ecdbe3d/config.json) |
| 腾讯 Hy4-flash | 42 层先用 2 层稀疏 MLA，再重复 10 组「3 SWA + 1 稀疏 MLA」，合计 **30 SWA + 12 稀疏层**。窗口宽 512，IndexPool 按组选择，至多读出 2,048 个原文位置。 | 多模态 MoE，另含二元、三元 N-gram embedding 和 5 层 DFly2。 | [模型卡](https://huggingface.co/tencent/Hy4-flash/blob/1e3e4005da28b6ef7f53c1298b09c8e00bfc659e/README.md) · [配置](https://huggingface.co/tencent/Hy4-flash/blob/1e3e4005da28b6ef7f53c1298b09c8e00bfc659e/config.json) |
| MiniMax-M3.1-Flash | **60 层全部使用 MiniMax Sparse Attention（MSA）**。各 GQA 组独立选块，每块 128 个 token，每次最多选 16 块，其中一个名额留给当前局部块。块分数取 token 分数最大值，主 attention 读取选中块内的逐位置 KV。 | 前代 M3 同为 60 层，先 3 层 Full、后 57 层 MSA。两代的 `sparse_attention_freq` 可直接对照。 | [模型卡](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/ce7f4df87d2e05262f5775f373dac4772f134041/README.md) · [M3.1 配置](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/ce7f4df87d2e05262f5775f373dac4772f134041/config.json) · [M3 配置](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/8f11016727d9e05be3ca12d45ce8ad88ccb2bafe/config.json) · [MSA 论文](https://arxiv.org/html/2606.13392) |
| 美团 LongCat-2.5 | 采用 MLA 与 LongCat Sparse Attention（LSA）。LSA 将部分稀疏预算留给开头和局部位置，其余用于动态选 token。此检查点给出 `index_topk=2048`、`index_local_tokens=1024`、`index_init_tokens=16`。 | 1.6T 总参数、48B 激活，524,288 上下文。配置登记 38 个主干块，3 个 MTP 模块另计。 | [美团技术发布文](https://tech.meituan.com/2026/11/02/Meituan-LongCat-2.5.html) · [模型卡](https://huggingface.co/meituan-longcat/LongCat-2.5/blob/60032d966e6369b822f0e61d2eff01368d38b111/README.md) · [配置](https://huggingface.co/meituan-longcat/LongCat-2.5/blob/60032d966e6369b822f0e61d2eff01368d38b111/config.json) · [LSA 设计 §3](https://arxiv.org/html/2608.01662) |
| Mistral Large 4 1T-A52B | **72 层均为 indexed attention**。每个位置保留 MLA 表示，每次选 2,048 个原文位置。44 层计算索引，28 层复用索引。 | 1T 总参数、52B 激活，1M。索引是否复用与某一层从哪一层借 KV 分别由 `indexer_types` 和 `kv_source_layers` 描述。 | [模型卡](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/6c0166e17ab8a3d504ff1553804abec9fb0993dc/README.md) · [配置](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/6c0166e17ab8a3d504ff1553804abec9fb0993dc/config.json) · [公开实现说明](https://huggingface.co/docs/transformers/model_doc/mistral_large4) |
| 百度 ERNIE-5.5-Flash-Preview | **37 HCA + 6 MLA-DSA**。HCA 每 128 个 token 合成一条远程 KV，同时读宽 128 的局部窗口。6 个 DSA 层保留逐位置 KV，远程稀疏预算为 2,048 个位置。 | 43 个主干层，280B 总参数、14B 激活，1M。该配置的 `compress_ratios` 用 `128` 标 HCA、`-2` 标 MLA-DSA。 | [Preview 模型卡](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview/blob/ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe/README.md) · [配置](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview/blob/ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe/config.json) · [百度基座架构说明](https://ernie.baidu.com/release/ernie-5-5-flash-base/) |
| DeepSeek-V3.2 | 61 层主干在逐位置 MLA 上使用 DSA。Lightning Indexer 给单个 token 打分，每个 query 至多选 2,048 个位置。 | MoE，前 3 层用 Dense FFN。配置另有 1 层 MTP。索引器的低精度计算和主 KV 的潜在维度是两个独立参数。 | [报告 §2.1](https://arxiv.org/html/2512.02556) · [配置](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/config.json) |
| GLM-5 | 78 层主干，在 MLA-256 上续训引入 DSA。按 token 检索，配置的 top-k 为 2,048。 | 744B MoE。训练中 3 个 MTP 步骤共享参数。 | [报告 §2.1](https://arxiv.org/html/2602.15763) · [配置](https://huggingface.co/zai-org/GLM-5/blob/c183ef8c61faee82855eca1ed9bb3a9a7ce3b0b2/config.json) |
| Qwen3.8-Flash-Next | 48 层中有 36 层 GDN 和 12 个全局层位。预训练用 Full，续训将这些层全部换成 QSA。每 4 个 token 构成一个索引块，选中后展开原文，完整块的预算为 2,048 个原文 token，尾块另计。 | MoE，采用 N-gram embedding 和 MTP。配置中的 `full_attention` 标识全局层位，是否启用 QSA 要结合 indexer 配置与训练阶段判断。 | [报告图 1、图 3](https://arxiv.org/html/2608.30320) · [配置](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json) |
| KSA v2（1.9B、4B） | **3 C-KSA + 1 S-KSA**。24 层版为 18 + 6，36 层版为 27 + 9。C-KSA 层把远程 Summary 压成 Meta。S-KSA 用 Summary 引导选块，再读块内原文。 | 两个规模主配置都用 4-token 选块，4,096 个远程位置（含 8 个 sink），另加 1,024 个局部位置。论文单列 C-KSA + Full 作为中间对照。 | [报告 §2、表 2](https://arxiv.org/html/2610.18654v3) |

<a id="稀疏读压缩条目--deepseek-v4"></a>
<a id="deepseek-kv"></a>

## DeepSeek-V4 与 V4.1 · 稀疏查询读到哪种 KV

| 检查点 | 主干层序 | 远程预算与配套结构 | 一手来源 |
| --- | --- | --- | --- |
| DeepSeek-V4.1-Flash-1017 | **20 层因果编码器 + 20 层解码器**。编码器为 2 SWA + 18 CSA2（每 2 个位置合成一条远程 KV）。解码器 20 层均为 CSA2，远程 KV 由编码器末层表示生成，每个原文位置一条。两侧 CSA2 至多选 **512 条远程 KV**，还读本层 128-token 窗口。 | 解码侧的 `compress_ratio=1` 保留逐位置 KV。`Full / Reindex / Reuse` 描述生成或复用 KV、是否重算索引，三种模式都稀疏读取。`compress_ratios` 前 40 项属于主干，最后 3 个 `0` 属于预测模块。 | [V4.1 技术报告 §2.1、§4.1](https://arxiv.org/html/2609.19969) · [1017 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json) · [DeepSeek 版本记录](https://api-docs.deepseek.com/updates/) |
| DeepSeek-V4-Pro-0813 | 延续 V4-Pro 的 **30 CSA + 31 HCA**。CSA 的每条远程 KV 对应 4 个原文位置，top-k 为 1,024 条。HCA 每 128 个位置合一条，二者另读 128-token 局部窗口。 | 61 个主干层。0813 的预测模块支持 DSpark，配置的附加项另计。该版本与 V4.1-Flash 使用不同的远程 KV 粒度。 | [模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813/blob/72e1d3230f6c080a530b0a1d46f8eb4602340597/README.md) · [配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813/blob/72e1d3230f6c080a530b0a1d46f8eb4602340597/config.json) |
| DeepSeek-V4-Flash | 43 层。先 2 层纯 SWA，随后 CSA、HCA 交替。共 2 SWA、21 CSA、20 HCA。配置值 `0` 只启用 128-token 滑窗。数组末尾的 `0` 属于额外的 MTP 层。[数组与源码对照](notes/DeepSeek-V4.md) | CSA 每 4 个位置生成一条压缩 KV，至多选 512 条。HCA 每 128 个位置生成一条并遍历可见条目。二者另读 128-token 局部原文。284B 总参数、13B 激活，MoE + MTP。 | [V4 报告 §2.3、§4.2.1](https://arxiv.org/html/2606.19348) · [配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json) |
| DeepSeek-V4-Pro | 61 层。先 2 层 HCA，随后 CSA、HCA 交替。共 30 CSA、31 HCA。 | CSA 的 top-k 提高到 1,024 个压缩条目，压缩速率和局部窗口与 Flash 相同。1.6T 总参数、49B 激活，MoE + MTP。 | [V4 报告 §2.3、§4.2.1](https://arxiv.org/html/2606.19348) · [配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/config.json) |

把同一条距离超过 128 的原文位置放进三代模型，V3.2 的 DSA 可以选中该位置自己的潜在 KV。初版 V4-Flash、V4-Pro 的 CSA 选中覆盖它的压缩条目。到 V4.1-Flash 的解码段，这个位置又有一条自己的远程 KV，能否读到取决于稀疏索引。比较 top-k 时要同时标出 KV 条目代表多少个位置。[V3.2](https://arxiv.org/html/2512.02556) · [V4](https://arxiv.org/html/2606.19348) · [V4.1](https://arxiv.org/html/2609.19969)

共享层权重、执行多轮的模型还要看每轮是否保留自己的 KV。Inkling 2 Mini 和 GLM-5.4 的做法分别见两份独立笔记。[Inkling 2 Mini](notes/Inkling-2-Mini.md) · [GLM-5.4](notes/GLM-5.4.md)

<a id="disclosure"></a>

## 其他近期发布型号的架构披露

以下记录发布方可核实的架构信息。只公布上下文长度或产品能力时，混合比例与 KV 类型留空。

| 模型 | 官方已披露 | 尚待逐层证据确认 | 一手来源 |
| --- | --- | --- | --- |
| Meta Muse Spark Open 816B-A42B、Muse Wonder / Wonder Full | Spark Open 的语言主干有 62 层门控 GQA（128 Q / 16 KV），816B 总参数、42B 激活，1M 上下文。模型卡的「每四层一次 Full」写在视觉编码器一栏。Wonder 系列有单独的发布说明。 | Spark Open 的语言主干全局层分布，以及 Wonder 各层的 KV 表示与选路粒度。 | [Spark Open 模型卡 · 模型结构表](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B-NVFP4/blob/75271573ed1e94a216d2e69a988c3354a4b69208/README.md) · [Wonder 系列发布说明](https://about.fb.com/news/2026/10/introducing-muse-wonder-models/) |
| 字节跳动 Seed2.1 Pro / Turbo | Seed 团队列出 Pro、Turbo 两个体量，均面向通用任务。 | 语言主干每层采用的 attention 类型和远程 KV 的读取单位。 | [Seed 团队模型目录](https://seed.bytedance.com/en/models/) · [Seed2.1 发布说明](https://seed.bytedance.com/en/seed2_1) |
| Google Gemini 4 Carbon / Neon | Neon 模型卡将架构指向 Carbon，Carbon 再指向 Argon。Argon 文档确认了原生多模态、稀疏 MoE Transformer。 | 专家路由解决 FFN 计算分配。上述文档尚不足以给 token attention 指定 GQA、DSA 或混合层序。 | [Neon 模型卡](https://deepmind.google/models/model-cards/gemini-4-neon/) · [Carbon 模型卡](https://deepmind.google/models/model-cards/gemini-4-carbon/) · [Argon 架构说明](https://deepmind.google/models/model-cards/gemini-4-argon/) |
| OpenAI GPT-6.2 Astra / Sol | 发布文确认了两个模型及各自的使用场景。开放权重 gpt-oss 的 SWA / Full 排布列在上文。 | GPT-6.2 的逐层 attention 排布、KV 表示和选择预算。 | [OpenAI 发布文](https://openai.com/index/introducing-gpt-6-2-astra-sol/) |
| Anthropic Claude Fable 5.2 / Mythos 5.2、Opus 5.5 | 发布文区分了 Fable、Mythos 两款以及日常使用的 Opus 产品线。 | 这些版本逐位置保存 KV 的层数，以及是否使用窗口或稀疏检索。 | [Anthropic 发布文](https://www.anthropic.com/claude-fable-and-mythos-5-2) |
| xAI Grok 4.7 | 官方公布了该版本及 API 中的推理设置。 | 语言主干的 attention 层序、远程 KV 粒度及 top-k。 | [Grok 4.7 发布文](https://x.ai/news/grok-4-7) · [API 发布记录](https://docs.x.ai/developers/release-notes) |

NVIDIA 在 12 月 1 日预告 Nemotron 4 Super，计划于 2027 年初提供。上文可逐层核对的是已发布的 Nemotron 3.5 Super VL。[NVIDIA 预告](https://investor.nvidia.com/news/press-release-details/2026/NVIDIA-Open-Models-Advance-Frontier-for-Enterprises-and-Industries/)
