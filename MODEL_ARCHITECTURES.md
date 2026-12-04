# 长上下文模型架构对照

[返回幻灯片综述与论文目录](README.md)　·　[模型规模、MoE 与 MTP 配置](#model-details)

这份对照表按模型读取远端历史的方式整理语言主干。模型名链接到技术报告或模型卡，层数链接到相应版本的配置。资料截至 **2026-12-03**。

| 按读取方式查找 | 代表模型 | 对照重点 |
| --- | --- | --- |
| [全注意力](#full-prefix) | Qwen3、Kimi K2、MiniMax-M2.5 | 每个历史 token 都可单独访问，比较 GQA 与 MLA 的 KV 表示 |
| [高效层 + 全注意力](#window-and-full) | Qwen3.5、Kimi Linear、gpt-oss、Gemma 4 | 全局层多久出现一次，首尾层怎样安排 |
| [稀疏读取原文](#sparse-original) | Qwen4-Max、DeepSeek-V3.2、KSA V2 | 以 token 还是块为单位选路，局部窗口是否另计 |
| [压缩与共享 KV](#deepseek-kv) | DeepSeek-V4、DeepSeek-V4.1-Flash | 远程 KV 覆盖多少 token，哪些层重新选路 |
| [循环深度](#loop-depth) | GLM-5.4、Inkling 2 Mini | 独立层数、实际执行次数和跨轮 KV 复用 |
| [架构披露有限的模型](#disclosure) | Muse、Gemini、GPT、Claude 等 | 已公开的语言主干信息与仍待确认的字段 |

**读表口径**　层数统计语言主干，含首尾特殊层，MTP（多 token 预测）另计。主体周期描述重复部分，例如“三层 GDN 配一层 Full”；计算整网开销时应使用实际层数。以下 W 表示局部窗口长度，单位为 token；Q / KV 表示 query 头数与 KV 头数；“—”表示来源未披露。

<a id="full-prefix"></a>

## 全注意力

这些模型的全局层可以为每个历史 token 单独打分。GQA 在头之间共享 KV；MLA 则为每个 token 缓存低维表示。

| 模型 | 主干层序 | 注意力头或块结构 |
| --- | --- | --- |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | [`Full GQA × 36`](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json) | 32 Q / 8 KV |
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B) | [`Full GQA × 48`](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/config.json) | 32 Q / 4 KV |
| [MiniMax-M2.5](https://arxiv.org/html/2605.26494) | [`Full GQA × 62`](https://huggingface.co/MiniMaxAI/MiniMax-M2.5/blob/36f171c15db66576b4b40a4011eb77fe9ac770c2/config.json) | 48 Q / 8 KV |
| [Kimi K2-Base](https://arxiv.org/html/2507.20534) | [`Full MLA × 61`](https://huggingface.co/moonshotai/Kimi-K2-Base/blob/ce72df012259dcc55d945e890f815fe7ef69159c/config.json) | 64 Q |
| [Kimi K2.5](https://arxiv.org/html/2602.02276) | [`Full MLA × 61`](https://huggingface.co/moonshotai/Kimi-K2.5/blob/94b44e57fb4797fde1c1872bed70aef3c93a07f6/config.json) | 64 Q |
| [LongCat-Flash-Lite](https://arxiv.org/html/2601.21204) | [`(MLA × 2) × 14`](https://huggingface.co/meituan-longcat/LongCat-Flash-Lite/blob/b62b68827ead0b7fef3ba98b57f18484acaaec06/config.json) | 14 个 shortcut block，28 次 MLA |

<a id="window-and-full"></a>

## 高效层与全注意力交替

### 线性注意力、递归状态与摘要层

| 模型 | 主体周期 | 实际层数（高效 + Full） | 窗口与配置 |
| --- | --- | --- | --- |
| [Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) | `GDN × 3 + Full GQA × 1` | [45 + 15 = 60](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/8472618112abcbd45acbcdc58436aff4233c23f7/config.json) | Full 带门控，32 Q / 2 KV |
| [Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/4f885e51d6bbfee5866446d56d3f96f336c39723/README.md) | `GDN × 3 + Full GQA × 1` | [69 + 23 = 92](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/4f885e51d6bbfee5866446d56d3f96f336c39723/config.json) | Full 带门控，64 Q / 4 KV |
| [Kimi Linear-48B-A3B-Instruct](https://arxiv.org/html/2510.26692) | `KDA × 3 + Full MLA × 1` | [20 + 7 = 27](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/e1df551a447157d4658b573f9a695d57658590e9/config.json) | 末层 Full MLA，NoPE |
| [Kimi K3](https://arxiv.org/html/2607.24653) | `KDA × 3 + Full MLA × 1` | [69 + 24 = 93](https://huggingface.co/moonshotai/Kimi-K3/blob/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b/config.json) | Full MLA 带门控，第 92、93 层均为 Full |
| [Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air/blob/ff099487f6f57165e6fa9386ad61fddfafc78b76/README.md) | `KDA × 5 + Full MLA × 1` | [35 + 7 = 42](https://huggingface.co/inclusionAI/Ling-3.2-air/blob/ff099487f6f57165e6fa9386ad61fddfafc78b76/config.json) | Full MLA 带门控 |
| [MiniMax-Text-01](https://arxiv.org/html/2501.08313) | `Lightning Attention × 7 + Full GQA × 1` | [70 + 10 = 80](https://huggingface.co/MiniMaxAI/MiniMax-Text-01/blob/a7351bf2bee0e1253919d349f1ad304e6dac13e9/config.json) | 64 Q / 8 KV |
| [Hybrid KSA（1.9B / 4B）](https://arxiv.org/html/2604.24432) | `KSA × 3 + Full × 1` | [18 + 6 = 24<br>27 + 9 = 36](https://arxiv.org/html/2610.18654v3) | 1.9B 用 MHA，4B 用 GQA |
| [NVIDIA Nemotron 3.5 Super VL 120B-A12B](https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b/modelcard) | Mamba-2、全局 GQA | [40 Mamba-2 + 8 GQA](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/blob/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/config.json) | 另有 40 个 MoE 子层，GQA 为 32 Q / 2 KV |

### 滑动窗口

| 模型 | 主体周期 | 实际层数（高效 + Full） | 窗口与配置 |
| --- | --- | --- | --- |
| [gpt-oss-20b](https://deploymentsafety.openai.com/gpt-oss/architecture) | `SWA × 1 + Full GQA × 1` | 12 + 12 = 24 | W=128，64 Q / 8 KV |
| [gpt-oss-120b](https://deploymentsafety.openai.com/gpt-oss/architecture) | `SWA × 1 + Full GQA × 1` | 18 + 18 = 36 | W=128，64 Q / 8 KV |
| [Step-3.5-Flash](https://arxiv.org/html/2602.10604) | `SWA × 3 + Full × 1` | [33 + 12 = 45](https://huggingface.co/stepfun-ai/Step-3.5-Flash/blob/ab446a3de5e171ea341227e24bb1f090e1b771f7/config.json) | W=512，开头另有 1 层 Full |
| [MiMo-V2-Flash](https://arxiv.org/html/2601.02780) | `SWA × 5 + Full × 1` | [39 + 9 = 48](https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash/blob/7bcd25152243a37043045e8196144c8b65e11494/config.json) | W=128，首层改用 Full |
| [MiMo-V2.6-Flash-MOPD](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/blob/a4e75e0c97f418be3bca40d6371c3a09638c0b94/README.md) | `SWA × 5 + Full × 1` | [39 + 9 = 48](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/blob/a4e75e0c97f418be3bca40d6371c3a09638c0b94/config.json) | W=128，首层改用 Full |
| [MiMo-V2.6-Pro-MOPD](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-MOPD/blob/e94b6b4e3b4fb80f7093c87a4c4e26b093dfc66a/README.md) | `SWA × 7 + Full × 1` 或 `SWA × 6 + Full × 1` | [60 + 10 = 70](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-MOPD/blob/e94b6b4e3b4fb80f7093c87a4c4e26b093dfc66a/config.json) | W=128，首层 Full |
| [Google Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it/blob/842da3794eaa0b77d5f08bae87a17459d91ff475/README.md) | `SWA × 5 + Full × 1` | [50 + 10 = 60](https://huggingface.co/google/gemma-4-31B-it/blob/842da3794eaa0b77d5f08bae87a17459d91ff475/config.json) | W=1,024 |
| [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) | `SWA × 5 + Full × 1` | [20 + 4 = 24 个独立层](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/config.json) | W=1,024，中段 12 层跑 3 轮，各轮独立 KV |

<a id="稀疏读原文--全网使用或与压缩层交替"></a>

<a id="sparse-original"></a>

## 稀疏读取远端原文

同样写作 TopK，选 512 个块和选 512 个 token 的读取量可能相差数倍。下表把块长、按头分组的预算，以及 local / sink 的计入方式列在最后一栏。

### 高效层与稀疏层交替

| 模型 | 注意力层型 / 周期 | 主干层数 | 稀疏预算与窗口 |
| --- | --- | --- | --- |
| [Qwen4-Max](https://qwen.ai/blog?id=qwen4-max) | `GDN × 3 + QSA × 1` | — | — |
| [Qwen3.8-Flash-Next](https://arxiv.org/html/2608.30320) | `GDN × 3 + QSA × 1`（续训） | [36 + 12 = 48](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json) | 4 token/块，选 2,048 token，尾块另计 |
| [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/README.md) | `KDA × 3 + Gated DSA × 1` | [69 + 24 = 93](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/config.json) | 2,048 token |
| [Step-5-Preview](https://platform.stepfun.ai/blog/inside-step-5-preview) | `SWA × 3 + Sparse GQA × 1` | [69 + 23 = 92](https://huggingface.co/stepfun-ai/Step-5-Preview/blob/364b3b03fed2477aa0953fe855a2c4c8c48ee3cc/config.json) | W=512，每 KV 组选 512 个 8-token 块，尾块另计 |
| [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/README.md) | `KDA × 3 + 块稀疏层 × 1` | [34 + 11 = 45](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/config.json) | 512 个 4-token 块，尾块另计 |
| [腾讯 Hy4-flash](https://huggingface.co/tencent/Hy4-flash/blob/1e3e4005da28b6ef7f53c1298b09c8e00bfc659e/README.md) | `SWA × 3 + 稀疏 MLA × 1` | [30 + 12 = 42](https://huggingface.co/tencent/Hy4-flash/blob/1e3e4005da28b6ef7f53c1298b09c8e00bfc659e/config.json) | W=512，IndexPool 选 2,048 token |
| [百度 ERNIE-5.5-Flash-Preview](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview/blob/ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe/README.md) | `HCA × 6 + MLA-DSA × 1` | [37 + 6 = 43](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview/blob/ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe/config.json) | HCA r=128、W=128，DSA 选 2,048 token |
| [KSA v2（1.9B / 4B）](https://arxiv.org/html/2610.18654v3) | `C-KSA × 3 + S-KSA × 1` | 18 + 6 = 24<br>27 + 9 = 36 | 4 token/块，远程 4,096（含 8 个 sink）+ 局部 1,024 |

### 全主干使用稀疏注意力

| 模型 | 注意力层型 / 周期 | 主干层数 | 稀疏预算与窗口 |
| --- | --- | --- | --- |
| [DeepSeek-V3.2](https://arxiv.org/html/2512.02556) | DSA（MLA） | [61 层](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/config.json) | 2,048 token |
| [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3/blob/ba32f8c19c8738e2c57c71798c601d477a7bf844/README.md) | DSA（MLA） | [78 层，21 重选 + 57 复用](https://huggingface.co/zai-org/GLM-5.3/blob/ba32f8c19c8738e2c57c71798c601d477a7bf844/config.json) | 2,048 token |
| [GLM-5](https://arxiv.org/html/2602.15763) | DSA（MLA-256） | [78 层](https://huggingface.co/zai-org/GLM-5/blob/c183ef8c61faee82855eca1ed9bb3a9a7ce3b0b2/config.json) | 2,048 token |
| [腾讯 Hy4](https://huggingface.co/tencent/Hy4/blob/d5189e504c89ca3bcf58a2d1b58e5a9f2ecdbe3d/README.md) | Gated DSA（MLA） | [78 层，21 重选 + 57 复用](https://huggingface.co/tencent/Hy4/blob/d5189e504c89ca3bcf58a2d1b58e5a9f2ecdbe3d/config.json) | 2,048 token |
| [MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/ce7f4df87d2e05262f5775f373dac4772f134041/README.md) | MSA（分组 GQA） | [60 层](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/ce7f4df87d2e05262f5775f373dac4772f134041/config.json) | 每组最多 16 个 128-token 块，含 1 个局部块 |
| [美团 LongCat-2.5](https://tech.meituan.com/2026/11/02/Meituan-LongCat-2.5.html) | LSA（MLA） | [38 个主干块](https://huggingface.co/meituan-longcat/LongCat-2.5/blob/60032d966e6369b822f0e61d2eff01368d38b111/config.json) | 2,048 token，含局部 1,024、开头 16 |
| [Mistral Large 4 1T-A52B](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/6c0166e17ab8a3d504ff1553804abec9fb0993dc/README.md) | Indexed Attention（MLA） | [72 层，44 重选 + 28 复用](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/6c0166e17ab8a3d504ff1553804abec9fb0993dc/config.json) | 2,048 token |

<a id="稀疏读压缩条目--deepseek-v4"></a>

<a id="deepseek-kv"></a>

## DeepSeek-V4 系列的远程 KV

先看压缩比 r，再看选路预算。例如 V4-Flash 的 CSA 选 512 **条压缩 KV**；V4.1 解码段的 r=1，入选条目与原始 token 位置一一对应。

| 模型 | 语言主干层序 | 主干层数 | 远程 KV 与读取预算 |
| --- | --- | --- | --- |
| [DeepSeek-V4-Flash](https://arxiv.org/html/2606.19348) | `SWA × 2 + (CSA + HCA) × 20 + CSA` | [2 SWA + 21 CSA + 20 HCA = 43](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json) | CSA r=4，选 512 条<br>HCA r=128，读全部 |
| [DeepSeek-V4-Pro](https://arxiv.org/html/2606.19348) | `HCA + (HCA + CSA) × 30` | [30 CSA + 31 HCA = 61](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/config.json) | CSA r=4，选 1,024 条<br>HCA r=128，读全部 |
| [DeepSeek-V4-Pro-0813](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813/blob/72e1d3230f6c080a530b0a1d46f8eb4602340597/README.md) | `HCA + (HCA + CSA) × 30` | [30 CSA + 31 HCA = 61](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813/blob/72e1d3230f6c080a530b0a1d46f8eb4602340597/config.json) | CSA r=4，选 1,024 条<br>HCA r=128，读全部 |
| [DeepSeek-V4.1-Flash-1017](https://arxiv.org/html/2609.19969) | 编码 `SWA × 2 + CSA2 × 18`<br>解码 `CSA2 × 20` | [20 编码 + 20 解码](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json) | CSA2 每层最多读 512 条入选 KV<br>编码 r=2，解码 r=1 |

本表各型号均用 W=128。初版 V4 的 `r=0` 只启用 SWA，V4-Flash 配置末尾的 `0` 属于 MTP。V4.1 解码段的 `r=1` 为每个原文位置保留一条远程 KV。[V4-Flash 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json) · [MTP 实现](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L783-L793)

**V4.1 解码段的 20 层**　1 个 Full 层建立共享远程 KV 与候选池，4 个 Reindex 层在候选池中重选，15 个 Reuse 层沿用最近一次的索引。这里的 Full 是 CSA2 的选路模式，主注意力仍只读入选的远程 KV 和本层 local KV。[技术报告 §2.3](https://arxiv.org/html/2609.19969)

<a id="loop-depth"></a>

## 循环深度与跨轮 KV

循环模型需要分别计算独立权重层数和每个 token 实际经过的层数。中段执行两轮或三轮时，KV 的跨轮处理方式也可以不同。

| 模型 | 执行顺序（前段 → 循环段 → 后段） | 独立层 / 层计算次数 | 第二轮及以后的 KV |
| --- | --- | --- | --- |
| [GLM-5.4](https://z.ai/blog/glm-5.4?lang=en) | 26 → 28 层 × 2 轮 → 24 | [78 / 106](https://cdn.bigmodel.cn/markdown/feishu-fbd39b457f-2.jpg) | 沿用首轮入选的 2,048 个远端位置及其 KV，本轮单独计算 W=128 的 local KV |
| [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) | 6 → 12 层 × 3 轮 → 6 | 24 / 48 | 循环段各轮独立保存 KV；滑窗与 Full 的层序见[高效层对照](#window-and-full) |

<a id="disclosure"></a>

## 公开信息有限的模型

| 模型 | 已披露的语言主干结构 | 待确认 |
| --- | --- | --- |
| [Meta Muse Spark Open 816B-A42B](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B-NVFP4/blob/75271573ed1e94a216d2e69a988c3354a4b69208/README.md) | `Gated GQA * 62`，128 Q / 16 KV | 语言主干的全局层分布 |
| [Meta Muse Wonder / Wonder Full](https://about.fb.com/news/2026/10/introducing-muse-wonder-models/) | — | 逐层 KV 类型与选路粒度 |
| [字节跳动 Seed2.1 Pro / Turbo](https://seed.bytedance.com/en/seed2_1) · [目录](https://seed.bytedance.com/en/models/) | — | 层序、远程 KV 粒度 |
| [Google Gemini 4 Carbon](https://deepmind.google/models/model-cards/gemini-4-carbon/) / [Neon](https://deepmind.google/models/model-cards/gemini-4-neon/) | 原生多模态、稀疏 MoE Transformer（[Argon 架构](https://deepmind.google/models/model-cards/gemini-4-argon/)） | Attention 类型与层序 |
| [OpenAI GPT-6.2 Astra / Sol](https://openai.com/index/introducing-gpt-6-2-astra-sol/) | — | 层序、KV 类型与稀疏预算 |
| [Anthropic Claude Fable 5.2 / Mythos 5.2、Opus 5.5](https://www.anthropic.com/claude-fable-and-mythos-5-2) | — | 全局、滑窗或稀疏层的分布 |
| [xAI Grok 4.7](https://x.ai/news/grok-4-7) · [API](https://docs.x.ai/developers/release-notes) | — | 层序、远程 KV 粒度与 top-k |

<a id="model-details"></a>

## 模型规模与配置备注

<details>
<summary>展开查看参数规模、专家配置、MTP 与层号细节</summary>

| 模型 | 参数、模块或配置口径 |
| --- | --- |
| Qwen4-Max | 2.4T 主干，激活 71B，1M。第 2 层另有 328B N-gram embedding。原生视觉，4 条门控残差分支。11 月 16 日发布。QSA 块长与 top-k 未披露。 [阿里发布公告](https://www.alibabagroup.com/en-US/document-2060139246777270272) · [QSA 设计](https://arxiv.org/html/2608.30320) · [Qwen API 版本记录](https://docs.qwencloud.com/changelog/models) |
| GLM-5.4 | 约 750B，1M。L27–54 共享权重，两轮分别做逐 token 门控。次轮两路 KV 共用 softmax。11 月 23 日发布。 [官方文档](https://docs.z.ai/guides/llm/glm-5.4) · [官方架构说明](https://z.ai/blog/glm-5.4?lang=en) |
| Qwen3-4B | Dense FFN。 |
| Qwen3-30B-A3B | MoE 每层 128 个专家选 8 个。 |
| MiniMax-M2.5 | 256 个专家选 8 个，MTP 3 个模块，FP8。 |
| Kimi K2-Base | 首层 Dense，后续 384 个路由专家选 8 个，另有共享专家。发布配置 `num_nextn_predict_layers=0`，[K3 回顾表](https://arxiv.org/html/2607.24653)列 1 层 MTP，训练引入阶段未披露。 |
| Kimi K2.5 | 约 1T，激活 32B。MoonViT-3D 接 MLP 投影，再接 K2 MoE 主干。 [模型卡](https://huggingface.co/moonshotai/Kimi-K2.5) |
| LongCat-Flash-Lite | 68.5B 中有 31.4B N-gram embedding。MoE 含零计算专家，每 token 激活量可变。 [基础架构 §2](https://arxiv.org/html/2509.01322) |
| Qwen3.5-397B-A17B | 397B，激活 17B。视觉编码器、MoE，另有 1 层 MTP。 |
| Qwen3.8-2.4T-A95B | 开放权重版本，2.4T，激活 95B。 |
| Kimi Linear-48B-A3B-Instruct | 48B，激活 3B，MoE。Full MLA 位于第 4、8、12、16、20、24、27 层。 |
| Kimi K3 | 2.8T，激活 104B。全局层位于第 4、8、…、92、93 层。 |
| Ling-3.2-air | 原生多模态 MoE，124B，激活 5.5B，上下文 262,144。 |
| MiniMax-Text-01 | MoE 每层 32 个专家选 2 个。 |
| gpt-oss-20b / 120b | 每 token 选 4 个专家，20b 和 120b 分别有 32 和 128 个专家。 |
| Step-3.5-Flash | 196B，激活 11B。前 3 层 Dense、后 42 层 MoE，另有 MTP-3。SWA 为 96 Q / 8 KV，Full 为 64 Q / 8 KV。 |
| MiMo-V2-Flash | 309B，激活 15B。首层 Dense，后续 MoE。SWA 为 64 Q / 8 KV，Full 为 64 Q / 4 KV。MTP 另用 SWA 和 Dense FFN。 |
| MiMo-V2.6-Flash-MOPD / Pro-MOPD | 多模态 MoE。Flash 为 309B、激活 15B，Pro 为 1.02T、激活 42B。Pro 的 Full 层号为 1、8、16、24、32、40、48、56、63、70。 |
| Gemma 4 31B IT | 31B Dense，层序见 `text_config.layer_types`。 |
| Inkling 2 Mini | 24 个独立层，执行 `6 + 12 * 3 + 6 = 48` 次。 [模型发布说明](https://thinkingmachines.ai/news/inkling-2-mini/) |
| Nemotron 3.5 Super VL | 120B，激活 12B，1M。MoE 单列为子层。MTP 另有 1 个 attention 和 1 个 MoE 子层。 [Nemotron 4 Super](https://investor.nvidia.com/news/press-release-details/2026/NVIDIA-Open-Models-Advance-Frontier-for-Enterprises-and-Industries/) 于 12 月 1 日预告，计划在 2027 年初提供。 |
| Qwen3.8-Flash-Next | 预训练为 Full，续训在同一层位启用 QSA。配置仍写 `full_attention`。MoE，含 N-gram embedding 和 MTP。 |
| Kimi K3.1 Pro | 1M。沿用 K3 的 24 个全局层位。`full_attn_layers` 与 `dsa_layers` 的层号相同，含第 92、93 层。 |
| Step-5-Preview | 600B，激活 27B，1M。`full_attention` 层由 `sparse_config` 启用 Sparse GQA，另有 3 个 MTP 模块。 |
| GLM-5.3-Flash | 第 45 层为 KDA。4-token 池化只用于索引，主 KV 按 token 保存。 [GLM-5.3-Flash 选块实验 §5.5](https://arxiv.org/html/2603.28458v5) |
| GLM-5.3 | `indexer_types` 中的 `full` 表示重算索引，主注意力仍为 DSA。 |
| GLM-5 | 744B MoE，续训引入 DSA。训练时 3 个 MTP 步骤共享参数。 |
| Hy4 | 770B 语言主干，激活 49B，1M。跨层复用采用 IndexCache，另有 5 层 DFly2 drafter。 |
| Hy4-flash | 开头另有 2 层稀疏 MLA。多模态 MoE，含二元、三元 N-gram embedding 和 5 层 DFly2。 |
| MiniMax-M3.1-Flash | 前代 M3 为 3 Full + 57 MSA。M3.1 按块内 token 的最大分数选块。 [M3 配置](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/8f11016727d9e05be3ca12d45ce8ad88ccb2bafe/config.json) · [MSA 论文](https://arxiv.org/html/2606.13392) |
| LongCat-2.5 | 1.6T，激活 48B，上下文 524,288，另有 3 个 MTP 模块。配置字段为 `index_topk`、`index_local_tokens`、`index_init_tokens`。 [模型卡](https://huggingface.co/meituan-longcat/LongCat-2.5/blob/60032d966e6369b822f0e61d2eff01368d38b111/README.md) · [LSA 设计 §3](https://arxiv.org/html/2608.01662) |
| Mistral Large 4 | 1T，激活 52B，1M。`indexer_types` 指定索引复用，`kv_source_layers` 指定 KV 来源。 [公开实现说明](https://huggingface.co/docs/transformers/model_doc/mistral_large4) |
| ERNIE-5.5-Flash-Preview | 280B，激活 14B，1M。开头另有 1 层 HCA。配置用 `128` 标 HCA、`-2` 标 MLA-DSA。 [百度基座架构说明](https://ernie.baidu.com/release/ernie-5-5-flash-base/) |
| DeepSeek-V3.2 | MoE，前 3 层 Dense FFN，另有 1 层 MTP。 |
| DeepSeek-V4-Flash | 284B，激活 13B，MoE + MTP。 |
| DeepSeek-V4-Pro | 1.6T，激活 49B，MoE + MTP。 |
| DeepSeek-V4-Pro-0813 | 预测模块支持 DSpark，附加项另计。 |
| DeepSeek-V4.1-Flash-1017 | 解码段远程 KV 来自编码器末层。CSA2 模式为 Full（新建 KV 和索引后选路）、Reindex（复用 KV 后重选）、Reuse（沿用选路）。末尾 3 个 `0` 属于预测模块。 [DeepSeek 版本记录](https://api-docs.deepseek.com/updates/) |
| Muse Spark Open | 816B，激活 42B，1M。模型卡中每四层一次 Full 的配置属于视觉编码器。 |

</details>
