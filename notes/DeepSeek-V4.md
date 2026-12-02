# DeepSeek-V4 的 CSA 与 HCA

DeepSeek-AI，2026。把报告中的压缩算子、滑窗分支和两个型号的超参数一起看。[技术报告](https://arxiv.org/html/2606.19348)

- **值得记住的**　Compressed Sparse Attention（CSA）在序列轴上学习池化 KV，平均每 4 个原文位置生成一个压缩条目，再用索引器从这些条目中取 top-k。Heavily Compressed Attention（HCA）每 128 个位置生成一个条目，主注意力遍历因果可见的压缩条目。两者都另读 128-token 的近期原文窗口。Flash 的 CSA 选至多 512 个条目，Pro 选至多 1,024 个。这里一个名额对应一个压缩条目。[报告 §2 与模型配置](https://arxiv.org/html/2606.19348)
- **对我有什么用**　比较两个都写着“选块”的方法，可以问选中以后究竟把什么交给主注意力。CSA 交付聚合后的远程 KV，QSA 和 S-KSA 展开被选中的块，块内各 token 的 KV 分别参与归一化。仅比较两个 indexer 的 top-k 数字，会把两种不同的读取单位混在一起。[QSA 图 3](https://arxiv.org/html/2608.30320) · [S-KSA 图 4](https://arxiv.org/html/2610.18654v3)

## 怎样读 Flash 的 `compress_ratios`

每一层先建立 128-token 因果滑窗的原文索引。数值控制的是滑窗之外的**压缩 KV 分支**，只有数值非零时才向窗口索引追加压缩条目。[窗口索引](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L255-L265) · [注意力前向](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L507-L533)

| 配置值 | 来自原文的位置 | 另外可读的压缩历史 |
| --- | --- | --- |
| `0`（纯 SWA） | 最近最多 128 个位置，含当前 token | 无。解码缓存只有窗口大小，旧位置被滚动覆盖。 |
| `4`（CSA） | 同样的局部窗口 | 每 4 个位置产生一条压缩 KV，由索引器选择至多 512 条（Flash）。 |
| `128`（HCA） | 同样的局部窗口 | 每 128 个位置产生一条压缩 KV，遍历所有因果可见的压缩条目。 |

按原文位置从 1 开始编号，第 129 个 token 在 `0` 层只能直接读第 2 到第 129 个位置。全因果注意力在这时还能读第 1 个。两者的可见位置只在前缀长度不超过 128 时重合。[缓存分配](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L466-L479) · [滑窗索引与因果边界](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L255-L265)

Flash 的数组共 44 项。下标 0–42 对应 43 层主干。开头两个 `0` 是纯 SWA，其后是 21 层 CSA 和 20 层 HCA，主干末层的值为 `4`。下标 43 的 `0` 属于单独的 MTP 模块，构造时其层号从主干层数开始。[Flash 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json) · [主干与 MTP 的构造](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py#L783-L793) · [技术报告 §4.2.1](https://arxiv.org/html/2606.19348#S4.SS2.SSS1)
