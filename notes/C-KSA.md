# C-KSA · Compressed KSA

Kwai Summary Attention V2，2026。§2.1 介绍两级压缩，§2.3 说明增量解码时哪些条目留在缓存中。[论文 v3](https://arxiv.org/html/2610.18654v3)

- **值得记住的**　每个含 $k_s$ 个文本 token 的块末尾有一个 Summary，它读取本块并把隐藏状态传给下一层。每个 C-KSA 层将远处连续 $k_m$ 个 Summary 的 KV 聚合为一个本层专用的 Meta KV。当前文本 query 同时读取局部原文、分组边界上仍可见的 Summary，以及完整远程组的 Meta。对于长度为 $T$ 的历史，远端 Meta 条目数约为 $T/(k_s k_m)$，此外还要计入窗口和边界。
- **对我有什么用**　同一个事实移出窗口后，C-KSA 能给它所在的远程组分配权重，但组内各原始位置已经合并。KSA v2 每三层 C-KSA 接一层 S-KSA，让该层可以对被找回的原始位置分别加权。把 C-KSA 的压缩倍数推广到整网时，要同时计入 S-KSA 为远程检索保留的逐位置 KV。[同报告 §2.2–2.3](https://arxiv.org/html/2610.18654v3) · [S-KSA 笔记](S-KSA.md)
