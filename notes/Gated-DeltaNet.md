# Gated DeltaNet（GDN）

Songlin Yang、Jan Kautz 与 Ali Hatamizadeh，ICLR 2025。从因果线性注意力的状态更新读起，再看遗忘门和 delta rule 如何配合。[论文](https://arxiv.org/abs/2412.06464)

- **值得记住的**　每个头用一个矩阵保存历史的键值关联。写入新 token 时，遗忘门先衰减旧状态，再用当前 key 读出一个值，用它和目标 value 之间的差来修正状态。这样既能遗忘旧关联，也能有针对性地改写同一 key 对应的内容。固定头数和状态维度时，解码要保存的状态大小随上下文长度保持不变。
- **对我有什么用**　如果早先出现过两个相似的人名，当前 query 只能从矩阵读出关联，无法指定“回到第 137 个 token 读它的 value”。Qwen3.5 用周期性的全局 GQA 层保留逐位置读取机会。Kimi Delta Attention（KDA）则沿另一方向改进 GDN，把每个头一个遗忘率细化到特征维度。[Qwen3.5 模型卡](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) · [KDA 论文](https://arxiv.org/html/2510.26692)
