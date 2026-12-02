# KDA 与 Kimi Linear

Kimi Team，2025。论文同时给出 Kimi Delta Attention（KDA）的状态更新和混合层设计，发布配置列出每一层的类型。[原始论文](https://arxiv.org/html/2510.26692) · [48B-A3B-Instruct 配置](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/e1df551a447157d4658b573f9a695d57658590e9/config.json)

- **值得记住的**　KDA 将 Gated DeltaNet 每头一个的遗忘率细化到特征维度，允许状态中的不同方向以不同速度衰减。delta 更新按当前 key 读出的值与新 value 的差写入关联。解码时每层只保留固定大小的递推状态和短卷积所需的近期输入。Kimi Linear 的全局层则用 Full MLA，保留逐位置 KV。
- **对我有什么用**　Kimi Linear 论文的设计比例是三层 KDA 配一层 Full MLA。发布的 27 层检查点有 20 层 KDA 和 7 层 Full MLA，最后的全局层在第 27 层。KSA v2 同样以三层高效层配一层远程原文读出，但两侧分别换成分层 Summary 和按块选取原文。相同的混合比例可以对应不同的远程缓存和检索机会。[Kimi Linear 配置](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/e1df551a447157d4658b573f9a695d57658590e9/config.json) · [KSA v2](https://arxiv.org/html/2610.18654v3)
