# GLM-5.4 · Toward Generalized Coding with Our First Loop Transformer

Z.ai，2026-11-23。官方技术文章的架构部分说明了从 GLM-5 基座继续训练的路线，以及跨轮的门控更新、KV 缓存和稀疏索引设计。[官方技术文章](https://z.ai/blog/glm-5.4?lang=en)

- **值得记住的**　GLM-5.4 将中间 28 层执行两轮。每轮用按 token 计算的门值控制残差更新幅度，两轮都会执行。第二轮沿用第一轮索引器选出的历史位置并复用对应 KV，同时在局部滑窗保留自己新算的 KV。两路所覆盖的位置可以重叠，同一近邻可以提供来自不同轮次的表示。
- **对我有什么用**　和 Inkling 2 Mini 对读时，可以沿一条具体查询追踪索引器运行几次、第二轮远程 KV 从哪里读，以及第二轮新增多少缓存。GLM-5.4 的第二轮直接复用首轮索引，其新增 KV 随独立滑窗分配。比较循环结构的长上下文成本时，这三项比单报循环次数更有解释力。[GLM-5.4 架构说明](https://z.ai/blog/glm-5.4?lang=en) · [Inkling 的逐轮实现](https://vllm.ai/blog/2026-11-20-inkling2-mini)
