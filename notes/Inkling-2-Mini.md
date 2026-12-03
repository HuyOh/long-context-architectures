# Inkling 2 Mini

Thinking Machines Lab，2026-11-20。团队发布了固定三轮的主模型，以及另行训练的可变轮数研究模型。vLLM 的实现说明给出逐轮的数据流与缓存布局。[团队发布说明](https://thinkingmachines.ai/news/inkling-2-mini/) · [vLLM 实现说明](https://vllm.ai/blog/2026-11-20-inkling2-mini)

- **值得记住的**　24 个不同的 decoder 层分成前 6、中间 12、后 6。主模型的中间 12 层执行三次，共 $6+12\times3+6=48$ 次层计算。每轮从同一份前段输出出发，后续轮通过带门控的消息读入前一轮的信息。vLLM 为每次核心层调用保留独立的 KV 缓存，所以同一历史位置可同时保有三个版本。[实现中的层与缓存](https://vllm.ai/blog/2026-11-20-inkling2-mini)
- **对我有什么用**　研究“再跑一轮有什么收益”时，应对照可变轮数研究模型的结果。团队在这一版本中看到 GraphWalks BFS 等长上下文任务随轮数增加而改善，SimpleQA Verified 等知识密集任务的收益有限。引用时可以把实验 checkpoint、轮数和任务一起记下。[团队对可变轮数的评测](https://thinkingmachines.ai/news/inkling-2-mini/)

### 同一层在下一轮读了谁的消息？

Goodfire 在发布模型上分析了跨轮读取权重。图 8 按层画出对上一轮两个中段块的偏好，图 7 及后续分解追踪一个隐藏坐标对这些读取分数的贡献。它提供了观察真实模型跨轮消息的手段。Louapre 的文章则可以改变共享层执行次数，在可控任务中比较多跳推导和事实记忆。[Goodfire 原文图 7、8](https://www.goodfire.com/research/interpreting-inkling-2-mini/) · [交互实验笔记](Looped-Transformers-Louapre.md)
