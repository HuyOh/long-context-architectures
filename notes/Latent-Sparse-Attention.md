# Latent Sparse Attention

Kubicek、Caciolai、Peng 等，2026。[论文](https://arxiv.org/abs/2610.42147)

**方法**　LSA 在学习到的潜空间中组织历史 key。query 先给簇中心打分，沿层次结构缩小远端搜索范围，再对入选位置做注意力。D-LSA 通过蒸馏适配预训练模型，N-LSA 使用下一 token 目标原生训练。[Figure 1](https://arxiv.org/pdf/2610.42147#page=1)

**Oracle 消融**　附录 A 单独用真实注意力分数选路。Qwen3.8-27B 在 RULER 128K 上保留开头 4 个 token、512 个近邻和远端 TopK。各头分数求和后共用选中位置，再逐头重新归一化。K = 512 时访问约 0.8% 的位置，RULER 准确率约为 Full Attention 的 98%。单针检索在 K = 16 时仍稳定，部分多键检索和词频统计任务较早下降。[Figure 8](https://arxiv.org/pdf/2610.42147#page=17)

**实验对照**　结合[逐页讲稿中的 Qwen3 Oracle 实验](../talks/long-context-attention-seminar-讲稿.md#第-12-页--qwen3-oracle-实验)，可以比较远端预算缩小时的质量趋势。两者的模型、上下文长度与窗口设置不同。Figure 8 依赖稠密打分，LSA 的实际选路效果和运行成本需从部署算法的实验判断。
