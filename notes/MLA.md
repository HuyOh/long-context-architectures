# MLA · DeepSeek-V2

DeepSeek-AI，2024。表 1 和 Multi-head Latent Attention 一节给出了每个位置的缓存构成。[原始论文](https://arxiv.org/html/2405.04434)

- **值得记住的**　将每个位置的隐藏状态投影成供各头使用的低维 KV 潜向量。为支持旋转位置编码，原版 DeepSeek-V2 还缓存一个各头共享的位置键。因此每层每个位置的缓存元素数可写为 $d_c+d_{\mathrm{RoPE}}$，两项分别来自潜向量和解耦的位置键。历史位置仍可逐个寻址。
- **对我有什么用**　GQA 按 KV 头数压缩宽度，MLA 通过低秩表示压缩宽度。KSA 在序列轴上把远处多个位置汇成 Summary。比较两条路线时，可以把每个历史条目的字节数与需要保留的条目数分别核算。[KSA v2 §2.3](https://arxiv.org/html/2610.18654v3)
