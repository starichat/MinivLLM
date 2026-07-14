from dataclasses import dataclass


@dataclass
class SamplingParams:
    temperature: float = 1.0
    max_tokens: int = 64  # Maximum number of tokens to generate (completion tokens only)
    ignore_eos: bool = False
    max_model_length: int | None = None  # Maximum total sequence length (prompt + completion)
    # task 控制序列的前向/后处理路径:
    #   "generate"           — 自回归生成 (默认)
    #   "embedding"          — 一次 prefill 后取 pooling 向量, 不走 decode
    #   "reranker"           — 一次 prefill 后取打分, 不走 decode
    #   "layerwise_reranker" — 逐层 lightweight-head 打分 + 融合, decoder-only 路径
    task: str = "generate"
    # lookahead decoding: 是否启用 n-gram 并行解码 (投机验证)
    lookahead_enabled: bool = False

    def __post_init__(self):
        assert self.temperature > 1e-10, "greedy sampling is not permitted"
        assert self.task in ("generate", "embedding", "reranker", "layerwise_reranker"), \
            f"unsupported task: {self.task}"