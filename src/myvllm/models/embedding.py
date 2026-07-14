"""
Qwen2ForEmbedding: 复用 Qwen2Model + Pooler, 一次 prefill 后直接得到向量,
不做 LMHead / Sampler / decode.

典型对应模型
------------
- BAAI/bge-llm-embedding-0.5B / 1.5B / 7B 等基于 Qwen2 微调的 embedding 模型
  (state_dict 里通常没有 dense 层, 只在 last token 上做 pool + L2 normalize)
- 也兼容 "model.dense.{weight,bias}" 这类带可选 dense 投影的 BGE 变体

调用约定
--------
- forward(input_ids)    -> hidden_states (与 Qwen2ForCausalLM 行为一致)
- embed(hidden, cu_seqlens_k) -> L2-normalized embedding vectors
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from myvllm.layers.pooler import Pooler
from myvllm.models.qwen2 import Qwen2Model


class Qwen2ForEmbedding(nn.Module):
    """Qwen2-based embedding model.

    前向路径: input_ids -> Qwen2Model -> hidden_states (varlen) ->
              Pooler -> (可选 dense + tanh) -> F.normalize -> 1D 向量.

    Args:
        所有 Qwen2 架构超参: vocab_size / hidden_size / num_heads / head_dim /
        num_kv_heads / rms_norm_epsilon / qkv_bias / use_qk_norm / base /
        max_position / intermediate_size / ffn_bias / num_layers /
        tie_word_embeddings / block_size, 含义与 Qwen2ForCausalLM 一致.
        pooling_type:  "last" (默认) | "cls" | "mean"
        use_dense:     是否在 pool 之后过一层 nn.Linear + tanh (BGE 旧版 dense)
        dense_bias:    dense 层是否带 bias
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_heads: int,
        head_dim: int | None = None,
        scale: float = 1.0,
        num_kv_heads: int | None = None,
        rms_norm_epsilon: float = 1e-5,
        qkv_bias: bool = False,
        use_qk_norm: bool = False,
        base: int = 10000,
        max_position: int = 16384,
        intermediate_size: int = 4 * 1024,
        ffn_bias: bool = True,
        num_layers: int = 12,
        tie_word_embeddings: bool = False,
        block_size: int = 256,
        pooling_type: str = "last",
        use_dense: bool = False,
        dense_bias: bool = False,
    ) -> None:
        super().__init__()
        # 主体: 完全复用 Qwen2Model
        self.model = Qwen2Model(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            scale=scale,
            num_kv_heads=num_kv_heads,
            rms_norm_epsilon=rms_norm_epsilon,
            qkv_bias=qkv_bias,
            use_qk_norm=use_qk_norm,
            base=base,
            max_position=max_position,
            intermediate_size=intermediate_size,
            ffn_bias=ffn_bias,
            num_layers=num_layers,
            block_size=block_size,
        )
        # 可选 dense 投影 (与 BGE "model.dense.*" 命名对齐, 便于权重加载)
        if use_dense:
            self.dense = nn.Linear(hidden_size, hidden_size, bias=dense_bias)
        else:
            self.dense = None
        # pooler (无参数)
        self.pooler = Pooler(pooling_type=pooling_type)
        self.pooling_type = pooling_type

    # 与 Qwen2ForCausalLM 接口对齐: 返回 hidden_states
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids)

    # 由 ModelRunner.run_model 在 is_prefill 分支调用
    def embed(
        self,
        hidden_states: torch.Tensor,   # (total_tokens, hidden_size)
        cu_seqlens_k: torch.Tensor,     # (num_seqs + 1,)
    ) -> torch.Tensor:                 # (num_seqs, hidden_size), L2-normalized
        pooled = self.pooler(hidden_states, cu_seqlens_k)
        if self.dense is not None:
            pooled = self.dense(pooled)
            pooled = torch.tanh(pooled)
        # BGE 风格: 1D 向量先 L2 normalize, 余弦相似度可直接 dot
        return F.normalize(pooled, p=2, dim=-1)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # embedding 模型不做 LMHead / decode, 不存在 logits.
        # 仅用于 warmup 与 CUDA graph 捕获时统一接口 (返回 hidden_states 原值),
        # 真实向量由 prefill 分支调用 embed() 给出.
        return hidden_states
