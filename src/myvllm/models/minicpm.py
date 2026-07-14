"""
MiniCPM 模型 + Layerwise Reranker.

完全独立的实现, 不引用 Qwen2 的任何类, 只复用 layers/ 下的通用基础设施:
  - RMSNorm (layers/rms_norm.py)
  - RotaryEmbedding (layers/rotary_embedding.py)
  - Attention (layers/attention.py — paged attention kernel)
  - QKVColumnParallelLinear / RowParallelLinear / MergedColumnParallelLinear (layers/linear.py)
  - SiluAndMul (layers/activation.py)
  - VocabParallelEmbedding (layers/embedding_head.py)
  - Pooler (layers/pooler.py)

基于 bge-reranker-v2-minicpm-layerwise 的真实实现:
  - 嵌入缩放:    embed_tokens(x) * scale_emb
  - 残差缩放:    residual + x * (scale_depth / sqrt(num_hidden_layers))
  - Head 缩放:   linear_head(x / (hidden_size / dim_model_base))
  - cutoff 层:   过 final RMSNorm 再 head
  - head 索引:   i - start_layer (从 start_layer 起每层一个独立 head)
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.distributed as dist

from myvllm.layers import (
    Attention,
    MergedColumnParallelLinear,
    QKVColumnParallelLinear,
    RMSNorm,
    RotaryEmbedding,
    RowParallelLinear,
    SiluAndMul,
    VocabParallelEmbedding,
)
from myvllm.layers.pooler import Pooler


# ---------------------------------------------------------------------------
# MiniCPMAttention — 独立实现, 不依赖 Qwen2Attention
# ---------------------------------------------------------------------------
class MiniCPMAttention(nn.Module):
    """MiniCPM self-attention.

    与 Qwen2 的差异:
    - 无 qkv_bias (config: attention_bias=False)
    - 无 qk_norm
    - 标准 1/sqrt(head_dim) 缩放
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        num_kv_heads: int | None = None,
        max_position: int = 2048,
        base: float = 10000.0,
        block_size: int = 16,
    ) -> None:
        super().__init__()
        self.tp_size = dist.get_world_size() if dist.is_initialized() else 1
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.total_num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.num_kv_heads = self.total_num_kv_heads // self.tp_size
        self.num_kv_groups = self.num_heads // self.num_kv_heads if self.num_kv_heads > 0 else 1
        self.q_size = head_dim * self.num_heads
        self.kv_size = head_dim * self.num_kv_heads

        # MiniCPM: 无 bias
        self.qkv_projection = QKVColumnParallelLinear(
            input_size=hidden_size,
            head_size=head_dim,
            num_heads=num_heads,
            num_kv_heads=self.total_num_kv_heads,
            bias=False,
        )
        self.o_proj = RowParallelLinear(
            input_size=head_dim * num_heads,
            output_size=hidden_size,
            bias=False,
        )
        self.rotary_emb = RotaryEmbedding(
            base=base,
            rotary_embedding=head_dim,
            max_position=max_position,
        )
        self.attention = Attention(
            self.num_heads,
            head_dim,
            1.0,
            self.num_kv_heads,
            block_size,
        )

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = x.shape[0], x.shape[1] if x.dim() == 3 else x.shape[0]

        qkv = self.qkv_projection(x)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        if q.dim() == 2:
            q = q.view(-1, self.num_heads, self.head_dim)
            k = k.view(-1, self.num_kv_heads, self.head_dim)
            v = v.view(-1, self.num_kv_heads, self.head_dim)
        else:
            B, N = q.size(0), q.size(1)
            q = q.view(B, N, self.num_heads, self.head_dim)
            k = k.view(B, N, self.num_kv_heads, self.head_dim)
            v = v.view(B, N, self.num_kv_heads, self.head_dim)

        q, k = self.rotary_emb(positions, q, k)
        o = self.attention(q, k, v)
        o = self.o_proj(o)
        return o


# ---------------------------------------------------------------------------
# MiniCPMMLP — 独立实现
# ---------------------------------------------------------------------------
class MiniCPMMLP(nn.Module):
    """MiniCPM FFN: gate_up (MergedColumnParallel) → SiluAndMul → down_proj."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_up = MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[intermediate_size] * 2,
            bias=False,
        )
        self.activation = SiluAndMul()
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=hidden_size,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.activation(self.gate_up(x)))


# ---------------------------------------------------------------------------
# MiniCPMDecoderLayer — 带 scale_depth 残差缩放
# ---------------------------------------------------------------------------
class MiniCPMDecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        num_kv_heads: int | None = None,
        rms_norm_eps: float = 1e-5,
        base: float = 10000.0,
        max_position: int = 2048,
        intermediate_size: int = 5760,
        scale_depth: float = 1.4,
        num_hidden_layers: int = 40,
        block_size: int = 16,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.self_attn = MiniCPMAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
            max_position=max_position,
            base=base,
            block_size=block_size,
        )
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = MiniCPMMLP(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        )
        # MiniCPM 残差缩放
        self.residual_scale = scale_depth / math.sqrt(num_hidden_layers)

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from myvllm.utils import get_context

        if residual is not None:
            x, residual = self.input_layernorm(x, residual)
        else:
            residual = x
            x = self.input_layernorm(x)

        # positions
        context = get_context()
        if context.is_prefill and context.cu_seqlens_q is not None:
            positions = []
            cu_list = context.cu_seqlens_q.cpu().tolist()
            for i in range(len(cu_list) - 1):
                positions.extend(range(cu_list[i + 1] - cu_list[i]))
            positions = torch.tensor(positions, dtype=torch.long, device=x.device)
        elif context.is_prefill:
            positions = torch.arange(x.size(0), device=x.device)
        else:
            positions = context.context_lens - 1

        # attention + 残差缩放
        attn_out = self.self_attn(x, positions=positions)
        x = residual + attn_out * self.residual_scale

        # MLP + 残差缩放
        residual = x
        x = self.post_attention_layernorm(x)
        mlp_out = self.mlp(x)
        x = residual + mlp_out * self.residual_scale

        # 返回新的 hidden 和 residual (注意: residual 是 MLP 之前的 x)
        return x, x


# ---------------------------------------------------------------------------
# MiniCPMModel — 带 scale_emb 嵌入缩放
# ---------------------------------------------------------------------------
class MiniCPMModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        num_kv_heads: int | None = None,
        rms_norm_eps: float = 1e-5,
        base: float = 10000.0,
        max_position: int = 2048,
        intermediate_size: int = 5760,
        num_hidden_layers: int = 40,
        scale_depth: float = 1.4,
        scale_emb: float = 12.0,
        block_size: int = 16,
    ) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(vocab_size, hidden_size)
        # MiniCPM: embed 输出直接乘 scale_emb (不是 / sqrt(hidden_size))
        self.embed_scale = scale_emb
        self.scale_depth = scale_depth
        self.num_hidden_layers = num_hidden_layers

        self.layers = nn.ModuleList([
            MiniCPMDecoderLayer(
                hidden_size=hidden_size,
                num_heads=num_heads,
                head_dim=head_dim,
                num_kv_heads=num_kv_heads,
                rms_norm_eps=rms_norm_eps,
                base=base,
                max_position=max_position,
                intermediate_size=intermediate_size,
                scale_depth=scale_depth,
                num_hidden_layers=num_hidden_layers,
                block_size=block_size,
            )
            for _ in range(num_hidden_layers)
        ])
        self.norm = RMSNorm(hidden_size, eps=rms_norm_eps)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids) * self.embed_scale
        residual = None
        for layer in self.layers:
            x, residual = layer(x, residual)
        x, _ = self.norm(x, residual)
        return x


# ---------------------------------------------------------------------------
# MiniCPMForLayerwiseReranker
# ---------------------------------------------------------------------------
class MiniCPMForLayerwiseReranker(nn.Module):
    """MiniCPM-based layerwise reranker.

    forward:
      embed (× scale_emb) → 逐层 DecoderLayer (× residual_scale) →
        每 cutoff 层: final_norm → head_scale → linear_head → 存分数
      → return final hidden

    rerank:
      各 cutoff 层分数 stack → sum → (num_seqs,)

    HF state_dict:
      model.*                          → MiniCPMModel
      linear_head.{i}.weight           → (1, hidden_size)  i 从 0 开始,
                                          对应层号 = i + start_layer
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_heads: int,
        head_dim: int | None = None,
        num_kv_heads: int | None = None,
        rms_norm_eps: float = 1e-5,
        base: float = 10000.0,
        max_position: int = 2048,
        intermediate_size: int = 5760,
        num_hidden_layers: int = 40,
        scale_depth: float = 1.4,
        scale_emb: float = 12.0,
        dim_model_base: int = 256,
        start_layer: int = 8,
        block_size: int = 16,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.dim_model_base = dim_model_base
        self.start_layer = start_layer
        self.num_hidden_layers = num_hidden_layers

        self.model = MiniCPMModel(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
            rms_norm_eps=rms_norm_eps,
            base=base,
            max_position=max_position,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            scale_depth=scale_depth,
            scale_emb=scale_emb,
            block_size=block_size,
        )

        # 每层独立 head, 从 start_layer 到 num_hidden_layers
        # head 索引 0 对应 layer start_layer
        num_heads_total = num_hidden_layers - start_layer
        self.linear_head = nn.ModuleList([
            nn.Linear(hidden_size, 1, bias=False)
            for _ in range(num_heads_total)
        ])
        self.pooler = Pooler(pooling_type="last")
        self._scores: list[torch.Tensor] = []

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        from myvllm.utils import get_context

        context = get_context()
        cu = context.cu_seqlens_k

        # embed + scale_emb
        x = self.model.embed_tokens(input_ids) * self.model.embed_scale
        residual = None
        scores: list[torch.Tensor] = []

        # head 缩放因子: hidden_size / dim_model_base
        head_scale = self.hidden_size / self.dim_model_base

        for i, layer in enumerate(self.model.layers):
            x, residual = layer(x, residual)

            # cutoff 层: 过 final norm → head_scale → linear_head
            if i >= self.start_layer:
                normed, _ = self.model.norm(x, residual)
                pooled = self.pooler(normed, cu)  # (num_seqs, D)
                scaled = pooled / head_scale       # MiniCPM 的 LM head 缩放
                head_idx = i - self.start_layer
                score = self.linear_head[head_idx](scaled).squeeze(-1)  # (num_seqs,)
                scores.append(score)

        self._scores = scores
        # 返回 final normed hidden (兼容 model_runner 的 hidden_states 接口)
        x, _ = self.model.norm(x, residual)
        return x

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # reranker 不走 LMHead / decode, 不存在 logits.
        # 该方法仅用于 warmup 与 CUDA graph 捕获时统一接口 (返回 hidden_states 原值),
        # 真实的重排分数由 prefill 分支调用 rerank() 给出.
        return hidden_states

    def rerank(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
    ) -> torch.Tensor:
        if not self._scores:
            raise RuntimeError("forward must be called before rerank()")
        # 各 cutoff 层分数求和 (也可改成加权平均 / 取 max)
        stacked = torch.stack(self._scores, dim=-1)  # (num_seqs, num_cutoffs)
        return stacked.sum(dim=-1)                    # (num_seqs,)
