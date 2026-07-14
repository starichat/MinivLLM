"""
MTP (Multi-Token Prediction) — 模型内投机解码.

架构 (DeepSeek-V3 风格):
  BaseModel forward → hidden[0], token[0]
  for k in 1..K:
    emb = embed(token[k-1])  (shared with base model)
    combined = concat(emb, hidden[k-1]) → Linear(2D→D) → RMSNorm
    hidden[k] = MTPTransformerBlock(combined, positions=pos+k)
    token[k] = lm_head(norm(hidden[k]))  (shared lm_head with base)

推理流程:
  1. Base model 生成 token[0]
  2. MTP heads 依次生成 token[1..K]
  3. 将 [token[0..K]] 一起送入 base model 验证
  4. 接受匹配的 token，拒绝第一个不匹配的

权重映射 (HF state_dict):
  model.layers.{i}.mtp.{k}.{param} → mtp_blocks{k}.{param}
  model.embed_tokens              → shared with base
  lm_head                         → shared with base
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn

from myvllm.layers import (
    RMSNorm,
    RotaryEmbedding,
    SiluAndMul,
    RowParallelLinear,
    MergedColumnParallelLinear,
    QKVColumnParallelLinear,
    Attention,
)


class MTPAttention(nn.Module):
    """MTP block 内的 attention (结构极简, 独立实现)."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        num_kv_heads: int = 0,
        base: float = 10000.0,
        max_position: int = 2048,
        block_size: int = 256,
    ):
        super().__init__()
        if num_kv_heads <= 0:
            num_kv_heads = num_heads
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_kv_heads = num_kv_heads

        self.qkv_proj = QKVColumnParallelLinear(
            input_size=hidden_size,
            head_size=head_dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            bias=False,
        )
        self.o_proj = RowParallelLinear(
            input_size=head_dim * num_heads,
            output_size=hidden_size,
            bias=False,
        )
        self.rotary = RotaryEmbedding(
            base=base,
            rotary_embedding=head_dim,
            max_position=max_position,
        )
        self.attn = Attention(
            num_heads=num_heads,
            head_dim=head_dim,
            scale=1.0,
            num_kv_heads=num_kv_heads,
            block_size=block_size,
        )

    def forward(self, x: torch.Tensor, positions: torch.Tensor):
        qkv = self.qkv_proj(x)
        q_size = self.head_dim * self.num_heads
        kv_size = self.head_dim * self.num_kv_heads
        q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)

        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)

        q, k = self.rotary(positions, q, k)
        o = self.attn(q, k, v)
        return self.o_proj(o)


class MTPMLP(nn.Module):
    """MTP block 内的 FFN."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_up = MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[intermediate_size, intermediate_size],
            bias=False,
        )
        self.act = SiluAndMul()
        self.down = RowParallelLinear(
            input_size=intermediate_size,
            output_size=hidden_size,
            bias=False,
        )

    def forward(self, x: torch.Tensor):
        return self.down(self.act(self.gate_up(x)))


class MTPTransformerBlock(nn.Module):
    """MTP 的一个 Transformer block (先 attention 再 MLP, pre-norm)."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        num_kv_heads: int,
        intermediate_size: int,
        rms_norm_eps: float,
        base: float,
        max_position: int,
        block_size: int,
    ):
        super().__init__()
        self.attn_norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.attn = MTPAttention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
            base=base,
            max_position=max_position,
            block_size=block_size,
        )
        self.mlp_norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = MTPMLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor, positions: torch.Tensor):
        x = x + self.attn(self.attn_norm(x), positions)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class MTPHead(nn.Module):
    """单个 MTP 预测头:
    concat(token_emb, prev_hidden) → proj → norm → TransformerBlock → norm → lm_head
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        num_kv_heads: int,
        intermediate_size: int,
        rms_norm_eps: float,
        base: float,
        max_position: int,
        block_size: int,
    ):
        super().__init__()
        # 合并 token embedding 和上一次 hidden 的投影
        self.proj = nn.Linear(2 * hidden_size, hidden_size, bias=False)
        self.norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.block = MTPTransformerBlock(
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
            intermediate_size=intermediate_size,
            rms_norm_eps=rms_norm_eps,
            base=base,
            max_position=max_position,
            block_size=block_size,
        )
        self.final_norm = RMSNorm(hidden_size, eps=rms_norm_eps)

    def forward(self, token_emb: torch.Tensor, prev_hidden: torch.Tensor, positions: torch.Tensor):
        """token_emb: (bs, D), prev_hidden: (bs, D) → (bs, D)"""
        x = self.proj(torch.cat([token_emb, prev_hidden], dim=-1))
        x = self.norm(x)
        x = self.block(x, positions)
        return self.final_norm(x)


class MTPForCausalLM(nn.Module):
    """MTP 包装器: 在已有 causal LM 上附加 MTP heads.

    支持两种模式:
      1. 加载预训练的 MTP 权重 (state_dict 包含 mtp_heads.* )
      2. 从零初始化 (用于 demo / 研究)

    forward:
      → base model forward → hidden_base
      → base_model.compute_logits(hidden_base) → token_base
      → 循环 k 次 MTPHead → hidden_k, token_k
      → 返回 (tokens, hiddens)
    """

    def __init__(
        self,
        base_model: nn.Module,            # 已有的 causal LM (含 compute_logits)
        vocab_size: int,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        num_kv_heads: int,
        intermediate_size: int,
        rms_norm_eps: float = 1e-6,
        base: float = 10000.0,
        max_position: int = 2048,
        block_size: int = 256,
        num_mtp_heads: int = 2,           # MTP head 数量 (默认 2, 即预测未来 2 token)
    ):
        super().__init__()
        self.base_model = base_model
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.num_mtp_heads = num_mtp_heads

        # MTP heads 链
        self.mtp_heads = nn.ModuleList([
            MTPHead(
                hidden_size=hidden_size,
                num_heads=num_heads,
                head_dim=head_dim,
                num_kv_heads=num_kv_heads,
                intermediate_size=intermediate_size,
                rms_norm_eps=rms_norm_eps,
                base=base,
                max_position=max_position,
                block_size=block_size,
            )
            for _ in range(num_mtp_heads)
        ])

    @property
    def embed_tokens(self):
        """暴露 base model 的 embedding (方便 MTP 共享)."""
        return self.base_model.model.embed_tokens

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """透传 base model 的 compute_logits."""
        return self.base_model.compute_logits(hidden_states)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """标准 forward: 返回 base model 的 hidden states (兼容现有 pipeline)."""
        return self.base_model(input_ids)

    # ===== MTP 投机推理专用 =====
    @torch.inference_mode()
    def mtp_draft(
        self,
        base_hidden: torch.Tensor,       # (num_seqs, D), base model 最后 token 的 hidden
        base_token: torch.Tensor,        # (num_seqs,), base model 采样的 token
        positions: torch.Tensor,         # (num_seqs,), 当前位置
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """
        从 base model 的输出出发, 用 MTP heads 串行预测未来 k 个 token.
        返回: (draft_tokens, hidden_list)
          draft_tokens[k]: (num_seqs,)
          hidden_list[k]:  (num_seqs, D)
        """
        draft_tokens = []
        hiddens = []

        prev_token = base_token
        prev_hidden = base_hidden

        for head_idx, head in enumerate(self.mtp_heads):
            # 获取当前 token 的 embedding (共享 embed_tokens)
            token_emb = self.embed_tokens(prev_token)  # (num_seqs, D)

            # MTP head forward
            pos = positions + head_idx + 1  # 每个 head 预测下一个位置
            hidden = head(token_emb, prev_hidden, pos)  # (num_seqs, D)

            # 共享 lm_head 计算 logits
            logits = self.base_model.compute_logits(hidden)  # (num_seqs, V)
            token = logits.argmax(dim=-1)  # greedy

            draft_tokens.append(token)
            hiddens.append(hidden)

            prev_token = token
            prev_hidden = hidden

        return draft_tokens, hiddens
