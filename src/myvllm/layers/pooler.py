"""
Pooling 层：从 prefill 之后的 varlen hidden_states 中抽取每条序列的表征向量。

设计要点
--------
- 输入是 varlen 形式的 hidden_states: shape (total_tokens, hidden_size),
  即所有序列被拼成一条 1D 序列, 序列边界由 cu_seqlens 描述
  (cu_seqlens[i]..cu_seqlens[i+1] 是第 i 条序列对应的 token 范围).
- 输出 shape (num_seqs, hidden_size), 每个序列对应一个向量
- 复用 paged attention 阶段在 cu_seqlens_k 里记录的全量序列长度
  (与 LMHead 的 last_token 取法保持一致, 不需要 attention_mask 即可定位)

支持的 pooling 类型
------------------
- "last": 取每条序列的最后一个 token (BGE-llm-embedding 的默认做法)
- "cls" : 取每条序列的第一个 token
- "mean": 在每条序列的 token 维度上做平均
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Pooler(nn.Module):
    """对 varlen 形式的 hidden_states 抽取每个序列的表征向量.

    Args:
        pooling_type: "last" | "cls" | "mean"
    """

    def __init__(self, pooling_type: str = "last") -> None:
        super().__init__()
        if pooling_type not in ("last", "cls", "mean"):
            raise ValueError(
                f"unsupported pooling_type: {pooling_type!r}; "
                "expected one of 'last', 'cls', 'mean'"
            )
        self.pooling_type = pooling_type

    def forward(
        self,
        hidden_states: torch.Tensor,  # (total_tokens, hidden_size)
        cu_seqlens: torch.Tensor,     # (num_seqs + 1,) int32/int64
    ) -> torch.Tensor:                # (num_seqs, hidden_size)
        num_seqs = cu_seqlens.size(0) - 1
        if self.pooling_type == "last":
            # 与 ParallelLMHead 取 last_token 的逻辑完全一致
            # cu_seqlens = [0, 5, 8, 12] -> last_indices = [4, 7, 11]
            last_indices = cu_seqlens[1:] - 1
            return hidden_states[last_indices]
        if self.pooling_type == "cls":
            # 序列起点 = cu_seqlens[:-1]
            first_indices = cu_seqlens[:-1]
            return hidden_states[first_indices]

        # ---- mean pooling ----
        # 整个 batch 上 scatter_add 之后再除以长度, 避免 Python 循环.
        # 由于 varlen 输入没有 padding, 平均范围就是 [start, end).
        hidden_size = hidden_states.size(-1)
        # 每个 token 属于第几条序列
        seq_lens = cu_seqlens[1:] - cu_seqlens[:-1]            # (num_seqs,)
        # repeat_interleave 重建 token -> seq 的映射
        token_to_seq = torch.repeat_interleave(
            torch.arange(num_seqs, device=hidden_states.device),
            seq_lens,
        )
        summed = torch.zeros(
            num_seqs, hidden_size,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        summed.index_add_(0, token_to_seq, hidden_states)
        # 防止 seq_len=0 导致除零 (理论上 prefill 不会有空序列)
        denom = seq_lens.to(hidden_states.dtype).clamp_min(1).unsqueeze(1)
        return summed / denom


if __name__ == "__main__":
    # 简单 smoke test: 3 条长度不同的序列
    h = torch.tensor([
        [1.0, 0.0], [2.0, 0.0], [3.0, 0.0],    # seq0, last=3, mean=2
        [0.0, 4.0], [0.0, 5.0],                 # seq1, last=5, mean=4.5
        [0.0, 0.0],                             # seq2, last=0
    ])
    cu = torch.tensor([0, 3, 5, 6], dtype=torch.int32)

    pooler = Pooler(pooling_type="last")
    print("last:", pooler(h, cu).tolist())  # [[3,0],[0,5],[0,0]]

    pooler = Pooler(pooling_type="cls")
    print("cls :", pooler(h, cu).tolist())  # [[1,0],[0,4],[0,0]]

    pooler = Pooler(pooling_type="mean")
    print("mean:", pooler(h, cu).tolist())  # [[2,0],[0,4.5],[0,0]]
