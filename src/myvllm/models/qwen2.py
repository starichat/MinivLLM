from myvllm.layers import *
import torch 
import torch.nn as nn
import torch.nn.functional as F



class Qwen2Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        num_kv_heads: int | None = None,
        max_position: int = 16384,
        base: float = 1000000.0,
        qkv_bias: bool = False,
        use_qk_norm: bool = False,
        rms_norm_epsilon: float = 1e-6,
        block_size: int = 256,

    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_kv_heads = num_kv_heads
        self.num_kv_groups = num_heads // num_kv_heads
        self.max_position = max_position
        self.total_num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.total_num_heads = num_heads
        self.q_size = head_dim * self.num_heads
        self.kv_size = head_dim * self.num_kv_heads
        self.qkv_bias = qkv_bias
        self.use_qk_norm = use_qk_norm
        # 仅在需要 QK-Norm 时创建 q_norm 和 k_norm，并使用正确的 epsilon
        if self.use_qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=rms_norm_epsilon)
            self.k_norm = RMSNorm(head_dim, eps=rms_norm_epsilon)
        self.head_dim = head_dim if head_dim is not None else hidden_size // num_heads

        
        # # 原生实现
        # self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        # self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        # self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        # # 输出投影无 bias
        # self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.rotary_emb = RotaryEmbedding(
            base=base,
            rotary_embedding=head_dim,
            max_position=self.max_position
        )
        self.attention = Attention(
            self.num_heads,
            head_dim,
            1.0,
            self.num_kv_heads,
            block_size
        )
        # 优化实现 - bias 由 qkv_bias 控制
        self.qkv_projection = QKVColumnParallelLinear(
            input_size=hidden_size,
            head_size=head_dim,
            num_heads=self.total_num_heads,
            num_kv_heads=self.total_num_kv_heads,
            bias=True,
        )
        self.o_proj = RowParallelLinear(
            input_size=head_dim * self.total_num_heads,
            output_size=hidden_size,
            bias=False,
        )
        
    def forward(
        self, 
        x: torch.Tensor,
        positions: torch.Tensor,
        past_kv=None, attn_mask=None
    ) -> torch.Tensor:        
        # GQA 前向传播
        bsz, seq_len = x.shape
        
        # 1. 投影
        qkv = self.qkv_projection(x)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        # 2. 拆分多头 [bsz, heads,s, head_dim]
        if q.dim() == 2:
            # Varlen mode: (total_tokens, q_size) -> (total_tokens, num_heads, head_dim)
            q = q.view(-1, self.num_heads, self.head_dim)
            k = k.view(-1, self.num_kv_heads, self.head_dim)
            v = v.view(-1, self.num_kv_heads, self.head_dim)
        else:
            # Batched mode: (B, N, q_size) -> (B, N, num_heads, head_dim)
            B, N = q.size(0), q.size(1)
            q = q.view(B, N, self.num_heads, self.head_dim)
            k = k.view(B, N, self.num_kv_heads, self.head_dim)
            v = v.view(B, N, self.num_kv_heads, self.head_dim)
        # 3. QK-Norm（由 use_qk_norm 独立控制，而非 qkv_bias）
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        # 3. RoPE
        q, k = self.rotary_emb(positions, q, k) 

        # # 4. attention 算子处理
        # ## 4.0  kv cache 缓存
        # if past_kv is not None:
        #     past_k, past_v = past_kv
        #     k = torch.cat([past_k, k], dim=2)  # 在 seq 维拼接
        #     v = torch.cat([past_v, v], dim=2)
        # new_kv = (k, v)  # 返回更新后的 cache
        # ## 4.1 GQA: 把 2 组 KV 复制成 14 组来匹配 Q
        # k = k.repeat_interleave(self.num_kv_groups, dim=1)  # [b, 14, s, 64]
        # v = v.repeat_interleave(self.num_kv_groups, dim=1)
        # ## 4.2 注意力计算 (scaled dot-product)
        # scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        # if attn_mask is not None:
        #     scores = scores + attn_mask  # 因果 mask
        # attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        # out = torch.matmul(attn, v)  # [b, 14, s, 64]
        # # 5. 输出投影
        # out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        # out = self.o_proj(out)
        # return out, new_kv
        o = self.attention(q, k, v)
        # o shape: (B*N, num_heads, head_dim)     - Per-GPU, different heads per GPU

        # ===== Output Projection (Row Parallel - COMMUNICATION HAPPENS HERE by dist.all_reduce) =====
        o = self.o_proj(o)
        # Input: (B*N, num_heads * head_dim) sharded across GPUs
        # Output: (B*N, hidden_size) REPLICATED on all GPUs (after all_reduce)

        return o
        

class Qwen2MLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        bias: bool = True,
    ):
        super().__init__()
        self.gate_up = MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[intermediate_size] * 2,
            bias=bias,
        )
        self.activation = SiluAndMul()
        # self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=hidden_size,
            bias=bias,
        )
    
    def forward(self, x):
        x = self.down_proj(self.activation(self.gate_up(x)))
        return x
    


class Qwen2DecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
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
        block_size: int = 256,
    ):
        super().__init__()
        self.num_layers = num_layers
        # 0. LayerNorm - 传入 rms_norm_epsilon
        gamma = torch.ones(hidden_size)
        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_epsilon) # 后面进行计算时需要额外做残差链接
        # 1. !!!attention 层!!!
        self.self_attn = Qwen2Attention(
            hidden_size=hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
            max_position=max_position,
            base=base,
            qkv_bias=qkv_bias,
            use_qk_norm=use_qk_norm,
            rms_norm_epsilon=rms_norm_epsilon,
            block_size=block_size,
            )
        
        # 2. LayerNorm
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_epsilon) # 后面也要做残差连接
        # 3. MLP
        self.mlp = Qwen2MLP(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            bias=ffn_bias,
        )
    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        # 0. 输入层归一化&&做残差链接

        if residual is not None:
            x, residual = self.input_layernorm(x, residual)
        else:
            residual = x  # Save BEFORE normalization
            x = self.input_layernorm(x)
        # 这段代码还需要再理解一下？？？
        from myvllm.utils import get_context
        context = get_context()
        if context.is_prefill and context.cu_seqlens_q is not None:
            # For batched prefill, create positions that restart at 0 for each sequence
            positions = []
            cu_seqlens = context.cu_seqlens_q.cpu().tolist()
            for i in range(len(cu_seqlens) - 1):
                seq_len = cu_seqlens[i+1] - cu_seqlens[i]
                positions.extend(range(seq_len))
            positions = torch.tensor(positions, dtype=torch.long, device=x.device)
        elif context.is_prefill:
            # For single sequence prefill, use sequential positions
            positions = torch.arange(x.size(0), device=x.device)
        else:
            # For decode, use context_lens - 1 as positions (current position for each sequence)
            positions = context.context_lens - 1
            
        # 1. attn 
        x = self.self_attn(x, positions=positions)
        # 后处理归一化&&残差连接
        x, residual = self.post_attention_layernorm(x, residual)
        # 3. MLP
        x = self.mlp(x)
        return x, residual


class Qwen2Model(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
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
        block_size: int = 256,
    ):
        super().__init__()
        # embedding 
        self.embed_tokens = VocabParallelEmbedding(vocab_size, hidden_size)
        # block
        self.layers = nn.ModuleList(
            Qwen2DecoderLayer(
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
                block_size=block_size,   
            )
            for _ in range(num_layers)
        )
        gamma = torch.ones(hidden_size)

        self.norm = RMSNorm(hidden_size, eps=rms_norm_epsilon)
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            x, residual = layer(x, residual)
        x, _ = self.norm(x, residual)
        return x    

## Model class
class Qwen2ForCausalLM(nn.Module):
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
    ):
        super().__init__()
        ## 定义model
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
        ## 定义lm_head
        self.lm_head = ParallelLMHead(
            num_embeddings=vocab_size,
            embedding_dim=hidden_size,
        )
        if tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.model(input_ids)
        return x 

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(hidden_states)
        return logits
        
        

if __name__ == "__main__":
    model = Qwen2ForCausalLM(
        vocab_size=50257,
        hidden_size=768,
        num_heads=12,
        head_dim=64,
        intermediate_size=3072,
        num_layers=2,
    )
    input_ids = torch.randint(0, 50257, (2, 16)).cuda()
    output = model(input_ids)
    