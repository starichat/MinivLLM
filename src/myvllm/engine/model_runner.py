import math
import torch
import pickle
import torch.distributed as dist
from pathlib import Path
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from myvllm.models.qwen3 import Qwen3ForCausalLM
from myvllm.models.qwen2 import Qwen2ForCausalLM
from myvllm.models.embedding import Qwen2ForEmbedding
from myvllm.models.minicpm import MiniCPMForLayerwiseReranker
from myvllm.models.mtp import MTPForCausalLM

from myvllm.models.llama import LlamaForCausalLM
from myvllm.layers.sampler import SamplerLayer
from myvllm.engine.sequence import Sequence
from myvllm.utils import *

class ModelRunner:
    def __init__(self, config: dict, rank: int, event: Event | list[Event]):
        self.config = config
        self.event = event

        # set distributed config
        self.block_size = config['block_size']
        self.world_size = config['world_size']
        self.enforce_eager = config.get('enforce_eager', False)

        self.rank = rank
        dist.init_process_group('nccl', "tcp://localhost:12345", world_size=config['world_size'], rank=rank)
        torch.cuda.set_device(rank)

        # set model
        # 原来按目录名 match 不再合适 —— BGE 目录名五花八门.
        # 现在按 config.json 里的 model_type + config['task'] 来选模型类.
        path_str = self.config['model_name_or_path']
        model_name = Path(path_str).name
        model_type = config.get('model_type', 'qwen2')
        task = config.get('task', 'generate')

        if model_type == 'qwen2':
            # 所有 Qwen2 系列 (CausalLM / Embedding / Reranker) 共享同一组
            # 架构超参, 唯一区别是顶层的 head.
            qwen2_kwargs = dict(
                vocab_size=config['vocab_size'],
                hidden_size=config['hidden_size'],
                num_heads=config['num_heads'],
                head_dim=config['head_dim'],
                scale=config['scale'],
                num_kv_heads=config['num_kv_heads'],
                rms_norm_epsilon=config['rms_norm_epsilon'],
                qkv_bias=config['qkv_bias'],
                use_qk_norm=config.get('use_qk_norm', False),
                base=config['base'],
                max_position=config['max_position'],
                intermediate_size=config['intermediate_size'],
                ffn_bias=config['ffn_bias'],
                num_layers=config['num_layers'],
                tie_word_embeddings=config['tie_word_embeddings'],
                block_size=self.block_size,
            )
            if task == 'generate':
                self.model = Qwen2ForCausalLM(**qwen2_kwargs)
            elif task == 'embedding':
                self.model = Qwen2ForEmbedding(
                    **qwen2_kwargs,
                    pooling_type=config.get('pooling_type', 'last'),
                    use_dense=config.get('use_dense', False),
                    dense_bias=config.get('dense_bias', False),
                )
            else:
                raise ValueError(f"unsupported task for qwen2: {task!r}")
        elif model_type == 'utu':
            # Youtu-Embedding (tencent/Youtu-Embedding):
            #   架构上近似 Qwen2 (RMSNorm + SiLU + RoPE + no-bias), 复用 Qwen2ForEmbedding.
            #   关键差异: UTU 的 Q/K 投影后恒做 RMSNorm (q_norm / k_norm),
            #   对应 Qwen2 的 use_qk_norm=True.
            #   仅支持 embedding 任务.
            if task not in ('embedding', ):
                raise NotImplementedError(
                    f"utu only supports task='embedding', got {task!r}"
                )
            self.model = Qwen2ForEmbedding(
                vocab_size=config['vocab_size'],
                hidden_size=config['hidden_size'],
                num_heads=config['num_heads'],
                head_dim=config['head_dim'],
                scale=config['scale'],
                num_kv_heads=config['num_kv_heads'],
                rms_norm_epsilon=config['rms_norm_epsilon'],
                qkv_bias=config['qkv_bias'],
                use_qk_norm=True,     # UTU 恒做 Q/K RMSNorm, 不通过 config 控制
                base=config['base'],
                max_position=config['max_position'],
                intermediate_size=config['intermediate_size'],
                ffn_bias=config['ffn_bias'],
                num_layers=config['num_layers'],
                tie_word_embeddings=config['tie_word_embeddings'],
                block_size=self.block_size,
                pooling_type=config.get('pooling_type', 'last'),
                use_dense=config.get('use_dense', False),
                dense_bias=config.get('dense_bias', False),
            )
        elif model_type == 'qwen3':
            # Qwen3 当前仅支持 generate 任务
            if task != 'generate':
                raise NotImplementedError(
                    f"qwen3 only supports task='generate', got {task!r}"
                )
            self.model = Qwen3ForCausalLM(
                vocab_size=config['vocab_size'],
                hidden_size=config['hidden_size'],
                num_heads=config['num_heads'],
                head_dim=config['head_dim'],
                scale=config['scale'],
                num_kv_heads=config['num_kv_heads'],
                rms_norm_epsilon=config['rms_norm_epsilon'],
                qkv_bias=config['qkv_bias'],
                base=config['base'],
                max_position=config['max_position'],
                intermediate_size=config['intermediate_size'],
                ffn_bias=config['ffn_bias'],
                num_layers=config['num_layers'],
                tie_word_embeddings=config['tie_word_embeddings'],
                block_size=self.block_size,
            )
        elif model_type == 'llama':
            if task != 'generate':
                raise NotImplementedError(
                    f"llama only supports task='generate', got {task!r}"
                )
            self.model = LlamaForCausalLM(
                vocab_size=config['vocab_size'],
                hidden_size=config['hidden_size'],
                head_dim=config['head_dim'],
                num_qo_heads=config['num_qo_heads'],
                num_kv_heads=config['num_kv_heads'],
                has_attn_bias=config['has_attn_bias'],
                rms_norm_epsilon=config['rms_norm_epsilon'],
                rope_base=config['rope_base'],
                max_position_embeddings=config['max_position_embeddings'],
                intermediate_size=config['intermediate_size'],
                ffn_bias=config['ffn_bias'],
                num_layers=config['num_layers'],
                block_size=self.block_size,
                tie_word_embeddings=config['tie_word_embeddings'],
            )
        elif model_type == 'minicpm':
            if task != 'layerwise_reranker':
                raise NotImplementedError(
                    f"minicpm only supports task='layerwise_reranker', got {task!r}"
                )
            self.model = MiniCPMForLayerwiseReranker(
                vocab_size=config['vocab_size'],
                hidden_size=config['hidden_size'],
                num_heads=config['num_attention_heads'],
                head_dim=config['hidden_size'] // config['num_attention_heads'],
                num_kv_heads=config.get('num_key_value_heads', config['num_attention_heads']),
                rms_norm_eps=config.get('rms_norm_eps', 1e-5),
                base=config.get('rope_theta', 10000.0),
                max_position=config.get('max_position_embeddings', 2048),
                intermediate_size=config['intermediate_size'],
                num_hidden_layers=config['num_hidden_layers'],
                scale_depth=config.get('scale_depth', 1.4),
                scale_emb=config.get('scale_emb', 12.0),
                dim_model_base=config.get('dim_model_base', 256),
                start_layer=config.get('start_layer', 8),
                block_size=self.block_size,
            )
        else:
            raise ValueError(
                f"Unsupported model_type: {model_type!r} (model_name={model_name!r}, task={task!r})"
            )

        # ===== MTP (Multi-Token Prediction) 包装器 =====
        # 配置项 use_mtp=True 时, 在已有 causal LM 上包装 MTPForCausalLM,
        # 附加 MTP heads 用于模型内投机解码.
        self._mtp_enabled = config.get('use_mtp', False)
        if self._mtp_enabled:
            if task != 'generate':
                raise NotImplementedError(
                    f"MTP only supports task='generate', got {task!r}"
                )
            num_heads = config.get('num_heads', config.get('num_attention_heads'))
            head_dim = config.get('head_dim', config['hidden_size'] // num_heads)
            num_kv_heads = config.get('num_kv_heads', config.get('num_key_value_heads', num_heads))
            self.model = MTPForCausalLM(
                base_model=self.model,
                vocab_size=config['vocab_size'],
                hidden_size=config['hidden_size'],
                num_heads=num_heads,
                head_dim=head_dim,
                num_kv_heads=num_kv_heads,
                intermediate_size=config['intermediate_size'],
                rms_norm_eps=config.get('rms_norm_epsilon', config.get('rms_norm_eps', 1e-6)),
                base=config.get('base', config.get('rope_theta', 10000.0)),
                max_position=config.get('max_position', config.get('max_position_embeddings', 2048)),
                block_size=self.block_size,
                num_mtp_heads=config.get('num_mtp_heads', 2),
            )

        # Load weights in GPU (model moved to GPU before loading weights)
        self.model = self.model.cuda(rank)

        # Load pretrained weights if model_name_or_path is provided
        if config.get('model_name_or_path'):
            from myvllm.utils.loader import load_weights_from_checkpoint
            load_weights_from_checkpoint(self.model, config['model_name_or_path'])

        # Load weights in CPU (move the model to GPU after loading weights)
        # self.model = self.model.cuda(rank)

        self.sampler = SamplerLayer()

        # ===== DSpark: 双 CUDA stream 用于 prefill/decode 并行 =====
        self._dspark_enabled = config.get('use_dspark', False)
        if self._dspark_enabled:
            self.prefill_stream = torch.cuda.Stream(device=rank)
            self.decode_stream = torch.cuda.Stream(device=rank)
        else:
            self.prefill_stream = torch.cuda.current_stream()
            self.decode_stream = torch.cuda.current_stream()

        # Store default dtype before it's needed in allocate_kv_cache
        self.default_dtype = torch.get_default_dtype()

        # Debug flag for first decode step
        self._first_decode = False

        # warm up model so that we know peak memory usage
        self.warmup_model()
        # allocate kv cache
        self.allocate_kv_cache()
        # capture cuda graph for decoding.
        # 仅 generate 任务 (自回归 decode) 需要 CUDA graph; embedding / reranker
        # 是 prefill-only, 不走 decode, 且它们的 forward 依赖 cu_seqlens_k (pooling),
        # 而 graph 捕获阶段不会设置 cu_seqlens, 捕获会触发 AttributeError. 故跳过.
        if not self.enforce_eager and task == 'generate':
            self.capture_cudagraph()
        else:
            # 非 generate 任务不捕获 graph, 但需初始化占位属性,
            # 避免 exit() 中 `del self.graphs / self.graph_vars` 触发 AttributeError.
            self.graphs = {}
            self.graph_vars = {}

        torch.set_default_device(f'cuda:{rank}')
        torch.set_default_dtype(self.default_dtype)

        # IMPORTANT: Set up shared memory and barrier AFTER all model initialization
        # This ensures both ranks complete warmup/allocation before rank 1 enters its event loop
        if self.world_size > 1:
            # Synchronize before setting up shared memory
            dist.barrier()
            if self.rank == 0:
                # Try to clean up existing shared memory first
                try:
                    old_shm = SharedMemory(name='myvllm')
                    old_shm.close()
                    old_shm.unlink()
                except FileNotFoundError:
                    pass  # Doesn't exist, which is fine
                self.shm = SharedMemory(name='myvllm', create=True, size=2**20)
                # Barrier to ensure rank 1 waits until shared memory is created
                dist.barrier()
            else:
                # Wait for rank 0 to create shared memory
                dist.barrier()
                self.shm = SharedMemory(name='myvllm')
                # Don't call self.loop() here - let the spawning code handle it
                # Otherwise we'll be stuck in an infinite loop during __init__

    # only use read when rank != 0
    def read_shm(self):
        assert self.world_size > 1 and self.rank != 0, "read_shm can only be called when world_size > 1 and rank != 0"
        self.event.wait()
        n = int.from_bytes(self.shm.buf[:4], 'little') # read length
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    # only use write when rank == 0
    def write_shm(self, method_name: str, args: tuple):
        assert self.world_size > 1 and self.rank == 0, "write_shm can only be called when world_size > 1 and rank == 0"
        # encode the length first
        # Flatten: (method_name, args) where args is a tuple -> (method_name, *args)
        data = pickle.dumps((method_name, *args))
        n = len(data)
        self.shm.buf[:4] = n.to_bytes(4, 'little')
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    # close shared memory, destroy process group, delete graphs
    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs
            del self.graph_vars
        torch.cuda.synchronize()
        # Check if process group exists before destroying
        if dist.is_initialized():
            dist.destroy_process_group()
    
    # wait to read method and args from shared memory
    # execute the method with args
    # write results back to shared memory
    def loop(self):
        assert self.world_size > 1 and self.rank != 0, "loop can only be called when world_size > 1 and rank != 0"
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args) # Unpack args when calling
            if method_name == 'exit':
                self.exit()
                break

    # will be called by both rank == 0 and rank != 0
    # given method name and args from shared memory
    # execute the method and return results
    def call(self, method_name: str, *args: dict):
        if self.world_size > 1 and self.rank == 0: # will be called in main engine
            self.write_shm(method_name, args)
        method = getattr(self, method_name, None)
        if method:
            return method(*args)
        raise ValueError(f"Unknown method: {method_name}")

    # cleanup memory
    # compute max number of sequence based on max token and max model length
    # run empty sequence to warm up the model
    # clear memory
    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_tokens = self.config['max_num_batch_tokens']
        max_model_length = self.config['max_model_length']
        # batch_size >= 1 so that warmup always runs a real forward pass.
        # When max_model_length > max_num_batch_tokens, an integer-divide of 0
        # would produce an empty batch, making peak-memory stats meaningless and
        # causing allocate_kv_cache to over-allocate blocks (OOM on real decode).
        batch_size = max(1, max_tokens // max_model_length)
        # cap total prefill tokens to max_num_batch_tokens to stay within limits
        prefill_len = min(max_model_length, max_tokens // batch_size)
        seqs = [Sequence(token_ids=[0]*prefill_len, block_size=self.config['block_size']) for _ in range(batch_size)]
        self.run(seqs, is_prefill=True)
        torch.cuda.empty_cache()

    # allocate kv cache memory blocks for model
    def allocate_kv_cache(self):
        # find all available memory
        free_mem, total_mem = torch.cuda.mem_get_info()
        total_free_mem = free_mem * self.config['gpu_memory_utilization']
        peak_mem_usage = torch.cuda.memory_stats()['allocated_bytes.all.peak']
        current_mem_usage = torch.cuda.memory_stats()['allocated_bytes.all.current']
        # reserve some room for peak memory usage during model execution
        available_mem = total_free_mem - (peak_mem_usage - current_mem_usage)
        
        # find parameters to compute kv cache size
        # 兼容不同 config 字段: Qwen2 用 num_layers/num_kv_heads, MiniCPM 用 num_hidden_layers/num_key_value_heads
        num_layers = self.config.get('num_layers', self.config.get('num_hidden_layers'))
        raw_kv_heads = self.config.get('num_kv_heads', self.config.get('num_key_value_heads', self.config.get('num_attention_heads')))
        num_kv_heads = raw_kv_heads // self.world_size
        raw_num_heads = self.config.get('num_heads', self.config.get('num_attention_heads'))
        head_dim = self.config.get('head_dim', self.config['hidden_size'] // raw_num_heads)

        # check whether the current free memory can hold at least one block
        # compute the actual byte required of each block
        block_bytes = self.block_size * 2 * num_layers * num_kv_heads * head_dim * self.default_dtype.itemsize
        num_available_kv_blocks = int(available_mem // block_bytes)
        assert num_available_kv_blocks >= 1, f'Not enough memory to hold at least one block of KV cache on rank {self.rank}'
        
        # Synchronize max_cached_blocks across all ranks.
        # Each rank independently computed num_available_kv_blocks from its own
        # free GPU memory. Ranks may differ slightly: rank-0 carries extra overhead
        # (NCCL buffers, process-group state) so it often has less free memory than
        # workers. Without sync, the scheduler (which runs only on rank-0) would use
        # rank-0's local value and could allocate more blocks than some rank can hold,
        # causing an OOM on that rank during KV cache writes.
        if self.world_size > 1:
            print(f"[Rank {self.rank}] Local max_cached_blocks: {num_available_kv_blocks}")
            per_rank_max_blocks_tensor = torch.tensor(
                num_available_kv_blocks,
                dtype=torch.long,
                device=f'cuda:{self.rank}'
            )
            # all_reduce with MIN: every rank learns the most conservative limit,
            # i.e. the block count that even the most memory-constrained rank can serve.
            # This single agreed-upon value is then stored in config so the Scheduler
            # (initialized afterwards on rank-0) never allocates more blocks than any
            # rank can physically hold.
            dist.all_reduce(per_rank_max_blocks_tensor, op=dist.ReduceOp.MIN)
            self.config['max_cached_blocks'] = per_rank_max_blocks_tensor.item()
        else:
            # Single GPU: no cross-rank sync needed; use the local value directly.
            self.config['max_cached_blocks'] = num_available_kv_blocks
        if self.rank == 0:
            print(f"[Rank 0] Global max_cached_blocks (min): {self.config['max_cached_blocks']}")

        # allocate max possible kv cache for the model, instead for each sequence
        # this is the key for paged attention: one giant KV cache pool, divided into blocks
        # IMPORTANT: Use zeros() instead of empty() to avoid garbage values
        allocated_kv_cache = torch.zeros(2, num_layers, self.config['max_cached_blocks'], self.block_size, num_kv_heads, head_dim, device=f'cuda:{self.rank}')
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, 'k_cache') and hasattr(module, 'v_cache'):
                module.k_cache = allocated_kv_cache[0, layer_id]
                module.v_cache = allocated_kv_cache[1, layer_id]
                layer_id += 1

    # given seqs
    # prepare the data needed for a prefill forward pass
    # taking prefix cache into consideration: 
    # input_ids, positions, cu_seqlens_q/k, slot_mapping (where to write new KV values), block_tables (where to read KV values)
    # cu_seqlens_q = [0, 3, 5, 9]
    #               │  │  │  │
    #               │  │  │  └─ end of seq3 (position 9)
    #               │  │  └──── end of seq2 (position 5)
    #               │  └─────── end of seq1 (position 3)
    #               └────────── start (position 0)
    def prepare_prefill(self, seqs: list[Sequence]) -> torch.Tensor:
        # length: sum of all input_ids after prefix cache
        input_ids = []
        # length: sum of all input_ids after prefix cache
        slot_mappings = []
        # length: num_seqs
        seqlens_q = []
        # length: num_seqs
        seqlens_k = []
        # length: num_seqs + 1
        cu_seqlens_q = [0]
        # length: num_seqs + 1
        cu_seqlens_k = [0]
        # block_tables: num_seqs x num_blocks (padded)
        block_tables = []
        for seq in seqs:
            token_ids = seq.token_ids
            num_cached_tokens = seq.num_cached_tokens
            input_ids.extend(token_ids[num_cached_tokens:])
            seqlens_q.append(len(token_ids) - num_cached_tokens)
            seqlens_k.append(len(token_ids))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlens_q[-1])
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlens_k[-1])
            if seq.block_table:
                for i, block_id in enumerate(seq.block_table[seq.num_cached_blocks:]):
                    if seq.num_cached_blocks + i != seq.num_blocks - 1:
                        slot_mappings.extend(list(range(block_id * self.block_size, (block_id+1) * self.block_size)))
                    else:
                        slot_mappings.extend(list(range(block_id * self.block_size, block_id * self.block_size + seq.last_block_num_tokens)))
        if cu_seqlens_q[-1] < cu_seqlens_k[-1]:
            # pad block_tables
            all_block_tables = [seq.block_table for seq in seqs]
            max_num_blocks = max(len(bt) for bt in all_block_tables)
            for i, seq in enumerate(seqs):
                block_table = seq.block_table + [-1]*(max_num_blocks - len(seq.block_table))
                block_tables.append(block_table)
        input_ids = torch.tensor(input_ids, dtype=torch.long, pin_memory=True).cuda(non_blocking=True)
        slot_mapping_tensor = torch.tensor(slot_mappings, dtype=torch.long, pin_memory=True).cuda(non_blocking=True)

        set_context(
            is_prefill=True,
            cu_seqlens_q=torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True),
            cu_seqlens_k=torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True),
            max_seqlen_q=max(seqlens_q),
            max_seqlen_k=max(seqlens_k),
            slot_mapping=slot_mapping_tensor,
            context_lens=None,
            block_tables=torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True) if block_tables else None,
        )
        return input_ids


    # prepare input data for decoding
    def prepare_decode(self, seqs: list[Sequence]) -> torch.Tensor:
        input_ids = []
        context_lens = []   
        slot_mappings = []  
        block_tables = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            context_lens.append(len(seq))
            slot_mappings.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)
        all_block_tables = [seq.block_table for seq in seqs]
        max_num_blocks = max(len(bt) for bt in all_block_tables)
        for i, seq in enumerate(seqs):
            block_table = seq.block_table + [-1]*(max_num_blocks - len(seq.block_table))
            block_tables.append(block_table)
        input_ids = torch.tensor(input_ids, dtype=torch.long, pin_memory=True).cuda(non_blocking=True)
        set_context(
            is_prefill=False,
            cu_seqlens_q=None,
            cu_seqlens_k=None,
            max_seqlen_q=0,
            max_seqlen_k=0,
            slot_mapping=torch.tensor(slot_mappings, dtype=torch.long, pin_memory=True).cuda(non_blocking=True),
            context_lens=torch.tensor(context_lens, dtype=torch.long, pin_memory=True).cuda(non_blocking=True),
            block_tables=torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True) if block_tables else None,
        )
        return input_ids    

    # prepare the temperature
    def prepare_sample(self, seqs: list[Sequence]) -> None:
        return torch.tensor([seq.temperature for seq in seqs], dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)

    # when prefilling, directly compute model forward + logits
    # when decoding, use cuda graph execution to speed up
    # allocate input_ids, positions, slot_mapping, context_lens, block_tables, outputs
    # into graph_variable, and then replay the graph
    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, is_prefill: bool, task: str = "generate") -> torch.Tensor:
        if is_prefill or self.enforce_eager:
            # For varlen prefill, keep input_ids as 1D (concatenated tokens)
            # Do NOT unsqueeze - flash_attn_varlen_func expects 1D input with cu_seqlens
            hidden_states = self.model(input_ids)
            if task == "generate":
                logits = self.model.compute_logits(hidden_states)
                return logits
            elif task == "embedding":
                # 由 model 层 (e.g. Qwen2ForEmbedding) 提供: 取 pooling 向量并归一化
                return self.model.embed(hidden_states, get_context().cu_seqlens_k)
            elif task in ("reranker", "layerwise_reranker"):
                # 由 model 层 (e.g. MiniCPMForLayerwiseReranker) 提供
                return self.model.rerank(hidden_states, get_context().cu_seqlens_k)
            else:
                raise ValueError(f"Unknown task in run_model: {task}")
        else:
            bs = input_ids.size(0)
            context = get_context()

            # finds smallest captured graph that fits the batch size
            graph = self.graphs[next(bs_ for bs_ in self.graphs.keys() if bs_ >= bs)]
            vars = self.graph_vars
            # copy input data into graph variables
            vars['input_ids'][:bs].copy_(input_ids)
            vars['slot_mapping'][:bs].fill_(-1)
            vars['slot_mapping'][:bs].copy_(context.slot_mapping)
            vars["context_lens"].zero_()
            vars['context_lens'][:bs].copy_(context.context_lens)
            vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            # replay the graph
            graph.replay()
            logits = self.model.compute_logits(vars['outputs'][:bs])

        return logits


    # prepare prefill
    # prepare sample
    # run model
    # sample logits
    # reset context
    def run(self, seqs: list[Sequence], is_prefill: bool) -> torch.Tensor | list[int] | None:
        # 整个 batch 的 task 必须一致 (embedding/reranker 不支持与 generate 混批)
        task = seqs[0].task if seqs else "generate"
        if is_prefill:
            input_ids = self.prepare_prefill(seqs)
        else:
            input_ids = self.prepare_decode(seqs)
        outputs = self.run_model(input_ids, is_prefill, task)
        # only sample when rank == 0 and task == generate
        result = None
        if self.rank == 0:
            if task == "generate":
                result = self.sampler(outputs, self.prepare_sample(seqs))
            else:
                # embedding/reranker: outputs 已经是 pooling 结果 (tensor), 直接返回
                result = outputs
        reset_context()
        return result

    # ===== Lookahead Decoding: speculative verify =====
    @torch.inference_mode()
    def run_speculative_verify(
        self, seq: Sequence, draft_tokens: list[int]
    ) -> tuple[torch.Tensor, list[int]]:
        """投机验证: 一次 prefill 前向, 返回 (logits, draft_tokens)."""
        task = seq.task
        input_ids = self.prepare_prefill([seq])
        outputs = self.run_model(input_ids, is_prefill=True, task=task)
        reset_context()
        return outputs, draft_tokens

    # ===== MTP: 模型内多 token 预测 =====
    @torch.inference_mode()
    def run_mtp_speculative(
        self, seq: Sequence
    ) -> tuple[list[int], torch.Tensor]:
        """
        MTP 投机: 在正常 decode 之后, 用 MTP heads 预测未来 k 个 token,
        再将整组送入 base model 验证.
        返回: (accepted_tokens, final_hidden) — 供引擎追加 token 并更新隐藏状态.
        """
        # 1) 正常 decode — 复用现有路径获取 base hidden + sampled token
        input_ids = self.prepare_decode([seq])
        # 保存隐藏状态前需要前向: 在 run_model decode 路径里 base model 输出 hidden
        # 但对于 MTP, 我们需要 hidden states, 所以强制走 eager 路径
        is_prefill_for_mtp = False
        if self.enforce_eager or not self.graphs:
            hidden_states = self.model(input_ids)
        else:
            bs = 1
            context = get_context()
            graph = self.graphs[next(bs_ for bs_ in self.graphs.keys() if bs_ >= bs)]
            vars = self.graph_vars
            vars['input_ids'][:bs].copy_(input_ids)
            vars['slot_mapping'][:bs].fill_(-1)
            vars['slot_mapping'][:bs].copy_(context.slot_mapping)
            vars['context_lens'].zero_()
            vars['context_lens'][:bs].copy_(context.context_lens)
            vars['block_tables'][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            hidden_states = vars['outputs'][:bs]

        # 计算 base token
        logits_base = self.model.compute_logits(hidden_states)
        base_token = self.sampler(logits_base, torch.tensor([seq.temperature], device=logits_base.device))
        base_token = base_token[0].item()  # scalar

        # 2) MTP draft
        position = seq.num_tokens  # 当前 token 的绝对位置 (0-indexed, 所以新 token 位置 = len)
        draft_tokens, _ = self.model.mtp_draft(
            base_hidden=hidden_states,
            base_token=torch.tensor([base_token], device=hidden_states.device),
            positions=torch.tensor([position], device=hidden_states.device),
        )
        draft_list = [t.item() for t in draft_tokens]

        reset_context()
        return [base_token] + draft_list, hidden_states

    # ===== DSpark: 双 stream 并发执行 prefill + decode =====
    def run_dual_stream(
        self,
        prefill_seqs: list[Sequence],
        decode_seqs: list[Sequence],
    ) -> tuple[list[int] | None, list[int] | None]:
        """
        DSpark 双流调度: 在同一模型上并发送 prefill 和 decode.
        prefill 在 prefill_stream 上运行, decode 在 decode_stream 上运行,
        利用 GPU 的利用率互补 (prefill 算力密集, decode 显存密集).
        """
        task_prefill = prefill_seqs[0].task if prefill_seqs else "generate"
        task_decode = decode_seqs[0].task if decode_seqs else "generate"

        prefill_result = None
        decode_result = None

        # 1) Decode 流: 先启动 (decode 较轻量)
        if decode_seqs:
            with torch.cuda.stream(self.decode_stream):
                dec_input = self.prepare_decode(decode_seqs)
                dec_outputs = self.run_model(dec_input, is_prefill=False, task=task_decode)
                # 暂不采样, 等同步后再处理

        # 2) Prefill 流: 再启动 (prefill 较重)
        if prefill_seqs:
            with torch.cuda.stream(self.prefill_stream):
                pref_input = self.prepare_prefill(prefill_seqs)
                pref_outputs = self.run_model(pref_input, is_prefill=True, task=task_prefill)

        # 3) 同步收集结果
        current_stream = torch.cuda.current_stream()
        if decode_seqs and self.decode_stream != current_stream:
            current_stream.wait_stream(self.decode_stream)
        if prefill_seqs and self.prefill_stream != current_stream:
            current_stream.wait_stream(self.prefill_stream)

        # 4) 对 rank 0 采样
        if self.rank == 0:
            if decode_seqs and task_decode == "generate":
                decode_result = self.sampler(dec_outputs, self.prepare_sample(decode_seqs))
            elif decode_seqs:
                decode_result = dec_outputs
            if prefill_seqs and task_prefill == "generate":
                prefill_result = self.sampler(pref_outputs, self.prepare_sample(prefill_seqs))
            elif prefill_seqs:
                prefill_result = pref_outputs

        reset_context()
        return prefill_result, decode_result

    # capture the CUDA graph:
    # pre-allocation at maximum sizes: allocated onece and reuse for all graphs
    # capture for different common batch sizes: [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
    # with torch.cuda.graph(graph, self.graph_pool):
    #        run model() and exact sequence of CUDA kernels for running self.model() will be captured
    # (later use graph.replay() to run the captured graph)
    @torch.inference_mode()
    def capture_cudagraph(self) -> None:
        max_bs = self.config['max_num_seqs']
        # max_num_blocks must cover the longest sequence the decode graph may ever
        # see. A single scheduled batch can contain `max_num_seqs` sequences, each
        # up to `max_num_batch_tokens / max_num_seqs` tokens long (the scheduler
        # caps per-batch tokens at max_num_batch_tokens). We derive the block count
        # from that real upper bound instead of from `max_model_length` alone, so
        # that sequences longer than one `block_size` (i.e. spanning multiple
        # blocks) are still covered even when max_model_length is not a multiple of
        # block_size. This keeps the paged-attention decode kernel (which reads
        # block_tables[:, :] dynamically) from hitting a too-narrow graph buffer.
        max_seq_len = max(
            self.config.get('max_model_length', self.block_size),
            self.config['max_num_batch_tokens'] // max(1, max_bs),
        )
        max_num_blocks = math.ceil(max_seq_len / self.block_size)
        # for decoding, input is always of shape (batch_size, 1)
        input_ids = torch.zeros(max_bs, dtype=torch.long, device=f'cuda:{self.rank}')
        # for paged attention
        # where to write new KV values in the cache
        slot_mapping = torch.zeros(max_bs, dtype=torch.long, device=f'cuda:{self.rank}')
        # how many tokens each sequence has processed
        context_lens = torch.zeros(max_bs, dtype=torch.long, device=f'cuda:{self.rank}')
        # where to read KV values in the cache
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32, device=f'cuda:{self.rank}')
        # output hidden_states (compute_logits is applied outside the graph)
        outputs = torch.zeros(max_bs, self.config['hidden_size'], device=f'cuda:{self.rank}')

        # graphs to be captured for different batch sizes
        batch_sizes = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        graph_pool = None

        for batch_size in reversed(batch_sizes):
            graph = torch.cuda.CUDAGraph()
            set_context(
                is_prefill=False,
                cu_seqlens_q=None,
                cu_seqlens_k=None,
                max_seqlen_q=0,
                max_seqlen_k=0,
                slot_mapping=slot_mapping[:batch_size],
                context_lens=context_lens[:batch_size],
                block_tables=block_tables[:batch_size],
            )
            outputs[:batch_size] = self.model(input_ids[:batch_size])

            with torch.cuda.graph(graph, graph_pool):
                outputs[:batch_size] = self.model(input_ids[:batch_size])
            # pool() must be called AFTER a successful capture (i.e. outside the
            # `with` block), otherwise it raises "Called CUDAGraph::pool()
            # without a preceding successful capture". The first capture has no
            # pool yet, so we obtain one from it and share it across all later
            # graphs to reuse the same memory pool.
            if graph_pool is None:
                graph_pool = graph.pool()
            # store the captured graph
            self.graphs[batch_size] = graph

            # make sure that the capture is done before resetting and next capture
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )