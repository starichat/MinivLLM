import atexit
import torch.distributed as dist
import time
import torch.multiprocessing as mp

from myvllm.engine.sequence import Sequence, SequenceStatus
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.model_runner import ModelRunner
from myvllm.sampling_parameters import SamplingParams
from transformers import AutoTokenizer


def worker_process(config, rank, event):
    """Worker process function that initializes ModelRunner and enters loop."""
    # FIRST print before any other code
    import sys
    import os
    sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)  # Line buffering
    sys.stderr = os.fdopen(sys.stderr.fileno(), 'w', buffering=1)

    model_runner = ModelRunner(config, rank, event)
    model_runner.loop()


class LLMEngine:
    def __init__(self, config: dict):
        self.config = config
        world_size = config.get("world_size", 1)
        ctx = mp.get_context("spawn")
        self.processes = []
        self.events = []
        for i in range(1, world_size):
            event = ctx.Event()
            process = ctx.Process(target=worker_process, args=(config, i, event))
            self.events.append(event)
            self.processes.append(process)
            process.start()
        # start the engine only on the master thread with rank = 0
        self.model_runner = ModelRunner(config, rank=0, event=self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.get("model_name_or_path", "gpt2"))
        
        # scheduler needs to init after model_runner: when world_size > 1,
        # ModelRunner.__init__ calls dist.init_process_group() which is a
        # collective barrier — rank-0 blocks until all worker ranks have joined.
        # The scheduler should only be created after that rendezvous completes.
        # When world_size == 1 there is no barrier and no real dependency.
        self.scheduler = Scheduler(
            max_num_sequences=config.get("max_num_sequences", 16),
            max_num_batched_tokens=config.get("max_num_batched_tokens", 1024),
            max_cached_blocks=config.get("max_cached_blocks", 1024),
            block_size=config.get("block_size", 256),
            eos=config.get("eos", 50256)
        )

        atexit.register(self.exit)


    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for process in self.processes:
            process.join()

    # call scheduler to schedule the next batch
    # return scheduled sequences and whether it is for prefilling
    # call model_runner.run() to run the model
    # call postprocessor to process the outputs and update sequences and update block manager
    def step(self) -> tuple[list, bool]:
        # ===== DSpark: 双 stream 并发调度 =====
        if self.config.get('use_dspark', False):
            return self._step_dspark()

        scheduled_sequences, is_prefill = self.scheduler.schedule()
        if not scheduled_sequences:
            return [], is_prefill
        task = scheduled_sequences[0].task
        # run the model
        outputs = self.model_runner.call("run", scheduled_sequences, is_prefill)
        # Move outputs to CPU and convert them to a list.
        # For generate: outputs is a list[int] (sampled token per seq).
        # For embedding/reranker: outputs is a tensor of pooling results
        #   (shape (num_seqs, D) or (num_seqs,)), tolist() yields a nested list.
        if outputs is not None and task != "generate":
            outputs = outputs.cpu().tolist()
        # postprocess the outputs
        self.scheduler.postprocess(scheduled_sequences, outputs)

        if task == "generate":
            outputs = [(seq.seq_id, seq.completion_token_ids) for seq in scheduled_sequences if seq.is_finished]
        else:
            # embedding/reranker: 返回 (seq_id, seq.output) 配对
            outputs = [(seq.seq_id, seq.output) for seq in scheduled_sequences if seq.is_finished]
        num_processed_tokens = sum(len(seq) for seq in scheduled_sequences) if is_prefill else len(scheduled_sequences)

        return outputs, num_processed_tokens, is_prefill

    def _step_dspark(self) -> tuple[list, bool]:
        """DSpark 双流调度: 并发执行 prefill 和 decode."""
        prefill_seqs, decode_seqs = self.scheduler.schedule_dual()
        if not prefill_seqs and not decode_seqs:
            return [], False

        all_seqs = prefill_seqs + decode_seqs
        outputs_p, outputs_d = self.model_runner.call(
            "run_dual_stream", prefill_seqs, decode_seqs
        )

        # 后处理 prefill
        if prefill_seqs and outputs_p is not None:
            task_p = prefill_seqs[0].task
            if task_p != "generate":
                outputs_p = outputs_p.cpu().tolist()
            self.scheduler.postprocess(prefill_seqs, outputs_p)

        # 后处理 decode
        if decode_seqs and outputs_d is not None:
            task_d = decode_seqs[0].task
            if task_d != "generate":
                outputs_d = outputs_d.cpu().tolist()
            self.scheduler.postprocess(decode_seqs, outputs_d)

        # 收集结果
        result = []
        for seq in all_seqs:
            if seq.is_finished:
                if seq.task == "generate":
                    result.append((seq.seq_id, seq.completion_token_ids))
                else:
                    result.append((seq.seq_id, seq.output))

        is_prefill = len(prefill_seqs) > 0
        num_tokens = sum(len(s) for s in prefill_seqs) + len(decode_seqs)
        return result, num_tokens, is_prefill


    # add prompt string to the waiting queue by first transforming it to Sequence object
    def add_prompt(self, prompt: str, sampling_params: SamplingParams) -> None:
        self.scheduler.add_sequence(Sequence(token_ids=self.tokenizer.encode(prompt), block_size=self.config['block_size'],sampling_params=sampling_params))

    # given a list of prompts
    # add_prompt for each prompt
    # call step until all sequences are finished
    # return the generated texts
    def generate(self, prompts: list[str], sampling_params: SamplingParams) -> list[str]:
        for prompt in prompts:
            self.add_prompt(prompt, sampling_params)
        generated_tokens = {}

        lookahead_enabled = getattr(sampling_params, "lookahead_enabled", False)
        mtp_enabled = self.config.get('use_mtp', False)

        while not self.scheduler.is_finished():
            start_t = time.time()
            outputs, num_processed_tokens, is_prefill = self.step()
            end_t = time.time()
            running_time = end_t - start_t + 1e-10
            if is_prefill:
                print(num_processed_tokens, 'number of processed tokens', num_processed_tokens/running_time, "tokens/sec during prefilling")
            else:
                print(num_processed_tokens, 'number of processed tokens', num_processed_tokens/running_time, "tokens/sec during decoding")
            generated_tokens.update({seq_id: tokens for seq_id, tokens in outputs})

            # ===== 投机解码: MTP 优先, Lookahead 其次 =====
            if mtp_enabled:
                for seq in list(self.scheduler.running):
                    self._try_mtp_speculation(seq, sampling_params)
            elif lookahead_enabled:
                for seq in list(self.scheduler.running):
                    self._try_lookahead_speculation(seq, sampling_params)

        generated_tokens = [generated_tokens[seq_id] for seq_id in sorted(generated_tokens.keys())]
        output = {'text': [self.tokenizer.decode(tokens) for tokens in generated_tokens], 'token_ids': generated_tokens}
        return output

    # ===== MTP (Multi-Token Prediction) helpers =====
    def _try_mtp_speculation(self, seq: Sequence, sampling_params: SamplingParams) -> None:
        """MTP 模型内投机解码: 在正常 decode 后, MTP heads 预测未来 token 并验证."""
        # 1) 记录原始状态
        orig_num_tokens = seq.num_tokens
        orig_block_table = list(seq.block_table)
        orig_num_cached = seq.num_cached_tokens

        # 2) MTP draft — 返回 base_token + draft_tokens
        try:
            all_tokens, base_hidden = self.model_runner.call(
                "run_mtp_speculative", seq
            )
        except Exception:
            return

        # all_tokens[0] 是 base model token (已被 scheduler.postprocess 追加过),
        # all_tokens[1:] 是 MTP 推测的未来 token
        draft = all_tokens[1:]
        if not draft:
            return

        # 3) 扩展 seq 并分配 block
        seq.token_ids.extend(draft)
        seq.num_tokens = len(seq.token_ids)
        seq.num_cached_tokens = 0

        extra_blocks = 0
        try:
            extra_blocks = self.scheduler.block_manager.allocate_extra_blocks(seq, len(draft))
        except RuntimeError:
            self._rollback_seq_state(seq, orig_num_tokens, orig_block_table, orig_num_cached)
            return

        # 4) 验证 prefill
        try:
            logits, _ = self.model_runner.call("run_speculative_verify", seq, draft)
        except Exception:
            self.scheduler.block_manager.deallocate_extra_blocks(seq, extra_blocks)
            self._rollback_seq_state(seq, orig_num_tokens, orig_block_table, orig_num_cached)
            return

        # 5) 逐位验证
        accepted = 0
        for j in range(len(draft)):
            pred_pos = orig_num_tokens - 1 + j
            if pred_pos >= logits.size(0):
                break
            predicted = logits[pred_pos].argmax().item()
            if predicted == draft[j]:
                accepted += 1
            else:
                seq.token_ids[orig_num_tokens + j] = predicted
                accepted += 1
                break

        # 6) 截断 & 清理
        final_len = orig_num_tokens + accepted
        rejected = len(draft) - accepted
        if rejected > 0:
            old_total = orig_num_tokens + len(draft)
            seq.num_tokens = old_total
            old_blocks = seq.num_blocks
            seq.num_tokens = final_len
            new_blocks = seq.num_blocks
            blocks_to_free = old_blocks - new_blocks
            if blocks_to_free > 0:
                self.scheduler.block_manager.deallocate_extra_blocks(seq, blocks_to_free)

        seq.token_ids = seq.token_ids[:final_len]
        seq.num_tokens = final_len
        seq.last_token = seq.token_ids[-1]
        seq.num_cached_tokens = 0

        # 7) 停止条件
        for _ in range(accepted):
            if seq.num_completion_tokens >= seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.scheduler.block_manager.deallocate(seq)
                if seq in self.scheduler.running:
                    self.scheduler.running.remove(seq)
                break
            if seq.max_model_length is not None and seq.num_tokens >= seq.max_model_length:
                seq.status = SequenceStatus.FINISHED
                self.scheduler.block_manager.deallocate(seq)
                if seq in self.scheduler.running:
                    self.scheduler.running.remove(seq)
                break

    def _rollback_seq_state(self, seq, orig_num_tokens, orig_block_table, orig_num_cached):
        """回滚 sequence 到原始状态."""
        seq.token_ids = seq.token_ids[:orig_num_tokens]
        seq.num_tokens = orig_num_tokens
        seq.block_table = orig_block_table
        seq.num_cached_tokens = orig_num_cached
        seq.last_token = seq.token_ids[-1] if seq.token_ids else None

    # ===== Lookahead Decoding helpers =====
    def _lookahead_draft(
        self, token_ids: list[int], ngram_max: int = 4, draft_max: int = 5
    ) -> list[int]:
        """在 token_ids 中搜索 n-gram 重复模式, 返回后续 draft token 列表."""
        if len(token_ids) < 2 * ngram_max:
            return []
        for n in range(ngram_max, 1, -1):
            if len(token_ids) < 2 * n:
                continue
            suffix = tuple(token_ids[-n:])
            # 在历史中搜索 (排除最后 n 个, 即自身)
            search_end = len(token_ids) - n
            for i in range(search_end - n + 1):
                if tuple(token_ids[i : i + n]) == suffix:
                    draft = token_ids[i + n : i + n + draft_max]
                    if draft:
                        return draft
        return []

    def _try_lookahead_speculation(self, seq: Sequence, sampling_params: SamplingParams) -> None:
        """对单个 sequence 执行 lookahead 投机解码."""
        # 1) 搜索 draft
        draft = self._lookahead_draft(seq.token_ids)
        if not draft:
            return

        # 2) 记录原始状态 (回滚用)
        orig_num_tokens = seq.num_tokens
        orig_block_table = list(seq.block_table)
        orig_num_cached = seq.num_cached_tokens

        # 3) 扩展 token_ids 并分配 block
        seq.token_ids.extend(draft)
        seq.num_tokens = len(seq.token_ids)
        # 将 num_cached 设为 0, 让 prefill 重新计算所有 token 的 KV
        seq.num_cached_tokens = 0

        extra_blocks = 0
        try:
            extra_blocks = self.scheduler.block_manager.allocate_extra_blocks(
                seq, len(draft)
            )
        except RuntimeError:
            # 没有空闲 block, 回滚
            seq.token_ids = seq.token_ids[:orig_num_tokens]
            seq.num_tokens = orig_num_tokens
            seq.num_cached_tokens = orig_num_cached
            return

        # 4) 投机验证前向 — 重计算前缀 + draft, 返回 logits
        try:
            logits, _ = self.model_runner.call(
                "run_speculative_verify", seq, draft
            )
        except Exception:
            # 前向失败, 回滚
            self.scheduler.block_manager.deallocate_extra_blocks(seq, extra_blocks)
            seq.token_ids = seq.token_ids[:orig_num_tokens]
            seq.num_tokens = orig_num_tokens
            seq.block_table = orig_block_table
            seq.num_cached_tokens = orig_num_cached
            return

        # 5) 逐位验证 draft token
        accepted = 0
        for j in range(len(draft)):
            # 位置 orig_num_tokens - 1 + j 的 logits 预测位置 orig_num_tokens + j 的 token
            pred_pos = orig_num_tokens - 1 + j
            if pred_pos >= logits.size(0):
                break
            predicted = logits[pred_pos].argmax().item()
            if predicted == draft[j]:
                accepted += 1
            else:
                # 不匹配: 用预测 token 替换 draft[j], 停止
                seq.token_ids[orig_num_tokens + j] = predicted
                accepted += 1
                break

        # 6) 截断序列到接受的 token 数
        final_len = orig_num_tokens + accepted
        rejected = len(draft) - accepted

        # 释放被拒绝的 token 占用的 block (如果有的话)
        if rejected > 0:
            # 计算需要释放多少额外的 block
            old_total = orig_num_tokens + len(draft)
            new_total = final_len
            seq.num_tokens = old_total
            old_blocks = seq.num_blocks
            seq.num_tokens = new_total
            new_blocks = seq.num_blocks
            # 释放多余的 block
            blocks_to_free = old_blocks - new_blocks
            if blocks_to_free > 0:
                self.scheduler.block_manager.deallocate_extra_blocks(seq, blocks_to_free)
                extra_blocks -= blocks_to_free

        # 截断 token_ids
        seq.token_ids = seq.token_ids[:final_len]
        seq.num_tokens = final_len
        seq.last_token = seq.token_ids[-1]
        # 恢复 num_cached_tokens (prefill 已将所有 KV 写入 cache)
        seq.num_cached_tokens = 0  # prefill 写入时未使用 prefix cache

        # 7) 检查停止条件
        for _ in range(accepted):
            completion = seq.num_completion_tokens
            if seq.num_completion_tokens >= seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.scheduler.block_manager.deallocate(seq)
                if seq in self.scheduler.running:
                    self.scheduler.running.remove(seq)
                break
            if seq.max_model_length is not None and seq.num_tokens >= seq.max_model_length:
                seq.status = SequenceStatus.FINISHED
                self.scheduler.block_manager.deallocate(seq)
                if seq in self.scheduler.running:
                    self.scheduler.running.remove(seq)
                break

    # ===== embedding / reranker 接口 =====
    # 内部公共循环: 把一批文本作为非 generate 任务加入队列, step 到全部结束, 收集 seq.output
    def _run_representation(self, texts: list[str], sampling_params: SamplingParams) -> list:
        for text in texts:
            self.add_prompt(text, sampling_params)
        results = {}
        while not self.scheduler.is_finished():
            outputs, _, _ = self.step()
            results.update({seq_id: out for seq_id, out in outputs})
        # 按入队顺序 (seq_id 升序) 返回
        return [results[seq_id] for seq_id in sorted(results.keys())]

    # embedding: 返回每个文本的向量 (list[list[float]])
    def embed(self, texts: list[str], sampling_params: SamplingParams | None = None) -> list[list[float]]:
        if sampling_params is None:
            sampling_params = SamplingParams(task="embedding")
        else:
            assert sampling_params.task == "embedding", "embed() requires task='embedding'"
        return self._run_representation(texts, sampling_params)

    # reranker: 给定 query 与一批 passages, 返回每个 (query, passage) 对的分数 (list[float])
    def rerank(self, query: str, passages: list[str], sampling_params: SamplingParams | None = None) -> list[float]:
        if sampling_params is None:
            sampling_params = SamplingParams(task="reranker")
        else:
            assert sampling_params.task in ("reranker", "layerwise_reranker"), \
                f"rerank() requires task='reranker' or 'layerwise_reranker', got {sampling_params.task!r}"
        # 把 query 与每个 passage 拼成一条文本 (具体拼接格式由 tokenizer/模型约定)
        texts = [f"{query} [SEP] {passage}" for passage in passages]
        scores = self._run_representation(texts, sampling_params)
        # scores 可能是 [[s]] 或 [s]; 统一压成标量列表
        return [s[0] if isinstance(s, list) and len(s) == 1 else s for s in scores]
