import sys, os
from pathlib import Path
import torch.distributed as dist
import json
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from myvllm.engine.llm_engine import LLMEngine as LLM
from myvllm.sampling_parameters import SamplingParams

config1 = {
    'max_num_sequences': 16,
    'max_num_batched_tokens': 1024,
    'max_cached_blocks': 1024,

    'max_num_batch_tokens': 4096,
    'max_model_length': 128,
    'gpu_memory_utilization': 0.9,

    'block_size': 256,
    'world_size': 1,
    'num_kv_heads':2,
    'rms_norm_epsilon':1e-06,
    'qkv_bias':False,
    'base':10000.0,
    'max_position':32768,
    'max_model_length': 128,
    'gpu_memory_utilization': 0.9,
    'max_num_seqs': 10,
    'num_layers':24,
    'max_position_embeddings': 32768, # should be >= max_model_length, max position index allowed in rotary embedding
    'ffn_bias': False,
    'tie_word_embeddings': True,
}

def main():
    
    parser = argparse.ArgumentParser(description="Qwen2 vLLM 分布式推理")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="模型路径（即 model_name_or_path），指向包含 config.json 和权重的目录，"
             "例如：/data/models/models/Qwen2-0.5B-Instruct",
    )
    parser.add_argument("--temperature", type=float, default=0.6, help="采样温度")
    parser.add_argument("--max-tokens", type=int, default=256, help="最大生成 token 数")
    parser.add_argument("--max-model-length", type=int, default=None,
                        help="最大模型长度（含 prompt），默认从 config.json 读取")
    parser.add_argument("--world-size", type=int, default=1, help="分布式训练的 GPU 数量")
    parser.add_argument("--block-size", type=int, default=256, help="KV Cache 块大小")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9,
                        help="GPU 显存用于 KV Cache 的比例")
    args = parser.parse_args()
    config = json.load(open(args.model+"/config.json"))
    # 合并参数
    config1.update(config)
    config = config1
    config["scale"]=1.0
    config["model_name_or_path"]= args.model
    config["num_heads"]= config["num_attention_heads"]
    config["head_dim"] = config["hidden_size"] // config["num_heads"]
    config["world_size"] = args.world_size
    config["block_size"] = args.block_size
    config["gpu_memory_utilization"] = args.gpu_memory_utilization

    # max_tokens 和 max_model_length 的优先级：命令行 > config.json > 默认值
    config["max_num_batch_tokens"] = args.max_tokens
    config["max_model_length"] = (
        args.max_model_length if args.max_model_length is not None
        else config.get("max_model_length", config.get("max_position_embeddings", 32768))
    )
    print(f"config:{config}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(config=config)
    
    # max_tokens is the max number of generated tokens
    # max_model_length is the max total length including prompt
    # both should be set in SamplingParams and help to determine when to stop generation
    sampling_params = SamplingParams(temperature=0.6, max_tokens=256, max_model_length=128)
    prompts = [
        "你好，介绍一下自己",# * 15,
        "list all prime numbers within 100",# * 15,
        "give me your opinion on the impact of artificial intelligence on society",# * 15,
    ] #* 30
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    outputs = llm.generate(prompts, sampling_params)

    # outputs is a dict with 'text' and 'token_ids' keys
    generated_texts = outputs['text']

    for prompt, output in zip(prompts, generated_texts):
        print("\n")
        print(f"Prompt: {prompt}")
        print(f"Completion: {output}")


if __name__ == "__main__":
    main()
