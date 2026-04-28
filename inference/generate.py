import os
import json
import sys
from argparse import ArgumentParser
from typing import List

import torch
import torch.distributed as dist
from transformers import AutoTokenizer
from safetensors.torch import load_model

from model import Transformer, ModelArgs
current_dir = os.path.dirname(os.path.abspath(__file__))
encoding_dir = os.path.join(current_dir, '../encoding')
sys.path.insert(0, os.path.abspath(encoding_dir))
from encoding_dsv4 import encode_messages, parse_message_from_completion_text


def sample(logits, temperature: float = 1.0):
    """Gumbel-max trick: equivalent to multinomial sampling but faster on GPU,
    since it avoids the GPU-to-CPU sync in torch.multinomial."""
    logits = logits / max(temperature, 1e-5)
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    return probs.div_(torch.empty_like(probs).exponential_(1)).argmax(dim=-1)


@torch.inference_mode()
def generate(
    model: Transformer,
    prompt_tokens: List[List[int]],
    max_new_tokens: int,
    eos_id: int,
    temperature: float = 1.0
) -> List[List[int]]:
    """批量自回归生成.

    这段代码支持"一个 batch 里每个样本 prompt 长度不同"的场景.
    整体思路是:

    1. 先把所有 prompt 放进同一个二维 token buffer.
    2. 第一轮利用最短 prompt 长度做一次 prefill.
    3. 后续每一轮只向前推进一个位置, 进入 decode.
    4. 如果某个样本当前位置本来还属于它自己的 prompt,
       就强制写回真实 token, 而不是采用模型预测值.
    5. 模型内部通过 `start_pos` 和 KV cache 复用历史计算结果.
    """
    # 记录 batch 中每个样本的 prompt 长度.
    prompt_lens = [len(t) for t in prompt_tokens]

    # 最长 prompt 不能超过模型支持的最大上下文长度.
    assert max(prompt_lens) <= model.max_seq_len, f"Prompt length exceeds model maximum sequence length (max_seq_len={model.max_seq_len})"

    # 生成缓冲区的总长度:
    # 最多生成到"最长 prompt + max_new_tokens",
    # 同时不能超过模型最大序列长度.
    total_len = min(model.max_seq_len, max_new_tokens + max(prompt_lens))

    # 统一的 token buffer, 形状是 [batch_size, total_len].
    # 初始填 -1, 表示这个位置还没有 token.
    tokens = torch.full((len(prompt_tokens), total_len), -1, dtype=torch.long)

    # 把每个样本自己的 prompt 拷进去, 都是从第 0 列开始放.
    for i, t in enumerate(prompt_tokens):
        tokens[i, :len(t)] = torch.tensor(t, dtype=torch.long)

    # prev_pos 表示"这次 forward 输入切片的起始绝对位置".
    # 第一次是 0, 表示从序列开头开始做 prefill.
    prev_pos = 0

    # 标记哪些样本已经在"生成阶段"遇到 EOS.
    # 注意: 只有模型新生成出的 EOS 才算结束.
    # prompt 里原本就有的 token 不应触发 finished.
    finished = torch.tensor([False] * len(prompt_tokens))

    # prompt_mask[b, p] = True 表示第 b 个样本的第 p 个位置
    # 本来就属于输入 prompt, 不是模型自由生成出来的.
    prompt_mask = tokens != -1

    # 从"最短 prompt 的长度"开始推进.
    # 因为在此之前, 对所有样本来说这些位置都已经是确定的输入 token,
    # 没必要逐列生成.
    for cur_pos in range(min(prompt_lens), total_len):
        # 核心调用:
        # tokens[:, prev_pos:cur_pos] 表示"这一次新送进模型的 token 切片".
        # 它不是把整段历史反复重算, 而是只输入相对上一轮新增的那一段.
        #
        # prev_pos 表示这段切片在完整序列里的绝对起始位置.
        # 模型内部会用它来:
        # 1. 确定这批 token 对应的 RoPE 位置.
        # 2. 决定 KV cache 应该写到哪里.
        # 3. 区分第一次较长切片的 prefill 和后续通常单 token 的 decode.
        #
        # 举个例子:
        # 假设两个样本的 prompt 长度分别是 5 和 8.
        # 第一次循环时, cur_pos = 5, prev_pos = 0.
        # 此时送入模型的是 tokens[:, 0:5], 表示先处理前 5 列公共上下文.
        # 下一轮时, cur_pos = 6, prev_pos = 5.
        # 此时送入模型的是 tokens[:, 5:6], 表示只增量处理第 5 列这个新位置.
        #
        # 第一次循环通常是 prefill:
        #   输入所有样本共享的 prompt 前缀, 让模型把 KV cache 建起来.
        #
        # 后续循环通常是 decode:
        #   每轮只多处理一个新 token.
        logits = model.forward(tokens[:, prev_pos:cur_pos], prev_pos)

        # 根据 temperature 选择下一个 token:
        # - temperature > 0: 采样
        # - temperature == 0: 贪心
        if temperature > 0:
            next_token = sample(logits, temperature)
        else:
            next_token = logits.argmax(dim=-1)

        # 对于那些当前位置仍属于原始 prompt 的样本,
        # 强制使用真实 prompt token 覆盖模型预测.
        #
        # 这样一个 batch 里就能同时容纳不同长度的 prompt:
        # 短 prompt 的样本已经开始生成,
        # 长 prompt 的样本可能还在继续"灌入"自己的剩余 prompt.
        #
        # 例子:
        # 如果当前 cur_pos = 5, 两个样本的 prompt 长度还是 5 和 8.
        # 那么第 1 个样本在位置 5 已经离开 prompt, 应该使用模型预测.
        # 第 2 个样本在位置 5 还处在自己的 prompt 里, 应该直接使用真实 token.
        next_token = torch.where(prompt_mask[:, cur_pos], tokens[:, cur_pos], next_token)

        # 把当前位置最终确定的 token 写回缓冲区.
        tokens[:, cur_pos] = next_token

        # 只有在"当前位置不属于 prompt 且生成出了 eos_id"时,
        # 才认为该样本已经完成生成.
        finished |= torch.logical_and(~prompt_mask[:, cur_pos], next_token == eos_id)

        # 当前列已经处理完, 下一轮从这里继续往后推进.
        prev_pos = cur_pos

        # 如果整个 batch 都结束了, 就提前退出循环.
        if finished.all():
            break

    # 从统一缓冲区中取出每个样本真正生成出的 completion.
    completion_tokens = []
    for i, toks in enumerate(tokens.tolist()):
        # 去掉前面的 prompt, 只保留新生成部分.
        toks = toks[prompt_lens[i]:prompt_lens[i]+max_new_tokens]

        # 如果中途生成过 EOS, 则在 EOS 前截断.
        if eos_id in toks:
            toks = toks[:toks.index(eos_id)]

        # 最后补一个 EOS, 便于后续 decode / parse 流程统一处理.
        toks.append(eos_id)
        completion_tokens.append(toks)
    return completion_tokens


def main(
    ckpt_path: str,
    config: str,
    input_file: str = "",
    interactive: bool = True,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
) -> None:
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group("nccl")
    global print
    if rank != 0:
        print = lambda *_, **__: None
    torch.cuda.set_device(local_rank)
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")
    torch.set_default_dtype(torch.bfloat16)
    torch.set_num_threads(8)
    torch.manual_seed(33377335)
    with open(config) as f:
        args = ModelArgs(**json.load(f))
    if interactive:
        args.max_batch_size = 1
    print(args)
    with torch.device("cuda"):
        model = Transformer(args)
    tokenizer = AutoTokenizer.from_pretrained(ckpt_path)
    print("load model")
    load_model(model, os.path.join(ckpt_path, f"model{rank}-mp{world_size}.safetensors"), strict=False)
    torch.set_default_device("cuda")
    print("I'm DeepSeek 👋")

    if interactive:
        messages = []
        while True:
            if world_size == 1:
                prompt = input(">>> ")
            elif rank == 0:
                prompt = input(">>> ")
                objects = [prompt]
                dist.broadcast_object_list(objects, 0)
            else:
                objects = [None]
                dist.broadcast_object_list(objects, 0)
                prompt = objects[0]
            if prompt == "/exit":
                break
            elif prompt == "/clear":
                messages.clear()
                continue
            messages.append({"role": "user", "content": prompt})
            prompt_tokens = tokenizer.encode(encode_messages(messages, thinking_mode="chat"))
            completion_tokens = generate(model, [prompt_tokens], max_new_tokens, tokenizer.eos_token_id, temperature)
            completion = tokenizer.decode(completion_tokens[0])
            print(completion)
            messages.append(parse_message_from_completion_text(completion, thinking_mode="chat"))
    else:
        with open(input_file) as f:
            prompts = f.read().split("\n\n")
        prompt_tokens = [tokenizer.encode(encode_messages([{"role": "user", "content": prompt}], thinking_mode="chat")) for prompt in prompts]
        completion_tokens = generate(model, prompt_tokens, max_new_tokens, tokenizer.eos_token_id, temperature)
        completions = tokenizer.batch_decode(completion_tokens)
        for prompt, completion in zip(prompts, completions):
            print("Prompt:", prompt)
            print("Completion:", completion)
            print()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--ckpt-path", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--input-file", type=str, default="")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.6)
    args = parser.parse_args()
    assert args.input_file or args.interactive, "Either input-file or interactive mode must be specified"
    main(args.ckpt_path, args.config, args.input_file, args.interactive, args.max_new_tokens, args.temperature)
