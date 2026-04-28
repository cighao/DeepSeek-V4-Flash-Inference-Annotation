import math
from dataclasses import dataclass
from typing import Tuple, Optional, Literal
from functools import lru_cache
from contextlib import contextmanager

import torch
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from kernel import act_quant, fp4_act_quant, fp8_gemm, fp4_gemm, sparse_attn, hc_split_sinkhorn


world_size = 1
rank = 0
block_size = 128
fp4_block_size = 32
default_dtype = torch.bfloat16
scale_fmt = None
scale_dtype = torch.float32


@contextmanager
def set_dtype(dtype):
    """Temporarily override torch default dtype, restoring it on exit (even if an exception occurs)."""
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)

@dataclass
class ModelArgs:
    """Model hyperparameters. Field names match the config JSON keys."""
    max_batch_size: int = 4
    max_seq_len: int = 4096
    dtype: Literal["bf16", "fp8"] = "fp8"
    scale_fmt: Literal[None, "ue8m0"] = "ue8m0"
    expert_dtype: Literal[None, "fp4"] = None
    scale_dtype: Literal["fp32", "fp8"] = "fp8"
    vocab_size: int = 129280
    dim: int = 4096
    moe_inter_dim: int = 4096
    n_layers: int = 7
    n_hash_layers: int = 0
    n_mtp_layers: int = 1
    n_heads: int = 64
    # moe
    n_routed_experts: int = 8
    n_shared_experts: int = 1
    n_activated_experts: int = 2
    score_func: Literal["softmax", "sigmoid", "sqrtsoftplus"] = "sqrtsoftplus"
    route_scale: float = 1.
    swiglu_limit: float = 0.
    # mqa
    q_lora_rank: int = 1024
    head_dim: int = 512
    rope_head_dim: int = 64
    norm_eps: float = 1e-6
    o_groups: int = 8
    o_lora_rank: int = 1024
    window_size: int = 128
    compress_ratios: Tuple[int] = (0, 0, 4, 128, 4, 128, 4, 0)
    # yarn
    compress_rope_theta: float = 40000.0
    original_seq_len: int = 0
    rope_theta: float = 10000.0
    rope_factor: float = 40
    beta_fast: int = 32
    beta_slow: int = 1
    # index
    index_n_heads: int = 64
    index_head_dim: int = 128
    index_topk: int = 512
    # hc
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6


class ParallelEmbedding(nn.Module):
    """Embedding sharded along the vocab dimension. Each rank holds vocab_size // world_size rows.
    Out-of-range indices are zero-masked before all_reduce to combine partial embeddings."""
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        assert vocab_size % world_size == 0, f"Vocabulary size must be divisible by world size (world_size={world_size})"
        self.part_vocab_size = (vocab_size // world_size)
        self.vocab_start_idx = rank * self.part_vocab_size
        self.vocab_end_idx = self.vocab_start_idx + self.part_vocab_size
        self.weight = nn.Parameter(torch.empty(self.part_vocab_size, self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if world_size > 1:
            mask = (x < self.vocab_start_idx) | (x >= self.vocab_end_idx)
            x = x - self.vocab_start_idx
            x[mask] = 0
        y = F.embedding(x, self.weight)
        if world_size > 1:
            y[mask] = 0
            dist.all_reduce(y)
        return y


def linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Dispatches to fp4_gemm / fp8_gemm / F.linear based on weight dtype.
    For quantized weights, x is first quantized to FP8 via act_quant."""
    assert bias is None

    if weight.dtype == torch.float4_e2m1fn_x2:
        x, s = act_quant(x, block_size, scale_fmt, scale_dtype)
        return fp4_gemm(x, s, weight, weight.scale, scale_dtype)
    elif weight.dtype == torch.float8_e4m3fn:
        x, s = act_quant(x, block_size, scale_fmt, scale_dtype)
        return fp8_gemm(x, s, weight, weight.scale, scale_dtype)
    else:
        return F.linear(x, weight)


class Linear(nn.Module):
    """Linear layer supporting BF16, FP8, and FP4 weight formats with per-block scaling."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype = None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        dtype = dtype or default_dtype
        if dtype == torch.float4_e2m1fn_x2:
            # FP4: weight is [out, in//2] in float4_e2m1fn_x2, logically [out, in] in fp4
            # Scale is [out, in//32] in float8_e8m0fnu (1 scale per 32 fp4 elements along K)
            self.weight = nn.Parameter(torch.empty(out_features, in_features // 2, dtype=torch.float4_e2m1fn_x2))
            scale_out_features = out_features
            scale_in_features = in_features // fp4_block_size
            self.weight.scale = self.scale = nn.Parameter(torch.empty(scale_out_features, scale_in_features, dtype=torch.float8_e8m0fnu))
        elif dtype == torch.float8_e4m3fn:
            self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype))
            scale_out_features = (out_features + block_size - 1) // block_size
            scale_in_features = (in_features + block_size - 1) // block_size
            self.weight.scale = self.scale = nn.Parameter(torch.empty(scale_out_features, scale_in_features, dtype=torch.float8_e8m0fnu))
        else:
            self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype))
            self.register_parameter("scale", None)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear(x, self.weight, self.bias)


class ColumnParallelLinear(Linear):
    """Shards output dim across TP ranks. No all-reduce needed on output."""
    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype = None):
        assert out_features % world_size == 0, f"Output features must be divisible by world size (world_size={world_size})"
        self.part_out_features = out_features // world_size
        super().__init__(in_features, self.part_out_features, bias, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear(x, self.weight, self.bias)


class RowParallelLinear(Linear):
    """Shards input dim across TP ranks. All-reduce on output to sum partial results."""
    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype = None):
        assert in_features % world_size == 0, f"Input features must be divisible by world size (world_size={world_size})"
        self.part_in_features = in_features // world_size
        super().__init__(self.part_in_features, out_features, bias, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = linear(x, self.weight, None)
        if world_size > 1:
            y = y.float()
            dist.all_reduce(y)
        if self.bias is not None:
            y += self.bias
        return y.type_as(x)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        # rmsnorm in the checkpoint is stored in bf16, while the parameter here is stored in fp32 for convenient.
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor):
        dtype = x.dtype
        x = x.float()
        var = x.square().mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return (self.weight * x).to(dtype)


@lru_cache(2)
def precompute_freqs_cis(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow) -> torch.Tensor:
    """Precomputes complex exponentials for rotary embeddings with YaRN scaling.
    When original_seq_len > 0, applies frequency interpolation with a smooth
    linear ramp between beta_fast and beta_slow correction ranges."""

    def find_correction_dim(num_rotations, dim, base, max_seq_len):
        return dim * math.log(max_seq_len / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

    def find_correction_range(low_rot, high_rot, dim, base, max_seq_len):
        low = math.floor(find_correction_dim(low_rot, dim, base, max_seq_len))
        high = math.ceil(find_correction_dim(high_rot, dim, base, max_seq_len))
        return max(low, 0), min(high, dim-1)

    def linear_ramp_factor(min, max, dim):
        if min == max:
            max += 0.001
        linear_func = (torch.arange(dim, dtype=torch.float32) - min) / (max - min)
        ramp_func = torch.clamp(linear_func, 0, 1)
        return ramp_func

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        low, high = find_correction_range(beta_fast, beta_slow, dim, base, original_seq_len)
        smooth = 1 - linear_ramp_factor(low, high, dim // 2)
        freqs = freqs / factor * (1 - smooth) + freqs * smooth

    t = torch.arange(seqlen)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Applies rotary positional embeddings in-place. Uses conjugate for inverse (de-rotation)."""
    y = x
    x = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    if x.ndim == 3:
        freqs_cis = freqs_cis.view(1, x.size(1), x.size(-1))
    else:
        freqs_cis = freqs_cis.view(1, x.size(1), 1, x.size(-1))
    x = torch.view_as_real(x * freqs_cis).flatten(-2)
    y.copy_(x)
    return y


def rotate_activation(x: torch.Tensor) -> torch.Tensor:
    """Applies randomized Hadamard rotation to spread information across dims before FP8 quant."""
    assert x.dtype == torch.bfloat16
    from fast_hadamard_transform import hadamard_transform
    return hadamard_transform(x, scale=x.size(-1) ** -0.5)


@lru_cache(1)
def get_window_topk_idxs(window_size: int, bsz: int, seqlen: int, start_pos: int):
    """生成 sparse_attn 访问滑动窗口 KV 的索引.

    这里的 topk_idxs 对窗口 KV 来说不是 learned top-k, 而是按 sliding window
    规则生成"当前 token 可以看哪些 cache 位置". 无效位置用 -1 表示, kernel
    里会跳过这些位置.

    返回形状:
    - prefill(start_pos=0): [batch,seqlen,window_size], 每个 token 一行 causal window.
    - decode(start_pos>0): [batch,1,window_size], 当前新 token 的窗口索引.
    """
    if start_pos >= window_size - 1:
        # decode 且已经填满窗口: kv_cache 的前 window_size 个位置按环形缓冲复用.
        # 例如 window_size=8, 原始 start_pos=10, start_pos%8=2,
        # 最近窗口在 cache 中的顺序是 [3,4,5,6,7,0,1,2].
        start_pos %= window_size
        # 当前 token 写在环形 cache 的 start_pos 位置. 窗口已满时,
        # start_pos 的下一个位置是最老的有效 KV, start_pos 自己是最新 KV.
        # 所以读取顺序是 [start_pos+1, ..., window_size-1] 再接 [0, ..., start_pos].
        # 例如 window_size=8, 原始 start_pos=10 -> 环形位置 2, 读取 [3,4,5,6,7,0,1,2].
        matrix = torch.cat([torch.arange(start_pos + 1, window_size),  torch.arange(0, start_pos + 1)], dim=0)
    elif start_pos > 0:
        # decode 但还没填满窗口: 只有 [0,start_pos] 是有效 KV,
        # 剩余窗口位置还没有写入过, 用 -1 padding.
        # 例如 window_size=8,start_pos=3 -> [0,1,2,3,-1,-1,-1,-1].
        matrix = F.pad(torch.arange(start_pos + 1), (0, window_size - start_pos - 1), value=-1)
    else:
        # prefill: 一次处理 seqlen 个 token, 为每个 token 生成自己的 causal window.
        # 例如 window_size=4,seqlen=6 时大致是:
        # token0 [0,-1,-1,-1], token1 [0,1,-1,-1],
        # token4 [1,2,3,4], token5 [2,3,4,5].
        base = torch.arange(seqlen).unsqueeze(1)
        matrix = (base - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size))
        matrix = torch.where(matrix > base, -1, matrix)
    # matrix 存的是传给 sparse_attn 的窗口 KV 下标索引:
    # - prefill 时对应临时 kv 的窗口位置.
    # - decode 时对应环形 self.kv_cache 的窗口位置.
    # unsqueeze(0) 先在最前面加 batch 维:
    # - prefill: [seqlen,window_size] -> [1,seqlen,window_size]
    # - decode:  [window_size] -> 可广播成 [1,1,window_size]
    # expand(bsz,-1,-1) 再把同一份窗口索引模板扩展到整个 batch:
    # - prefill 返回 [bsz,seqlen,window_size]
    # - decode 返回 [bsz,1,window_size]
    return matrix.unsqueeze(0).expand(bsz, -1, -1)


@lru_cache(2)
def get_compress_topk_idxs(ratio: int, bsz: int, seqlen: int, start_pos: int, offset: int):
    """为非 Indexer 压缩层生成 compressed KV 的访问下标.

    目的:
    HCA 这类没有 learned Indexer 的压缩层不会对压缩 KV 再打分选 top-k,
    而是按因果顺序访问当前 token 应该能看到的 compressed KV. 这个函数只生成下标,
    不生成也不读取 KV 内容.

    offset 表示压缩 KV 区在 sparse_attn 统一 KV 序列里的起始位置.
    例如最终布局是 [窗口 KV | 压缩 KV], window_size=128 时,
    compressed KV 本地下标 0 会变成 0+128.
    """
    if start_pos > 0:
        # decode: 当前实现约定 start_pos>0 时输入是单 token.
        # 这里列出到当前位置为止应该能访问的完整 compressed KV 下标.
        # 如果当前 token 正好补满一个压缩块, 这个下标会先生成出来,
        # 随后 Attention.forward 会调用 self.compressor(x,start_pos) 写入该块,
        # 再执行 sparse_attn 读取它.
        #
        # 例如 ratio=128,start_pos=255:
        # token 0..127 -> compressed KV 0
        # token 128..255 -> compressed KV 1
        # 一共2个压缩块, 所以 torch.arange(0, 2) 得到 [0,1], 加 offset 后变成
        # sparse_attn 可直接访问的统一 KV 下标.
        matrix = torch.arange(0, (start_pos + 1) // ratio) + offset
    else:
        # prefill: 一次处理 seqlen 个 token, 先假设每个 token 都能访问
        # 当前 prompt 内所有完整 compressed KV.
        #
        # 例如 seqlen=300,ratio=128 时, seqlen//ratio=2,
        # 初始 matrix 形状是 [300,2], 每一行都是 [0,1].
        matrix = torch.arange(seqlen // ratio).repeat(seqlen, 1)
        # 再按 query token 的位置做 causal mask. 第 i 个 token 只能访问它
        # 自己之前已经形成的完整压缩块, 不能访问未来压缩块.
        #
        # 还是 seqlen=300,ratio=128:
        # - token 0..126 还没有完整压缩块可看 -> [-1,-1]
        # - token 127..254 可以看 compressed KV 0 -> [offset+0,-1]
        # - token 255..299 可以看 compressed KV 0,1 -> [offset+0,offset+1]
        #
        # -1 表示无效位置, sparse_attn 后面会跳过这些下标.
        mask = matrix >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
        matrix = torch.where(mask, -1, matrix + offset)
    # matrix 存的是 compressed KV 在统一 KV 序列中的下标索引, 不是 KV 内容.
    # unsqueeze(0) 加 batch 维, expand 把同一份索引模板扩展到整个 batch.
    # 返回形状:
    # - prefill: [batch,seqlen,num_compressed_kv]
    # - decode:  [batch,1,num_compressed_kv]
    return matrix.unsqueeze(0).expand(bsz, -1, -1)


class Compressor(nn.Module):
    """Compresses KV cache via learned gated pooling over `compress_ratio` consecutive tokens.
    When overlap=True (ratio==4), uses overlapping windows for smoother compression boundaries."""

    def __init__(self, args: ModelArgs, compress_ratio: int = 4, head_dim: int = 512, rotate: bool = False):
        super().__init__()
        self.dim = args.dim
        self.head_dim = head_dim
        self.rope_head_dim = args.rope_head_dim
        self.nope_head_dim = head_dim - args.rope_head_dim
        self.compress_ratio = compress_ratio
        # overlap 表示是否使用重叠压缩窗口. 当前实现只在 compress_ratio=4 的 CSA 层开启.
        # 开启后 wkv/wgate 会为每个 token 生成 2*head_dim 维, 可看成前半 d 和后半 d:
        # 前半 d 用于和下一组 token 形成 overlap window, 后半 d 用于当前 normal window.
        self.overlap = compress_ratio == 4
        self.rotate = rotate
        # coff 控制 wkv/wgate/ape 最后一维有几份 head_dim.
        # - overlap=False: coff=1, 每个 token 只生成 [head_dim] 候选 KV/score.
        # - overlap=True:  coff=2, 每个 token 生成 [2*head_dim],
        #   后面 unflatten 只拆 token 维, 所以形状会从 [b,cutoff,2*head_dim]
        #   变成 [b,num_groups,ratio,2*head_dim], 再由 overlap_transform 拆成
        #   上一组前半 head_dim + 当前组后半 head_dim.
        coff = 1 + self.overlap

        self.ape = nn.Parameter(torch.empty(compress_ratio, coff * self.head_dim, dtype=torch.float32))
        # wkv and wgate in the checkpoint is stored in bf16, while the parameter here is stored in fp32 for convenient.
        # When overlap, the first half of dims is for overlapping compression, second half for normal.
        self.wkv = Linear(self.dim, coff * self.head_dim, dtype=torch.float32)
        self.wgate = Linear(self.dim, coff * self.head_dim, dtype=torch.float32)
        self.norm = RMSNorm(self.head_dim, args.norm_eps)
        self.kv_cache: torch.Tensor = None  # assigned lazily from Attention.kv_cache
        # State buffers for decode-phase incremental compression.
        # With overlap: state[:, :ratio] = overlapping window, state[:, ratio:] = current window.
        self.register_buffer("kv_state", torch.zeros(args.max_batch_size, coff * compress_ratio, coff * self.head_dim, dtype=torch.float32), persistent=False)
        self.register_buffer("score_state", torch.full((args.max_batch_size, coff * compress_ratio, coff * self.head_dim), float("-inf"), dtype=torch.float32), persistent=False)
        self.freqs_cis: torch.Tensor = None

    def overlap_transform(self, tensor: torch.Tensor, value=0):
        # tensor: [b,s,r,2d]
        b, s, _, _ = tensor.size()
        ratio, d = self.compress_ratio, self.head_dim
        new_tensor = tensor.new_full((b, s, 2 * ratio, d), value)
        new_tensor[:, :, ratio:] = tensor[:, :, :, d:]
        new_tensor[:, 1:, :ratio] = tensor[:, :-1, :, :d]
        return new_tensor

    def forward(self, x: torch.Tensor, start_pos: int):
        """把当前输入片段压缩成 compressed KV, 并写入绑定的压缩 KV cache.

        目的:
        将每 compress_ratio 个 token 的 hidden state 压成 1 个 KV entry.
        压缩不是简单平均, 而是先用 wkv 生成候选 KV, 用 wgate 生成 score,
        再对同一组 token 的 score 做 softmax 加权求和.

        使用场景:
        - Attention.compressor: 生成主 sparse_attn 后续读取的压缩 KV.
        - Indexer.compressor: 生成 Indexer 计算 index_score 用的轻量压缩 KV.
        self.kv_cache 由外层 Attention 或 Indexer 绑定进来, Compressor 只负责写入.

        prefill/decode 的区别:
        - start_pos=0 时, x 是从序列开头开始的一段输入, 可以一次按 ratio 分组压缩.
        - 当前实现约定 start_pos>0 时 x 是单 token decode, 先暂存在 kv_state/score_state,
          等凑满 compress_ratio 个 token 后才生成一个 compressed KV.

        例子:
        ratio=4 时, token 0..3 会被压成第 0 个 compressed KV; decode 到
        start_pos=3 时才刚好凑满这一组并写入 cache.
        """
        assert self.kv_cache is not None
        bsz, seqlen, _ = x.size()
        ratio, overlap, d, rd = self.compress_ratio, self.overlap, self.head_dim, self.rope_head_dim
        dtype = x.dtype
        # 压缩权重和加权求和用 fp32 计算.
        x = x.float()
        # kv 是每个 token 的候选压缩 KV; score 是同组 token 内的加权打分.
        kv = self.wkv(x)
        score = self.wgate(x)
        if start_pos == 0:
            # prefill: 一次处理一段 prompt. 只有长度达到 ratio 才能压出至少一个 KV.
            should_compress = seqlen >= ratio
            remainder = seqlen % ratio
            cutoff = seqlen - remainder
            offset = ratio if overlap else 0
            if overlap and cutoff >= ratio:
                # ratio=4 的 overlap 路径需要保留最后一个完整 ratio-token 分组的候选 KV/score
                # 供后续 decode 组成 overlap 窗口
                self.kv_state[:bsz, :ratio] = kv[:, cutoff-ratio : cutoff]
                self.score_state[:bsz, :ratio] = score[:, cutoff-ratio : cutoff] + self.ape
            if remainder > 0:
                # prompt 尾部不足 ratio 的 token 不能马上压缩, 先存到 state,
                # 等后续 decode token 补满一组.
                kv, self.kv_state[:bsz, offset : offset+remainder] = kv.split([cutoff, remainder], dim=1)
                self.score_state[:bsz, offset : offset+remainder] = score[:, cutoff:] + self.ape[:remainder]
                score = score[:, :cutoff]
            # 把完整部分按 ratio 分组, 为后面的组内加权池化做准备.
            # 这里前面已经把尾部 remainder 暂存起来, 所以当前长度 cutoff 可以被 ratio 整除.
            # unflatten(1, (-1, ratio)) 会把第 1 维从 cutoff 拆成 [num_groups, ratio]:
            # 例如 seqlen=10, ratio=4, cutoff=8 时,
            # [batch,8,head_dim] -> [batch,2,4,head_dim].
            # 形状变化:
            # - 非 overlap: kv [b,cutoff,head_dim] -> [b,num_groups,ratio,head_dim].
            # - overlap: kv [b,cutoff,2*head_dim] -> [b,num_groups,ratio,2*head_dim].
            kv = kv.unflatten(1, (-1, ratio))
            # score 做同样分组后加 self.ape.
            # self.ape 是压缩窗口内相对位置的可学习偏置, 让组内第 0/1/2/... 个 token
            # 可以有不同的 score 偏置.
            # score 的形状和 kv 对齐, self.ape 会按 [ratio,head_dim] 或
            # [ratio,2*head_dim] 广播到每个 batch 和 group.
            score = score.unflatten(1, (-1, ratio)) + self.ape
            if overlap:
                # overlap=True 时, 当前形状是 [b,num_groups,ratio,2*head_dim].
                # 最后一维的 2*head_dim 可拆成:
                # - 前半 head_dim: 给下一组 overlap window 使用.
                # - 后半 head_dim: 给当前 normal window 使用.
                #
                # overlap_transform 会把它变成 [b,num_groups,2*ratio,head_dim]:
                # - 新窗口后半 ratio 个位置来自当前组的后半 head_dim.
                # - 新窗口前半 ratio 个位置来自上一组的前半 head_dim.
                #
                # 例如 ratio=4:
                # group0 压缩窗口 = [padding, group0 后半表示]
                # group1 压缩窗口 = [group0 前半表示, group1 后半表示]
                #
                # 第一个 group 没有上一组, 所以前半是 padding:
                # kv 用 0 padding; score 用 -inf padding, 这样后面 softmax 权重为 0.
                kv = self.overlap_transform(kv, 0)
                score = self.overlap_transform(score, float("-inf"))
            # learned gated pooling: 每组 ratio (或2*ratio) 个 token 通过 score.softmax 加权求和,
            # 压成 1 个 compressed KV.
            #
            # 此时 kv/score 的第 2 维是当前压缩窗口内的候选 token:
            # - 非 overlap: [batch,num_groups,ratio,head_dim].
            # - overlap:    [batch,num_groups,2*ratio,head_dim].
            # score.softmax(dim=2) 会在这个窗口维度上归一化, 得到每个候选 token
            # 对 compressed KV 的权重; 再沿 dim=2 求和, 形状变成
            # [batch,num_groups,head_dim].
            #
            # 简化例子: ratio=4, head_dim=1, 一组 kv=[10,20,30,40],
            # 如果 score.softmax 后权重是 [0.1,0.2,0.3,0.4],
            # 则 compressed KV = 10*0.1 + 20*0.2 + 30*0.3 + 40*0.4 = 30.
            # 真实实现里 head_dim 不止 1, 每个维度都会按自己的 score 权重加权.
            kv = (kv * score.softmax(dim=2)).sum(dim=2)
        else:
            # decode: 当前通常只有 1 个新 token. 先判断这个 token 是否刚好补满一组.
            should_compress = (start_pos + 1) % self.compress_ratio == 0
            score += self.ape[start_pos % ratio]
            if overlap:
                self.kv_state[:bsz, ratio + start_pos % ratio] = kv.squeeze(1)
                self.score_state[:bsz, ratio + start_pos % ratio] = score.squeeze(1)
                if should_compress:
                    # overlap 路径把上一组窗口和当前窗口拼成重叠压缩窗口.
                    kv_state = torch.cat([self.kv_state[:bsz, :ratio, :d], self.kv_state[:bsz, ratio:, d:]], dim=1)
                    score_state = torch.cat([self.score_state[:bsz, :ratio, :d], self.score_state[:bsz, ratio:, d:]], dim=1)
                    kv = (kv_state * score_state.softmax(dim=1)).sum(dim=1, keepdim=True)
                    self.kv_state[:bsz, :ratio] = self.kv_state[:bsz, ratio:]
                    self.score_state[:bsz, :ratio] = self.score_state[:bsz, ratio:]
            else:
                # 非 overlap 路径只维护当前正在凑的一组 ratio 个 token.
                self.kv_state[:bsz, start_pos % ratio] = kv.squeeze(1)
                self.score_state[:bsz, start_pos % ratio] = score.squeeze(1)
                if should_compress:
                    kv = (self.kv_state[:bsz] * self.score_state[:bsz].softmax(dim=1)).sum(dim=1, keepdim=True)
        if not should_compress:
            # decode 时未凑满一组, 本次不产生新的 compressed KV.
            return
        # 压缩 KV 生成后再做 norm、RoPE 和量化模拟.
        kv = self.norm(kv.to(dtype))
        if start_pos == 0:
            freqs_cis = self.freqs_cis[:cutoff:ratio]
        else:
            freqs_cis = self.freqs_cis[start_pos + 1 - self.compress_ratio].unsqueeze(0)
        apply_rotary_emb(kv[..., -rd:], freqs_cis)
        if self.rotate:
            kv = rotate_activation(kv)
            fp4_act_quant(kv, fp4_block_size, True)
        else:
            act_quant(kv[..., :-rd], 64, scale_fmt, scale_dtype, True)
        if start_pos == 0:
            # prefill 写入前 seqlen//ratio 个 compressed KV.
            self.kv_cache[:bsz, :seqlen // ratio] = kv
        else:
            # decode 写入当前压缩组对应的位置.
            self.kv_cache[:bsz, start_pos // ratio] = kv.squeeze(1)
        return kv


class Indexer(torch.nn.Module):
    """Selects top-k compressed KV positions for sparse attention via learned scoring.
    Has its own Compressor (with Hadamard rotation) to build compressed KV for scoring."""

    def __init__(self, args: ModelArgs, compress_ratio: int = 4):
        super().__init__()
        self.dim = args.dim
        self.n_heads = args.index_n_heads
        self.n_local_heads = args.index_n_heads // world_size
        self.head_dim = args.index_head_dim
        self.rope_head_dim = args.rope_head_dim
        self.index_topk = args.index_topk
        self.q_lora_rank = args.q_lora_rank
        self.wq_b = ColumnParallelLinear(self.q_lora_rank, self.n_heads * self.head_dim)
        self.weights_proj = ColumnParallelLinear(self.dim, self.n_heads, dtype=torch.bfloat16)
        self.softmax_scale = self.head_dim ** -0.5
        self.compress_ratio = compress_ratio

        self.compressor = Compressor(args, compress_ratio, self.head_dim, True)
        # Indexer 也需要自己的 kv_cache, 因为它要维护一套"打分用"的轻量压缩 KV.
        # 这份 cache 不直接给主 sparse_attn 读取, 而是用于计算 index_score:
        # 当前 query 和这些压缩 KV 做点积, 再 top-k 选出主 attention 应该看的压缩位置.
        #
        # 它和 Attention.kv_cache 不是同一份:
        # - Attention.kv_cache 保存主 attention 真正读取的窗口 KV + 压缩 KV.
        # - Indexer.kv_cache 保存 learned top-k selection 用的压缩 KV 表示.
        # 两者的 head_dim 也不同: 主 attention 用 args.head_dim, Indexer 用 args.index_head_dim.
        self.register_buffer("kv_cache", torch.zeros(args.max_batch_size, args.max_seq_len // compress_ratio, self.head_dim), persistent=False)
        self.freqs_cis = None

    def forward(self, x: torch.Tensor, qr: torch.Tensor, start_pos: int, offset: int):
        """为 CSA 层选择 sparse_attn 要访问的压缩 KV 位置.

        目的:
        根据当前 token 的 query latent(qr) 和 Indexer 自己维护的压缩 KV cache,
        计算每个压缩 KV entry 的 index_score, 然后 top-k 选出最相关的位置。
        返回的是压缩 KV 的索引, 不是 KV 内容本身.

        这里是 CSA 的 learned sparse selection: 先用轻量 Indexer 选择压缩 KV 位置,
        外层 Attention 再把这些索引拼到窗口 KV 索引后交给 sparse_attn().

        Indexer 有自己的 Compressor 和 kv_cache, 用来生成"打分用"的压缩 KV;
        主 attention 最终读取的压缩 KV 由 Attention.compressor 生成, 不是这里这份.

        参数语义:
        - x: 当前 attention 输入片段的 hidden state, 形状 [batch,seqlen,dim].
        - qr: Attention 中 wq_a -> q_norm 得到的 query latent, 形状 [batch,seqlen,q_lora_rank].
        - start_pos: 当前片段在完整序列里的绝对起点, 用于 RoPE、cache 写入和 prefill mask.
        - offset: 压缩 KV 在 sparse_attn 实际读取的统一 KV 序列里的起始下标.

        例子:
        如果最终 KV 布局是 [窗口 KV | 压缩 KV], 且窗口长度 win=128,
        Indexer 选出压缩 KV 的本地位置 3, 那么返回给 sparse_attn 的下标是 3+128.
        """
        bsz, seqlen, _ = x.size()
        freqs_cis = self.freqs_cis[start_pos:start_pos+seqlen]
        ratio = self.compress_ratio
        rd = self.rope_head_dim
        end_pos = start_pos + seqlen
        if self.compressor.kv_cache is None:
            # 第一次 forward 时把 Indexer 自己的 kv_cache 交给内部 Compressor.
            # 这份 cache 只用于 index_score 打分, 不直接作为主 attention 的 KV 内容.
            self.compressor.kv_cache = self.kv_cache
            self.compressor.freqs_cis = self.freqs_cis

        # 用 qr 生成 Indexer 的 query. 这不是主 attention 的 query,
        # 而是给压缩 KV entry 打分用的 query.
        # qr: [batch,seqlen,q_lora_rank]
        # wq_b 后: [batch,seqlen,index_n_local_heads*index_head_dim]
        q = self.wq_b(qr)
        # 拆成多头格式 [batch,seqlen,index_n_local_heads,index_head_dim].
        # 这里的 head_dim 是 index_head_dim, 通常小于主 attention 的 head_dim.
        q = q.unflatten(-1, (self.n_local_heads, self.head_dim))
        # 只对最后 rope_head_dim 维应用 RoPE, 让打分 query 带上当前位置编码.
        apply_rotary_emb(q[..., -rd:], freqs_cis)
        # Hadamard rotation 会把信息分散到各维度, 为后面的 FP4 量化模拟做准备.
        q = rotate_activation(q)
        # Indexer 的 q 以 BF16 张量承载, 但这里会做 in-place FP4 量化模拟.
        # Indexer.compressor 生成的打分 KV 也会走类似的 FP4 量化模拟.
        fp4_act_quant(q, fp4_block_size, True)
        # 更新 Indexer 打分用的压缩 KV cache.
        # 注意: 这不是主 attention 后面 sparse_attn 读取的那份压缩 KV.
        self.compressor(x, start_pos)
        # 每个 indexer head 的聚合权重, 后面用于把多 head 的 index_score 合成总分.
        weights = self.weights_proj(x) * (self.softmax_scale * self.n_heads ** -0.5)
        # index_score 使用的 q/kv_cache 仍是 BF16 张量, 但数值已经按 FP4 路径做过量化模拟.
        # 对每个 query head 和每个压缩 KV entry 做点积打分:
        # q: [b,s,h,d], kv_cache: [b,t,d] -> index_score: [b,s,h,t],
        # 其中 t=end_pos//ratio 是当前已有的压缩 KV 数量.
        index_score = torch.einsum("bshd,btd->bsht", q, self.kv_cache[:bsz, :end_pos // ratio])
        # 负分截断为 0, 再用 learned weights 聚合 heads, 得到 [b,s,t].
        index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)
        if world_size > 1:
            # TP 下每个 rank 只算本地 heads 的贡献, all_reduce 后得到全局 index_score.
            dist.all_reduce(index_score)
        if start_pos == 0:
            # prefill 一次处理多个 token, 需要 mask 掉每个 token 不能看的未来压缩 KV.
            mask = torch.arange(seqlen // ratio).repeat(seqlen, 1) >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
            index_score += torch.where(mask, float("-inf"), 0)
        # 对每个 query token 从压缩 KV entry 中选分数最高的 top-k, 返回的是索引.
        # 此时 index_score 形状是 [batch,seqlen,num_compressed_kv].
        # topk(..., dim=-1) 是在最后的 compressed KV 维度上选, 因此会保留 seqlen 维:
        # 返回形状是 [batch,seqlen,topk].
        #
        # 这意味着 top-k 是每个 query token 各自选一次, 不是整段 prompt 共用一组.
        # 当前配置 index_topk=512. 例如 seqlen=100 且 ratio=4 时,
        # 压缩后最多有 25 个 KV, 实际 topk=min(512,25)=25; 每个 token 会在
        # 自己因果可见的压缩 KV 里选择, 不可见的位置最终会变成 -1.
        # 例如 token0..2 还没有可见 compressed KV, token3 起才可能访问 compressed KV 0.
        # 当压缩 KV 数量超过 512 时, 每个 token 才会各自只选分数最高的 512 个.
        topk_idxs = index_score.topk(min(self.index_topk, end_pos // ratio), dim=-1)[1]
        if start_pos == 0:
            # prefill 下再次把不该访问的位置置为 -1, 并把本地压缩 KV 下标加 offset
            # 转成 sparse_attn 可直接使用的统一 KV 下标.
            mask = topk_idxs >= torch.arange(1, seqlen + 1).unsqueeze(1) // ratio
            topk_idxs = torch.where(mask, -1, topk_idxs + offset)
        else:
            # decode 时只需要把压缩 KV 的本地下标平移到统一 KV 序列的压缩区.
            topk_idxs += offset
        return topk_idxs


class Attention(nn.Module):
    """Multi-head Latent Attention (MLA) with sliding window + optional KV compression.
    Uses low-rank Q projection (wq_a -> q_norm -> wq_b) and grouped low-rank O projection."""
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.layer_id = layer_id
        self.dim = args.dim
        self.n_heads = args.n_heads
        self.n_local_heads = args.n_heads // world_size
        self.q_lora_rank = args.q_lora_rank
        self.o_lora_rank = args.o_lora_rank
        self.head_dim = args.head_dim
        self.rope_head_dim = args.rope_head_dim
        self.nope_head_dim = args.head_dim - args.rope_head_dim
        self.n_groups = args.o_groups
        self.n_local_groups = self.n_groups // world_size
        self.window_size = args.window_size
        self.compress_ratio = args.compress_ratios[layer_id]
        self.eps = args.norm_eps

        # attn_sink 是每个 attention head 一个可学习的 attention sink logit.
        # sparse_attn() 会把它当作额外的"虚拟 KV 位置"参与 softmax 归一化:
        # softmax([真实 KV logits..., attn_sink]) @ [真实 V..., 0].
        # 因为这个虚拟位置的 value 等价于 0, 它只增加 softmax 分母, 不直接向输出 acc_o 写入内容.
        # 这样当 sparse attention 只给出部分 KV,
        # 且当前 query 对这些 KV 都不太需要关注时, 模型可以把一部分概率质量分给 sink, 
        # 避免被迫把全部概率分到有限的候选 KV 上.
        # 形状是 [n_local_heads], 这里先 empty 分配, 实际数值来自 checkpoint.
        self.attn_sink = nn.Parameter(torch.empty(self.n_local_heads, dtype=torch.float32))

        self.wq_a = Linear(self.dim, self.q_lora_rank)
        self.q_norm = RMSNorm(self.q_lora_rank, self.eps)
        self.wq_b = ColumnParallelLinear(self.q_lora_rank, self.n_heads * self.head_dim)
        self.wkv = Linear(self.dim, self.head_dim)
        self.kv_norm = RMSNorm(self.head_dim, self.eps)
        self.wo_a = ColumnParallelLinear(self.n_heads * self.head_dim // self.n_groups, self.n_groups * args.o_lora_rank, dtype=torch.bfloat16)
        self.wo_b = RowParallelLinear(self.n_groups * args.o_lora_rank, self.dim)
        self.softmax_scale = self.head_dim ** -0.5

        # compress_ratio 来自 config.json 的 compress_ratios[layer_id], 是逐层配置.
        # 当前配置里只使用 0/4/128:
        # - 0: 不启用压缩 KV, 这一层只使用 sliding window attention.
        # - 4: CSA (Compressed Sparse Attention), 压缩率 m=4. CSA 需要从压缩 KV
        #      里选 top-k 位置做 sparse attention, 所以这里会创建 Indexer.
        # - 128: HCA (Heavily Compressed Attention), 压缩率 m'=128. HCA 不走
        #        learned top-k sparse selection, 所以只创建 Compressor, 不创建 Indexer.
        if self.compress_ratio:
            self.compressor = Compressor(args, self.compress_ratio, self.head_dim)
            if self.compress_ratio == 4:
                self.indexer = Indexer(args, self.compress_ratio)
            else:
                self.indexer = None

        # 每个 Attention 层都有自己的运行时 KV cache, 用于同一次生成里的
        # prefill/decode 增量推理. 这不是 prefix cache, 也不是 checkpoint 权重.
        #
        # cache 的组织方式:
        # - 前 args.window_size 个位置保存滑动窗口 KV, 也就是最近一段 token 的 KV.
        # - 如果 self.compress_ratio != 0, 后面再追加 args.max_seq_len // compress_ratio
        #   个位置保存压缩 KV. Compressor 会绑定到 self.kv_cache[:, window_size:]
        #   这段区域, 把生成的压缩 KV 直接写进 Attention 统一维护的 cache.
        kv_cache_size = args.window_size + (args.max_seq_len // self.compress_ratio if self.compress_ratio else 0)
        # register_buffer 是 PyTorch nn.Module 的方法, 会把 kv_cache 注册成模块状态:
        # 效果类似 self.kv_cache = torch.zeros(args.max_batch_size, kv_cache_size, self.head_dim).
        self.register_buffer("kv_cache", torch.zeros(args.max_batch_size, kv_cache_size, self.head_dim), persistent=False)
        if self.compress_ratio:
            original_seq_len, rope_theta = args.original_seq_len, args.compress_rope_theta
        else:
            # disable YaRN and use base rope_theta in pure sliding-window attention
            original_seq_len, rope_theta = 0, args.rope_theta
        freqs_cis = precompute_freqs_cis(self.rope_head_dim, args.max_seq_len, original_seq_len,
                                         rope_theta, args.rope_factor, args.beta_fast, args.beta_slow)
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

    def forward(self, x: torch.Tensor, start_pos: int):
        """Attention 子层前向过程.

        目的:
        对当前这段 token 的 hidden state 做 sparse attention, 并返回同样形状的
        [batch, seqlen, dim] 输出, 供 Block 后面的 hc_post() 写回多路状态.

        和普通 Transformer 不同的地方:
        - 普通 attention 通常对完整历史做全量 causal attention. 这里先构造
          topk_idxs, 只让 sparse_attn() 读取滑动窗口和压缩 KV 里的部分位置.
        - 这里维护 KV cache. start_pos=0 时是从序列开头开始的 prefill,
          会写入一段输入的 KV; 当前实现约定 start_pos>0 时是单 token decode,
          每次只把这个新 token 写到 cache 的对应位置.
        - KV 不是每个 head 各一份标准 K/V, 而是共享的 latent KV 表示; 输出投影也
          分成 wo_a 和 wo_b 两步.

        参数语义:
        - x: hc_pre() 和 attn_norm() 之后的单路 hidden state, 形状 [batch,seqlen,dim].
        - start_pos: 当前这段 token 在完整序列里的绝对起点, 用于 RoPE 和 KV cache 定位.

        例子:
        如果 decode 阶段传入的是完整序列第 5 个位置的新 token, 那么 start_pos=5,
        这一步会把它的 KV 写到滑动窗口 cache 的 `5 % window_size` 位置.
        """
        bsz, seqlen, _ = x.size()
        # self.freqs_cis 是预先算好的 RoPE 频率表.
        # 当前输入片段在完整序列里的位置是 [start_pos, start_pos+seqlen),
        # 所以这里切出同一段频率. 例如 decode 单 token 时 start_pos=5,seqlen=1,
        # 就取 self.freqs_cis[5:6]; prefill 从头处理 128 个 token 时取 [0:128].
        freqs_cis = self.freqs_cis[start_pos:start_pos+seqlen]
        win = self.window_size
        ratio = self.compress_ratio
        rd = self.rope_head_dim
        if self.compress_ratio and self.compressor.kv_cache is None:
            # 第一次 forward 时把 Attention.kv_cache 的压缩 KV 区域交给 Compressor.
            # self.kv_cache[:, :win] 是滑动窗口 KV, self.kv_cache[:, win:] 是压缩 KV.
            # 这里不是复制数据, 而是让 Compressor 后续直接写入 Attention 统一维护的 cache 后半段.
            self.compressor.kv_cache = self.kv_cache[:, win:]
            self.compressor.freqs_cis = self.freqs_cis
            if self.indexer is not None:
                self.indexer.freqs_cis = self.freqs_cis

        # 生成 attention query:
        # 普通 Transformer 通常是一次 q = Wq(x). 这里先用 wq_a 把
        # [batch,seqlen,dim] 投影成低秩 query latent [batch,seqlen,q_lora_rank],
        # 再做 q_norm 得到 qr.
        # 以当前配置为例, 这是对当前层 hidden state 做 4096 -> 1024 的 query
        # 低秩投影.
        #
        # qr 会被复用:
        # - 主 attention 继续通过本层的 wq_b 生成真正用于 sparse_attn 的 q.
        # - 如果这一层是 CSA 且有 Indexer, Indexer 也会拿 qr 生成打分用的 query.
        #
        # 这里可理解为 query latent: 主 attention 和 Indexer 都从 qr 派生各自 query.
        qr = q = self.q_norm(self.wq_a(x))
        # wq_b 把 query latent 投影到 n_local_heads * head_dim.
        # 从全局维度看是 1024 -> n_heads*head_dim = 64*512 = 32768;
        # 在 TP 下每个 rank 只保留本地 heads.
        # unflatten 后得到 [batch,seqlen,n_local_heads,head_dim].
        q = self.wq_b(q).unflatten(-1, (self.n_local_heads, self.head_dim))
        # 按每个 head 的最后一维再做一次 RMS 缩放, 稳定后续 q·kv 打分.
        q *= torch.rsqrt(q.square().mean(-1, keepdim=True) + self.eps)
        # 只对最后 rope_head_dim 维应用 RoPE.
        apply_rotary_emb(q[..., -rd:], freqs_cis)

        # 生成当前输入片段的 latent KV.
        # 这里每次 forward 都会执行, 但只对当前传入的 x 计算 KV:
        # - prefill 时 x 是从序列开头开始的一段输入, 算完会写入 cache.
        # - start_pos>0 时当前实现约定 x 是单 token decode, 历史 KV 直接从 self.kv_cache 复用.
        kv = self.wkv(x)
        kv = self.kv_norm(kv)
        apply_rotary_emb(kv[..., -rd:], freqs_cis)
        # non-rope 维做 in-place FP8 量化模拟以匹配 QAT; rope 维保留 BF16 以保留位置精度.
        act_quant(kv[..., :-rd], 64, scale_fmt, scale_dtype, True)
        # 为 sparse_attn 生成滑动窗口 KV 的位置索引; 无效位置用 -1 表示.
        # 先取滑动窗口内的位置;
        topk_idxs = get_window_topk_idxs(win, bsz, seqlen, start_pos)
        # 如果本层启用了 KV 压缩, 再拼接压缩 KV 的索引.
        if self.compress_ratio:
            # offset 是压缩 KV 在 sparse_attn 实际读取的 KV 序列里的起始下标.
            #
            # prefill(start_pos=0) 时, sparse_attn 读取的是临时拼出来的 kv:
            #   [当前 prompt 的 KV | 压缩 KV]
            # 所以压缩 KV 的起点是当前 prompt KV 的长度 kv.size(1).
            #
            # decode(start_pos>0) 时, sparse_attn 读取的是 self.kv_cache:
            #   [滑动窗口 KV | 压缩 KV]
            # 其中滑动窗口区域长度是 win, 所以压缩 KV 的起点是 win.
            #
            # 后面生成的压缩 KV 索引会加上这个 offset, 才能和窗口 KV 索引一起
            # 作为 self.kv_cache/临时 kv 的统一下标交给 sparse_attn.
            offset = kv.size(1) if start_pos == 0 else win
            if self.indexer is not None:
                # CSA 层使用 learned Indexer 从压缩 KV 中选 top-k 位置.
                # Indexer 会根据 x 和 query latent(qr) 打分, 返回已加 offset 的压缩 KV 统一下标.
                compress_topk_idxs = self.indexer(x, qr, start_pos, offset)
            else:
                compress_topk_idxs = get_compress_topk_idxs(ratio, bsz, seqlen, start_pos, offset)
            topk_idxs = torch.cat([topk_idxs, compress_topk_idxs], dim=-1)

        # topk_idxs 是 sparse_attn 的 KV 读取索引表, 形状是 [batch,seqlen,topk], 含义是:
        # topk_idxs[b,s,:] 给出第 b 个样本、第 s 个 query token 要从 kv/self.kv_cache 里读取哪些位置参与 attention.
        # 不同 query token 可以有不同的索引列表; -1 表示无效位置, sparse_attn kernel 会跳过.
        # 这里转成 int32, 匹配 kernel 的索引参数类型.
        topk_idxs = topk_idxs.int()

        # 维护 KV cache 并执行 sparse attention.
        if start_pos == 0:
            # prefill: 当前输入是一段 prompt, 需要把窗口 KV 写入 cache.
            if seqlen <= win:
                self.kv_cache[:bsz, :seqlen] = kv
            else:
                cutoff = seqlen % win
                self.kv_cache[:bsz, cutoff: win], self.kv_cache[:bsz, :cutoff] = kv[:, -win:].split([win - cutoff, cutoff], dim=1)
            if self.compress_ratio:
                if (kv_compress := self.compressor(x, start_pos)) is not None:
                    kv = torch.cat([kv, kv_compress], dim=1)
            # kv 仍以 BF16 张量承载, 但 non-rope 维上面已经做过 in-place FP8 量化模拟.
            o = sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
        else:
            # decode: 当前实现约定这里是单 token, 写到环形滑动窗口 cache 的对应位置.
            self.kv_cache[:bsz, start_pos % win] = kv.squeeze(1)
            if self.compress_ratio:
                self.compressor(x, start_pos)
            o = sparse_attn(q, self.kv_cache[:bsz], self.attn_sink, topk_idxs, self.softmax_scale)
        # attention 输出的 rope 部分做 inverse RoPE, 再进入输出投影.
        apply_rotary_emb(o[..., -rd:], freqs_cis, True)

        # 输出投影:
        # sparse_attn 输出是多头结果, 这里先按 group 走 wo_a, 再通过 wo_b 回到 dim.
        o = o.view(bsz, seqlen, self.n_local_groups, -1)
        wo_a = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
        # NOTE: wo_a is FP8 in checkpoint; could do FP8 einsum here for better perf,
        # but using BF16 for simplicity.
        o = torch.einsum("bsgd,grd->bsgr", o, wo_a)
        x = self.wo_b(o.flatten(2))
        return x


class Gate(nn.Module):
    """MoE gating: computes expert routing scores and selects top-k experts.
    Supports hash-based routing (first n_hash_layers) where expert indices are
    predetermined per token ID, and score-based routing (remaining layers)."""
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.dim = args.dim
        self.topk = args.n_activated_experts
        self.score_func = args.score_func
        self.route_scale = args.route_scale
        self.hash = layer_id < args.n_hash_layers
        self.weight = nn.Parameter(torch.empty(args.n_routed_experts, args.dim))
        if self.hash:
            self.tid2eid = nn.Parameter(torch.empty(args.vocab_size, args.n_activated_experts, dtype=torch.int32), requires_grad=False)
            self.bias = None
        else:
            self.bias = nn.Parameter(torch.empty(args.n_routed_experts, dtype=torch.float32))

    def forward(self, x: torch.Tensor, input_ids: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = linear(x.float(), self.weight.float())
        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1)
        elif self.score_func == "sigmoid":
            scores = scores.sigmoid()
        else:
            scores = F.softplus(scores).sqrt()
        original_scores = scores
        # Bias shifts scores for expert selection (topk) but does not affect routing weights.
        if self.bias is not None:
            scores = scores + self.bias
        if self.hash:
            indices = self.tid2eid[input_ids]
        else:
            indices = scores.topk(self.topk, dim=-1)[1]
        weights = original_scores.gather(1, indices)
        if self.score_func != "softmax":
            weights /= weights.sum(dim=-1, keepdim=True)
        weights *= self.route_scale
        return weights, indices


class Expert(nn.Module):
    """Single MoE expert: SwiGLU FFN (w1, w2, w3). Computation in float32 for stability."""
    def __init__(self, dim: int, inter_dim: int, dtype=None, swiglu_limit=0):
        super().__init__()
        self.w1 = Linear(dim, inter_dim, dtype=dtype)
        self.w2 = Linear(inter_dim, dim, dtype=dtype)
        self.w3 = Linear(dim, inter_dim, dtype=dtype)
        self.swiglu_limit = swiglu_limit

    def forward(self, x: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        dtype = x.dtype
        gate = self.w1(x).float()
        up = self.w3(x).float()
        if self.swiglu_limit > 0:
            up = torch.clamp(up, min=-self.swiglu_limit, max=self.swiglu_limit)
            gate = torch.clamp(gate, max=self.swiglu_limit)
        x = F.silu(gate) * up
        if weights is not None:
            x = weights * x
        return self.w2(x.to(dtype))


class MoE(nn.Module):
    """Mixture-of-Experts: gate routes each token to top-k routed experts + 1 shared expert.
    Experts are sharded across TP ranks; each rank handles n_routed_experts // world_size experts."""
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.layer_id = layer_id
        self.dim = args.dim
        assert args.n_routed_experts % world_size == 0, f"Number of experts must be divisible by world size (world_size={world_size})"
        self.n_routed_experts = args.n_routed_experts
        self.n_local_experts = args.n_routed_experts // world_size
        self.n_activated_experts = args.n_activated_experts
        self.experts_start_idx = rank * self.n_local_experts
        self.experts_end_idx = self.experts_start_idx + self.n_local_experts
        self.gate = Gate(layer_id, args)
        expert_dtype = torch.float4_e2m1fn_x2 if args.expert_dtype == "fp4" else None
        self.experts = nn.ModuleList([Expert(args.dim, args.moe_inter_dim, dtype=expert_dtype, swiglu_limit=args.swiglu_limit) if self.experts_start_idx <= i < self.experts_end_idx else None
                                       for i in range(self.n_routed_experts)])
        assert args.n_shared_experts == 1
        # no swiglu_limit
        self.shared_experts = Expert(args.dim, args.moe_inter_dim)

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        """MoE 前向过程.

        目的:
        对每个 token 先通过 gate 选择 n_activated_experts 个 routed experts,
        再把 token 按 expert 聚合后批量计算, 最后加上 shared expert 输出.

        当前配置中:
        - n_routed_experts=256: 总 routed expert 数.
        - n_activated_experts=6: 每个 token 选择 6 个 routed experts.
        - n_shared_experts=1: 每个 token 额外都会经过同一个 shared expert.

        返回形状和输入 x 相同. 例如输入 [batch,seqlen,dim],
        内部会先展平成 [batch*seqlen,dim] 做 routing 和 expert 计算,
        最后再 view 回原形状.
        """
        shape = x.size()
        # 把 batch/sequence 等 token 维展平, 后面统一按 token 做 MoE routing.
        # 例如 [batch,seqlen,dim] -> [num_tokens,dim].
        x = x.view(-1, self.dim)
        # gate 为每个 token 选择 top-k experts.
        # weights/indices 形状都是 [num_tokens,n_activated_experts].
        # indices[t,k] 是第 t 个 token 选中的第 k 个 expert id;
        # weights[t,k] 是这个 expert 对该 token 的路由权重.
        weights, indices = self.gate(x, input_ids.flatten())
        # routed experts 的输出累加 buffer. 一个 token 会经过多个 experts,
        # 所以这里用 FP32 累加多个 expert 的加权输出.
        y = torch.zeros_like(x, dtype=torch.float32)
        # 统计每个 expert 被多少个 token 选中, 后面可以跳过没有 token 的 expert.
        # indices.flatten(): [num_tokens,topk] -> [num_tokens*topk].
        counts = torch.bincount(indices.flatten(), minlength=self.n_routed_experts).tolist()
        # experts 按 tensor parallel rank 分片. 每个 rank 只遍历和计算自己负责的 experts.
        # 例如 n_routed_experts=256, world_size=4 时, 每个 rank 负责 64 个 experts.
        for i in range(self.experts_start_idx, self.experts_end_idx):
            if counts[i] == 0:
                continue
            expert = self.experts[i]
            # 找出哪些 token 选择了当前 expert i.
            # idx 是 token 下标, top 表示 expert i 是该 token 选中的第几个 expert.
            # 例如 indices[10] = [3,18,72,91,120,201], 当前 i=72 时,
            # idx=10, top=2.
            idx, top = torch.where(indices == i)
            # 对选中当前 expert 的 token 批量执行 expert, 并按对应路由权重累加到 y.
            # weights[idx, top, None] 形状是 [num_selected_tokens,1],
            # 会在 Expert.forward() 内乘到 expert 的中间输出上.
            y[idx] += expert(x[idx], weights[idx, top, None])
        if world_size > 1:
            # 多卡时每个 rank 只算本地 experts 的贡献; all_reduce 按元素求和,
            # 让所有 rank 都得到完整 routed experts 输出. 这里是求和合并, 不是拼接.
            dist.all_reduce(y)
        # shared expert 是所有 token 都会经过的公共 FFN, 不由 gate 选择.
        # 最终 MoE 输出 = routed experts 加权输出 + shared expert 输出.
        y += self.shared_experts(x)
        # dtype 转回输入 dtype, 并恢复进入 MoE 前的形状.
        return y.type_as(x).view(shape)


class Block(nn.Module):
    """Transformer block with Hyper-Connections (HC) mixing.
    Instead of a simple residual, HC maintains `hc_mult` copies of the hidden state.
    hc_pre: reduces hc copies -> 1 via learned weighted sum (pre-weights from Sinkhorn).
    hc_post: expands 1 -> hc copies via learned post-weights + combination matrix."""
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.layer_id = layer_id
        self.norm_eps = args.norm_eps
        self.attn = Attention(layer_id, args)
        self.ffn = MoE(layer_id, args)
        self.attn_norm = RMSNorm(args.dim, self.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, self.norm_eps)
        self.hc_mult = hc_mult = args.hc_mult
        self.hc_sinkhorn_iters = args.hc_sinkhorn_iters
        self.hc_eps = args.hc_eps
        mix_hc = (2 + hc_mult) * hc_mult
        hc_dim = hc_mult * args.dim
        with set_dtype(torch.float32):
            self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim))
            self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim))
            self.hc_attn_base = nn.Parameter(torch.empty(mix_hc))
            self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc))
            self.hc_attn_scale = nn.Parameter(torch.empty(3))
            self.hc_ffn_scale = nn.Parameter(torch.empty(3))

    def hc_pre(self, x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor):
        """Hyper-Connections 子层前混合.

        目的:
        把当前 token 的 hc_mult 路 hidden state 动态压成 1 路, 供后面的
        attention 或 FFN/MoE 子层使用; 同时算出 hc_post() 需要的 post 和 comb,
        让子层输出后还能写回多路 hidden state.

        和普通 Transformer 不同的地方:
        - 普通 Transformer 的子层输入通常是单路 [batch, seqlen, dim].
        - 这里输入是 [batch, seqlen, hc_mult, dim], 需要先用 pre 权重把多路状态
          加权合成单路表示, 而不是直接把 x 送进 attention 或 FFN.

        例子:
        如果 hc_mult=4, 那么每个 token 有 4 份 hidden state. 这里会先根据这 4 份
        状态预测 pre/post/comb, 再用 pre 把 4 路按权重求和成 1 路 [batch, seqlen, dim].
        """
        # x: [b,s,hc,d], hc_fn: [mix_hc,hc*d], hc_scale: [3], hc_base: [mix_hc]
        shape, dtype = x.size(), x.dtype
        # 合并 hc 和 d 维度成 [b,s,hc*d], 转 fp32 后用于预测混合权重.
        x = x.flatten(2).float()
        # 按最后一维计算 RMS 缩放因子, 稳定后面的混合权重预测.
        rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.norm_eps)
        # 这一步的主要目的:
        # 根据当前 token 的多路 hidden state, 预测 Hyper-Connections 需要的
        # 混合控制参数. 它不产生新的 token 表示, 而是为后面的 hc_pre/hc_post
        # 决定"怎么压成单路"和"怎么写回多路".
        #
        # 具体来说, hc_fn 的形状是 [mix_hc,hc*d], 所以 F.linear(x, hc_fn)
        # 会得到 [b,s,mix_hc]. 这里 mix_hc = (2 + hc_mult) * hc_mult.
        # 下一步 hc_split_sinkhorn 会把 mixes 拆成:
        # - pre:  [b,s,hc], 子层前怎么把多路 hidden state 压成 1 路.
        # - post: [b,s,hc], 子层输出怎么写回多路 hidden state.
        # - comb: [b,s,hc,hc], residual 多路状态之间怎么混合.
        # 乘 rsqrt 是按当前 token 的 RMS 尺度做缩放, 避免 F.linear 的输出过度受 x 幅度影响.
        mixes = F.linear(x, hc_fn) * rsqrt
        # hc_split_sinkhorn 会把 mixes 拆成:
        # - pre: 子层前把 hc_mult 路压成 1 路的权重.
        # - post: 子层输出写回各路状态的权重.
        # - comb: 原 residual 多路状态之间的混合矩阵.
        pre, post, comb = hc_split_sinkhorn(mixes, hc_scale, hc_base, self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps)
        # 用 pre 沿 hc 维度加权求和, 得到后续子层实际处理的单路 hidden state.
        y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=2)
        return y.to(dtype), post, comb

    def hc_post(self, x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor):
        # x: [b,s,d], residual: [b,s,hc,d], post: [b,s,hc], comb: [b,s,hc,hc], y: [b,s,hc,d]
        y = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
        return y.type_as(x)

    def forward(self, x: torch.Tensor, start_pos: int, input_ids: Optional[torch.Tensor]) -> torch.Tensor:
        """单个 Block 的前向过程.

        目的:
        在当前这一层上, 对多路 hidden state 依次执行 attention 子层和 FFN/MoE 子层,
        并返回更新后的多路 hidden state.

        和普通 Transformer 不同的地方:
        - 普通 Transformer 通常是单路残差流, 形如 `x -> norm -> attn -> residual add`,
          然后再做一次 `norm -> ffn -> residual add`.
        - 这里输入 `x` 的形状是 [batch, seqlen, hc_mult, dim], 不是单路表示.
        - 每个子层前后都不是简单 residual add, 而是通过 hc_pre() / hc_post()
          在多路状态之间做混合. 这是这个实现里明显不同于普通 Transformer 的流程.

        参数语义:
        - x: 当前层输入的多路 hidden state, 形状是 [batch, seqlen, hc_mult, dim].
        - start_pos: 这次 token 切片在完整序列里的绝对起点. attention 会用它对齐
          位置编码并写入 KV cache.
        - input_ids: 当前这次输入的 token id 切片. FFN 里的 MoE gate 可能会用它做
          hash routing.

        例子:
        如果上层传进来的是第 5 列的新 token, 那么这里的 `start_pos=5`.
        attention 子层会把这批 token 当作完整序列里从位置 5 开始的一段来处理.
        """
        # attention 子层:
        # 先把 hc_mult 路状态压成当前工作的单路表示, 再做 norm 和 attention,
        # 最后把结果写回多路状态.
        residual = x
        x, post, comb = self.hc_pre(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        x = self.attn_norm(x)
        x = self.attn(x, start_pos)
        x = self.hc_post(x, residual, post, comb)

        # FFN 子层:
        # 流程和上面类似, 但这里的子层主体是 MoE.
        # input_ids 会继续传给 gate, 某些层可直接按 token id 做 hash routing.
        residual = x
        x, post, comb = self.hc_pre(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        x = self.ffn_norm(x)
        x = self.ffn(x, input_ids)
        x = self.hc_post(x, residual, post, comb)
        return x


class ParallelHead(nn.Module):

    def __init__(self, vocab_size: int, dim: int, norm_eps: float = 1e-6, hc_eps: float = 1e-6):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.norm_eps = norm_eps
        self.hc_eps = hc_eps
        self.part_vocab_size = (vocab_size // world_size)
        # lm_head in the checkpoint is stored in bf16, while the parameter here is stored in fp32 for easier computation of logits later.
        self.weight = nn.Parameter(torch.empty(self.part_vocab_size, self.dim, dtype=torch.float32))

    def get_logits(self, x):
        return F.linear(x[:, -1].float(), self.weight)

    def forward(self, x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor, norm: RMSNorm):
        # x: [b,s,hc,d]
        x = self.hc_head(x, hc_fn, hc_scale, hc_base)
        logits = self.get_logits(norm(x))
        if world_size > 1:
            all_logits = [torch.empty_like(logits) for _ in range(world_size)]
            dist.all_gather(all_logits, logits)
            logits = torch.cat(all_logits, dim=-1)
        return logits

    def hc_head(self, x: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor):
        shape, dtype = x.size(), x.dtype
        x = x.flatten(2).float()
        rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(x, hc_fn) * rsqrt
        pre = torch.sigmoid(mixes * hc_scale + hc_base) + self.hc_eps
        y = torch.sum(pre.unsqueeze(-1) * x.view(shape), dim=2)
        return y.to(dtype)


class MTPBlock(Block):

    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__(layer_id, args)
        self.e_proj = Linear(args.dim, args.dim)
        self.h_proj = Linear(args.dim, args.dim)
        self.enorm = RMSNorm(args.dim, args.norm_eps)
        self.hnorm = RMSNorm(args.dim, args.norm_eps)
        self.norm = RMSNorm(args.dim, args.norm_eps)
        self.hc_mult = hc_mult = args.hc_mult
        hc_dim = hc_mult * args.dim
        with set_dtype(torch.float32):
            self.hc_head_fn = nn.Parameter(torch.empty(hc_mult, hc_dim))
            self.hc_head_base = nn.Parameter(torch.empty(hc_mult))
            self.hc_head_scale = nn.Parameter(torch.empty(1))
        self.embed: ParallelEmbedding = None
        self.head: ParallelHead = None

    @torch.inference_mode()
    def forward(self, x: torch.Tensor, start_pos: int, input_ids: torch.Tensor) -> torch.Tensor:
        # x: [b,s,hc,d]
        assert self.embed is not None and self.head is not None
        e = self.embed(input_ids)
        e = self.enorm(e)
        x = self.hnorm(x)
        x = self.e_proj(e).unsqueeze(2) + self.h_proj(x)
        x = super().forward(x, start_pos, input_ids)
        logits = self.head(x, self.hc_head_fn, self.hc_head_scale, self.hc_head_base, self.norm)
        return logits


class Transformer(nn.Module):
    """Full DeepSeek-V4 model: embed -> HC-expand -> N blocks -> HC-head -> logits.
    Sets global state (world_size, rank, default_dtype, scale_fmt, scale_dtype) in __init__."""
    def __init__(self, args: ModelArgs):
        global world_size, rank, default_dtype, scale_fmt, scale_dtype
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        default_dtype = torch.float8_e4m3fn if args.dtype == "fp8" else torch.bfloat16
        scale_fmt = "ue8m0" if args.scale_dtype == "fp8" else args.scale_fmt
        scale_dtype = torch.float8_e8m0fnu if args.scale_dtype == "fp8" else torch.float32
        super().__init__()
        self.max_seq_len = args.max_seq_len
        self.norm_eps = args.norm_eps
        self.hc_eps = args.hc_eps
        self.embed = ParallelEmbedding(args.vocab_size, args.dim)
        self.layers = torch.nn.ModuleList()
        for layer_id in range(args.n_layers):
            self.layers.append(Block(layer_id, args))
        self.norm = RMSNorm(args.dim, self.norm_eps)
        self.head = ParallelHead(args.vocab_size, args.dim, self.norm_eps, self.hc_eps)
        self.mtp = torch.nn.ModuleList()
        for layer_id in range(args.n_mtp_layers):
            self.mtp.append(MTPBlock(args.n_layers + layer_id, args))
            self.mtp[-1].embed = self.embed
            self.mtp[-1].head = self.head
        self.hc_mult = hc_mult = args.hc_mult
        hc_dim = hc_mult * args.dim
        with set_dtype(torch.float32):
            self.hc_head_fn = nn.Parameter(torch.empty(hc_mult, hc_dim))
            self.hc_head_base = nn.Parameter(torch.empty(hc_mult))
            self.hc_head_scale = nn.Parameter(torch.empty(1))

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, start_pos: int = 0):
        """模型顶层前向入口.

        目的:
        把当前这一次输入的 token 切片转换成 next-token logits.
        这里不直接处理采样, 只负责完成从 token id 到 logits 的主干计算.

        参数语义:
        - input_ids: 当前这一次送进模型的 token 切片, 形状是 [batch, seqlen].
        - start_pos: 这段切片在完整序列里的绝对起点. 下层 attention 会用它对齐
          RoPE 位置并写入 KV cache.

        例子:
        如果上层传入的是 `tokens[:, 5:6]` 和 `start_pos=5`,
        那么这里处理的就是"完整序列里第 5 个位置的新 token", 而不是整段历史.
        """
        # 先把 token id 变成 embedding.
        h = self.embed(input_ids)
        # 把 [batch, seqlen, dim] 扩成 [batch, seqlen, hc_mult, dim].
        #
        # 具体来说:
        # 1. `unsqueeze(2)` 先插入一个长度为 1 的新维度,
        #    形状从 [batch, seqlen, dim] 变成 [batch, seqlen, 1, dim].
        # 2. `repeat(1, 1, self.hc_mult, 1)` 再沿着这个新维度复制 `hc_mult` 次,
        #    得到 [batch, seqlen, hc_mult, dim].
        #
        # 这里不是做新的特征变换, 而是把同一份初始 hidden state 复制成
        # hc_mult 份完全相同的并行分支. 后面的每个 Block 会把这几路状态一起传下去,
        # 并通过 hc_pre / hc_post 在这些分支之间做混合, 所以顶层前向一开始就需要
        # 把单路表示扩成多路表示.
        #
        # 可以粗略对比成:
        # - 普通 Transformer: 每个 token 只有 1 份 hidden state.
        # - 这里: 每个 token 一开始就有 hc_mult 份 hidden state,
        #   后面每层再通过 hc_pre() 和 hc_post() 在这些分支之间做混合.
        h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        # 所有层共享同一个 start_pos, 因为这次前向处理的是同一段绝对位置区间.
        for layer in self.layers:
            h = layer(h, start_pos, input_ids)
        # 把最后一层隐藏状态映射成词表 logits.
        logits = self.head(h, self.hc_head_fn, self.hc_head_scale, self.hc_head_base, self.norm)
        return logits


if __name__ == "__main__":
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")
    torch.manual_seed(0)
    args = ModelArgs(n_hash_layers=0)
    x = torch.randint(0, args.vocab_size, (2, 128))
    model = Transformer(args)

    print(model(x).size())
    for i in range(128, 150):
        print(i, model(x[:, 0:1], i).size())

    h = torch.randn(2, 128, args.hc_mult, args.dim)
    mtp = model.mtp[0]
    print(mtp(h, 0, x).size())
    print(mtp(h[:, 0:1], 1, x[:, 0:1]).size())
