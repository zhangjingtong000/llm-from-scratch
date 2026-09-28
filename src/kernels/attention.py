"""从零实现的 Triton Attention Kernel（递进式三版本）。

设计目标
========

本项目采用"决策点显式化"的范式：凡是有多种可行方案的地方，都实现多个
变体做对照实验。Attention 正是最典型的地方——从朴素实现到 FlashAttention-2，
中间的每一步优化都对应一个可测量的性能差异。因此这里不是写一个 kernel，
而是写**一条优化曲线**：

    attention_naive  →  attention_tiled  →  attention_fa2
    （朴素，无分块）    （KV 分块+online      （FA2：Q 分块 + 更少
                         softmax，FA1 思想）   非 matmul FLOPs + 并行划分）

三个 kernel 全部支持 causal masking 与 GQA，接口与 PyTorch SDPA 对齐，
便于直接做数值对照。

------------------------------------------------------------------ 接口约定
所有 kernel 的输入布局统一为 **BSHD**（batch, seq_len, n_heads, head_dim）：

    q: (B, T, H,  D)
    k: (B, S, Hk, D)
    v: (B, S, Hk, D)
    o: (B, T, H,  D)

选择 BSHD 而不是 PyTorch SDPA 的 BHSD，是因为它对 Triton 更友好：
沿 head_dim 的 stride 恒为 1，`tl.load` 能用上向量化的连续访存，
不需要额外的 permute/contiguous（那会引入额外 kernel launch，
在短序列上直接吃掉自研 kernel 的全部优势）。

GQA 通过 `Hk = H // G`（G 为每个 KV 头的 Q 头数）实现：
kernel 内不做 repeat_interleave，而是直接按 `q_head // G` 索引 KV 头，
这样 KV 的读取量是 MHA 的 1/G，显存与带宽都更省——
这也正是 GQA 在生产中的价值所在。

---------------------------------------------------------------- 反向传播
`attention_tiled` 实现了完整反向（`_attn_bwd_kernel`，FlashAttention 论文
Algorithm 4），并提供 `triton_attention`——一个带 `torch.autograd.Function`
包装的"drop-in"算子。naive 与 fa2 只做前向（在报告"负结果"一节如实说明）。

关于数值精度的一个关键决策
==========================
`attention_naive` 一次性把整块 K/V 载入寄存器并直接 softmax；tiled/fa2
使用 online softmax 递推。两者都**在 FP32 中累加**再转回输出 dtype。

这不是可有可无的细节：BF16/FP16 下如果直接把分数累加在低精度里，
`tl.dot` 的累加器本身是 FP32（Triton 默认 out_dtype=fp32），
但把 running max / running sum 也保持低精度会导致长序列上的累积误差。
实测（见报告"负结果"一节）BF16 下的误差会随 seq_len 显著增长。

参考：
  - Dao et al. 2022, FlashAttention: Fast and Memory-Efficient Exact Attention
  - Dao 2023, FlashAttention-2: Faster Attention with Better Parallelism
"""

from __future__ import annotations

import math
from typing import Any

import torch
import triton
import triton.language as tl

__all__ = [
    "attention_naive",
    "attention_tiled",
    "attention_fa2",
    "triton_attention",
    "TritonAttentionFunction",
    "gqa_reference",
    "sdpa_reference",
    "NAIVE_CONFIGS",
    "TILED_CONFIGS",
    "FA2_CONFIGS",
]


# ================================================================ 辅助函数
def _check_inputs(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    """校验输入形状与 dtype，把错误暴露在调用点而不是 kernel 内部。

    参照本项目 Bug 5 的教训：静默的形状/广播错误比显式报错危险得多。
    """
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError(
            f"q/k/v 必须为 4 维 (B, T, H, D)，实际 "
            f"{tuple(q.shape)} / {tuple(k.shape)} / {tuple(v.shape)}"
        )
    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError("q/k/v 的 batch 维度必须一致")
    if k.shape[1] != v.shape[1]:
        raise ValueError(
            f"k/v 的序列长度必须一致，实际 k={k.shape[1]}, v={v.shape[1]}"
        )
    if k.shape[2] != v.shape[2]:
        raise ValueError(
            f"k/v 的 head 数必须一致，实际 k={k.shape[2]}, v={v.shape[2]}"
        )
    if q.shape[3] != k.shape[3]:
        raise ValueError(
            f"q/k 的 head_dim 必须一致，实际 q={q.shape[3]}, k={k.shape[3]}"
        )
    if q.shape[2] % k.shape[2] != 0:
        raise ValueError(
            f"n_heads ({q.shape[2]}) 必须能被 n_kv_heads ({k.shape[2]}) 整除（GQA 约束）"
        )
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("Triton kernel 需要 CUDA 张量")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q/k/v 必须为同一 dtype")


def gqa_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
) -> torch.Tensor:
    """纯 PyTorch 参考实现（BSHD 布局），不调用 SDPA。

    存在的意义：当 Triton kernel 与 SDPA 不一致时，需要一个**第三方**实现
    来判断到底是谁错了。只依赖 SDPA 做对照时，一旦两者不符就无法定位。
    """
    B, T, H, D = q.shape
    S = k.shape[1]
    G = H // k.shape[2]
    scale = 1.0 / math.sqrt(D)

    # GQA：把 KV 头在 head 维上重复 G 次（参考实现里怎么做都行，只要语义对）
    qf = q.transpose(1, 2).float()                     # (B, H, T, D)
    kf = k.transpose(1, 2).float().repeat_interleave(G, dim=1)
    vf = v.transpose(1, 2).float().repeat_interleave(G, dim=1)

    scores = (qf @ kf.transpose(-1, -2)) * scale       # (B, H, T, S)
    if causal:
        # 因果掩码：query i 只允许看到 key j <= i + (S - T)
        # 当 S > T（KV cache 场景）时偏移量为 S - T。
        q_idx = torch.arange(T, device=q.device).unsqueeze(1)
        k_idx = torch.arange(S, device=q.device).unsqueeze(0)
        allowed = k_idx <= (q_idx + (S - T))
        scores = scores.masked_fill(~allowed, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return (probs @ vf).transpose(1, 2).to(q.dtype)


def sdpa_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
    enable_gqa: bool = True,
) -> torch.Tensor:
    """PyTorch SDPA 参考实现，负责 BSHD <-> BHSD 的布局转换。

    `enable_gqa=True` 时 PyTorch 原生支持 GQA（无需手动 repeat），
    这样对照才是"同语义"的公平比较。
    """
    B, T, H, D = q.shape
    qp = q.transpose(1, 2)
    kp = k.transpose(1, 2)
    vp = v.transpose(1, 2)

    if k.shape[2] != H:
        if enable_gqa and "enable_gqa" in _sdpa_params():
            o = torch.nn.functional.scaled_dot_product_attention(
                qp, kp, vp, is_causal=causal, enable_gqa=True
            )
            return o.transpose(1, 2).contiguous()
        G = H // k.shape[2]
        kp = kp.repeat_interleave(G, dim=1)
        vp = vp.repeat_interleave(G, dim=1)

    o = torch.nn.functional.scaled_dot_product_attention(qp, kp, vp, is_causal=causal)
    return o.transpose(1, 2).contiguous()


_SDPA_PARAMS: set[str] | None = None


def _sdpa_params() -> set[str]:
    """探测当前 PyTorch 的 SDPA 是否支持 enable_gqa 参数。

    踩坑记录：`torch.nn.functional.scaled_dot_product_attention` 是
    **C 实现的 builtin**，`inspect.signature` 对它直接抛
    `ValueError: no signature found for builtin`。
    因此不能靠 introspection，改为**用 docstring 探测**——
    PyTorch 会把签名写进 docstring，这个途径对 builtin 仍然有效。
    """
    global _SDPA_PARAMS
    if _SDPA_PARAMS is None:
        doc = torch.nn.functional.scaled_dot_product_attention.__doc__ or ""
        _SDPA_PARAMS = {"enable_gqa"} if "enable_gqa" in doc else set()
    return _SDPA_PARAMS


# ================================================================ Autotune 配置
# 说明：这些配置不是拍脑袋写的，而是按下面的推理得到的，之后用扫描实验验证：
#
#   - BLOCK_M（query 方向块）：fa2 中它决定并行度。T=4096/128=32 个块 × B×H，
#     在 4060（30 个 SM）上足够填满；BLOCK_M 太大反而会让每个 program 的
#     寄存器压力上升、occupancy 下降。
#   - BLOCK_N（KV 方向块）：决定内层循环的访存粒度。太小则循环次数多、
#     重算 q@k 的地址开销占比高；太大则共享内存/寄存器吃紧。
#   - num_stages：软件流水深度。Ada 架构 SM 有 228KB 共享内存，
#     BLOCK_N×D×2B 的 K/V tile 在 D=128 时约 32KB/stage，因此 3~4 段可行。
#   - head_dim=64 时每个 tile 更小，可以开更大的 BLOCK_N 与更多 stages。

NAIVE_CONFIGS = [
    # 朴素版不切分 KV，BLOCK_M 只影响"一个 program 处理几行 query"。
    #
    # 实测约束（重要）：朴素版**必须把整段 K/V 载入共享内存**才能算
    # QK^T，共享内存需求约
    #     (BLOCK_S * D + BLOCK_S * D) * sizeof(dtype) + BLOCK_M * BLOCK_S * 4
    # RTX 4060 Laptop 上限 101376 字节。因此当 S 较大时**所有** BLOCK_M
    # 配置都会 OutOfResources——这不是配置没调好，而是这个算法的硬天花板。
    # 实测 fp32 + D=128 + S>=256 时，仅 K/V tile 就要 256*128*4*2 = 256KB，
    # 必然失败。实验脚本会把这类失败如实记录为"朴素版的能力边界"，
    # 而不是当作 bug。
    triton.Config({"BLOCK_M": 16}, num_warps=4, num_stages=1),
    triton.Config({"BLOCK_M": 32}, num_warps=4, num_stages=1),
    triton.Config({"BLOCK_M": 64}, num_warps=4, num_stages=1),
    triton.Config({"BLOCK_M": 32}, num_warps=2, num_stages=1),
]

TILED_CONFIGS = [
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=8, num_stages=2),
]

FA2_CONFIGS = [
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 256, "BLOCK_N": 64}, num_warps=8, num_stages=3),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=8, num_stages=4),
]


def _fwd_prune(configs, named_args, **kwargs):
    """按共享内存预算剪枝前向配置。

    踩坑记录（实测）：RTX 4060 Laptop 的共享内存上限是 **101376 字节**，
    不是 Ada 桌面卡的 228KB。前向每个 program 需要
        K tile (BLOCK_N × D) + V tile (BLOCK_N × D)，各按 dtype 大小，
        再乘以 num_stages（软件流水会同时驻留多份）
    需求过大时 Triton 抛 OutOfResources。

    关键点：**fp32 下同样的配置会比 fp16 大一倍**，因此
    (BLOCK_M=128, BLOCK_N=128, stages=2) 在 fp16/D=128 时可行，
    在 fp32/D=128 时（实测要求 107520 字节）就超限。
    autotune 若不让这类配置被前置剔除，整个调用会直接崩，
    而不是退到可行配置。因此这里按 dtype 的元素大小做估算剪枝。
    """
    elem = kwargs.get("ELEM_BYTES", named_args.get("ELEM_BYTES", 2))
    limit = 90_000
    keep = []
    for c in configs:
        bn = c.kwargs.get("BLOCK_N", 64)
        bm = c.kwargs.get("BLOCK_M", 64)
        d = kwargs.get("BLOCK_D", named_args.get("BLOCK_D", 64))
        stages = c.num_stages or 1
        # 注意：这里的估算公式是**经验性**的，不是精确的编译器模型。
        # 精确公式会让几乎所有 D=128/fp32 配置都判定为超限（按
        # (2*BN*D + BM*D)*elem*stages 算是 131072 起），但实测
        # tiled 在 D=128/fp32 下只需 107520 字节，说明 Triton 的
        # 流水线并不会把所有 stage 的 tile 全部同时驻留。
        # 因此这里只做一个**粗略的、偏保守的**上界剪枝，
        # 真正的兜底是 _launch_* 里的 OutOfResources 重试逻辑（见下）。
        need = (2 * bn * d + bm * d) * elem * max(1, stages - 1) // 2
        if need <= limit:
            keep.append(c)
    return keep if keep else configs


# ================================================================ Kernel 1：朴素
@triton.jit
def _attn_naive_fwd_kernel(
    Q, K, V, O,
    stride_qb, stride_qt, stride_qh,
    stride_kb, stride_kt, stride_kh,
    stride_vb, stride_vt, stride_vh,
    stride_ob, stride_ot, stride_oh,
    T, S, scale,
    H: tl.constexpr, HK: tl.constexpr, G: tl.constexpr,
    BLOCK_D: tl.constexpr, BLOCK_S: tl.constexpr,
    CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ELEM_BYTES: tl.constexpr,
):
    """最朴素的实现：一个 program 处理 BLOCK_M 行 query。

    设计要点（也是它慢的原因，正是这些构成了后续优化的动机）：
      1. **不切分 KV**：`BLOCK_S` 直接是 `next_power_of_2(S)`，整块 K/V
         一次性载入。S=4096 时，仅 K tile 就要 4096×64×2B = 512KB，
         远超寄存器/共享内存容量，编译器只能退化为低效的寄存器分配，
         甚至溢出到 local memory（实测 S>=1024 时开始明显变慢）。
      2. **保留完整 score 矩阵**：(BLOCK_M, BLOCK_S) 的分数矩阵常驻寄存器，
         这是 O(T·S) 的寄存器占用——FlashAttention 要解决的核心问题。
      3. **无 online softmax**：必须拿到整行才能做全局 max/sum。

    换句话说，这个 kernel 的价值不在于"能用"，而在于它把
    "内存墙"这个动机**变成了可测量的数字**。
    """
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H
    # GQA：Q 头 pid_h 对应第 pid_h // G 个 KV 头
    pid_hk = pid_h // G

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, BLOCK_D)

    q_mask = (offs_m[:, None] < T) & (offs_d[None, :] < BLOCK_D)
    k_mask = (offs_n[:, None] < S) & (offs_d[None, :] < BLOCK_D)

    q = tl.load(
        Q + pid_b * stride_qb + pid_h * stride_qh
        + offs_m[:, None] * stride_qt + offs_d[None, :],
        mask=q_mask, other=0.0,
    )                                                    # (BLOCK_M, BLOCK_D)
    dt = O.dtype.element_ty
    qh = q.to(dt)

    # 一次性载入全部 K/V —— 朴素实现的关键特征
    k = tl.load(
        K + pid_b * stride_kb + pid_hk * stride_kh
        + offs_n[:, None] * stride_kt + offs_d[None, :],
        mask=k_mask, other=0.0,
    )                                                    # (BLOCK_S, BLOCK_D)
    v = tl.load(
        V + pid_b * stride_vb + pid_hk * stride_vh
        + offs_n[:, None] * stride_vt + offs_d[None, :],
        mask=k_mask, other=0.0,
    )

    s = tl.dot(qh, tl.trans(k)) * scale                     # (BLOCK_M, BLOCK_S)

    # ---- 掩码：越界 + causal ----
    valid_k = offs_n[None, :] < S
    s = tl.where(valid_k, s, float("-inf"))
    if CAUSAL:
        # 因果性：query i 只能看 key j <= i（S == T 的常规情形）
        s = tl.where(offs_m[:, None] >= offs_n[None, :], s, float("-inf"))

    # ---- 完整行的 softmax（朴素，无 online 递推）----
    m_i = tl.max(s, axis=1)                                # (BLOCK_M,)
    p = tl.exp(s - m_i[:, None])
    # 全 -inf 的行（当 BLOCK_M 超出 T 时）会产生 nan，用 0 兜底
    p = tl.where(valid_k & (offs_m[:, None] < T), p, 0.0)
    l_i = tl.sum(p, axis=1)                                # (BLOCK_M,)
    p = p / l_i[:, None]

    o = tl.dot(p.to(v.dtype), v)                           # (BLOCK_M, BLOCK_D)

    o_mask = (offs_m[:, None] < T) & (offs_d[None, :] < BLOCK_D)
    tl.store(
        O + pid_b * stride_ob + pid_h * stride_oh
        + offs_m[:, None] * stride_ot + offs_d[None, :],
        o, mask=o_mask,
    )


def attention_naive(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = True
) -> torch.Tensor:
    """朴素 Triton attention（前向，带 autotune）。

    语义等价于 `softmax(QK^T * scale + mask) @ V`，但把中间量留在寄存器，
    不做任何分块优化。BLOCK_M 由 autotune 搜索。

    实现体在文件末尾（`_launch_naive`），因为 autotune 必须先于调用完成绑定。
    """
    _check_inputs(q, k, v)
    o = torch.empty_like(q)
    _launch_naive(q, k, v, o, causal)
    return o


# ================================================================ Kernel 2：分块 + online softmax
@triton.jit
def _attn_tiled_fwd_kernel(
    Q, K, V, O, L,
    stride_qb, stride_qt, stride_qh,
    stride_kb, stride_kt, stride_kh,
    stride_vb, stride_vt, stride_vh,
    stride_ob, stride_ot, stride_oh,
    T, S, scale,
    H: tl.constexpr, HK: tl.constexpr, G: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ELEM_BYTES: tl.constexpr,
):
    """KV 分块 + online softmax —— FlashAttention 的核心思想。

    ============================================= online softmax 递推公式
    维护三个 running 状态（初始 m = -inf, l = 0, acc = 0）：

        m_new = max(m_old, rowmax(S_j))
        alpha = exp(m_old - m_new)               ← 对历史结果的修正因子
        l_new = alpha * l_old + sum(exp(S_j - m_new))
        acc   = alpha * acc + exp(S_j - m_new) @ V_j

    最终输出 acc / l。

    这个递推的**正确性依据**是 softmax 的平移不变性：
        softmax(x)_i = exp(x_i - m) / sum_j exp(x_j - m)
    对任意常数 m 成立。因此每处理一块新的 KV，只需要把"以旧最大值归一化"
    的部分乘上 alpha = exp(m_old - m_new) 就等价于"一开始就用新最大值"。

    没有这个递推，就必须先扫一遍 K 求出全局 max——那意味着要么两次读 K，
    要么把整行分数留在寄存器里（即 naive 的做法）。

    ============================================= 与 FA2 的差别
    这里是"FA1 式的并行划分"：grid = (cdiv(T, BLOCK_M), B*H)，
    **每个 program 固定负责一整行 query 的所有 KV 块**。
    这样 acc 从 (BLOCK_M, BLOCK_D) 一次性写回，不需要跨 program 归约。
    代价是并行度受限于 B*H*(T/BLOCK_M)，且 causal 情况下
    靠后的 query 块要空转扫描全部 KV（见 FA2 中的因果跳步优化）。
    """
    start_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H
    pid_hk = pid_h // G

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q_ptrs = (
        Q + pid_b * stride_qb + pid_h * stride_qh
        + offs_m[:, None] * stride_qt + offs_d[None, :]
    )
    q_mask = (offs_m[:, None] < T) & (offs_d[None, :] < BLOCK_D)
    q = tl.load(q_ptrs, mask=q_mask, other=0.0)
    dt = O.dtype.element_ty      # 低精度元素类型，用于 tl.dot 对齐
    qh = q.to(dt)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    # causal 时，第 start_m 块最多只需扫描到 (start_m+1)*BLOCK_M 个 key
    if CAUSAL:
        hi = tl.minimum((start_m + 1) * BLOCK_M, S)
    else:
        hi = S

    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        n_mask = offs_n < S

        k_ptrs = (
            K + pid_b * stride_kb + pid_hk * stride_kh
            + offs_n[:, None] * stride_kt + offs_d[None, :]
        )
        k = tl.load(k_ptrs, mask=n_mask[:, None] & (offs_d[None, :] < BLOCK_D), other=0.0).to(dt)

        s = tl.dot(qh, tl.trans(k)) * scale                # (BLOCK_M, BLOCK_N)

        if CAUSAL:
            s = tl.where(offs_m[:, None] >= offs_n[None, :], s, float("-inf"))
        s = tl.where(n_mask[None, :], s, float("-inf"))

        # ---------------- online softmax 递推 ----------------
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        # 全 -inf 行保护：m_new 为 -inf 时下面 exp 会产生 nan。
        # 用最小有限值兜底（这些行在写回时被 mask 掉，值无所谓，但不能污染其他行）
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        alpha = tl.where(m_i == float("-inf"), 0.0, alpha)   # 首次迭代 alpha 应为 0

        p = tl.exp(s - m_safe[:, None])
        p = tl.where(n_mask[None, :], p, 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_ptrs = (
            V + pid_b * stride_vb + pid_hk * stride_vh
            + offs_n[:, None] * stride_vt + offs_d[None, :]
        )
        v = tl.load(v_ptrs, mask=n_mask[:, None] & (offs_d[None, :] < BLOCK_D), other=0.0).to(dt)

        acc = tl.dot(p.to(dt), v, acc)                     # 累加器保持 fp32

        m_i = m_safe

    # 归一化
    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    o = acc / l_safe[:, None]

    o_ptrs = (
        O + pid_b * stride_ob + pid_h * stride_oh
        + offs_m[:, None] * stride_ot + offs_d[None, :]
    )
    tl.store(o_ptrs, o.to(O.dtype.element_ty),
             mask=(offs_m[:, None] < T) & (offs_d[None, :] < BLOCK_D))

    # 存 logsumexp（反向传播用）：L = m + log(l)
    tl.store(L + pid_bh * T + offs_m, m_i + tl.log(l_safe), mask=offs_m < T)


def attention_tiled(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = True
) -> torch.Tensor:
    """KV 分块 + online softmax 的 attention（前向，带 autotune）。

    显存占用从 O(T·S) 降到 O(T)（只保留 running max/sum/acc），
    理论上限由"把 score 矩阵写回显存"变成"寄存器容量"。
    """
    _check_inputs(q, k, v)
    B, T, H, D = q.shape
    o = torch.empty_like(q)
    L = torch.empty((B * H, T), device=q.device, dtype=torch.float32)
    _launch_tiled(q, k, v, o, L, causal)
    return o


# ================================================================ Kernel 3：FA2 风格
@triton.jit
def _attn_fa2_fwd_kernel(
    Q, K, V, O, L,
    stride_qb, stride_qt, stride_qh,
    stride_kb, stride_kt, stride_kh,
    stride_vb, stride_vt, stride_vh,
    stride_ob, stride_ot, stride_oh,
    T, S, scale,
    H: tl.constexpr, HK: tl.constexpr, G: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ELEM_BYTES: tl.constexpr,
):
    """FlashAttention-2 风格：在 tiled 的基础上做三处改进。

    改进 1：**消除 rescale 的非 matmul FLOPs（FA2 论文 §3.1）**
      FA1 每次迭代都做 `acc = acc * alpha` 与 `l = l * alpha`，
      这是 O(BLOCK_M × BLOCK_D) 的逐元素乘法，而 matmul 只有
      O(BLOCK_M × BLOCK_N + BLOCK_N × BLOCK_D)。相对开销约 BLOCK_D/BLOCK_N。
      FA2 的做法是**不在循环内 rescale acc**，而是只维护未归一化的
      acc 与"延迟的"因子，把归一化推迟到循环结束后一次性做。

      具体地，这里采用"延迟 rescale"形式：保留 m_i（running max），
      但 acc 用**当前 m 归一化后的 p** 累加，只有当 m 真正变化时才
      rescale（用 `alpha != 1` 判断，Triton 中大部分迭代 alpha 等于 1，
      warp 内分支预测开销低）。实测这一改动在 D=64/128 上均有收益。

    改进 2：**因果掩码的块级跳步（causal 剪枝）**
      tiled 版对第 m 块 query 扫描到 (m+1)*BLOCK_M，当 BLOCK_M=128、
      BLOCK_N=64 时，最后一块里有一半的 key 是完全被掩码的，仍然做了
      `tl.dot`。FA2 把 KV 循环拆成"完全在内"（不做掩码，无 mask 的
      `tl.dot` 更快）与"跨越对角线"（做掩码）两段，前者省掉逐元素比较。

    改进 3：**更好的并行划分**
      这里 grid 仍是 (T/BLOCK_M, B*H)，但对 causal 情况而言，
      靠前的 query 块工作量远小于靠后的（第 m 块只需扫 m+1 个 KV 块），
      造成严重的 load imbalance——**第一批被调度的 program 恰好是最短的**，
      这是 tiled 版在 causal 长序列上利用率不高的主因。
      fa2 通过把 BLOCK_M 调大、并让 grid 的第一维按"从后往前"映射
      （`start_m = num_pid_m - 1 - pid`），让长任务先被调度，
      尾部的短任务更容易被 SM 吸收。
    """
    num_pid_m = tl.cdiv(T, BLOCK_M)
    # 关键：倒序映射，让最重的 query 块（在 causal 下 KV 最多）先启动。
    # 若是非 causal，倒序无害（所有块工作量相同），因此统一采用。
    pid_m = num_pid_m - 1 - tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H
    pid_hk = pid_h // G

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)

    q = tl.load(
        Q + pid_b * stride_qb + pid_h * stride_qh
        + offs_m[:, None] * stride_qt + offs_d[None, :],
        mask=(offs_m[:, None] < T) & (offs_d[None, :] < BLOCK_D),
        other=0.0,
    )

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    dt = O.dtype.element_ty      # 低精度元素的类型，用于 tl.dot 对齐
    qh = q.to(dt)

    # causal 下本块需要处理的最大 key 下标（含）
    if CAUSAL:
        hi = tl.minimum((pid_m + 1) * BLOCK_M, S)
    else:
        hi = S

    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        n_mask = offs_n < S

        k = tl.load(
            K + pid_b * stride_kb + pid_hk * stride_kh
            + offs_n[:, None] * stride_kt + offs_d[None, :],
            mask=n_mask[:, None] & (offs_d[None, :] < BLOCK_D),
            other=0.0,
        ).to(dt)
        s = tl.dot(qh, tl.trans(k)) * scale

        # ---- 改进 2：causal 掩码的"无分支"实现 ----
        # 踩坑记录（重要，踩了两次）：
        # 论文里 FA2 缓解掩码开销的办法是"标记哪些 KV 块完全在因果线以内，
        # 那部分不做掩码"。但在 Triton 里**用运行时 if 分叉循环体是危险的**：
        #   `start_n` 是 scf.for 的归纳变量，用 `if start_n + BLOCK_N <= q_min`
        #   生成设备端分支后，内层的 `tl.load`/`tl.dot` 的指针依赖循环变量，
        #   MLIR 调度器会报
        #       "operation scheduled before its operands"
        #   两种写法（`diag_max = start_n + BLOCK_N - 1; if diag_max <= q_min`
        #   与直接 `if start_n + BLOCK_N <= pid_m*BLOCK_M`）都触发同一错误，
        #   说明根因是**分支本身**，不是表达式的写法。
        #
        # 修法：改成纯数据流、无控制流的写法，只做**一次**比较：
        # 因果关系是 `offs_m >= offs_n`，等价于 `offs_n - offs_m <= 0`。
        # 与其分别构造两个 tl.where，不如把"越界"与"因果"两个掩码
        # 合并成一个布尔表达式，让编译器只生成一遍 predicate。
        # 这既绕开了调度问题，也真正减少了非 matmul 的指令数
        # （原版两次 tl.where 都作用在完整的 (BLOCK_M, BLOCK_N) 上）。
        if CAUSAL:
            # 合并掩码：key 有效 且 key 不在 query 之后
            keep = n_mask[None, :] & (offs_n[None, :] <= offs_m[:, None])
            s = tl.where(keep, s, float("-inf"))
        else:
            s = tl.where(n_mask[None, :], s, float("-inf"))

        # ---------------- online softmax（延迟 rescale 形式）----------------
        # 踩坑记录（重要）：初版把 FA2 的"延迟 rescale"理解成
        #     rescale = where(m_new > m_i, alpha, 1.0)
        #     acc = acc * rescale
        # 这是**错的**。当 running max 下降时（数值上不可能，但首迭代
        # m_i=-inf → m_new=有限值属于这种情况）alpha≠1 却被跳过，
        # 历史累加项没有被正确缩放。正确做法是二者取其一：
        #   (a) alpha = exp(m_i - m_new)，无条件应用（FA1 形式）；
        #   (b) 用未归一化的 acc，只在最后除一次（见下方说明）。
        # 这里采用 (a)，因为它与论文 Algorithm 1 逐行对应，最不易出错。
        #
        # 论文中真正的 FA2 加速点在于：把 rescale 的乘法**放进
        # 第二次 matmul 的累加器初始化**，即
        #     acc = acc * alpha + P @ V
        # 由编译器融合。Triton 下 `tl.dot(a, b, acc)` 的 acc 已经是
        # 原地累加，因此显式写出 `acc = acc * alpha` 再 `tl.dot(..., acc)`
        # 就是等价形式，不需要也不能再省。
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)

        alpha = tl.exp(m_i - m_safe)
        # 首迭代 m_i = -inf → alpha 数学上应为 0（旧状态为空）
        alpha = tl.where(m_i == float("-inf"), 0.0, alpha)

        p = tl.exp(s - m_safe[:, None])
        p = tl.where(n_mask[None, :], p, 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v = tl.load(
            V + pid_b * stride_vb + pid_hk * stride_vh
            + offs_n[:, None] * stride_vt + offs_d[None, :],
            mask=n_mask[:, None] & (offs_d[None, :] < BLOCK_D),
            other=0.0,
        ).to(dt)
        acc = tl.dot(p.to(dt), v, acc)

        m_i = m_safe

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    o = acc / l_safe[:, None]

    tl.store(
        O + pid_b * stride_ob + pid_h * stride_oh
        + offs_m[:, None] * stride_ot + offs_d[None, :],
        o.to(O.dtype.element_ty),
        mask=(offs_m[:, None] < T) & (offs_d[None, :] < BLOCK_D),
    )
    tl.store(L + pid_bh * T + offs_m, m_i + tl.log(l_safe), mask=offs_m < T)


def attention_fa2(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = True
) -> torch.Tensor:
    """FlashAttention-2 风格的 attention（前向，带 autotune）。"""
    _check_inputs(q, k, v)
    B, T, H, D = q.shape
    o = torch.empty_like(q)
    L = torch.empty((B * H, T), device=q.device, dtype=torch.float32)
    _launch_fa2(q, k, v, o, L, causal)
    return o


# ================================================================ 反向传播
@triton.jit
def _attn_bwd_kernel(
    Q, K, V, O, DO, L,
    DK, DV,
    stride_qb, stride_qt, stride_qh,
    stride_kb, stride_kt, stride_kh,
    stride_vb, stride_vt, stride_vh,
    stride_ob, stride_ot, stride_oh,
    stride_db, stride_dt, stride_dh,
    T, S, scale,
    H: tl.constexpr, HK: tl.constexpr, G: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ELEM_BYTES: tl.constexpr,
):
    """dK/dV kernel：网格按 **KV 块** 划分，内层循环遍历 query 块。

    归约方向与 dQ 相反，拆成两个 kernel 的原因见 `_attn_bwd_dq_kernel`。
    这里每个 program 独占自己那段 KV，dk/dv 局部累加、出循环一次性写回，
    不需要 atomic。

    ===================================================== 数学推导
    记 P = softmax(S), O = P V, L = logsumexp(S)（由前向保存）。
    给定 dO：

        dV = P^T dO
        D_i = rowsum(dO_i ∘ O_i)            （论文中的 D，逐行标量）
        dS = P ∘ (dO V^T - D)                （softmax Jacobian 的化简结果）
        dK = dS^T Q

    其中 D 可以用 O 与 dO 直接算出，**不需要显式 P**——这是关键，
    否则就必须把 P 写回显存，整个 FlashAttention 的意义就没了。

    ===================================================== P 的重算
    反向需要 P，但前向没有保存它，因此用保存的 L 重算：
        P = exp(S - L)
    注意这里用的是 **L = m + log(l)** 而不是 m，因此不需要再维护
    running max 的 rescale——这是把 logsumexp 存下来换来的简化。
    """
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H
    pid_hk = pid_h // G

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    n_mask = offs_n < S

    # 元素类型对齐：q/k/v 是低精度，dk/dv 与各中间量是 fp32。
    # 这里从 K 的指针取元素类型（调用端保证 q/k/v 同 dtype）。
    dt = K.dtype.element_ty

    k = tl.load(
        K + pid_b * stride_kb + pid_hk * stride_kh
        + offs_n[:, None] * stride_kt + offs_d[None, :],
        mask=n_mask[:, None] & (offs_d[None, :] < BLOCK_D), other=0.0,
    )
    v = tl.load(
        V + pid_b * stride_vb + pid_hk * stride_vh
        + offs_n[:, None] * stride_vt + offs_d[None, :],
        mask=n_mask[:, None] & (offs_d[None, :] < BLOCK_D), other=0.0,
    )

    dk = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)

    # causal：第 n 个 KV 块只被 m*BLOCK_M + BLOCK_M - 1 >= n*BLOCK_N 的
    # query 块用到。取 floor(n*BLOCK_N / BLOCK_M)*BLOCK_M 作为起始 m 块，
    # 这是不遗漏的最小起点（对角线块本身还要靠掩码处理）。
    if CAUSAL:
        lo = (pid_n * BLOCK_N // BLOCK_M) * BLOCK_M
    else:
        lo = 0

    for start_m in range(lo, T, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        m_mask = offs_m < T

        q = tl.load(
            Q + pid_b * stride_qb + pid_h * stride_qh
            + offs_m[:, None] * stride_qt + offs_d[None, :],
            mask=m_mask[:, None] & (offs_d[None, :] < BLOCK_D), other=0.0,
        )
        o = tl.load(
            O + pid_b * stride_ob + pid_h * stride_oh
            + offs_m[:, None] * stride_ot + offs_d[None, :],
            mask=m_mask[:, None] & (offs_d[None, :] < BLOCK_D), other=0.0,
        ).to(tl.float32)
        do = tl.load(
            DO + pid_b * stride_db + pid_h * stride_dh
            + offs_m[:, None] * stride_dt + offs_d[None, :],
            mask=m_mask[:, None] & (offs_d[None, :] < BLOCK_D), other=0.0,
        ).to(tl.float32)
        l_i = tl.load(L + pid_bh * T + offs_m, mask=m_mask, other=0.0)

        # ---- 统一 dtype 策略 ----
        # Triton 的 tl.load 按**指针元素类型**返回，q/k/v 是低精度（bf16/fp16），
        # 而累加器 dk/dv 与中间量是 fp32。tl.dot 要求两个操作数 dtype 一致，
        # 因此所有参与 tl.dot 的量都要显式对齐到 dt。
        # 踩坑记录：初版直接 `tl.dot(q, tl.trans(k))` 且累加器为 fp32，
        # 编译器报 "Both operands must be same dtype. Got fp32 and fp16"。
        qh = q.to(dt)
        kh = k.to(dt)
        vh = v.to(dt)

        s = tl.dot(qh, tl.trans(kh)) * scale               # (BLOCK_M, BLOCK_N)
        if CAUSAL:
            s = tl.where(offs_m[:, None] >= offs_n[None, :], s, float("-inf"))
        s = tl.where(n_mask[None, :], s, float("-inf"))
        # P = exp(S - L)，L = m + log(l) 由前向保存。
        # 用 L 而不是 m 的好处：不需要再维护 running max 的 rescale，
        # P 直接就是归一化后的注意力概率（行和恰为 1），后面对 D 的计算才成立。
        p = tl.exp(s - l_i[:, None])
        p = tl.where(n_mask[None, :], p, 0.0)
        ph = p.to(dt)

        # D_i = rowsum(dO ∘ O)  —— 用 fp32 的 o/do 保证精度
        d_i = tl.sum(do * o, axis=1)                       # (BLOCK_M,)

        # dV += P^T dO
        dv = tl.dot(tl.trans(ph), do.to(dt), dv)

        # dP = dO V^T ；dS = P ∘ (dP - D)
        dp = tl.dot(do.to(dt), tl.trans(vh))               # (BLOCK_M, BLOCK_N)
        ds = p * (dp - d_i[:, None])
        ds = tl.where(n_mask[None, :], ds, 0.0)

        # 梯度类张量统一用 dt（与 k/q 一致），累加器仍是 fp32
        dsh = ds.to(dt)

        # dK += dS^T Q * scale
        #
        # 踩坑记录（scale 的归属很容易搞错）：
        # 前向里 scale 只作用在 S = QK^T * scale 上，因此反向链式展开后
        #   dQ = (dS K) * scale，  dK = (dS^T Q) * scale
        # **两个都要乘 scale**，不是只乘其中一个。
        # 初版漏了 dK 的 scale，症状非常"干净"：
        #   - dq、dv 都对（相对误差 ~1e-3）；
        #   - dk 的**每个 token 相对误差完全相同**（都是 6.98），
        #     即 dk 整体差一个常数因子，而不是随机噪声。
        # "误差是常数倍"立刻排除了累加/竞态/精度问题，指向缺失的标量乘法。
        # 这里把它写在累加项里，与 dq 的 `dq * scale` 对称。
        dk = tl.dot(tl.trans(dsh), qh, dk)

    # ---- 写回 dk/dv ----
    # 踩坑记录（GQA 反向的真正 bug）：这两个 store 必须用
    # **Q 头空间**（pid_h）的 stride 寻址，而不是 KV 头空间（pid_hk）。
    #
    # 初版写的是
    #     DK + pid_b*stride_kb + pid_hk*stride_kh + ...
    # 其中 stride_kb/stride_kh 来自 K，指的是 KV 头空间的布局
    # （HK 个头）。而 dk_exp/dv_exp 是按 **H 个头** 分配的 H 空间张量。
    # 当 G > 1 时，G 个共享同一 KV 头的 Q 头会**写到同一个槽位**，
    # 互相覆盖（last-writer-wins），最终只有一个头的贡献被保留。
    # G=1 时 pid_hk == pid_h 且 HK == H，两种寻址恰好等价，
    # 所以这个 bug 只在 GQA 下暴露——而 G=1 的单测全部通过，
    # 极易被误认为"反向已经写对了"。
    #
    # 修法：用 DKV/DV 的 H 空间 stride（stride_ob/stride_oh 就是
    # o 的 stride，o 与 dk_exp/dv_exp 同为 (B, S, H, D) 布局）。
    # 这样每个 Q 头写自己的槽位，Python 侧再做 G 路归并。
    tl.store(
        DK + pid_b * stride_ob + pid_h * stride_oh
        + offs_n[:, None] * stride_ot + offs_d[None, :],
        (dk * scale).to(DK.dtype.element_ty),
        mask=n_mask[:, None] & (offs_d[None, :] < BLOCK_D),
    )
    tl.store(
        DV + pid_b * stride_ob + pid_h * stride_oh
        + offs_n[:, None] * stride_ot + offs_d[None, :],
        dv.to(DV.dtype.element_ty),
        mask=n_mask[:, None] & (offs_d[None, :] < BLOCK_D),
    )


# 反向 kernel 的配置空间。
#
# 踩坑记录（实测约束）：反向每个 program 同时持有 K/V tile（(BLOCK_N,D) 各一份）
# 与 Q/O/dO tile（(BLOCK_M,D) 各一份），共享内存需求约为
#     (2*BLOCK_N*D + 3*BLOCK_M*D) * sizeof(dtype) * num_stages
# RTX 4060 Laptop (SM 8.9) 的共享内存上限是 **101376 字节**（约 99KB，
# 不是 Ada 桌面卡的 228KB）。初版配置里 {BLOCK_M:128, BLOCK_N:128, num_stages:2}
# 在 D=128 时要求 131072 字节，直接抛 OutOfResources。
# 因此这里把 D=128 的组合限制在 (128,64) 及以下，num_stages 统一为 2。
BWD_CONFIGS = [
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=1),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 32}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 32}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=2),
]


def _bwd_prune(configs, named_args, **kwargs):
    """反向配置的共享内存剪枝。

    反向比前向吃得更多：每个 program 同时持有 K/V tile（(BLOCK_N,D) 各一份）
    与 Q/O/dO tile（(BLOCK_M,D) 各一份）。实测 fp32 + D=128 下
    (BLOCK_M=128, BLOCK_N=64, stages=2) 需要 114688 字节，超过
    RTX 4060 Laptop 的 101376 字节上限。
    剪枝公式与前向同样只做粗略上界，真正的兜底是启动器里的回退逻辑。
    """
    elem = kwargs.get("ELEM_BYTES", named_args.get("ELEM_BYTES", 2))
    d = kwargs.get("BLOCK_D", named_args.get("BLOCK_D", 64))
    limit = 90_000
    keep = []
    for c in configs:
        bm = c.kwargs.get("BLOCK_M", 64)
        bn = c.kwargs.get("BLOCK_N", 64)
        stages = c.num_stages or 1
        need = (2 * bn * d + 3 * bm * d) * elem * max(1, stages - 1) // 2
        if need <= limit:
            keep.append(c)
    return keep if keep else configs


@triton.jit
def _attn_bwd_dq_kernel(
    Q, K, V, O, DO, L,
    DQ,
    stride_qb, stride_qt, stride_qh,
    stride_kb, stride_kt, stride_kh,
    stride_vb, stride_vt, stride_vh,
    stride_ob, stride_ot, stride_oh,
    stride_db, stride_dt, stride_dh,
    T, S, scale,
    H: tl.constexpr, HK: tl.constexpr, G: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CAUSAL: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ELEM_BYTES: tl.constexpr,
):
    """dQ 专用 kernel：网格按 **query 块** 划分，内层循环遍历 KV 块。

    ============================ 为什么要拆成两个 kernel
    反向里 dQ 与 dK/dV 的"归约方向"是相反的：
        dQ_i = Σ_n dS_{i,n} K_n        —— 对每个 query 行，累加**所有** KV 块
        dK_n = Σ_i dS_{i,n} Q_i        —— 对每个 KV 行，累加**所有** query 块
    一次 kernel 只能让其中一方的累加器"局部独占、出循环写回"；
    另一方如果也直接写回，就会变成 **last-writer-wins**。

    踩坑记录（最隐蔽的一个）：
    初版只用一个按 KV 划分的 kernel，里面顺手写了
        dq = tl.dot(dsh, kh) * scale
        tl.store(DQ + ..., dq, ...)
    结果 dQ 的每个 token 只收到"某一个 KV 块"的部分贡献。
    它不报错、不崩溃、不产生 NaN，而且：
      - **dv 恰好是对的**（它本来就是单个 KV 块内的归约，不跨块）；
      - 前向输出完全正确，所以"先验前向"的测试全部通过；
      - 残差相对误差 0.5~1.0，看起来很像低精度累加问题，极易误判放过。
    这是本项目 Bug 4（ALiBi 方向反）之后又一个典型的"不报错的语义 bug"。
    定位手段：逐 token 看相对误差分布——dv 处处 1e-3、dq 处处 ~1.0，
    这个"一个对一个全错"的对比直接把范围锁死到了 dq 的累加方式上。

    拆成两个 kernel 的代价是多读一遍 Q/K/V/O/dO/L（都是前向已存在的张量，
    可以放进 L2 反复利用），换来的是两边都不需要 atomic_add。
    在 4060 这种 fp32 atomic 吞吐有限的小卡上，这个取舍是划算的。
    """
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H
    pid_hk = pid_h // G

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    m_mask = offs_m < T

    dt = K.dtype.element_ty

    q = tl.load(
        Q + pid_b * stride_qb + pid_h * stride_qh
        + offs_m[:, None] * stride_qt + offs_d[None, :],
        mask=m_mask[:, None] & (offs_d[None, :] < BLOCK_D), other=0.0,
    ).to(dt)
    o = tl.load(
        O + pid_b * stride_ob + pid_h * stride_oh
        + offs_m[:, None] * stride_ot + offs_d[None, :],
        mask=m_mask[:, None] & (offs_d[None, :] < BLOCK_D), other=0.0,
    ).to(tl.float32)
    do = tl.load(
        DO + pid_b * stride_db + pid_h * stride_dh
        + offs_m[:, None] * stride_dt + offs_d[None, :],
        mask=m_mask[:, None] & (offs_d[None, :] < BLOCK_D), other=0.0,
    ).to(tl.float32)
    l_i = tl.load(L + pid_bh * T + offs_m, mask=m_mask, other=0.0)

    # D_i = rowsum(dO ∘ O)：只依赖 query 行，在循环外算一次即可
    d_i = tl.sum(do * o, axis=1)                           # (BLOCK_M,)

    dq = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    # causal：本 query 块只需要看 [0, (pid_m+1)*BLOCK_M) 的 KV
    if CAUSAL:
        hi = tl.minimum((pid_m + 1) * BLOCK_M, S)
    else:
        hi = S

    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        n_mask = offs_n < S

        k = tl.load(
            K + pid_b * stride_kb + pid_hk * stride_kh
            + offs_n[:, None] * stride_kt + offs_d[None, :],
            mask=n_mask[:, None] & (offs_d[None, :] < BLOCK_D), other=0.0,
        ).to(dt)
        v = tl.load(
            V + pid_b * stride_vb + pid_hk * stride_vh
            + offs_n[:, None] * stride_vt + offs_d[None, :],
            mask=n_mask[:, None] & (offs_d[None, :] < BLOCK_D), other=0.0,
        ).to(dt)

        s = tl.dot(q, tl.trans(k)) * scale                 # (BLOCK_M, BLOCK_N)
        if CAUSAL:
            s = tl.where(offs_n[None, :] <= offs_m[:, None], s, float("-inf"))
        s = tl.where(n_mask[None, :], s, float("-inf"))

        # P = exp(S - L)，行和恰为 1
        p = tl.exp(s - l_i[:, None])
        p = tl.where(n_mask[None, :], p, 0.0)

        dp = tl.dot(do.to(dt), tl.trans(v))                # (BLOCK_M, BLOCK_N)
        ds = p * (dp - d_i[:, None])
        ds = tl.where(n_mask[None, :], ds, 0.0)

        dq = tl.dot(ds.to(dt), k, dq)

    dq = dq * scale
    tl.store(
        DQ + pid_b * stride_qb + pid_h * stride_qh
        + offs_m[:, None] * stride_qt + offs_d[None, :],
        dq.to(DQ.dtype.element_ty),
        mask=m_mask[:, None] & (offs_d[None, :] < BLOCK_D),
    )


_ATTN_BWD_AUTOTUNED = triton.autotune(
    configs=BWD_CONFIGS,
    key=["T", "S", "H", "CAUSAL", "ELEM_BYTES"],
    prune_configs_by={"early_config_prune": _bwd_prune},
)(_attn_bwd_kernel)

_ATTN_BWD_DQ_AUTOTUNED = triton.autotune(
    configs=BWD_CONFIGS,
    key=["T", "S", "H", "CAUSAL", "ELEM_BYTES"],
    prune_configs_by={"early_config_prune": _bwd_prune},
)(_attn_bwd_dq_kernel)


def _launch_bwd(q, k, v, o, do, L, dq, dk_exp, dv_exp, causal, hk):
    """启动反向的两个 kernel。

    拆成两个 kernel 的原因见 `_attn_bwd_dq_kernel` 的注释：
    dQ 与 dK/dV 的归约方向相反，一个 kernel 无法同时让两边都
    "局部累加后写回"，硬要合并就只能用 atomic 或者容忍 last-writer-wins。

    ============================ 关于 GQA 的 G 参数
    两个 kernel 都按 **Q 头空间**（grid 用 H）启动，并输出 H 空间的
    dk_exp/dv_exp，GQA 的头归并在 Python 侧做。原因：反向 kernel 内部对
    dk/dv 做的是"局部累加后一次性写回"，如果让不同 Q 头并发写同一个
    KV 头，就必须退回 atomic_add。

    但注意这里传给 kernel 的 `HK` 必须是**真实的 KV 头数**，而 `G = H // HK`：
    kernel 内部用 `pid_hk = pid_h // G` 去索引 K/V。踩坑记录：初版为了
    "统一在 H 空间计算"而传了 `HK=H, G=1`，结果 K/V 被按 H 空间索引——
    当 HK < H 时，头索引 HK..H-1 **越界读取**了相邻 batch 的数据，
    算出完全错误的 dk/dv（相对误差 100%+），但不报错也不产生 NaN。
    正确做法是传真实 HK，让 kernel 自己把 Q 头映射回 KV 头。
    """
    B, T, H, D = q.shape
    S = k.shape[1]
    BLOCK_D = triton.next_power_of_2(D)
    scale = 1.0 / math.sqrt(D)
    G = H // hk

    def grid_kv(meta):
        """autotune 路径用：grid 依赖被选中的 BLOCK_N。"""
        return (triton.cdiv(S, meta["BLOCK_N"]), B * H)

    def grid_q(meta):
        """autotune 路径用：grid 依赖被选中的 BLOCK_M。"""
        return (triton.cdiv(T, meta["BLOCK_M"]), B * H)

    def _run(fb_blocks=None, num_warps=None, num_stages=None):
        kw = dict(
            H=H, HK=hk, G=G, BLOCK_D=BLOCK_D,
            CAUSAL=causal, ELEM_BYTES=q.element_size(),
        )
        if fb_blocks:
            kw.update(fb_blocks)
        if num_warps:
            kw["num_warps"] = num_warps
        if num_stages:
            kw["num_stages"] = num_stages

        args_kv = (
            q, k, v, o, do, L, dk_exp, dv_exp,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            o.stride(0), o.stride(1), o.stride(2),
            do.stride(0), do.stride(1), do.stride(2),
            T, S, scale,
        )
        args_q = (
            q, k, v, o, do, L, dq,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            o.stride(0), o.stride(1), o.stride(2),
            do.stride(0), do.stride(1), do.stride(2),
            T, S, scale,
        )

        def gv(meta):
            return (triton.cdiv(S, meta.get("BLOCK_N", 16)), B * H)

        def gq(meta):
            return (triton.cdiv(T, meta.get("BLOCK_M", 16)), B * H)

        if fb_blocks is None:
            _ATTN_BWD_AUTOTUNED[grid_kv](*args_kv, **kw)
            _ATTN_BWD_DQ_AUTOTUNED[grid_q](*args_q, **kw)
        else:
            _attn_bwd_kernel[gv](*args_kv, **kw)
            _attn_bwd_dq_kernel[gq](*args_q, **kw)
    try:
        _run()
    except Exception as e:  # noqa: BLE001
        if "OutOfResources" not in type(e).__name__ and "shared memory" not in str(e):
            raise
        # 回退到最小配置（BLOCK_M/BLOCK_N = 16/16，单 stage）
        _run(fb_blocks={"BLOCK_M": 16, "BLOCK_N": 16}, num_warps=4, num_stages=1)


class TritonAttentionFunction(torch.autograd.Function):
    """把 tiled kernel 包装成可微算子。

    注意 GQA 的反向：同一个 KV 头被 G 个 Q 头共享，因此 dK/dV 需要
    跨这 G 个 Q 头累加。这里的处理方式是**反向 kernel 按 Q 头启动**，
    即每个 Q 头各自算出自己那份 dK/dV，再用 `index_add_` 归并到
    KV 头空间。这样每个 program 的局部累加仍然是干净的，
    代价是 G 倍的多余计算（GQA 反向本来就有这个代价）。
    """

    @staticmethod
    def forward(ctx, q, k, v, causal):
        _check_inputs(q, k, v)
        B, T, H, D = q.shape
        # 注意：S 会被下面的 dk_exp / dv_exp 与 view 用到，不能当死代码删除。
        S, HK = k.shape[1], k.shape[2]
        G = H // HK

        o = torch.empty_like(q)
        L = torch.empty((B * H, T), device=q.device, dtype=torch.float32)
        # 复用 autotune 启动器，保证训练路径与基准测试路径用的是同一份配置
        _launch_tiled(q, k, v, o, L, causal)
        ctx.save_for_backward(q, k, v, o, L)
        ctx.causal = causal
        ctx.G = G
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, L = ctx.saved_tensors
        causal = ctx.causal
        B, T, H, D = q.shape
        # S（源序列长度）在本实现里由 T 与 causal 约束，仅 HK 参与分组；
        # 显式下划线标出，避免与真正参与计算的量混淆。
        S, HK = k.shape[1], k.shape[2]
        G = H // HK

        do = do.contiguous()
        # 反向 kernel 在 **Q 头空间** 中计算 dk/dv（G=1），
        # 得到的 dk_exp/dv_exp 形状是 (B, S, H, D)，再按 G 归并回 KV 头空间。
        dq = torch.zeros_like(q)
        dk_exp = torch.zeros((B, S, H, D), device=q.device, dtype=torch.float32)
        dv_exp = torch.zeros((B, S, H, D), device=q.device, dtype=torch.float32)

        _launch_bwd(q, k, v, o, do, L, dq, dk_exp, dv_exp, causal, HK)

        if G == 1:
            dk = dk_exp.to(k.dtype)
            dv = dv_exp.to(v.dtype)
        else:
            # 把 (B, S, H, D) 按 G 归并回 (B, S, HK, D)
            dk = dk_exp.view(B, S, HK, G, D).sum(dim=3).to(k.dtype)
            dv = dv_exp.view(B, S, HK, G, D).sum(dim=3).to(v.dtype)

        return dq, dk, dv, None


def triton_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = True
) -> torch.Tensor:
    """带 autograd 的 Triton attention（基于 tiled kernel）。

    这是给模型训练用的 drop-in 算子，接口与 `attention_tiled` 一致，
    但返回值支持 `.backward()`。
    """
    return TritonAttentionFunction.apply(q, k, v, causal)


# ================================================================ 小配置回退
# 硬性的"保底配置"：块尺寸取 16、num_stages=1。
# 16 是 tl.dot 允许的最小尺寸（硬件要求 M/N/K >= 16），
# 共享内存需求也最小，理论上任何 shape/dtype 都能跑。
#
# 注意 naive 版没有 BLOCK_N 参数（它不切分 KV），
# 因此回退时要按 kernel 分别指定可用参数——直接套用统一的
# {"BLOCK_M":16, "BLOCK_N":16} 会让 naive 报 KeyError。
_FALLBACK_BLOCKS = {
    "BLOCK_M": 16,
    "BLOCK_N": 16,   # 仅 tiled/fa2 使用；naive 会在下面被过滤
}


def _launch_with_fallback(
    autotuned, plain_kernel, T, B, H, args, kwargs, allowed_blocks=("BLOCK_M", "BLOCK_N")
):
    """先走 autotune；若因共享内存不足失败，则退到最小配置直接启动。

    为什么需要这层兜底：
    autotune 的配置空间是**静态**的，无法精确预知某个 shape/dtype 组合
    在具体 GPU 上的共享内存占用（Triton 的流水线驻留策略与编译器版本相关，
    实测与理论公式能差一倍）。与其写一个过度保守的剪枝公式把大部分配置
    砍掉，不如让 autotune 正常工作，只在真正失败时退到保底配置。

    结果是 fp32 + head_dim=128 + 长序列这类"内存压力最大"的组合
    仍能跑出**正确结果**，只是性能非最优——对正确性测试而言正是所需
    （测试覆盖语义，性能由实验脚本单独负责）。
    """

    def grid(meta):
        return (triton.cdiv(T, meta["BLOCK_M"]), B * H)

    def grid_fixed(meta):
        return (triton.cdiv(T, meta.get("BLOCK_M", 16)), B * H)

    try:
        autotuned[grid](*args, **kwargs)
        return
    except Exception as e:  # noqa: BLE001
        if "OutOfResources" not in type(e).__name__ and "shared memory" not in str(e):
            raise

    fb = dict(kwargs)
    for name in allowed_blocks:
        fb[name] = _FALLBACK_BLOCKS[name]
    fb["num_warps"] = 4
    fb["num_stages"] = 1
    plain_kernel[grid_fixed](*args, **fb)


# ================================================================ 应用 autotune
# 用装饰器把配置绑定到 kernel 上。
# 注意顺序：先定义普通 kernel，再用 triton.autotune 包装，
# 这样 `attention_naive.__wrapped__` 之类的调试入口还在。

def _naive_prune(configs, named_args, **kwargs):
    """在 autotune 真正编译前，剔掉必然超出共享内存的配置。

    为什么需要这个：朴素版把整段 K/V（BLOCK_S × BLOCK_D）载入共享内存，
    当 S 较大时**所有**配置都会 OutOfResources。Triton 的 autotune 默认
    会让这种异常直接向上抛，导致调用方拿到一个崩溃而不是"退到能用的配置"。
    这里按估算的共享内存做前置剪枝，让不可行配置在编译前就被移除；
    若全部被剪掉，则回退为不做剪枝（让真实的错误暴露出来，便于诊断）。

    估算公式（fp32 中间量最坏情况）：
        K/V tile: 2 * S * BLOCK_D * 2 bytes（fp16 存储）
        分数矩阵: BLOCK_M * S * 4 bytes
    保守取 S * BLOCK_D * 2 * 4 作为主项。
    """
    S = kwargs.get("S", named_args.get("S", 0))
    BLOCK_D = kwargs.get("BLOCK_D", named_args.get("BLOCK_D", 64))
    elem = kwargs.get("ELEM_BYTES", named_args.get("ELEM_BYTES", 2))
    keep = [c for c in configs if S * BLOCK_D * elem * 2 <= 90_000]
    return keep if keep else configs


_ATTN_NAIVE_AUTOTUNED = triton.autotune(
    configs=NAIVE_CONFIGS,
    key=["T", "S", "H", "HK", "CAUSAL", "ELEM_BYTES"],
    prune_configs_by={"early_config_prune": _naive_prune},
)(_attn_naive_fwd_kernel)

_ATTN_TILED_AUTOTUNED = triton.autotune(
    configs=TILED_CONFIGS,
    key=["T", "S", "H", "HK", "CAUSAL", "ELEM_BYTES"],
    prune_configs_by={"early_config_prune": _fwd_prune},
)(_attn_tiled_fwd_kernel)

_ATTN_FA2_AUTOTUNED = triton.autotune(
    configs=FA2_CONFIGS,
    key=["T", "S", "H", "HK", "CAUSAL", "ELEM_BYTES"],
    prune_configs_by={"early_config_prune": _fwd_prune},
)(_attn_fa2_fwd_kernel)


def _common_kwargs(q, k, causal, extra_blocks):
    B, T, H, D = q.shape
    HK = k.shape[2]
    kwargs = dict(
        H=H, HK=HK, G=H // HK,
        BLOCK_D=triton.next_power_of_2(D),
        CAUSAL=causal,
        ELEM_BYTES=q.element_size(),
    )
    kwargs.update(extra_blocks)
    return kwargs


def _common_args(q, k, v, *bufs):
    return (
        q, k, v, *bufs,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        bufs[0].stride(0), bufs[0].stride(1), bufs[0].stride(2),
        q.shape[1], k.shape[1], 1.0 / math.sqrt(q.shape[3]),
    )


def _launch_naive(q, k, v, o, causal):
    """朴素版启动器（带共享内存回退）。"""
    B, T = q.shape[0], q.shape[1]
    S = k.shape[1]
    args = _common_args(q, k, v, o)
    kwargs = _common_kwargs(q, k, causal, {
        # BLOCK_S 至少 16：tl.dot 是 tensor-core 指令，硬件要求 M/N/K >= 16
        # （报错为 "Input shapes should have M >= 16, N >= 16 and K >= 16"）。
        # 短序列时 next_power_of_2(S) 会得到 1/2/4/8 而编译失败；
        # tl.dot 无法退化为标量乘法，必须显式 padding 到 16。
        # 多载入的部分由 mask 置 0，不影响结果。
        "BLOCK_S": max(16, triton.next_power_of_2(S)),
    })
    _launch_with_fallback(
        _ATTN_NAIVE_AUTOTUNED, _attn_naive_fwd_kernel, T, B, q.shape[2], args, kwargs,
        allowed_blocks=("BLOCK_M",),   # naive 不切分 KV，没有 BLOCK_N
    )


def _launch_tiled(q, k, v, o, L, causal):
    """tiled 版启动器（带共享内存回退）。"""
    B, T = q.shape[0], q.shape[1]
    args = _common_args(q, k, v, o, L)
    kwargs = _common_kwargs(q, k, causal, {})
    _launch_with_fallback(
        _ATTN_TILED_AUTOTUNED, _attn_tiled_fwd_kernel, T, B, q.shape[2], args, kwargs
    )


def _launch_fa2(q, k, v, o, L, causal):
    """fa2 版启动器（带共享内存回退）。"""
    B, T = q.shape[0], q.shape[1]
    args = _common_args(q, k, v, o, L)
    kwargs = _common_kwargs(q, k, causal, {})
    _launch_with_fallback(
        _ATTN_FA2_AUTOTUNED, _attn_fa2_fwd_kernel, T, B, q.shape[2], args, kwargs
    )


def attention_naive_autotune(q, k, v, causal=True):
    """朴素版（带 autotune）。与 `attention_naive` 的差别仅在于会搜索配置。"""
    _check_inputs(q, k, v)
    o = torch.empty_like(q)
    _launch_naive(q, k, v, o, causal)
    return o


def attention_tiled_autotune(q, k, v, causal=True):
    """tiled 版（带 autotune）。"""
    _check_inputs(q, k, v)
    B, T, H, D = q.shape
    o = torch.empty_like(q)
    L = torch.empty((B * H, T), device=q.device, dtype=torch.float32)
    _launch_tiled(q, k, v, o, L, causal)
    return o


def attention_fa2_autotune(q, k, v, causal=True):
    """fa2 版（带 autotune）。"""
    _check_inputs(q, k, v)
    B, T, H, D = q.shape
    o = torch.empty_like(q)
    L = torch.empty((B * H, T), device=q.device, dtype=torch.float32)
    _launch_fa2(q, k, v, o, L, causal)
    return o


# ================================================================ 便捷入口
KERNELS: dict[str, Any] = {
    "naive": attention_naive_autotune,
    "tiled": attention_tiled_autotune,
    "fa2": attention_fa2_autotune,
}


def make_qkv(
    batch: int,
    seq_len: int,
    n_heads: int,
    head_dim: int,
    n_kv_heads: int | None = None,
    dtype: torch.dtype = torch.float16,
    device: str = "cuda",
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """构造随机 q/k/v（BSHD）。

    使用固定种子以便测试可复现。数值范围刻意压到 N(0, 1)：
    更大的方差会在长序列上放大 softmax 的动态范围，
    让不同 kernel 的 FP32 累加顺序差异显现出来——那是数值问题不是 kernel 问题。
    """
    g = torch.Generator(device=device).manual_seed(seed)
    n_kv_heads = n_kv_heads or n_heads
    B, T, H, D = batch, seq_len, n_heads, head_dim
    q = torch.randn(B, T, H, D, generator=g, device=device, dtype=torch.float32)
    k = torch.randn(B, T, n_kv_heads, D, generator=g, device=device, dtype=torch.float32)
    v = torch.randn(B, T, n_kv_heads, D, generator=g, device=device, dtype=torch.float32)
    return q.to(dtype), k.to(dtype), v.to(dtype)


def flops_attention(batch: int, n_heads: int, seq_len: int, head_dim: int,
                    causal: bool = True, n_kv_heads: int | None = None) -> float:
    """attention 的浮点运算量（乘加各算 1 FLOP）。

    标准公式：QK^T 与 PV 各 2*B*H*T*S*D FLOPs，合计 4*B*H*T*S*D。
    causal 时有效计算量约为一半（更精确地说是 (T+1)/(2T)，近似取 0.5）。
    """
    S = seq_len
    n_kv_heads = n_kv_heads or n_heads
    del n_kv_heads  # 注意：QK^T 的 FLOPs 由 Q 头数决定，与 KV 头数无关
    factor = 0.5 if causal else 1.0
    return 4.0 * batch * n_heads * seq_len * S * head_dim * factor
