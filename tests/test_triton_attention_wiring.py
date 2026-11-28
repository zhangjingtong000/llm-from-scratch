"""验证 Triton FlashAttention **真的**接进了模型，且两条路径是同一算子。

## 为什么需要这个文件

`tests/test_attention_kernels.py` 证明的是 kernel 本身对不对；它不回答
「模型训练时到底用没用 kernel」。README 曾把「handwritten Triton
FlashAttention」列为核心能力，而 `Attention.forward` 里一行 kernel 都没有，
两者可以同时为真 —— 这正是本项目反复记录的「静默失效」：
**能力存在，但没有接到任何生产路径上**。

因此这里从**模型侧**（`Attention` 模块）出发，断言三件事：

1. 分支真的被走到：短序列 `last_used_triton is False`，
   长序列 `last_used_triton is True`。只看输出相等是不够的 ——
   若两条路径碰巧都走 PyTorch，输出当然相等。
2. 前向等价：同一组权重、同一输入，两条路径的输出在 fp32 容差内一致。
3. 反向等价：以同一个随机权重 w 构造 `loss = <o, w>`，比较输入梯度与
   `q_proj` 权重梯度。只测前向会漏掉 dK/dV 的 GQA 归并错误
   （那类 bug 在 kernel 测试里已经踩过一次）。

MHA 与 GQA 各跑一遍：kernel 内 GQA 是「按 q_head // G 索引 KV 头」，
模型侧若错误地先 repeat_interleave 再传进去，输出仍然「看着对」，
但反向的 GQA 归并会错 —— 只用 MHA 测不出来。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model.transformer import Attention, ModelConfig  # noqa: E402

try:  # Triton 在 Windows 上要单独装（triton-windows），缺失时整组跳过
    import triton  # noqa: F401

    _HAS_TRITON = True
except Exception:  # noqa: BLE001
    _HAS_TRITON = False

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and _HAS_TRITON),
    reason="Triton 路径需要 CUDA + triton（Windows 需 triton-windows）",
)

D_MODEL = 64
N_HEADS = 4
SEQ_LEN = 64


def _cfg(min_seq: int, attention_type: str) -> ModelConfig:
    return ModelConfig(
        vocab_size=128,
        d_model=D_MODEL,
        n_layers=1,
        n_heads=N_HEADS,
        max_seq_len=128,
        attention_type=attention_type,
        triton_min_seq_len=min_seq,
    )


def _attn(min_seq: int, attention_type: str, seed: int = 1) -> Attention:
    torch.manual_seed(seed)
    module = Attention(_cfg(min_seq, attention_type)).cuda()
    module.eval()
    return module


def _rel_err(got: torch.Tensor, expect: torch.Tensor) -> float:
    denom = expect.abs().max().clamp_min(1e-6)
    return (got - expect).abs().max().div(denom).item()


@pytest.mark.parametrize("attention_type", ["mha", "gqa"])
def test_triton_branch_is_actually_taken(attention_type: str) -> None:
    """阈值两侧各跑一次：分支必须真的切换，而不是永远走 PyTorch。"""
    x = torch.randn(1, SEQ_LEN, D_MODEL, device="cuda")

    short = _attn(10**9, attention_type)
    with torch.no_grad():
        short(x)
    assert short.last_used_triton is False, (
        f"{attention_type}: seq_len={SEQ_LEN} 低于阈值 1e9，却走了 Triton"
    )

    long = _attn(0, attention_type)
    with torch.no_grad():
        long(x)
    assert long.last_used_triton is True, (
        f"{attention_type}: seq_len={SEQ_LEN} 达到阈值 0，却没有走 Triton"
        "（kernel 不可用或分支条件写错）"
    )


@pytest.mark.parametrize("attention_type", ["mha", "gqa"])
def test_pytorch_and_triton_paths_agree(attention_type: str) -> None:
    """同一算子的两种实现：前向输出与反向梯度都必须接近。"""
    ref = _attn(10**9, attention_type)
    tri = _attn(0, attention_type)
    # 两个模块用同一份权重，差别只在「走哪条实现」
    tri.load_state_dict(ref.state_dict())

    torch.manual_seed(0)
    x = torch.randn(2, SEQ_LEN, D_MODEL, device="cuda")
    w = torch.randn(2, SEQ_LEN, D_MODEL, device="cuda")

    x_ref = x.clone().requires_grad_(True)
    o_ref, _ = ref(x_ref)
    (o_ref * w).sum().backward()

    x_tri = x.clone().requires_grad_(True)
    o_tri, _ = tri(x_tri)
    (o_tri * w).sum().backward()

    # 分支断言：否则「两条路径相等」可能只是两条都走了 PyTorch
    assert tri.last_used_triton is True
    assert ref.last_used_triton is False

    fwd_err = (o_ref - o_tri).abs().max().item()
    assert fwd_err < 5e-3, (
        f"{attention_type}: 前向不一致 max_err={fwd_err:.2e}"
    )

    # 反向：输入梯度 + 投影权重梯度。GQA 的 dK/dV 归并在 kernel 侧做，
    # 权重梯度是最终证据 —— 只比输入梯度会在某些布局下漏掉。
    assert _rel_err(x_tri.grad, x_ref.grad) < 5e-2, (
        f"{attention_type}: 输入梯度不一致 "
        f"(rel={_rel_err(x_tri.grad, x_ref.grad):.2e})"
    )
    assert _rel_err(tri.q_proj.weight.grad, ref.q_proj.weight.grad) < 5e-2, (
        f"{attention_type}: q_proj 权重梯度不一致 "
        f"(rel={_rel_err(tri.q_proj.weight.grad, ref.q_proj.weight.grad):.2e})"
    )


def test_cpu_and_cache_fall_back_to_pytorch() -> None:
    """CPU、KV cache 等 kernel 不支持的情形必须回退而不是报错。"""
    torch.manual_seed(0)
    module = Attention(_cfg(0, "mha"))       # 阈值 0，但 CPU 上应回退
    x = torch.randn(1, 32, D_MODEL)
    with torch.no_grad():
        out, cache = module(x, kv_cache=None, use_cache=True)
    assert out.shape == (1, 32, D_MODEL)
    assert module.last_used_triton is False
    assert cache is not None

    # 有 KV cache 历史时也不走 kernel：causal 掩码按 q/k 等长实现，
    # total_len > seq_len 会算错，因此必须回退。
    module = _attn(0, "mha")
    x = x.cuda()
    with torch.no_grad():
        _, cache = module(x[:, :16], kv_cache=None, use_cache=True)
        out, _ = module(x[:, 16:], kv_cache=cache, use_cache=True)
    assert out.shape == (1, 16, D_MODEL)
    assert module.last_used_triton is False
