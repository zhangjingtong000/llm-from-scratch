"""Triton 环境验证：确认能在 RTX 4060 上真正编译并执行 kernel。

这不是"import 成功"就算过，而是必须：
  1. 编译一个自定义 kernel
  2. 在 GPU 上实际执行
  3. 结果与 PyTorch 参考实现数值一致
"""

from __future__ import annotations

import sys

import torch
import triton
import triton.language as tl


@triton.jit
def _add_kernel(
    x_ptr, y_ptr, out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """最简 kernel：向量加法。用于验证编译与执行链路。"""
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


@triton.jit
def _softmax_kernel(
    out_ptr, in_ptr,
    in_row_stride, out_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """行级 softmax。比加法稍复杂，能验证 reduce 操作与数值精度。"""
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    row_start = in_ptr + row_idx * in_row_stride
    row = tl.load(row_start + col_offsets, mask=mask, other=-float("inf"))

    row_minus_max = row - tl.max(row, axis=0)
    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis=0)
    softmax_output = numerator / denominator

    out_row_start = out_ptr + row_idx * out_row_stride
    tl.store(out_row_start + col_offsets, softmax_output, mask=mask)


def test_vector_add() -> bool:
    """验证最简 kernel 能编译执行且数值正确。"""
    n = 98432
    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")
    out = torch.empty_like(x)

    BLOCK = 1024
    grid = (triton.cdiv(n, BLOCK),)
    _add_kernel[grid](x, y, out, n, BLOCK_SIZE=BLOCK)

    expected = x + y
    max_err = (out - expected).abs().max().item()
    ok = max_err < 1e-5
    print(f"  {'[PASS]' if ok else '[FAIL]'} vector_add: n={n}, max_err={max_err:.3e}")
    return ok


def test_softmax() -> bool:
    """验证 softmax kernel 与 PyTorch 数值一致。"""
    n_rows, n_cols = 1823, 781
    x = torch.randn(n_rows, n_cols, device="cuda")
    out = torch.empty_like(x)

    BLOCK = triton.next_power_of_2(n_cols)
    _softmax_kernel[(n_rows,)](out, x, x.stride(0), out.stride(0), n_cols, BLOCK_SIZE=BLOCK)

    expected = torch.softmax(x, dim=-1)
    max_err = (out - expected).abs().max().item()
    ok = max_err < 1e-5
    print(f"  {'[PASS]' if ok else '[FAIL]'} softmax: shape=({n_rows},{n_cols}), max_err={max_err:.3e}")
    return ok


def test_autotune() -> bool:
    """验证 autotune 机制可用（后续 attention kernel 会用到）。"""
    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
            triton.Config({"BLOCK_SIZE": 1024}, num_warps=4),
            triton.Config({"BLOCK_SIZE": 2048}, num_warps=8),
        ],
        key=["n_elements"],
    )
    @triton.jit
    def _add_autotune(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        tl.store(out_ptr + offsets, tl.load(x_ptr + offsets, mask=mask)
                 + tl.load(y_ptr + offsets, mask=mask), mask=mask)

    n = 65536
    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")
    out = torch.empty_like(x)
    grid = lambda meta: (triton.cdiv(n, meta["BLOCK_SIZE"]),)
    _add_autotune[grid](x, y, out, n)

    max_err = (out - (x + y)).abs().max().item()
    best = _add_autotune.best_config
    ok = max_err < 1e-5
    print(f"  {'[PASS]' if ok else '[FAIL]'} autotune: 最优配置 BLOCK_SIZE={best.kwargs.get('BLOCK_SIZE')}, "
          f"num_warps={best.num_warps}, max_err={max_err:.3e}")
    return ok


def main() -> int:
    print("=" * 70)
    print("Triton 环境验证 (RTX 4060 Laptop, SM 8.9)")
    print("=" * 70)
    print(f"  Python      : {sys.version.split()[0]}")
    print(f"  PyTorch     : {torch.__version__}")
    print(f"  Triton      : {triton.__version__}")
    print(f"  CUDA 可用   : {torch.cuda.is_available()}")
    print(f"  GPU         : {torch.cuda.get_device_name(0)}")
    print(f"  显存        : {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print(f"  Compute Cap : {torch.cuda.get_device_capability(0)}")
    print()

    results = []
    print("[1] 最简 kernel 编译与执行")
    results.append(test_vector_add())
    print("\n[2] 归约操作与数值精度")
    results.append(test_softmax())
    print("\n[3] Autotune 机制")
    results.append(test_autotune())

    print("\n" + "=" * 70)
    passed = sum(results)
    print(f"结果: {passed}/{len(results)} 通过")
    if passed == len(results):
        print("Triton 链路完全可用，可以进行 attention kernel 开发。")
    print("=" * 70)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
