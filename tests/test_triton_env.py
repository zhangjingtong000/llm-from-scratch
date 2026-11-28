"""Triton 环境验证：确认能在 RTX 4060 上真正编译并执行 kernel。

这不是"import 成功"就算过，而是必须：
  1. 编译一个自定义 kernel
  2. 在 GPU 上实际执行
  3. 结果与 PyTorch 参考实现数值一致
"""

from __future__ import annotations

import sys

import pytest
import torch

# triton 是**可选**依赖（requirements.txt 故意不含它：Windows 上官方 triton
# 没有发行版，只能装第三方 triton-windows 且必须 --no-deps）。
#
# 因此**不能在模块顶层直接 `import triton`**：没有 triton 的机器会在
# pytest 的**收集阶段**抛 ModuleNotFoundError，整个套件直接崩掉，
# 而不是把这些用例报成 skipped。
#
# `pytest.importorskip` 在收集期生效：缺 triton 时本模块整体记为 skipped，
# 且跳过原因会打印出来（可见的跳过，不是静默消失）。
triton = pytest.importorskip(
    "triton", reason="未安装 triton（Windows 需 triton-windows，见 README 前置要求）"
)
import triton.language as tl  # noqa: E402

# 本文件全部用例在 device="cuda" 上执行：有 triton 但没有 GPU 时（例如
# CPU-only 的 torch）必须跳过，否则会以 RuntimeError 而非 skip 结束。
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="这些 kernel 用例需要可用的 CUDA 设备",
)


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
    print(f"  vector_add: n={n}, max_err={max_err:.3e}")
    # ## 这里原本是 `ok = ...; return ok`
    #
    # pytest **忽略测试函数的返回值**，所以那种写法下这个测试
    # 无论 kernel 是否正确都显示 PASS——测试套件看起来在验证
    # 数值正确性，实际上什么都没验证。
    #
    # 这是本项目记录的第 26 条静默失效：**测试自身的 API 误用
    # 让断言从未生效**，而症状只是"一直通过"。
    assert max_err < 1e-5, f"vector_add 数值不符：max_err={max_err:.3e}"


def test_softmax() -> bool:
    """验证 softmax kernel 与 PyTorch 数值一致。"""
    n_rows, n_cols = 1823, 781
    x = torch.randn(n_rows, n_cols, device="cuda")
    out = torch.empty_like(x)

    BLOCK = triton.next_power_of_2(n_cols)
    _softmax_kernel[(n_rows,)](out, x, x.stride(0), out.stride(0), n_cols, BLOCK_SIZE=BLOCK)

    expected = torch.softmax(x, dim=-1)
    max_err = (out - expected).abs().max().item()
    print(f"  softmax: shape=({n_rows},{n_cols}), max_err={max_err:.3e}")
    # 同 test_vector_add：return 不会让 pytest 判定失败，必须用 assert
    assert max_err < 1e-5, f"softmax 数值不符：max_err={max_err:.3e}"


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
    print(f"  autotune: 最优配置 BLOCK_SIZE={best.kwargs.get('BLOCK_SIZE')}, "
          f"num_warps={best.num_warps}, max_err={max_err:.3e}")
    # 同前两个：必须用 assert。此外这里还额外验证 autotune 真的选出了配置——
    # 否则「autotune 可用」这个断言在 best_config 为空时也会通过。
    assert best is not None, "autotune 未产生 best_config"
    assert max_err < 1e-5, f"autotune 路径数值不符：max_err={max_err:.3e}"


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

    # ## 这里为什么从 `sum(results)` 改成了 try/except
    #
    # 三个测试函数原本写成 `return ok`，于是 `main()` 可以 `sum(results)`
    # 统计通过数。但 pytest **忽略返回值**——那三个测试因此**永远显示通过**，
    # 即使 kernel 完全算错（这类「测试永远显示通过」的失效已单独登记）。
    #
    # 改成 `assert` 后函数返回 None，`sum()` 会直接 TypeError。
    # 因此这里改为逐个捕获 AssertionError：
    # **断言失败被记为失败，而不是被静默跳过**。
    checks = [
        ("[1] 最简 kernel 编译与执行", test_vector_add),
        ("[2] 归约操作与数值精度", test_softmax),
        ("[3] Autotune 机制", test_autotune),
    ]
    n_pass = 0
    for title, fn in checks:
        print(title)
        try:
            fn()
            n_pass += 1
        except AssertionError as exc:
            print(f"  [FAIL] {exc}")
        print()

    print("=" * 70)
    print(f"结果: {n_pass}/{len(checks)} 通过")
    if n_pass == len(checks):
        print("Triton 链路完全可用，可以进行 attention kernel 开发。")
    print("=" * 70)
    return 0 if n_pass == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
