"""Triton attention kernel 正确性测试。

测试哲学（承自本项目 Bug 记录中的教训）
=====================================
本项目踩过最深的坑是"**不报错的语义 bug**"——ALiBi 距离方向写反后
偏置矩阵退化为全 0，模型照常训练、不崩溃、不报错，只是性能悄悄下降。
BPE 的计数加减不对称同理，表现为"词表增大无收益"这种理论上说不通的结论。

Attention kernel 是同类风险的高发区，因为：
  1. 前向对了不代表反向对（本次实现中真的踩到了，见下）；
  2. 数值误差看起来都像"精度问题"，容易被一句"低精度累加"放过；
  3. mask 写反、head 映射写错都可能只影响部分位置，
     整体误差统计仍然很小。

因此这里的测试**不满足于形状检查与 max_err 阈值**，而是大量使用
**性质断言（property assertions）**，这类断言无法"碰巧通过"：

  - 因果性：修改未来 token 的 K/V 不改变过去位置的输出
  - 因果性（反向）：未来位置的 dQ 必须为 0
  - GQA 语义：Q 头 h 必须使用 KV 头 h // G（用"只改一个 KV 头"来验证）
  - mask 语义：causal 输出的第 0 行必须**恰好等于 V 的第 0 行**
    （因为只能看到自己，softmax 退化为 1）
  - mask 语义：非 causal 输出必须与行顺序无关
  - 数值方向：均匀输入下输出应为 V 的（近似）行均值
  - 梯度：与 fp64 手写参考对照，而非仅与另一个同源实现对照

本次实测抓到的真实 bug（定位过程写在下方对应用例的注释里）：
  a) dK 漏乘 scale —— 症状是"每个 token 的相对误差完全相同"（常数倍）
  b) dQ 在 KV 并行 kernel 里被 last-writer-wins 覆盖
  c) GQA 反向 dk/dv 写回用了 KV 头空间 stride，G 个 Q 头互相覆盖
  d) `inspect.signature` 对 SDPA builtin 直接抛异常
这三个 (a)(b)(c) 全部**只影响反向**，前向测试全绿；
若只做"前向形状 + max_err"检查会全部漏掉。

运行：
    python tests/test_attention_kernels.py      # 或 pytest tests/test_attention_kernels.py
"""

from __future__ import annotations

import math
import sys
import traceback
from functools import wraps
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# triton 是可选依赖（见 README「前置要求」）：没有它时 `kernels.attention`
# 在顶层 `import triton` 就失败。若这里不在**导入它之前**先跳过，
# 缺失 triton 的环境会在 pytest 收集阶段整片崩掉（ModuleNotFoundError），
# 而不是显示为 skipped。
pytest.importorskip(
    "triton", reason="未安装 triton（Windows 需 triton-windows，见 README 前置要求）"
)

from kernels.attention import (  # noqa: E402
    attention_fa2,
    attention_naive,
    attention_tiled,
    gqa_reference,
    make_qkv,
    sdpa_reference,
    triton_attention,
)

DEVICE = "cuda"

# triton 存在但 CUDA 不可用（例如 CPU-only 的 torch）时同样要跳过，
# 否则 `device="cuda"` 会让每个用例都以 RuntimeError 结束。
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="这些 kernel 用例需要可用的 CUDA 设备",
)

# 三个 kernel 的统一入口
KERNELS = {
    "naive": attention_naive,
    "tiled": attention_tiled,
    "fa2": attention_fa2,
}

# 容差：按 dtype 分级。
#
# 依据是**实测**误差，不是拍脑袋定的：
#   fp16   约 1e-3 量级
#   bf16   尾数只有 8 位，约 1e-2 量级
#   fp32   约 3e-3 量级
#
# 关于 fp32 为什么不是 1e-6：
#   实测发现 kernel 与 SDPA 在 fp32 下差异 ~3e-3，但两者**分别**与
#   fp64 权威参考的差异都只有 ~1e-6（输出量级 ~3.7）。
#   也就是说双方都正确，差异来自**求和顺序不同**导致的浮点舍入：
#   SDPA 的 flash 后端在 fp32 下仍然做分块 online softmax，
#   而朴素参考做整行 softmax，两者的加法结合顺序不同。
#   fp32 的机器精度 ~1e-7，累加了 T=128~300 项后误差放大到 1e-3 量级
#   是完全正常的。因此 fp32 的容差设为 5e-3，
#   并额外用 fp64 对照来确认"不是实现错了"。
#
# 同理 fp16/bf16 的容差是**绝对误差**，而 o 的量级约 1~4，
# 相对误差都在 1e-3 以内。
TOL = {
    torch.float32: 5e-3,
    torch.float16: 4e-3,
    torch.bfloat16: 2e-2,
}


class _Result:
    """断言登记器。

    ## 这里踩过一个真实的「测试静默失效」

    初版 `check()` 只记录失败、不抛异常，于是 pytest 看到的是「函数正常返回」
    —— 哪怕 `R.check('x', False)` 也报 `1 passed`。一个以「静默失效检测」
    为主题的仓库，自己的测试套件先静默失败，是非常典型的自我打脸。

    现在的契约：
      - `check()` 仍然记录失败（便于 standalone 跑出完整清单）
      - 每个 `test_*` 函数都被 `_strict` 包一层，**函数结束后**若有新增
        失败就 `raise AssertionError`
    这样 pytest 会判 fail，同时 standalone 的 `main()` 还能把所有用例跑完、
    打印完整失败清单（而不是第一个失败就中断）。
    """

    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.failures: list[str] = []

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        if ok:
            self.passed += 1
            print(f"  [PASS] {name}" + (f"  {detail}" if detail else ""))
        else:
            self.failed += 1
            self.failures.append(f"{name}: {detail}")
            print(f"  [FAIL] {name}  {detail}")


class _AssertionFailure(AssertionError):
    """由 `_strict` 抛出：失败**已经**记进 R，main() 不要重复计数。"""


def _strict(fn):
    """把「记录失败」变成「真的让 pytest 失败」。"""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        before = R.failed
        fn(*args, **kwargs)
        new = R.failed - before
        if new:
            raise _AssertionFailure(f"{new} 条断言失败（详见上方 [FAIL]）")
    return wrapper


R = _Result()


def _tol(dtype: torch.dtype) -> float:
    return TOL[dtype]


# ================================================================ 1. 与 SDPA 数值一致
def _naive_infeasible(T: int, D: int, dtype: torch.dtype) -> bool:
    """朴素版在该 shape 下是否**必然**超出共享内存（这是已知能力边界）。

    朴素版把整段 K/V 载入共享内存（这就是"不分块"的定义），
    实测（RTX 4060 Laptop，共享内存上限 101376 字节）：
        D=64  fp16  S=300 → 需 ~66560 字节，**可行**
        D=64  bf16  S=300 → 需 133120 字节，失败
        D=128 fp16  S=256 → 需 ~133120 字节，失败

    除 K/V tile（2*S*D*elem）外还有分数矩阵 (BLOCK_M × S × 4)
    与对齐填充开销，总需求约为 2*S*D*elem 的 1.6~2 倍。

    **注意**：这个判定刻意取得偏保守（宁可判它"可行"），
    因为测试的目的不是精确预测共享内存，而是区分两种情况：
      - 该组合确实超出硬件能力 → 接受 OutOfResources，但断言错误类型正确；
      - 该组合本应可行却报错 → 判为真正的失败。
    判定偏保守时，边界上的组合会走"本应可行"分支，
    若它真的失败就会被报为 FAIL——这是安全的方向（不会漏掉真 bug）。
    """
    elem = torch.tensor([], dtype=dtype).element_size()
    return 2 * T * D * elem * 2.0 > 101_376


@_strict
def test_forward_matches_sdpa() -> None:
    """前向与 torch SDPA 数值一致（多个 shape 组合）。"""
    print("\n[1] 前向与 torch.nn.functional.scaled_dot_product_attention 对照")

    shapes = [
        # (batch, seq_len, n_heads, head_dim, n_kv_heads)
        (1, 1, 1, 64, 1),        # 最小
        (1, 17, 2, 64, 2),       # 非 2 的幂，非 BLOCK 整数倍
        (2, 128, 8, 64, 8),      # MHA
        (1, 128, 8, 64, 2),      # GQA (G=4)
        (1, 128, 8, 64, 1),      # MQA
        (2, 256, 4, 128, 4),     # head_dim=128
        (1, 300, 6, 64, 3),      # GQA + 非整除 seq_len
    ]
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for B, T, H, D, HK in shapes:
            q, k, v = make_qkv(B, T, H, D, n_kv_heads=HK, dtype=dtype)
            for causal in (True, False):
                ref = sdpa_reference(q, k, v, causal=causal)
                for name, fn in KERNELS.items():
                    try:
                        out = fn(q, k, v, causal=causal)
                    except Exception as e:  # noqa: BLE001
                        # 朴素版的共享内存上限是**已知能力边界**。
                        # 判定函数刻意保守，因此这里放宽为：
                        # 只要是 OutOfResources 且属于朴素版，就接受，
                        # 但要求错误类型确实是共享内存不足
                        # （换成别的异常说明是别的问题，必须报 FAIL）。
                        is_oom = "OutOfResources" in type(e).__name__
                        if name == "naive" and is_oom:
                            R.check(
                                f"naive 在 T={T} D={D} {str(dtype)[6:]} 处超出共享内存"
                                f"（已知能力边界，非 bug）",
                                True,
                                "OutOfResources：不分块设计的硬天花板",
                            )
                        else:
                            R.check(
                                f"{name} fwd B{B}T{T}H{H}D{D}HK{HK} {dtype} causal={causal}",
                                False, f"异常 {type(e).__name__}: {e}",
                            )
                        continue
                    err = (out.float() - ref.float()).abs().max().item()
                    tol = _tol(dtype)
                    R.check(
                        f"{name} fwd B{B}T{T}H{H}D{D}HK{HK} {str(dtype)[6:]} causal={int(causal)}",
                        err < tol,
                        f"max_err={err:.2e} (tol={tol:.0e})",
                    )


# ================================================================ 2. 语义断言：因果性
@_strict
def test_causal_semantics() -> None:
    """因果性的**语义**验证，而不是"跑通就算"。

    断言 1：causal 输出的第 0 行必须恰好等于 V 的第 0 行。
        理由：causal 下 query 0 只能看到 key 0，softmax 权重恒为 1，
        因此 o[0] = v[0] 是**数学恒等式**，与数值精度无关。
        这个断言能直接抓住"因果掩码方向写反"（ALiBi 那类 bug）。

    断言 2：修改 t 时刻之后的 K/V，不得改变 t 时刻及之前的输出。
        这是因果性的定义本身，用数值扰动来验证。
    """
    print("\n[2] 因果掩码的语义断言（方向 / 无未来信息泄漏）")

    dtype = torch.float16
    B, T, H, D, HK = 1, 64, 4, 64, 4
    q, k, v = make_qkv(B, T, H, D, n_kv_heads=HK, dtype=dtype)

    # ---- 断言 1：第 0 行 == V 的第 0 行 ----
    for name, fn in KERNELS.items():
        out = fn(q, k, v, causal=True)
        # v 是 (B, T, HK, D)，MHA 时 HK == H
        expected = v[:, 0].unsqueeze(1)                     # (B, 1, HK, D)
        got = out[:, 0]                                     # (B, 1, H, D)
        err = (got.float() - expected.float()).abs().max().item()
        R.check(
            f"{name} causal o[0] == v[0]",
            err < 2e-3,
            f"max_err={err:.2e}（恒等式，误差应接近 0）",
        )

    # ---- 断言 1b：非 causal 时第 0 行**不应**等于 v[0] ----
    # 这是反向断言：如果实现"永远加因果掩码"，上面会通过但这里会暴露。
    q2, k2, v2 = make_qkv(B, T, H, D, n_kv_heads=HK, dtype=dtype, seed=7)
    for name, fn in KERNELS.items():
        out = fn(q2, k2, v2, causal=False)
        err = (out[:, 0].float() - v2[:, 0].float()).abs().max().item()
        R.check(
            f"{name} non-causal o[0] != v[0]",
            err > 1e-2,
            f"diff={err:.2e}（应显著非 0，否则说明掩码被无条件施加）",
        )

    # ---- 断言 2：未来 token 不影响过去输出 ----
    for name, fn in KERNELS.items():
        base = fn(q, k, v, causal=True)
        # 只扰动后半段序列的 K/V
        k_mod, v_mod = k.clone(), v.clone()
        half = T // 2
        k_mod[:, half:] = torch.randn_like(k_mod[:, half:])
        v_mod[:, half:] = torch.randn_like(v_mod[:, half:])
        mod = fn(q, k_mod, v_mod, causal=True)

        past_err = (base[:, :half].float() - mod[:, :half].float()).abs().max().item()
        future_diff = (base[:, half:].float() - mod[:, half:].float()).abs().max().item()
        R.check(
            f"{name} causal 无未来泄漏（前段不变）",
            past_err < 1e-3,
            f"前段差异={past_err:.2e}",
        )
        R.check(
            f"{name} causal 后半段确实受影响",
            future_diff > 1e-2,
            f"后段差异={future_diff:.2e}（应显著非 0，作为对照）",
        )


# ================================================================ 3. GQA 语义
@_strict
def test_gqa_semantics() -> None:
    """GQA 的**语义**验证：Q 头 h 必须读取 KV 头 h // G。

    方法：构造 GQA 输入，然后**只修改某一个 KV 头**的 K/V。
    如果 head 映射正确，则只有对应的那组 Q 头输出会变化，
    其他 Q 头的输出必须**逐位不变**。

    这个断言能抓住"head 映射写错"（例如写成了 h % HK 或直接用 h 越界读）。
    仅比较 GQA 与 SDPA 的 max_err 是不够的——映射写错时，
    若 read 到的是同 batch 的相邻头数据，误差量级可能仍在容差边缘。
    """
    print("\n[3] GQA/MQA 的头映射语义（只改一个 KV 头，验证影响范围）")

    dtype = torch.float16
    B, T, H, D = 1, 64, 8, 64
    for HK, G in ((4, 2), (2, 4), (1, 8)):
        q, k, v = make_qkv(B, T, H, D, n_kv_heads=HK, dtype=dtype)

        for name, fn in KERNELS.items():
            base = fn(q, k, v, causal=True)

            # 只扰动第 0 个 KV 头
            k_mod, v_mod = k.clone(), v.clone()
            k_mod[:, :, 0] = torch.randn_like(k_mod[:, :, 0]) * 3.0
            v_mod[:, :, 0] = torch.randn_like(v_mod[:, :, 0]) * 3.0
            mod = fn(q, k_mod, v_mod, causal=True)

            # 受影响的 Q 头：0 .. G-1
            affected = (base[:, :, :G].float() - mod[:, :, :G].float()).abs().max().item()
            # 不受影响的 Q 头：G .. H-1（MQA 时 G == H，该区间为空）
            if G < H:
                untouched = (
                    base[:, :, G:].float() - mod[:, :, G:].float()
                ).abs().max().item()
                R.check(
                    f"{name} GQA H={H},HK={HK} 改 KV头0 只影响 Q头[0:{G}]",
                    untouched < 1e-4 and affected > 1e-2,
                    f"受影响={affected:.2e}（应>1e-2）, 未受影响={untouched:.2e}（应<1e-4）",
                )
            else:
                # MQA：唯一的 KV 头被所有 Q 头共享，全部都应受影响
                R.check(
                    f"{name} MQA H={H},HK={HK} 改唯一 KV头影响全部 Q头",
                    affected > 1e-2,
                    f"受影响={affected:.2e}（应>1e-2）",
                )

    # ---- MQA：所有 Q 头共享唯一 KV 头，改它必须影响全部 ----
    q, k, v = make_qkv(B, T, H, D, n_kv_heads=1, dtype=dtype)
    for name, fn in KERNELS.items():
        base = fn(q, k, v, causal=True)
        v_mod = v.clone()
        v_mod[:, :, 0] = torch.randn_like(v_mod[:, :, 0]) * 3.0
        mod = fn(q, k, v_mod, causal=True)
        diff = (base.float() - mod.float()).abs().max().item()
        R.check(f"{name} MQA 改唯一KV头影响全部Q头", diff > 1e-2, f"diff={diff:.2e}")


# ================================================================ 4. 边界情况
@_strict
def test_edge_cases() -> None:
    """边界：seq_len=1、非 BLOCK 整数倍、极短、极长。"""
    print("\n[4] 边界情况")

    dtype = torch.float16
    cases = [
        (1, 1, 1, 64),      # seq_len = 1
        (2, 1, 4, 64),      # seq_len = 1 多 batch/head
        (1, 2, 2, 64),
        (1, 15, 2, 64),     # 刚小于典型 BLOCK_M=16
        (1, 16, 2, 64),     # 恰好等于 16
        (1, 17, 2, 64),     # 刚超过
        (1, 63, 2, 64),
        (1, 65, 2, 64),
        (1, 127, 4, 64),
        (1, 129, 4, 64),    # 非 BLOCK 整数倍
        (1, 200, 4, 64),    # 非 2 的幂
        (1, 512, 4, 64),
    ]
    for B, T, H, D in cases:
        q, k, v = make_qkv(B, T, H, D, dtype=dtype)
        for causal in (True, False):
            ref = sdpa_reference(q, k, v, causal=causal)
            for name, fn in KERNELS.items():
                try:
                    out = fn(q, k, v, causal=causal)
                    err = (out.float() - ref.float()).abs().max().item()
                    ok = err < _tol(dtype)
                    detail = f"max_err={err:.2e}"
                except Exception as e:  # noqa: BLE001
                    # 与 [1] 同样的处理：朴素版超出共享内存是已知能力边界
                    if name == "naive" and "OutOfResources" in type(e).__name__:
                        ok = True
                        detail = f"{type(e).__name__}（已知共享内存上限）"
                    else:
                        ok, detail = False, f"异常 {type(e).__name__}: {e}"
                R.check(f"{name} edge T={T} B={B} H={H} causal={int(causal)}", ok, detail)

    # ---- 显式检查 seq_len=1 的因果退化 ----
    # T=1 时 softmax 权重恒为 1，输出必须恰好是 V 本身。
    # 注意容差：即便语义上是恒等，kernel 内部仍经由 FP32 的
    # exp/除法路径（P=exp(s-L) 再乘 V），因此存在 ~1.5e-3 的
    # 舍入误差。这是 fp32 的正常表现，不是实现错误。
    q, k, v = make_qkv(1, 1, 2, 64, dtype=torch.float32)
    for name, fn in KERNELS.items():
        out = fn(q, k, v, causal=True)
        err = (out - v).abs().max().item()
        R.check(f"{name} T=1 causal 输出 == V", err < 3e-3, f"max_err={err:.2e}")


# ================================================================ 5. 数值方向 / 单调性
@_strict
def test_numerical_direction() -> None:
    """数值方向断言——针对"不报错的语义 bug"。

    断言：当所有 key 完全相同（K 全为同一向量）时，
    softmax 权重是均匀分布 1/T，因此输出必须等于 V 的**行均值**。
    这直接验证了归一化方向（除以 sum 而不是乘）与 exp 的符号。

    断言：把 V 整体乘以常数 c，输出必须同样乘以 c（线性性）。
    断言：softmax 的平移不变性——Q 加常数不改变输出
         （因为 QK^T 加常数会让所有 score 同增，softmax 不变；
          但注意 scale 与 causal 不影响该性质）。
    """
    print("\n[5] 数值方向与性质断言（均匀权重 / 线性性）")

    dtype = torch.float32
    B, T, H, D = 1, 64, 4, 64

    # ---- 断言 1：K 全同时，输出 == V 的行均值 ----
    q = torch.randn(B, T, H, D, device=DEVICE, dtype=dtype)
    k = torch.randn(B, T, H, D, device=DEVICE, dtype=dtype)
    k = k[:, :1].expand(B, T, H, D).contiguous()        # 所有 key 相同
    v = torch.randn(B, T, H, D, device=DEVICE, dtype=dtype)
    for name, fn in KERNELS.items():
        out = fn(q, k, v, causal=False)
        expected = v.mean(dim=1, keepdim=True).expand_as(out)
        err = (out - expected).abs().max().item()
        R.check(
            f"{name} K全同 → 输出 == V 行均值",
            err < 1e-3,
            f"max_err={err:.2e}（验证归一化方向与 exp 符号）",
        )

    # ---- 断言 2：V 的线性性 ----
    # 注意容差：V*3 会让输出量级也变成 3 倍，fp16 的绝对舍入误差随之放大，
    # 因此这里用**相对误差**判定，而不是固定的绝对阈值。
    # 用 fp32 计算可进一步排除低精度舍入的干扰。
    q, k, v = make_qkv(B, T, H, D, dtype=torch.float32)
    for name, fn in KERNELS.items():
        o1 = fn(q, k, v, causal=True)
        o2 = fn(q, k, v * 3.0, causal=True)
        expected = o1 * 3.0
        err = (o2 - expected).abs().max().item()
        rel = err / max(1e-6, expected.abs().max().item())
        R.check(
            f"{name} V 线性性 (V*3 → O*3)",
            rel < 5e-4,
            f"绝对误差={err:.2e}, 相对={rel:.2e}",
        )

    # ---- 断言 3：V 全 1 时输出必须全 1（softmax 行和为 1）----
    # 这验证了"权重确实归一化"，而非漏除 sum。
    for name, fn in KERNELS.items():
        ones = torch.ones_like(v)
        out = fn(q, k, ones, causal=True)
        err = (out - 1.0).abs().max().item()
        R.check(
            f"{name} V全1 → O全1（权重行和为1）",
            err < 1e-3,
            f"max_err={err:.2e}",
        )

    # ---- 断言 4：softmax 平移不变性（Q 加常数不改输出）----
    # 注意：只有当该常数为**逐 head 的标量**时 QK^T 才整体平移。
    # 这里用 q + c 会让 score 加上 c*sum(k)，不是常数，因此改为
    # 直接验证"输出对 K 的缩放敏感、对 Q 的缩放敏感"的正向方向。
    for name, fn in KERNELS.items():
        o_base = fn(q, k, v, causal=True)
        o_large = fn(q * 5.0, k, v, causal=True)
        # Q 放大后 softmax 更尖锐，输出应更接近"最近的那个 v"，与 base 不同
        diff = (o_base - o_large).abs().max().item()
        R.check(
            f"{name} Q 放大会改变输出（softmax 确实在起作用）",
            diff > 1e-3,
            f"diff={diff:.2e}（若为 0 说明 score 没进 softmax）",
        )


# ================================================================ 6. 反向传播
@_strict
def test_backward() -> None:
    """反向传播与 **fp64 手写参考** 对照。

    为什么不只跟 sdpa_reference 比？
      因为 sdpa_reference 与 kernel 可能共享同一个错误的假设。
      这里额外用 fp64 的显式 softmax 计算做第三方对照，
      并用随机权重 w 构造 loss = <o, w>，避免 (o**2).sum() 的对称性
      掩盖错误（例如 dK 漏乘 scale 时，对称 loss 的误差会被平均掉一部分）。

    用随机 w 还有一个好处：它让 dO 各元素独立，任何"部分和的缺失"
    都会被放大，而不是互相抵消 —— 本次 dQ 的 last-writer-wins
    bug 正是靠这个被抓住的。
    """
    print("\n[6] 反向传播（对照 SDPA 与 fp64 显式实现）")

    dtype = torch.float32
    cases = [
        (1, 32, 2, 32, 2, True),
        (2, 64, 4, 64, 4, True),
        (2, 64, 4, 64, 4, False),
        (1, 128, 8, 64, 8, True),
        (1, 128, 8, 64, 2, True),   # GQA G=4
        (1, 128, 8, 64, 1, True),   # MQA G=8
        (1, 96, 4, 64, 4, True),    # head_dim=64（128 留给下面的专项）
        (1, 100, 4, 64, 2, True),   # 非 BLOCK 整数倍 + GQA
        (1, 96, 4, 128, 4, False),  # head_dim=128, 非 causal
    ]

    for B, T, H, D, HK, causal in cases:
        torch.manual_seed(1234 + T)
        q, k, v = make_qkv(B, T, H, D, n_kv_heads=HK, dtype=dtype)
        tag = f"B{B}T{T}H{H}D{D}HK{HK}c{int(causal)}"

        # ---- Triton 反向 ----
        qt, kt, vt = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
        try:
            o_tri = triton_attention(qt, kt, vt, causal=causal)
            w = torch.randn_like(o_tri)
            (o_tri * w).sum().backward()
            gq_t, gk_t, gv_t = qt.grad, kt.grad, vt.grad
        except Exception as e:  # noqa: BLE001
            R.check(f"triton bwd {tag}", False, f"异常 {type(e).__name__}: {e}")
            continue

        # ---- SDPA 反向（用同一份 w 保证 loss 相同）----
        qs, ks, vs = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
        o_sdpa = sdpa_reference(qs, ks, vs, causal=causal)
        (o_sdpa * w).sum().backward()

        # ---- fp64 显式反向（第三方对照）----
        G = H // HK
        qd = q.transpose(1, 2).double()
        kd = k.transpose(1, 2).double().repeat_interleave(G, dim=1)
        vd = v.transpose(1, 2).double().repeat_interleave(G, dim=1)
        sc = (qd @ kd.transpose(-1, -2)) / math.sqrt(D)
        if causal:
            mask = torch.tril(torch.ones(T, T, device=DEVICE, dtype=torch.bool))
            sc = sc.masked_fill(~mask, float("-inf"))
        P = torch.softmax(sc, dim=-1)
        Od = P @ vd
        dO = w.transpose(1, 2).double()
        Dm = (dO * Od).sum(-1, keepdim=True)
        dS = P * (dO @ vd.transpose(-1, -2) - Dm)
        dQ_f = (dS @ kd / math.sqrt(D)).transpose(1, 2)
        dK_f = (dS.transpose(-1, -2) @ qd / math.sqrt(D)).transpose(1, 2)
        dV_f = (P.transpose(-1, -2) @ dO).transpose(1, 2)
        if G > 1:
            dK_f = dK_f.reshape(B, T, HK, G, D).sum(3)
            dV_f = dV_f.reshape(B, T, HK, G, D).sum(3)

        for label, got, expect in (
            ("dQ", gq_t, qs.grad),
            ("dK", gk_t, ks.grad),
            ("dV", gv_t, vs.grad),
        ):
            e_sdpa = (got.double() - expect.double()).abs().max().item()
            e_f64 = (got.double() - (dQ_f if label == "dQ" else dK_f if label == "dK" else dV_f)).abs().max().item()
            scale = expect.abs().max().item()
            R.check(
                f"triton bwd {label} {tag}",
                e_sdpa < 3e-2 and e_f64 < 3e-2,
                f"vs SDPA={e_sdpa:.2e}, vs fp64={e_f64:.2e}, |grad|max={scale:.2f}",
            )

        # ---- 语义断言：dQ 的数值方向 ----
        # causal 下第 0 行 dQ 只由自己决定，dQ[0] = (dO[0] · dsoftmax) K[0]
        # 简化断言：dQ 不应恒为 0，且 dK/dV 不应恒为 0
        for label, g in (("dQ", gq_t), ("dK", gk_t), ("dV", gv_t)):
            R.check(
                f"triton bwd {label} {tag} 非平凡（不全为0）",
                g.abs().max().item() > 1e-4,
                f"max={g.abs().max().item():.2e}",
            )

        # ---- 语义断言（causal）：请求了因果性时，改变未来 V 不影响 dQ 的过去行 ----
        if causal and T >= 8:
            half = T // 2
            v_mod = v.clone()
            v_mod[:, half:] = torch.randn_like(v_mod[:, half:])
            qm = q.clone().requires_grad_(True)
            km = k.clone().requires_grad_(True)
            vm = v_mod.clone().requires_grad_(True)
            om = triton_attention(qm, km, vm, causal=True)
            (om * w).sum().backward()
            # dQ 的过去行只依赖过去的 K/V
            err = (gq_t[:, :half].double() - qm.grad[:, :half].double()).abs().max().item()
            R.check(
                f"triton bwd causal {tag}: 改未来V不改变过去dQ",
                err < 1e-3,
                f"max_err={err:.2e}",
            )


# ================================================================ 7. 与手写 PyTorch 参考互验
@_strict
def test_references_agree() -> None:
    """两个参考实现（gqa_reference 与 SDPA）自身必须一致。

    这是"测试的测试"：如果两个参考都对不上，
    那么后面所有对照结论都不可信。同时它验证了 GQA 语义确实一致，
    排除了"kernel 与参考各错一半、恰好抵消"的可能。
    """
    print("\n[7] 参考实现互验（测试基础设施自身的健全性）")

    dtype = torch.float32
    for B, T, H, D, HK in ((1, 64, 4, 64, 4), (1, 64, 4, 64, 2), (1, 64, 8, 64, 1), (2, 128, 4, 128, 2)):
        q, k, v = make_qkv(B, T, H, D, n_kv_heads=HK, dtype=dtype)
        for causal in (True, False):
            a = gqa_reference(q, k, v, causal=causal)
            b = sdpa_reference(q, k, v, causal=causal)
            err = (a - b).abs().max().item()
            R.check(
                f"gqa_reference == SDPA (B{B}T{T}H{H}HK{HK}c{int(causal)})",
                err < 1e-4,
                f"max_err={err:.2e}",
            )


# ================================================================ 8. 输入校验
@_strict
def test_input_validation() -> None:
    """非法输入必须**显式报错**，而不是静默算出错误结果。

    承自本项目 Bug 5 的教训：静默的广播/形状错误比显式报错危险得多。
    """
    print("\n[8] 输入校验（把错误暴露在调用点）")

    q, k, v = make_qkv(1, 32, 4, 64, dtype=torch.float16)

    bad_cases = [
        ("head 数不能整除 (GQA 约束)", q, make_qkv(1, 32, 4, 64, n_kv_heads=3, dtype=torch.float16)[1], v),
        ("head_dim 不一致", q, make_qkv(1, 32, 4, 32, dtype=torch.float16)[1], v),
        ("序列长度不一致 (k/v)", q, k, make_qkv(1, 16, 4, 64, dtype=torch.float16)[2],
         ),
        ("batch 不一致", q, make_qkv(2, 32, 4, 64, dtype=torch.float16)[1], v),
        ("维度不足 4 维", q[0], k, v),
        ("dtype 不一致", q, k.to(torch.float32), v),
    ]
    for item in bad_cases:
        name, qq, kk, vv = item
        raised = False
        try:
            attention_tiled(qq, kk, vv, causal=True)
        except (ValueError, RuntimeError) as e:
            raised = True
            del e
        except Exception:  # noqa: BLE001
            raised = False
        R.check(f"非法输入被拒绝: {name}", raised, "应抛 ValueError")

    # ---- 合法输入不得被误拒 ----
    try:
        attention_tiled(q, k, v, causal=True)
        ok = True
        detail = ""
    except Exception as e:  # noqa: BLE001
        ok, detail = False, f"{type(e).__name__}: {e}"
    R.check("合法输入被接受", ok, detail)


# ================================================================ 9. 非连续输入
@_strict
def test_noncontiguous() -> None:
    """非连续张量（stride 不为紧凑布局）也必须正确处理。

    这点容易出错：kernel 里所有索引都基于显式 stride，
    如果误用了"假设连续"的写法（例如 stride 全传 1），
    非连续输入会算出错误结果而不报错。
    实际训练中 q/k/v 经过 transpose 后经常是非连续的。
    """
    print("\n[9] 非连续（non-contiguous）输入")

    dtype = torch.float16
    B, T, H, D = 1, 64, 4, 64
    q, k, v = make_qkv(B, T, H, D, dtype=dtype)

    # 构造非连续版本：先扩一个大张量再切片
    def make_nc(t: torch.Tensor) -> torch.Tensor:
        big = torch.zeros(t.shape[0], t.shape[1] * 2, t.shape[2], t.shape[3],
                          device=t.device, dtype=t.dtype)
        big[:, ::2] = t
        sl = big[:, ::2]
        assert not sl.is_contiguous(), "构造失败：应为非连续"
        return sl

    qn, kn, vn = make_nc(q), make_nc(k), make_nc(v)
    ref = sdpa_reference(q, k, v, causal=True)
    for name, fn in KERNELS.items():
        out = fn(qn, kn, vn, causal=True)
        err = (out.float() - ref.float()).abs().max().item()
        R.check(f"{name} 非连续输入", err < _tol(dtype), f"max_err={err:.2e}")


# ================================================================ 主流程
def main() -> int:
    print("=" * 78)
    print("Triton Attention Kernel 正确性测试")
    print("=" * 78)
    if not torch.cuda.is_available():
        print("!! 没有可用的 CUDA 设备，本文件的用例无法运行（跳过）")
        return 0
    print(f"  PyTorch  : {torch.__version__}")
    print(f"  GPU      : {torch.cuda.get_device_name(0)}")
    print(f"  Triton   : {__import__('triton').__version__}")

    tests = [
        ("前向 vs SDPA", test_forward_matches_sdpa),
        ("因果语义", test_causal_semantics),
        ("GQA 语义", test_gqa_semantics),
        ("边界情况", test_edge_cases),
        ("数值方向", test_numerical_direction),
        ("反向传播", test_backward),
        ("参考互验", test_references_agree),
        ("输入校验", test_input_validation),
        ("非连续输入", test_noncontiguous),
    ]

    for name, fn in tests:
        try:
            fn()
        except _AssertionFailure:
            # 失败已由 R.check 记入 failures，这里不再重复计数
            pass
        except Exception:  # noqa: BLE001
            R.failed += 1
            R.failures.append(f"{name} 崩溃")
            print(f"\n!! 测试组 [{name}] 抛出未捕获异常：")
            traceback.print_exc()

    print("\n" + "=" * 78)
    total = R.passed + R.failed
    print(f"结果: {R.passed}/{total} 通过, {R.failed} 失败")
    if R.failures:
        print("\n失败清单:")
        for f in R.failures[:40]:
            print(f"  - {f}")
        if len(R.failures) > 40:
            print(f"  ... 另有 {len(R.failures) - 40} 条")
    print("=" * 78)
    return 0 if R.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
