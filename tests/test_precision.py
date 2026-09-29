"""半精度（autocast）行为与残差流精度的单元测试。

## 这里守的是什么

项目所有训练都写成 ``with torch.amp.autocast("cuda", dtype=torch.bfloat16)``，
看起来"用了 bf16"。但 bf16 autocast **只覆盖一部分算子**，
而残差流是否真的走 bf16，取决于几个不显眼的细节：

  1. ``nn.Embedding`` 不在 autocast 的降精度列表里 → 输出 fp32
  2. 归一化层若把 **fp32 权重参数**乘到 bf16 激活上，
     ``bf16 ⊗ fp32`` 的类型提升规则会把结果变回 fp32
  3. 残差相加 ``fp32 + bf16 = fp32``

三条任意一条成立，残差流就一路 fp32。**没有任何报错，loss 也完全正常**，
只是激活显存翻倍、每个 Linear 前多一次 dtype 转换。

本文件的断言全部是"实测 dtype"级别的：用 forward hook 抓每一层的
输出 dtype，而不是相信代码注释或配置值。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402
import torch  # noqa: E402

from model.transformer import (  # noqa: E402
    LayerNorm,
    ModelConfig,
    RMSNorm,
    Transformer,
    autocast_compute_dtype,
)


def _cfg(**over) -> ModelConfig:
    base = dict(vocab_size=500, d_model=128, n_layers=3, n_heads=4,
                max_seq_len=64, dropout=0.0)
    base.update(over)
    return ModelConfig(**base)


def _residual_dtypes(model: Transformer, x: torch.Tensor) -> list[torch.dtype]:
    """抓每个 TransformerBlock 输出的 dtype（即残差流的 dtype）。"""
    seen: list[torch.dtype] = []
    handles = [
        layer.register_forward_hook(
            lambda _m, _i, o: seen.append(o[0].dtype if isinstance(o, tuple) else o.dtype)
        )
        for layer in model.layers
    ]
    try:
        with torch.no_grad():
            model(x)
    finally:
        for h in handles:
            h.remove()
    return seen


# ================================================================ 归一化层
@pytest.mark.parametrize("norm_cls", [RMSNorm, LayerNorm])
def test_norm_preserves_low_precision_input(norm_cls) -> None:
    """归一化层必须**保持输入的 dtype**，不能偷偷提升回 fp32。

    这是残差流能否走半精度的决定性一环。权重是 fp32 参数，
    直接参与乘法会触发类型提升；这里断言 bf16 进、bf16 出。
    """
    norm = norm_cls(128)
    assert norm.weight.dtype == torch.float32, "测试前提：权重参数是 fp32"

    x32 = torch.randn(2, 8, 128)
    assert norm(x32).dtype == torch.float32

    x16 = torch.randn(2, 8, 128, dtype=torch.bfloat16)
    out = norm(x16)
    assert out.dtype == torch.bfloat16, (
        f"{norm_cls.__name__} 把 bf16 输入提升成了 {out.dtype}；"
        f"残差流会因此在第一层就退回 fp32"
    )
    print(f"  [PASS] {norm_cls.__name__}: fp32→fp32, bf16→bf16")


def test_norm_fp32_path_bitwise_unchanged() -> None:
    """fp32 路径必须是恒等变换——不能因为加了 dtype 转换就改变数值。

    ``self.weight.to(fp32)`` 是空操作，但"应该是空操作"和"实测逐位相同"
    是两件事。用固定权重与固定输入做逐位比较。
    """
    torch.manual_seed(0)
    norm = RMSNorm(64)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(64) * 0.5 + 1.0)
    x = torch.randn(4, 16, 64)

    dtype = x.dtype
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + norm.eps)
    reference = (xf * rms).to(dtype) * norm.weight

    assert torch.equal(norm(x), reference), "fp32 路径的数值被改动了"
    print("  [PASS] fp32 路径逐位与原始公式一致")


def test_norm_gradient_flows_with_low_precision_input() -> None:
    """低精度输入下梯度仍要回传到权重，且必须是有限值。"""
    norm = RMSNorm(64)
    x = torch.randn(2, 8, 64, dtype=torch.bfloat16)
    norm(x).float().sum().backward()
    assert norm.weight.grad is not None
    assert torch.isfinite(norm.weight.grad).all()
    print(f"  [PASS] bf16 输入下权重梯度有限，最大幅值 "
          f"{float(norm.weight.grad.abs().max()):.3e}")


# ================================================================ autocast 助手
def test_autocast_compute_dtype_helper() -> None:
    """助手函数在 autocast 内外必须给出正确的答案。"""
    assert autocast_compute_dtype("cpu") is None, "非 autocast 下应返回 None"
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        assert autocast_compute_dtype("cpu") == torch.bfloat16
        assert autocast_compute_dtype(torch.device("cpu")) == torch.bfloat16
    assert autocast_compute_dtype("cpu") is None, "退出 autocast 后应恢复 None"
    print("  [PASS] autocast 内返回 bfloat16，之外返回 None")


# ================================================================ 残差流
def test_residual_dtype_fp32_mode_keeps_fp32() -> None:
    """默认模式：残差流是 fp32 —— 记录既有行为。

    这条测试的作用不是"要求" fp32，而是**把既有行为固定下来**。
    将来若把默认值改成 compute，这里会失败，提醒同步更新文档与
    所有已发表数字的配置说明。
    """
    model = Transformer(_cfg())
    assert model.cfg.residual_dtype == "fp32"
    x = torch.randint(0, 500, (2, 16))
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        dtypes = _residual_dtypes(model, x)
    assert all(d == torch.float32 for d in dtypes), dtypes
    print(f"  [PASS] residual_dtype=fp32：各层残差流 dtype = {dtypes}")


def test_residual_dtype_compute_mode_makes_bf16() -> None:
    """compute 模式：残差流必须真的变成 bf16，且每一层都是。"""
    model = Transformer(_cfg(residual_dtype="compute"))
    x = torch.randint(0, 500, (2, 16))
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        dtypes = _residual_dtypes(model, x)
    assert all(d == torch.bfloat16 for d in dtypes), (
        f"compute 模式下残差流仍是 {dtypes}；"
        f"说明 autocast 没有真正覆盖残差路径"
    )
    print(f"  [PASS] residual_dtype=compute：各层残差流 dtype = {dtypes}")


def test_residual_dtype_switch_actually_changes_something() -> None:
    """阴性对照：两种模式必须产生**不同**的结果。

    若某个改动让开关失效（比如转换被别处的类型提升抵消），
    上面两条测试会有一条失败；但如果两条都"通过"而实际没差别，
    就说明开关是装饰品。这里直接把两个模式放在一起比较。
    """
    x = torch.randint(0, 500, (2, 16))
    out = {}
    for mode in ("fp32", "compute"):
        model = Transformer(_cfg(residual_dtype=mode))
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            out[mode] = _residual_dtypes(model, x)
    assert out["fp32"] != out["compute"], (
        f"两种模式的残差流 dtype 完全相同（{out['fp32']}），开关没有生效"
    )
    print(f"  [PASS] 开关确实生效: fp32→{out['fp32'][0].__str__().replace('torch.', '')}, "
          f"compute→{out['compute'][0].__str__().replace('torch.', '')}")


def test_residual_dtype_compute_is_noop_without_autocast() -> None:
    """不开 autocast 时 compute 模式不得改变任何东西。

    转换的触发条件是"处于 autocast 中且 dtype 不同"。
    若条件写错（比如只判断 dtype 不同），纯 fp32 训练会被莫名降精度。
    """
    x = torch.randint(0, 500, (2, 16))
    model = Transformer(_cfg(residual_dtype="compute"))
    dtypes = _residual_dtypes(model, x)
    assert all(d == torch.float32 for d in dtypes), dtypes
    print(f"  [PASS] 无 autocast 时 compute 模式仍为 fp32：{dtypes}")


def test_residual_dtype_config_validation() -> None:
    """非法取值必须在构造时被拒绝。"""
    with pytest.raises(ValueError):
        _cfg(residual_dtype="bf16")
    print("  [PASS] 已拒绝非法 residual_dtype")


def test_compute_mode_forward_backward_is_finite() -> None:
    """compute 模式下前向/反向数值必须有限，loss 不得爆炸。

    bf16 会降低精度，所以这里既检查有限性，也检查 loss 量级与
    fp32 残差模式**可比**（相同初始化下不应差出数量级）。
    """
    torch.manual_seed(0)
    x = torch.randint(0, 500, (4, 32))
    losses = {}
    for mode in ("fp32", "compute"):
        torch.manual_seed(0)
        model = Transformer(_cfg(residual_dtype=mode))
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            out = model(x, targets=x)
            loss = out["loss"]
        loss.backward()
        losses[mode] = float(loss)
        assert torch.isfinite(loss), f"{mode}: loss 非有限值 {loss}"
        bad = [n for n, p in model.named_parameters()
               if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not bad, f"{mode}: 这些参数梯度非有限 {bad[:5]}"

    ratio = losses["compute"] / losses["fp32"]
    assert 0.5 < ratio < 2.0, (
        f"两种模式的初始 loss 差异过大: fp32={losses['fp32']:.4f}, "
        f"compute={losses['compute']:.4f}（比值 {ratio:.3f}）"
    )
    print(f"  [PASS] 两模式 loss 可比: fp32={losses['fp32']:.4f}, "
          f"compute={losses['compute']:.4f}")


def test_compute_mode_kv_cache_incremental_still_matches() -> None:
    """compute 模式下 KV cache 增量解码仍须与完整前向一致。

    精度模式改了 dtype，若某处 cache 拼接或 mask 与 dtype 有关，
    这里会立刻暴露。
    """
    torch.manual_seed(0)
    model = Transformer(_cfg(residual_dtype="compute"))
    ids = torch.randint(0, 500, (1, 10))
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        full = model(ids)["logits"].float()
        out = model(ids[:, :6], use_cache=True)
        caches = out["kv_caches"]
        parts = [out["logits"][:, -1, :].float()]
        for t in range(6, 10):
            out = model(ids[:, t:t + 1], kv_caches=caches, use_cache=True,
                        offset=t)
            caches = out["kv_caches"]
            parts.append(out["logits"][:, -1, :].float())
        inc = torch.stack(parts, dim=1)
    d = (full[:, 5:, :] - inc).abs().max().item()
    assert d < 5e-2, f"增量解码与完整前向差异过大: {d:.3e}"
    print(f"  [PASS] compute 模式下增量解码差异 {d:.3e}")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
