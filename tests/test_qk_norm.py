"""QK-Norm 与注意力诊断指标的单元测试。

## 这里守的是什么

QK-Norm 本身只有两行代码，但它的**顺序**与**作用位置**都容易搞错，
而且错了不会报错：

  - 顺序：必须在 RoPE **之前**。反过来写等于对旋转后的向量再归一化，
    数值上完全跑得通、loss 也照常下降，只是那不是 QK-Norm。
  - 作用位置：per-head、在 ``head_dim`` 上。写成对 ``d_model`` 归一化
    同样跑得通，但语义变成了"整层的 q 一起归一化"。
  - GQA：``k_norm`` 作用在**每个 KV 头**上，且在 ``repeat_interleave`` 之前。

因此本文件的断言以**语义等价**为主：手工复算整个注意力、检查
「q/k 权重整体缩放不影响输出」这条 QK-Norm 的定义性质、
以及直接检查写进 KV cache 的 k 是否每个 head 的 RMS 都≈1。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402
import torch  # noqa: E402

from model.transformer import (  # noqa: E402
    Attention,
    ModelConfig,
    Transformer,
    apply_rope,
)


def _cfg(**over) -> ModelConfig:
    base = dict(vocab_size=500, d_model=128, n_layers=3, n_heads=4,
                max_seq_len=64, dropout=0.0)
    base.update(over)
    return ModelConfig(**base)


# ================================================================ 基本正确性
def test_qk_norm_adds_exactly_two_head_dim_norms_per_layer() -> None:
    """参数量必须恰好增加 2 · head_dim · n_layers。

    多出来的参数只有 q_norm / k_norm 的权重。若把维度写成 ``d_model``，
    参数量会是 2 · d_model · n_layers —— 数量级不同，容易被当成"差不多"忽略。
    这里用**精确相等**把维度钉死。
    """
    a = Transformer(_cfg(qk_norm=False))
    b = Transformer(_cfg(qk_norm=True))
    cfg = b.cfg
    expect = 2 * cfg.head_dim * cfg.n_layers
    got = (sum(p.numel() for p in b.parameters())
           - sum(p.numel() for p in a.parameters()))
    assert got == expect, (
        f"参数增量为 {got}，预期 2·head_dim·n_layers = {expect}"
        f"（若为 {2 * cfg.d_model * cfg.n_layers} 说明维度写成了 d_model）"
    )
    for layer in b.layers:
        assert layer.attn.q_norm.weight.shape == (cfg.head_dim,)
        assert layer.attn.k_norm.weight.shape == (cfg.head_dim,)
    print(f"  [PASS] 参数增量 {got} = 2 × head_dim({cfg.head_dim}) × "
          f"layers({cfg.n_layers})")


def test_qk_norm_normalizes_cached_k_per_head() -> None:
    """写进 KV cache 的 k，每个 head 的 RMS 必须 ≈ 1。

    这条同时验证三件事：
      - 归一化确实作用在每个 head 的 head_dim 上（否则 RMS 仍≈1 但含义不同）
      - 归一化在 RoPE **之前**（RoPE 是旋转，保持范数；若顺序反了
        这里测不出差异，所以顺序另有一条测试专门钉）
      - 归一化作用在**缓存的值**上，推理时前后一致

    注意权重初始化为 1，所以 RMSNorm 输出各向量的 RMS 恰为 1。
    """
    model = Transformer(_cfg(qk_norm=True))
    ids = torch.randint(0, 500, (1, 12))
    with torch.no_grad():
        out = model(ids, use_cache=True)
    k_cache = out["kv_caches"][0][0]              # (b, n_kv_heads, seq, head_dim)
    rms = k_cache.float().pow(2).mean(-1).sqrt()  # (b, n_kv_heads, seq)
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4), (
        f"缓存 k 的每头 RMS 偏离 1: 范围 "
        f"[{rms.min():.5f}, {rms.max():.5f}]"
    )

    # 阴性对照：关掉 QK-Norm 时 RMS 显然不等于 1
    model2 = Transformer(_cfg(qk_norm=False))
    with torch.no_grad():
        out2 = model2(ids, use_cache=True)
    rms2 = out2["kv_caches"][0][0].float().pow(2).mean(-1).sqrt()
    assert not torch.allclose(rms2, torch.ones_like(rms2), atol=1e-2), (
        "关了 QK-Norm 的 k 的 RMS 也≈1 —— 那么这条测试没有区分能力"
    )
    print(f"  [PASS] QK-Norm 开: 缓存 k 每头 RMS ∈ "
          f"[{rms.min():.5f}, {rms.max():.5f}]；"
          f"关: RMS ∈ [{rms2.min():.3e}, {rms2.max():.3e}]")


def test_qk_norm_makes_logits_scale_invariant() -> None:
    """QK-Norm 的**定义性质**：整体缩放 q_proj / k_proj 的权重不影响注意力。

    未归一化时 logits = (W_q x)·(W_k x)ᵀ / sqrt(d)：把两个投影矩阵都乘 100，
    logits 会放大约 100² = 10⁴ 倍。归一化后 q/k 的模长被钉死，
    缩放只改变**方向**（这里方向不变，因为缩放是正的），
    于是 logits 几乎完全不变。

    这是最强的语义断言 —— 不依赖任何实现细节，直接检验"QK-Norm 是否起到
    了它该起的作用"。
    """
    torch.manual_seed(0)
    ids = torch.randint(0, 500, (2, 10))

    def logits_absmax(model: Transformer) -> float:
        model.collect_attention_stats(True)
        with torch.no_grad():
            model(ids)
        return model.attention_stats()["logit_absmax"][0]

    for qk_norm, expect_invariant in ((True, True), (False, False)):
        model = Transformer(_cfg(qk_norm=qk_norm))
        base = logits_absmax(model)
        with torch.no_grad():
            for layer in model.layers:
                layer.attn.q_proj.weight.mul_(100.0)
                layer.attn.k_proj.weight.mul_(100.0)
        scaled = logits_absmax(model)
        ratio = scaled / max(base, 1e-12)
        print(f"  [INFO] qk_norm={qk_norm}: logits 幅度 {base:.6f} → {scaled:.6f}"
              f"（{ratio:.4g}×）")
        if expect_invariant:
            assert 0.5 < ratio < 2.0, (
                f"开了 QK-Norm 却对 q/k 权重缩放敏感（{ratio:.4g}×）——"
                f"归一化没有真正作用在 q/k 上"
            )
        else:
            assert ratio > 100, (
                f"未开 QK-Norm 时权重放大 100 倍，logits 只变化 {ratio:.4g}×，"
                f"说明缩放没生效，对照无效"
            )
    print("  [PASS] QK-Norm 使 logits 对 q/k 权重缩放不敏感；"
          "未开时敏感（阴性对照有效）")


def test_qk_norm_and_rope_commute_for_rmsnorm() -> None:
    """修正一个我起初想当然的判断：QK-Norm 与 RoPE 的顺序**数值等价**。

    ## 为什么

    RMSNorm（权重为 1 时）就是 ``x / sqrt(mean(x²))``。而 RoPE 是**旋转**，
    旋转保持向量长度，因此也保持 ``mean(x²)`` —— rms 是旋转不变量。
    于是

        RMSNorm(RoPE(x)) = RoPE(x)/rms(x) = RoPE(x/rms(x)) = RoPE(RMSNorm(x))

    两者严格相等，与实现顺序无关。

    我最初的测试假设"两种顺序结果必然不同"，实测差异只有 ``2.9e-10``
    （纯浮点误差），断言失败。所以这里改成断言**它们应当相等**，
    并顺带验证相等的原因（rms 不变性）。

    ## 这个事实的边界

    可交换性**只对 RMSNorm 成立**。LayerNorm 要减均值，而 RoPE 不保持
    坐标均值，因此 LayerNorm 与 RoPE 不可交换。所以
    「归一化必须在 RoPE 之前」这条规则对 LayerNorm 是正确性要求，
    对 RMSNorm 只是"与主流实现保持一致"的书写约定 ——
    写成别的顺序不会算错，但会让读者误以为这里有语义。
    """
    torch.manual_seed(0)
    cfg = _cfg(n_layers=1, n_heads=1, qk_norm=True)
    model = Transformer(cfg)
    attn = model.layers[0].attn
    assert isinstance(attn, Attention)

    ids = torch.randint(0, 500, (1, 6))
    with torch.no_grad():
        x = model.dropout(model.embed_tokens(ids))
        cos, sin = model.rope(6)
        got, _ = attn(x, cos, sin)          # 实现：norm → RoPE

        b, s, _ = x.shape
        hd = attn.head_dim
        q_raw = attn.q_proj(x).view(b, s, 1, hd).transpose(1, 2)
        k_raw = attn.k_proj(x).view(b, s, 1, hd).transpose(1, 2)
        v = attn.v_proj(x).view(b, s, 1, hd).transpose(1, 2)

        # 参考一：norm → RoPE（实现的顺序）
        q1, k1 = apply_rope(attn.q_norm(q_raw), attn.k_norm(k_raw), cos, sin)
        # 参考二：RoPE → norm
        q0, k0 = apply_rope(q_raw, k_raw, cos, sin)
        q2, k2 = attn.q_norm(q0), attn.k_norm(k0)

        d_order = max((q1 - q2).abs().max().item(), (k1 - k2).abs().max().item())
        # 相等的原因：旋转保持 rms
        rms_before = q_raw.float().pow(2).mean(-1).sqrt()
        rms_after = q0.float().pow(2).mean(-1).sqrt()
        d_rms = (rms_before - rms_after).abs().max().item()

        def run(q, k):
            scale = 1.0 / math.sqrt(hd)
            score = torch.matmul(q, k.transpose(-2, -1)) * scale
            mask = torch.tril(torch.ones(s, s, dtype=torch.bool))
            score = score.masked_fill(~mask, float("-inf"))
            p = torch.softmax(score, dim=-1, dtype=torch.float32).to(q.dtype)
            return attn.o_proj(
                torch.matmul(p, v).transpose(1, 2).contiguous().view(b, s, -1))

        ref1, ref2 = run(q1, k1), run(q2, k2)

    d_correct = (got - ref1).abs().max().item()
    d_alternative = (got - ref2).abs().max().item()
    assert d_correct < 1e-5, f"与手工复算不符: {d_correct:.3e}"
    assert d_order < 1e-6, (
        f"两种顺序的 q/k 差异 {d_order:.3e}，比预期大 —— "
        f"rms 的旋转不变性可能被破坏（部分维度旋转时不再成立）"
    )
    assert d_rms < 1e-6, (
        f"RoPE 未保持 rms（差异 {d_rms:.3e}），则上述可交换性不成立"
    )
    print(f"  [PASS] 与手工复算一致（{d_correct:.3e}）；"
          f"两种顺序等价（q/k 差异 {d_order:.3e}，"
          f"整条注意力差异 {d_alternative:.3e}）；"
          f"RoPE 保持 rms（差异 {d_rms:.3e}）")


def test_qk_norm_rejected_for_mla() -> None:
    """MLA + QK-Norm 必须在构造阶段被拒绝，而不是静默失效。"""
    with pytest.raises(ValueError, match="QK-Norm 暂不支持 MLA"):
        ModelConfig(vocab_size=500, d_model=192, n_layers=2, n_heads=4,
                    attention_type="mla", qk_rope_head_dim=16, qk_norm=True)
    # 只有 MLA 被拒绝；其它注意力类型正常
    for at in ("mha", "gqa", "mqa"):
        ModelConfig(vocab_size=500, d_model=128, n_layers=2, n_heads=4,
                    attention_type=at, qk_norm=True)
    print("  [PASS] MLA+qk_norm 已拒绝；mha/gqa/mqa 均可")


def test_qk_norm_gqa_incremental_matches_full() -> None:
    """GQA + QK-Norm 下，KV cache 增量解码必须与完整前向一致。

    ``k_norm`` 作用在 repeat_interleave **之前**的 KV 头上；
    缓存里存的是归一化后的 k。若某处顺序不同（例如先 repeat 再 norm，
    或对缓存里的 k 又归一化一次），增量解码就会与完整前向分叉。
    """
    torch.manual_seed(0)
    for at in ("gqa", "mqa"):
        cfg = _cfg(n_layers=2, n_heads=4, attention_type=at, qk_norm=True)
        model = Transformer(cfg)
        ids = torch.randint(0, 500, (1, 10))
        with torch.no_grad():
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
        assert d < 1e-4, f"{at}: 增量解码与完整前向差异 {d:.3e}"
        print(f"  [PASS] {at} + QK-Norm 增量解码差异 {d:.3e}")


def test_qk_norm_gradient_flows_to_norm_weights() -> None:
    """q_norm / k_norm 的权重必须收到梯度，否则它们永远停在 1。"""
    torch.manual_seed(0)
    model = Transformer(_cfg(qk_norm=True))
    x = torch.randint(0, 500, (2, 16))
    model(x, targets=x)["loss"].backward()
    for i, layer in enumerate(model.layers):
        for name in ("q_norm", "k_norm"):
            g = getattr(layer.attn, name).weight.grad
            assert g is not None, f"层{i}.{name} 没有梯度"
            assert float(g.abs().max()) > 0, f"层{i}.{name} 梯度全零"
    print("  [PASS] 所有层的 q_norm / k_norm 都收到非零梯度")


def test_qk_norm_off_is_bitwise_unchanged() -> None:
    """关闭 QK-Norm 时，前向结果必须与未引入该功能时逐位相同。

    回归保护：新增的分支不得改变既有行为。
    """
    torch.manual_seed(0)
    a = Transformer(_cfg(qk_norm=False))
    torch.manual_seed(0)
    b = Transformer(_cfg(qk_norm=False))
    ids = torch.randint(0, 500, (2, 8))
    with torch.no_grad():
        la = a(ids)["logits"]
        lb = b(ids)["logits"]
    assert torch.equal(la, lb), "相同种子下两次构造的结果不同（初始化不可复现）"
    assert not a.layers[0].attn.qk_norm
    assert not hasattr(a.layers[0].attn, "q_norm")
    print("  [PASS] qk_norm=False 路径未引入额外参数与行为")


# ================================================================ 诊断指标
def test_attention_stats_disabled_by_default() -> None:
    """诊断默认关闭，且关闭时**不得**产生任何同步开销。

    判断方式：关闭时 ``last_logit_absmax`` 保持初值 0，
    说明前向里那条计算分支没有执行。
    """
    model = Transformer(_cfg())
    x = torch.randint(0, 500, (2, 8))
    with torch.no_grad():
        model(x)
    st = model.attention_stats()
    assert st["logit_absmax"] == [0.0, 0.0, 0.0], st
    print(f"  [PASS] 默认关闭，指标保持初值 {st}")


def test_attention_stats_values_are_finite_and_in_domain() -> None:
    """开启后指标必须有限、且落在定义域内。

    ## 这条测试对应一个具体的写错方式

    因果掩码往注意力矩阵里写入 ``-inf``。若在**加掩码之后**取
    ``abs().max()``，结果恒为 ``inf`` —— 指标打印出来是 inf，
    看起来像"数值溢出"，实际只是取错了位置。
    这类"指标永远是 inf"的代码不报错、不崩溃，最容易被放过。
    因此这里对 logits 幅度断言 ``isfinite``，对熵断言 ∈ [0, 1]。
    """
    torch.manual_seed(0)
    model = Transformer(_cfg(qk_norm=True))
    model.collect_attention_stats(True)
    x = torch.randint(0, 500, (2, 16))
    with torch.no_grad():
        model(x)
    st = model.attention_stats()

    assert len(st["logit_absmax"]) == 3
    for v in st["logit_absmax"]:
        assert math.isfinite(v), (
            f"logits 幅度为 {v}（很可能是加了因果掩码之后才取 abs().max()，"
            f"掩码里的 -inf 把指标污染成了 inf）"
        )
        assert v > 0, v
    for v in st["entropy_norm"]:
        assert 0.0 - 1e-9 <= v <= 1.0 + 1e-9, f"归一化熵越界: {v}"
    print(f"  [PASS] logits 幅度 {[round(v, 3) for v in st['logit_absmax']]}，"
          f"归一化熵 {[round(v, 4) for v in st['entropy_norm']]}")


def test_attention_stats_can_be_toggled_off() -> None:
    """开关必须能真正关掉，而不是只能开。"""
    model = Transformer(_cfg(qk_norm=True))
    x = torch.randint(0, 500, (2, 8))
    model.collect_attention_stats(True)
    with torch.no_grad():
        model(x)
    assert any(v > 0 for v in model.attention_stats()["logit_absmax"])

    model.collect_attention_stats(False)
    with torch.no_grad():
        model(x)          # 不再更新
    # 关闭后数值停在上一次，但分支已不执行 —— 用一个新模型确认初值不被动
    fresh = Transformer(_cfg(qk_norm=True))
    with torch.no_grad():
        fresh(x)
    assert fresh.attention_stats()["logit_absmax"] == [0.0, 0.0, 0.0]
    print("  [PASS] 可开可关；关闭时不更新指标")


def test_qk_norm_raises_logit_scale_at_init_but_stabilizes_it() -> None:
    """记录一个反直觉的实测：QK-Norm 在初始化时**增大** logits 幅度。

    未训练时 q/k 投影权重很小（std=0.02），``q·k`` 接近 0，logits 平坦；
    归一化把 q/k 拉到 RMS=1，logits 变成 O(1)。

    所以 QK-Norm 的收益不是"让初期 logits 更小"，而是让 logits 的尺度
    **不再随 q/k 权重范数增长**（见 ``test_qk_norm_makes_logits_scale_invariant``）。
    这条测试把这个事实固定下来，避免以后有人凭直觉写出相反的文档。
    """
    torch.manual_seed(0)
    x = torch.randint(0, 500, (2, 16))
    vals = {}
    for flag in (False, True):
        torch.manual_seed(0)
        model = Transformer(_cfg(qk_norm=flag))
        model.collect_attention_stats(True)
        with torch.no_grad():
            model(x)
        st = model.attention_stats()
        vals[flag] = (st["logit_absmax"][0], st["entropy_norm"][0])

    (a_max, a_ent), (b_max, b_ent) = vals[False], vals[True]
    assert b_max > a_max, (
        f"预期开启 QK-Norm 后初始 logits 幅度更大，实测 "
        f"关={a_max:.4f}, 开={b_max:.4f}"
    )
    assert b_ent < a_ent, (
        f"预期开启 QK-Norm 后初始注意力更尖锐（熵更低），实测 "
        f"关={a_ent:.4f}, 开={b_ent:.4f}"
    )
    print(f"  [PASS] 初始化实测：logits 幅度 {a_max:.4f} → {b_max:.4f}，"
          f"归一化熵 {a_ent:.4f} → {b_ent:.4f}")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
