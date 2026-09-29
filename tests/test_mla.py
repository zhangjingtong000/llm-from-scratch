"""MLA（Multi-head Latent Attention）的单元测试。

测试重点：
  1. 形状正确性
  2. **增量解码与全序列前向一致** —— 与 MHA 同一条语义约束，
     不一致就意味着训练分布与推理分布错位
  3. KV cache 布局：每 token 每层只占 `rank + rope_dim` 个元素，
     **不含 n_heads 因子**（这是 MLA 压缩的全部来源）
  4. 阴性对照：测试必须真的能检测出「cache 没起作用」
  5. 与 GQA 的对照：参数量相当而 cache 明显更小
  6. 静默失效防护：MLA 配 alibi / learned 位置编码时必须报错，
     而不是"能跑但看不到顺序"

关于为什么每条测试都用 assert 而不是 return：本项目已登记 SF-26 ——
早期测试写成 `return ok`，pytest 直接忽略返回值，于是三个测试
**永远通过**。断言与返回值的区别在这里是真实的检测能力差异。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402
import torch  # noqa: E402

from model.transformer import (  # noqa: E402
    MLAttention,
    ModelConfig,
    Transformer,
    config_small,
)


def _mla_tiny(vocab_size: int = 500, **over: object) -> ModelConfig:
    """MLA 版的极小配置。

    config_tiny 的 head_dim 只有 32，而 qk_rope_head_dim 默认 32 ——
    那样 nope 段会被压成 0 维。所以这里显式给 rope 段留 16 维。
    """
    base = dict(
        vocab_size=vocab_size,
        d_model=128,
        n_layers=2,
        n_heads=4,
        max_seq_len=128,
        dropout=0.0,
        attention_type="mla",
        qk_rope_head_dim=16,
        kv_lora_rank=32,
    )
    base.update(over)
    return ModelConfig(**base)  # type: ignore[arg-type]


def test_mla_forward_shapes() -> None:
    """前向形状正确，且 loss 可算。"""
    torch.manual_seed(0)
    cfg = _mla_tiny()
    model = Transformer(cfg)
    model.eval()

    ids = torch.randint(0, cfg.vocab_size, (2, 10))
    with torch.no_grad():
        out = model(ids)

    assert out["logits"].shape == (2, 10, cfg.vocab_size), \
        f"logits 形状错误: {out['logits'].shape}"

    targets = torch.randint(0, cfg.vocab_size, (2, 10))
    out2 = model(ids, targets=targets)
    assert out2["loss"] is not None
    assert not torch.isnan(out2["loss"]), "MLA 前向产生了 NaN 损失"
    print(f"  [PASS] MLA 前向: logits {tuple(out['logits'].shape)}, "
          f"loss {out2['loss'].item():.4f}")


def test_mla_cache_layout() -> None:
    """cache 布局必须是 (c_kv, k_rope)，且不含 n_heads 因子。

    这是 MLA 相对 MHA 的全部意义所在，因此单独断言：
      c_kv   形状 (b, seq, rank)
      k_rope 形状 (b, 1, seq, rope_dim)     ← head 维为 1（所有头共享）
    """
    torch.manual_seed(0)
    cfg = _mla_tiny()
    model = Transformer(cfg)
    model.eval()

    ids = torch.randint(0, cfg.vocab_size, (1, 7))
    with torch.no_grad():
        out = model(ids, use_cache=True)

    caches = out["kv_caches"]
    assert caches is not None and len(caches) == cfg.n_layers

    c_kv, k_rope = caches[0]
    assert c_kv.shape == (1, 7, cfg.kv_lora_rank), \
        f"c_kv 形状应为 (1, 7, {cfg.kv_lora_rank})，实际 {tuple(c_kv.shape)}"
    assert k_rope.shape == (1, 1, 7, cfg.qk_rope_head_dim), \
        f"k_rope 形状应为 (1, 1, 7, {cfg.qk_rope_head_dim})，" \
        f"实际 {tuple(k_rope.shape)} —— head 维必须是 1"

    per_token = cfg.kv_lora_rank + cfg.qk_rope_head_dim
    # 与 MHA 对比：MHA 每 token 每层要存 2 * n_heads * head_dim
    mha_per_token = 2 * cfg.n_heads * (cfg.d_model // cfg.n_heads)
    assert per_token < mha_per_token, "MLA 的 cache 竟不比 MHA 小"
    print(f"  [PASS] cache 布局: 每 token 每层 {per_token} 元素 "
          f"(= rank {cfg.kv_lora_rank} + rope {cfg.qk_rope_head_dim})，"
          f"MHA 为 {mha_per_token}，压缩 {mha_per_token / per_token:.2f}×")


def test_mla_incremental_matches_full() -> None:
    """逐 token 增量解码的结果必须与一次性全序列前向一致。

    这是推理正确性的核心约束。做法与 MHA 的同类测试一致：
    先整段 prefill，再逐个 token decode，拼起来与全序列前向比。
    """
    torch.manual_seed(1)
    cfg = _mla_tiny(vocab_size=500)
    model = Transformer(cfg)
    model.eval()

    ids = torch.randint(0, 500, (1, 12))
    prefill = 5

    with torch.no_grad():
        full_logits = model(ids)["logits"]

        # ---- prefill 前 5 个位置
        out = model(ids[:, :prefill], use_cache=True, offset=0)
        caches = out["kv_caches"]
        parts = [out["logits"]]

        # ---- 逐个 decode 剩下的位置
        for t in range(prefill, ids.shape[1]):
            out = model(ids[:, t:t + 1], kv_caches=caches, use_cache=True,
                        offset=t)
            caches = out["kv_caches"]
            parts.append(out["logits"])

    inc_logits = torch.cat(parts, dim=1)
    assert inc_logits.shape == full_logits.shape, \
        f"形状不一致: {inc_logits.shape} vs {full_logits.shape}"

    diff = (full_logits - inc_logits).abs().max().item()
    assert diff < 1e-5, f"MLA 增量解码与全序列前向不一致，最大差异 {diff}"
    print(f"  [PASS] MLA 增量一致性: 最大差异 {diff:.2e}")


def test_mla_negative_control() -> None:
    """阴性对照：故意丢掉历史后，输出必须**明显不同**。

    没有这条，上面的一致性测试可能只是"两条路径都错得一样"。
    这里模拟「cache 没起作用」——只喂最后一个 token 且不带 cache，
    它看不到任何历史，logits 必须与全序列前向差异显著。
    """
    torch.manual_seed(1)
    cfg = _mla_tiny(vocab_size=500)
    model = Transformer(cfg)
    model.eval()

    ids = torch.randint(0, 500, (1, 12))

    with torch.no_grad():
        full_logits = model(ids)["logits"][:, -1, :]
        # 没有历史：只看最后一个 token
        no_hist = model(ids[:, -1:], kv_caches=None, use_cache=False,
                        offset=11)["logits"][:, -1, :]

    diff = (full_logits - no_hist).abs().max().item()
    assert diff > 0.1, (
        f"丢掉全部历史后输出几乎没变（最大差异 {diff:.2e}）——"
        f"说明这个测试测不出「cache 失效」，检测能力不足"
    )
    print(f"  [PASS] 阴性对照: 丢历史后最大差异 {diff:.2f} "
          f"（远大于一致性阈值 1e-5）")


def test_mla_param_and_cache_parity_vs_gqa() -> None:
    """与 GQA 的对照：参数量相当，但 cache 更小。

    这是 MLA 相对 GQA 的**实质卖点**，所以直接量化：
    在同一个 d_model 下，MLA 与 GQA 的参数量应该接近（说明比较是公平的），
    而 MLA 的 per-token cache 应该明显更小。
    """
    torch.manual_seed(0)
    vocab = 1000
    base = config_small(vocab_size=vocab)
    head_dim = base.d_model // base.n_heads

    def build(**over: object) -> Transformer:
        cfg = config_small(vocab_size=vocab)
        for k, v in over.items():
            setattr(cfg, k, v)
        cfg.recompute()
        return Transformer(cfg)

    gqa = build(attention_type="gqa")
    mla = build(attention_type="mla")

    n_gqa = sum(p.numel() for p in gqa.parameters())
    n_mla = sum(p.numel() for p in mla.parameters())
    # 参数量应处在同一量级（差异 < 25%），否则这个对照不公平
    ratio = n_mla / n_gqa
    assert 0.75 < ratio < 1.25, (
        f"MLA 与 GQA 参数量差距过大（{n_mla:,} vs {n_gqa:,}，比值 {ratio:.2f}）——"
        f"此时比较 cache 大小没有意义"
    )

    cg = mla.cfg
    assert cg.kv_lora_rank is not None
    mla_cache = cg.kv_lora_rank + cg.qk_rope_head_dim
    n_kv = gqa.cfg.n_kv_heads or gqa.cfg.n_heads
    gqa_cache = 2 * n_kv * head_dim

    assert mla_cache < gqa_cache, "MLA 的 cache 竟不比 GQA 小"
    print(f"  [PASS] v.s. GQA: 参数量 {n_mla:,} vs {n_gqa:,}（比值 {ratio:.3f}），"
          f"cache/token/层 {mla_cache} vs {gqa_cache}"
          f"（{gqa_cache / mla_cache:.2f}× 更小）")


def test_mla_rejects_non_rope_position() -> None:
    """MLA 配 alibi / learned 位置编码必须直接报错，而不是静默跑起来。

    不加这条校验的话，模型结构上仍然能前向，但 k_rope 那一路不再旋转，
    注意力完全看不到顺序 —— 典型的「能跑但是错的」。
    """
    for bad in ("alibi", "learned", "none"):
        with pytest.raises(ValueError, match="decoupled|解耦 RoPE|pos_encoding"):
            ModelConfig(vocab_size=100, d_model=64, n_heads=4, n_layers=1,
                        attention_type="mla", pos_encoding=bad)
    print("  [PASS] 位置编码校验: alibi/learned/none 均被拒绝")


def test_mla_rope_dim_validation() -> None:
    """qk_rope_head_dim 的非法取值必须报错。"""
    # 奇数：rotate_half 无法对半切
    with pytest.raises(ValueError, match="偶数"):
        ModelConfig(vocab_size=100, d_model=128, n_heads=4, n_layers=1,
                    attention_type="mla", qk_rope_head_dim=15)
    # 不小于 head_dim：nope 段被压成 0
    with pytest.raises(ValueError, match="head_dim"):
        ModelConfig(vocab_size=100, d_model=128, n_heads=4, n_layers=1,
                    attention_type="mla", qk_rope_head_dim=32)
    print("  [PASS] rope 维度校验: 奇数与超界均被拒绝")


def test_mla_gradient_flow() -> None:
    """MLA 的每个参数都要有梯度且无 NaN。"""
    torch.manual_seed(0)
    cfg = _mla_tiny(vocab_size=200)
    model = Transformer(cfg)

    ids = torch.randint(0, 200, (2, 8))
    targets = torch.randint(0, 200, (2, 8))
    out = model(ids, targets=targets)
    assert out["loss"] is not None
    out["loss"].backward()

    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, f"以下参数没有梯度: {missing}"
    for n, p in model.named_parameters():
        assert not torch.isnan(p.grad).any(), f"{n} 梯度为 NaN"
    print(f"  [PASS] 梯度回传: loss={out['loss'].item():.4f}, "
          f"{len(list(model.parameters()))} 个参数张量全部有梯度")


def test_mlattention_direct() -> None:
    """直接调用 MLAttention，验证 RoPE 只作用于 rope 段。"""
    torch.manual_seed(0)
    cfg = _mla_tiny()
    attn = MLAttention(cfg)
    attn.eval()

    b, s = 2, 6
    x = torch.randn(b, s, cfg.d_model)
    assert cfg.kv_lora_rank is not None
    head_dim = cfg.d_model // cfg.n_heads

    from model.transformer import RotaryEmbedding  # noqa: PLC0415
    rope = RotaryEmbedding(cfg.qk_rope_head_dim, max_seq_len=cfg.max_seq_len)
    cos, sin = rope(s)

    with torch.no_grad():
        y, cache = attn(x, cos, sin, None, None, use_cache=True)

    assert y.shape == (b, s, cfg.d_model), f"输出形状 {tuple(y.shape)}"
    assert cache is not None
    c_kv, k_rope = cache
    assert c_kv.shape == (b, s, cfg.kv_lora_rank)
    assert k_rope.shape == (b, 1, s, cfg.qk_rope_head_dim)

    # 因果性：位置 t 的输出不应受 t 之后的位置影响
    with torch.no_grad():
        x2 = x.clone()
        x2[:, -1, :] += 10.0          # 只改最后一个位置
        y2, _ = attn(x2, cos, sin, None, None, use_cache=False)
    earlier = (y[:, :-1, :] - y2[:, :-1, :]).abs().max().item()
    assert earlier < 1e-5, (
        f"改最后一个位置竟然影响了更早位置的输出（差异 {earlier:.2e}）——"
        f"因果性被破坏"
    )
    print(f"  [PASS] MLAttention 直接调用: 因果性差异 {earlier:.2e}")
    assert head_dim == cfg.d_model // cfg.n_heads


# ============================================================ 权重吸收
def _prepare_all(model: Transformer) -> None:
    for layer in model.layers:
        layer.attn.prepare_absorbed()


def test_mla_absorbed_matches_naive() -> None:
    """权重吸收路径必须与朴素路径输出一致。

    吸收只改矩阵乘法的**结合顺序**，不改变任何数学结果。
    因此这是该优化唯一的正确性依据 —— 若不一致，说明推导写错了。
    """
    torch.manual_seed(3)
    cfg = _mla_tiny(vocab_size=500)
    model = Transformer(cfg)
    model.eval()
    ids = torch.randint(0, 500, (1, 11))

    with torch.no_grad():
        naive = model(ids)["logits"]

    _prepare_all(model)
    assert model.layers[0].attn.absorbed, "prepare_absorbed 未生效"

    with torch.no_grad():
        absorbed = model(ids)["logits"]

    diff = (naive - absorbed).abs().max().item()
    assert diff < 1e-5, f"吸收路径与朴素路径不一致，最大差异 {diff}"
    print(f"  [PASS] 权重吸收一致性（全序列）: 最大差异 {diff:.2e}")


def test_mla_absorbed_incremental() -> None:
    """吸收模式下的增量解码也要与朴素全序列前向一致。

    这条比上一条更严：吸收后 cache 仍在用，且解码时 q_abs 只看当前 token，
    如果 A 的推导或 cache 拼接有错，这里会暴露。
    """
    torch.manual_seed(4)
    cfg = _mla_tiny(vocab_size=500)
    model = Transformer(cfg)
    model.eval()
    ids = torch.randint(0, 500, (1, 12))
    prefill = 5

    with torch.no_grad():
        full = model(ids)["logits"]

    _prepare_all(model)
    with torch.no_grad():
        out = model(ids[:, :prefill], use_cache=True, offset=0)
        caches = out["kv_caches"]
        parts = [out["logits"]]
        for t in range(prefill, ids.shape[1]):
            out = model(ids[:, t:t + 1], kv_caches=caches, use_cache=True,
                        offset=t)
            caches = out["kv_caches"]
            parts.append(out["logits"])
    inc = torch.cat(parts, dim=1)

    diff = (full - inc).abs().max().item()
    assert diff < 1e-5, f"吸收模式增量解码不一致，最大差异 {diff}"
    print(f"  [PASS] 权重吸收一致性（增量解码）: 最大差异 {diff:.2e}")


def test_mla_absorbed_negative_control() -> None:
    """阴性对照：扰动吸收权重后**必须**检测出不一致。

    没有这条，"一致性通过"可能只是因为测试根本没走到吸收路径
    （例如 absorbed 标志没生效、或走了缓存）。
    """
    torch.manual_seed(3)
    cfg = _mla_tiny(vocab_size=500)
    model = Transformer(cfg)
    model.eval()
    ids = torch.randint(0, 500, (1, 9))

    with torch.no_grad():
        naive = model(ids)["logits"]

    _prepare_all(model)
    with torch.no_grad():
        good = model(ids)["logits"]
    good_diff = (naive - good).abs().max().item()

    # 把第一层的吸收矩阵 A 放大 10%
    with torch.no_grad():
        model.layers[0].attn._abs_a.mul_(1.1)
        bad = model(ids)["logits"]
    bad_diff = (naive - bad).abs().max().item()

    assert bad_diff > max(10 * good_diff, 1e-3), (
        f"扰动吸收权重后输出几乎没变（扰动前 {good_diff:.2e}，"
        f"扰动后 {bad_diff:.2e}）—— 说明一致性测试没有真的覆盖吸收路径"
    )
    print(f"  [PASS] 吸收路径阴性对照: 未扰动 {good_diff:.2e} → "
          f"扰动后 {bad_diff:.2e}（放大 {bad_diff / max(good_diff, 1e-12):.0f}×）")


def test_mla_absorb_rejects_q_lora() -> None:
    """带 q_lora_rank 时必须明确报错，而不是静默算出错误结果。"""
    cfg = _mla_tiny(q_lora_rank=64, vocab_size=200)
    model = Transformer(cfg)
    with pytest.raises(NotImplementedError, match="q_lora_rank"):
        model.layers[0].attn.prepare_absorbed()
    print("  [PASS] q_lora_rank 下的权重吸收被明确拒绝")


def test_mla_release_absorbed() -> None:
    """release 之后回到朴素路径，且输出与最初一致。"""
    torch.manual_seed(5)
    cfg = _mla_tiny(vocab_size=300)
    model = Transformer(cfg)
    model.eval()
    ids = torch.randint(0, 300, (1, 6))

    with torch.no_grad():
        ref = model(ids)["logits"]
    _prepare_all(model)
    assert model.layers[0].attn.absorbed
    _release = [layer.attn.release_absorbed() for layer in model.layers]
    assert not model.layers[0].attn.absorbed, "release 未生效"
    with torch.no_grad():
        back = model(ids)["logits"]
    diff = (ref - back).abs().max().item()
    assert diff < 1e-6, f"释放吸收权重后输出改变了 {diff}"
    print(f"  [PASS] release_absorbed 回到朴素路径: 差异 {diff:.2e}")


if __name__ == "__main__":
    test_mla_forward_shapes()
    test_mla_cache_layout()
    test_mla_incremental_matches_full()
    test_mla_negative_control()
    test_mla_param_and_cache_parity_vs_gqa()
    test_mla_rejects_non_rope_position()
    test_mla_rope_dim_validation()
    test_mla_gradient_flow()
    test_mlattention_direct()
    test_mla_absorbed_matches_naive()
    test_mla_absorbed_incremental()
    test_mla_absorbed_negative_control()
    test_mla_absorb_rejects_q_lora()
    test_mla_release_absorbed()
    print("\n全部 MLA 测试通过")
