"""Transformer 架构的单元测试。

测试重点：
  1. 形状正确性（各变体）
  2. 因果性（不能看到未来 token）—— 这是最关键的语义约束
  3. 各架构变体都能构建并前向
  4. KV cache 与完整前向结果一致 —— 这是推理正确性的核心
  5. 参数量估算准确
  6. 梯度能正常回传
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from model.transformer import (  # noqa: E402
    ALiBi,
    Attention,
    FeedForward,
    LayerNorm,
    ModelConfig,
    RMSNorm,
    RotaryEmbedding,
    Transformer,
    apply_rope,
    config_0_1b,
    config_small,
    config_tiny,
    rotate_half,
)


def test_rmsnorm() -> None:
    """RMSNorm 正确性。"""
    norm = RMSNorm(64)
    x = torch.randn(2, 10, 64)
    out = norm(x)
    assert out.shape == x.shape, f"形状不符: {out.shape}"

    # 归一化后，各向量的 RMS 应接近 1（权重为 1 时）
    rms = out.pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3), \
        f"RMS 未归一化: {rms.mean().item():.4f}"
    print(f"  [PASS] RMSNorm: RMS 归一化到 {rms.mean().item():.4f}")


def test_layernorm() -> None:
    """LayerNorm 正确性。"""
    norm = LayerNorm(64)
    x = torch.randn(2, 10, 64)
    out = norm(x)
    assert torch.allclose(out.mean(-1), torch.zeros(2, 10), atol=1e-5)
    assert torch.allclose(out.std(-1, unbiased=False), torch.ones(2, 10), atol=1e-2)
    print(f"  [PASS] LayerNorm: 均值≈0, 标准差≈1")


def test_rope_shapes() -> None:
    """RoPE 形状与性质。"""
    head_dim, seq_len = 64, 32
    rope = RotaryEmbedding(head_dim, max_seq_len=128)
    cos, sin = rope(seq_len)
    assert cos.shape == (seq_len, head_dim), f"cos 形状: {cos.shape}"
    assert sin.shape == (seq_len, head_dim), f"sin 形状: {sin.shape}"

    q = torch.randn(2, 4, seq_len, head_dim)
    k = torch.randn(2, 4, seq_len, head_dim)
    q_r, k_r = apply_rope(q, k, cos, sin)
    assert q_r.shape == q.shape

    # RoPE 保持向量模长（旋转不改变长度）
    norm_before = q.norm(dim=-1)
    norm_after = q_r.norm(dim=-1)
    assert torch.allclose(norm_before, norm_after, atol=1e-4), \
        "RoPE 应保持向量模长"
    print(f"  [PASS] RoPE: 形状正确，旋转保持模长")


def test_rope_relative_position() -> None:
    """RoPE 的核心性质：内积只依赖相对位置。

    验证方式：取固定的 q、k 向量，把它们放到不同的绝对位置上，
    但保持相对距离不变，则 RoPE 之后的内积应当相同。
    """
    head_dim, theta = 64, 10000.0
    rope = RotaryEmbedding(head_dim, max_seq_len=256, theta=theta)

    torch.manual_seed(0)
    q_vec = torch.randn(head_dim)
    k_vec = torch.randn(head_dim)

    results = []
    for start in (0, 5, 20):
        # 取 2 个连续位置：start 和 start+1
        # 注意：apply_rope 期望 cos/sin 为 2 维 (seq_len, head_dim)，
        # 内部自行补 batch/head 维度。传入更高维会导致广播出多余的维度。
        cos, sin = rope(2, offset=start)

        # 构造形状 (1, 1, 2, head_dim) 的张量，两个位置放相同向量。
        # 用 repeat 而非 expand：apply_rope 内部会做 chunk 切分，
        # 需要真实分配的内存（expand 产生的广播视图在 size-1 维度上不可切分）。
        q_two = q_vec.view(1, 1, 1, -1).repeat(1, 1, 2, 1)
        k_two = k_vec.view(1, 1, 1, -1).repeat(1, 1, 2, 1)
        q_r, k_r = apply_rope(q_two, k_two, cos, sin)
        assert q_r.shape == (1, 1, 2, head_dim), f"输出形状: {q_r.shape}"

        # q 在位置 0（绝对 start），k 在位置 1（绝对 start+1）
        # 相对距离恒为 1，内积应不随 start 变化
        dot = (q_r[0, 0, 0] * k_r[0, 0, 1]).sum()
        results.append(dot.item())

    diffs = [abs(results[0] - r) for r in results[1:]]
    max_diff = max(diffs)
    assert max_diff < 1e-3, (
        f"相对位置性质不成立，不同绝对位置的内积: {results}, 最大差异 {max_diff}"
    )
    print(f"  [PASS] RoPE 相对位置: 内积只依赖相对距离 "
          f"(绝对位置 0/5/20 的结果 {[f'{r:.4f}' for r in results]})")


def test_rotate_half() -> None:
    """rotate_half 正确性。"""
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    out = rotate_half(x)
    expected = torch.tensor([[-3.0, -4.0, 1.0, 2.0]])
    assert torch.allclose(out, expected), f"实际: {out}"
    print(f"  [PASS] rotate_half 正确")


def test_alibi() -> None:
    """ALiBi 偏置形状与距离惩罚。

    注意 ALiBi 的语义：偏置矩阵包含完整的位置距离，
    未来位置（key 在 query 之后）由 causal mask 负责屏蔽，
    ALiBi 本身只提供"距离越远惩罚越大"的归纳偏置。
    """
    alibi = ALiBi(n_heads=4, max_seq_len=32)
    bias = alibi.bias(8, torch.device("cpu"))
    assert bias.shape == (4, 8, 8), f"实际: {bias.shape}"

    # 对角线（自身，距离 0）偏置为 0
    for i in range(8):
        assert bias[0, i, i] == 0, f"对角线 ({i},{i}) 偏置应为 0"

    # 过去位置应有负偏置，且距离越远惩罚越大
    assert bias[0, 7, 0] < bias[0, 7, 3] < bias[0, 7, 6] < 0, (
        f"过去位置的偏置应随距离递减: "
        f"{bias[0,7,0].item():.3f}, {bias[0,7,3].item():.3f}, "
        f"{bias[0,7,6].item():.3f}"
    )

    # 不同 head 的斜率不同（几何级数递减）
    slopes = alibi.slopes
    assert slopes[0] > slopes[-1], "head 斜率应递减"

    # KV cache 场景：offset > 0
    bias2 = alibi.bias(2, torch.device("cpu"), total_len=10, offset=8)
    assert bias2.shape == (4, 2, 10), f"offset 场景形状: {bias2.shape}"
    print(f"  [PASS] ALiBi: 形状正确，距离惩罚随距离递增 "
          f"(距离1={bias[0,7,6].item():.3f}, 距离7={bias[0,7,0].item():.3f})")


def test_attention_shapes() -> None:
    """注意力输出形状（含 GQA/MQA）。"""
    for attn_type in ("mha", "gqa", "mqa"):
        cfg = ModelConfig(
            d_model=128, n_heads=8, n_layers=2, attention_type=attn_type,
            max_seq_len=32,
        )
        attn = Attention(cfg)
        x = torch.randn(2, 16, 128)
        out, cache = attn(x)
        assert out.shape == (2, 16, 128), f"{attn_type} 输出形状: {out.shape}"
    print(f"  [PASS] 注意力 MHA/GQA/MQA 三种模式形状正确")


def test_causality() -> None:
    """因果性：修改未来 token 不应影响过去位置的输出。

    这是语言模型最关键的语义约束——违反它会导致训练时信息泄漏。
    """
    torch.manual_seed(0)
    cfg = config_tiny(vocab_size=1000)
    model = Transformer(cfg)
    model.eval()

    ids = torch.randint(0, 1000, (1, 16))
    with torch.no_grad():
        out1 = model(ids)["logits"]

    # 修改最后一个 token
    ids2 = ids.clone()
    ids2[0, -1] = (ids2[0, -1] + 1) % 1000
    with torch.no_grad():
        out2 = model(ids2)["logits"]

    # 前 15 个位置的输出应完全相同
    diff = (out1[0, :15] - out2[0, :15]).abs().max().item()
    assert diff < 1e-5, f"因果性被破坏，前 15 个位置最大差异 {diff}"

    # 最后一个位置应该不同
    diff_last = (out1[0, -1] - out2[0, -1]).abs().max().item()
    assert diff_last > 1e-6, "最后位置的输出应该改变"
    print(f"  [PASS] 因果性: 过去位置不受影响 (diff={diff:.2e}), "
          f"最后位置改变 (diff={diff_last:.4f})")


def test_model_variants() -> None:
    """所有架构变体都能构建与前向。"""
    variants = [
        {"norm_type": "rmsnorm", "norm_position": "pre"},
        {"norm_type": "layernorm", "norm_position": "pre"},
        {"norm_type": "rmsnorm", "norm_position": "post"},
        {"pos_encoding": "rope"},
        {"pos_encoding": "learned"},
        {"pos_encoding": "alibi"},
        {"pos_encoding": "none"},
        {"activation": "swiglu"},
        {"activation": "gelu"},
        {"activation": "relu"},
        {"attention_type": "mha"},
        {"attention_type": "gqa"},
        {"attention_type": "mqa"},
        {"use_bias": True},
        {"tie_embeddings": False},
    ]

    for v in variants:
        cfg = ModelConfig(
            vocab_size=256, d_model=64, n_layers=2, n_heads=4,
            max_seq_len=32, **v,
        )
        model = Transformer(cfg)
        ids = torch.randint(0, 256, (2, 16))
        out = model(ids)
        assert out["logits"].shape == (2, 16, 256), \
            f"变体 {v} 输出形状错误: {out['logits'].shape}"

    print(f"  [PASS] 全部 {len(variants)} 种架构变体可构建并前向")


def test_kv_cache_consistency() -> None:
    """KV cache 推理结果必须与完整前向一致。

    这是推理正确性的核心——如果缓存实现有误，
    生成的结果会与训练时的分布不一致。
    """
    torch.manual_seed(1)
    cfg = config_tiny(vocab_size=500)
    model = Transformer(cfg)
    model.eval()

    ids = torch.randint(0, 500, (1, 12))

    # 完整前向
    with torch.no_grad():
        full_logits = model(ids)["logits"]

    # 逐 token 前向 + KV cache
    caches = None
    step_logits = []
    with torch.no_grad():
        for t in range(ids.shape[1]):
            cur = ids[:, t:t + 1]
            out = model(cur, kv_caches=caches, use_cache=True, offset=t)
            caches = out["kv_caches"]
            step_logits.append(out["logits"])

    step_logits = torch.cat(step_logits, dim=1)

    diff = (full_logits - step_logits).abs().max().item()
    assert diff < 1e-4, f"KV cache 与完整前向不一致，最大差异 {diff}"
    print(f"  [PASS] KV cache 一致性: 最大差异 {diff:.2e}")


def test_gradient_flow() -> None:
    """梯度能正常回传，且无 NaN。"""
    cfg = config_tiny(vocab_size=200)
    model = Transformer(cfg)

    ids = torch.randint(0, 200, (2, 16))
    targets = torch.randint(0, 200, (2, 16))

    out = model(ids, targets=targets)
    loss = out["loss"]
    assert loss is not None and not torch.isnan(loss), "损失为 NaN"

    loss.backward()

    # 检查所有参数都有梯度且无 NaN
    n_no_grad = 0
    for name, p in model.named_parameters():
        if p.grad is None:
            n_no_grad += 1
            continue
        assert not torch.isnan(p.grad).any(), f"{name} 梯度为 NaN"

    assert n_no_grad == 0, f"有 {n_no_grad} 个参数没有梯度"
    print(f"  [PASS] 梯度回传: loss={loss.item():.4f}, "
          f"全部参数有梯度且无 NaN")


def test_loss_computation() -> None:
    """损失计算正确性（与手动计算对比）。"""
    cfg = config_tiny(vocab_size=100)
    model = Transformer(cfg)
    model.eval()

    ids = torch.randint(0, 100, (1, 8))
    targets = torch.randint(0, 100, (1, 8))

    with torch.no_grad():
        out = model(ids, targets=targets)
        logits = out["logits"]
        # 手动计算交叉熵
        manual = torch.nn.functional.cross_entropy(
            logits.view(-1, 100), targets.view(-1)
        )
    diff = abs(out["loss"].item() - manual.item())
    assert diff < 1e-5, f"损失计算不符: {out['loss'].item()} vs {manual.item()}"
    print(f"  [PASS] 损失计算: {out['loss'].item():.4f} 与手动一致")


def test_ignore_index() -> None:
    """ignore_index=-100 应被正确忽略（SFT 场景）。"""
    cfg = config_tiny(vocab_size=100)
    model = Transformer(cfg)
    model.eval()

    ids = torch.randint(0, 100, (1, 8))
    targets = torch.randint(0, 100, (1, 8))
    targets[0, :4] = -100  # mask 掉前 4 个

    with torch.no_grad():
        out = model(ids, targets=targets)
        logits = out["logits"]
        manual = torch.nn.functional.cross_entropy(
            logits.view(-1, 100), targets.view(-1), ignore_index=-100
        )
    diff = abs(out["loss"].item() - manual.item())
    assert diff < 1e-5, f"ignore_index 处理错误"
    print(f"  [PASS] ignore_index: mask 后损失 {out['loss'].item():.4f}")


def test_param_count() -> None:
    """参数量统计与手算一致。"""
    cfg = config_tiny(vocab_size=1000)
    model = Transformer(cfg)
    bd = model.param_breakdown()

    # 手算
    v, d, L, ff = 1000, 128, 2, cfg.d_ff
    embed = v * d
    # attention: q,k,v,o 各 d*d
    attn = L * 4 * d * d
    # swiglu: gate + up + down
    ffn = L * 3 * d * ff
    # norms: 每层 2 个 * d，加最后 1 个 * d
    norms = (2 * L + 1) * d
    expected = embed + attn + ffn + norms

    assert bd["embedding"] == embed, f"embedding: {bd['embedding']} vs {embed}"
    assert bd["attention"] == attn, f"attention: {bd['attention']} vs {attn}"
    assert bd["ffn"] == ffn, f"ffn: {bd['ffn']} vs {ffn}"
    assert bd["total"] == model.n_params(), "param_breakdown 与 n_params 不一致"

    print(f"  [PASS] 参数量: total={bd['total']:,}, "
          f"embedding 占比 {bd['embedding_ratio']:.1%}, "
          f"ffn 占比 {bd['ffn_ratio']:.1%}")


def test_0_1b_param_count() -> None:
    """0.1B 配置的参数量应在合理范围。"""
    cfg = config_0_1b(vocab_size=32000)
    model = Transformer(cfg)
    n = model.n_params()
    bd = model.param_breakdown()

    print(f"        0.1B 配置: d_model={cfg.d_model}, n_layers={cfg.n_layers}, "
          f"d_ff={cfg.d_ff}, vocab={cfg.vocab_size}")
    print(f"        总参数: {n:,} ({n/1e6:.1f}M)")
    print(f"        embedding: {bd['embedding']:,} ({bd['embedding_ratio']:.1%})")
    print(f"        attention: {bd['attention']:,} "
          f"({bd['attention']/bd['total']:.1%})")
    print(f"        ffn: {bd['ffn']:,} ({bd['ffn_ratio']:.1%})")

    assert 80e6 < n < 150e6, f"参数量 {n/1e6:.1f}M 不在 0.1B 量级"
    print(f"  [PASS] 0.1B 配置参数量合理")


def test_generate() -> None:
    """生成功能可用。"""
    cfg = config_tiny(vocab_size=200)
    model = Transformer(cfg)
    ids = torch.randint(0, 200, (1, 5))
    out = model.generate(ids, max_new_tokens=10, temperature=1.0, top_k=10)
    assert out.shape == (1, 15), f"生成形状: {out.shape}"
    print(f"  [PASS] 生成: {ids.shape[1]} -> {out.shape[1]} tokens")


def main() -> int:
    print("=" * 70)
    print("Transformer 架构单元测试")
    print("=" * 70)

    tests = [
        ("RMSNorm", test_rmsnorm),
        ("LayerNorm", test_layernorm),
        ("RoPE 形状与保模长", test_rope_shapes),
        ("RoPE 相对位置性质", test_rope_relative_position),
        ("rotate_half", test_rotate_half),
        ("ALiBi", test_alibi),
        ("注意力形状（MHA/GQA/MQA）", test_attention_shapes),
        ("因果性", test_causality),
        ("架构变体", test_model_variants),
        ("KV cache 一致性", test_kv_cache_consistency),
        ("梯度回传", test_gradient_flow),
        ("损失计算", test_loss_computation),
        ("ignore_index", test_ignore_index),
        ("参数量统计", test_param_count),
        ("0.1B 配置参数量", test_0_1b_param_count),
        ("生成", test_generate),
    ]

    passed = failed = 0
    for name, fn in tests:
        print(f"\n[{name}]")
        try:
            fn()
            passed += 1
        except AssertionError as e:
            print(f"  [FAIL] {e}")
            failed += 1
        except Exception as e:  # noqa: BLE001
            import traceback
            print(f"  [ERROR] {type(e).__name__}: {e}")
            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 70)
    print(f"结果: {passed} 通过, {failed} 失败")
    print("=" * 70)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
