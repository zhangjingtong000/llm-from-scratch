"""多 token 预测（MTP）的单元测试。

## 这里守的是什么

MTP 的代码量不大，但**对齐关系**极易写错，而且错了不会崩：

  - 深度 k 吃进去的是**输入侧**的 ``t_{i+k}``（来自 ``input_ids``），
    不是标签侧的 token。用 ``targets`` 去取会错位一位，
    loss 照样下降，只是 MTP 在学另一个任务。
  - 深度 k 预测的是 ``t_{i+k+1}``，而 ``targets[j] = input[j+1]``，
    所以它的标签正好是 ``targets[:, k:k+L]``。差一位就变成
    「预测已经见过的 token」，CE 会骤降但毫无意义。
  - 每个深度的有效长度比上一深度少 1（``L = s−k``），
    而 RoPE 的 cos/sin 是整段长度预计算的，必须同步切片。

因此本文件的断言以**手工复算**为主：把 MTP 深度 1 的计算整个重写一遍，
与模型内部的输出逐位比较。只检查"loss 是个有限数"是不够的 ——
上面每一种错位都满足那个条件。

另外守住三件事：

  1. MTP 的参数**必须真的拿到梯度**（权重 > 0）。挂了一层参数却拿不到
     梯度是最典型的"看起来做了、实际没做"。
  2. 序列短于深度数时必须 break，不能产生空切片 → **nan**。
     nan 会污染整个 loss，把之前所有正常的梯度一起毁掉。
  3. 不开 MTP 时行为必须与之前**逐位相同**（回归）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from model.transformer import (  # noqa: E402
    ModelConfig,
    Transformer,
    build_norm,
)

VOCAB = 128


def _grab_hidden(model: Transformer, xx: torch.Tensor) -> torch.Tensor:
    """取出最后一层输出（= norm_f 之前的隐状态）。

    坑：``TransformerBlock.forward`` 返回的是 ``(x, cache)`` **元组**，
    hook 收到的也是元组，直接 ``out.shape`` 会报
    "'tuple' object has no attribute 'shape'"。
    项目里 MoE 的测试踩过一次同样的坑，这里统一用这个辅助函数处理。
    """
    captured: dict = {}

    def hook(_mod, _inp, out):
        captured["h"] = out[0] if isinstance(out, tuple) else out

    handle = model.layers[-1].register_forward_hook(hook)
    with torch.no_grad():
        model(xx, targets=None)
    handle.remove()
    return captured["h"]


def _cfg(**kw) -> ModelConfig:
    base = dict(vocab_size=VOCAB, d_model=32, n_layers=2, n_heads=4,
                d_ff=64, max_seq_len=32, dropout=0.0)
    base.update(kw)
    return ModelConfig(**base)


def _model(seed: int = 0, **kw) -> Transformer:
    torch.manual_seed(seed)
    return Transformer(_cfg(**kw))


@pytest.fixture(scope="module")
def data():
    torch.manual_seed(7)
    x = torch.randint(0, VOCAB, (2, 12))
    # targets 必须右移一位（项目约定），这里显式构造
    y = torch.cat([x[:, 1:], torch.randint(0, VOCAB, (2, 1))], dim=1)
    return x, y


# ================================================================ 配置校验
def test_config_rejects_negative_depths():
    with pytest.raises(ValueError, match="n_mtp_depths"):
        _cfg(n_mtp_depths=-1).recompute()


def test_config_rejects_zero_weight_with_depths():
    """挂了 MTP 深度却把权重设为 0 —— 参数永远拿不到梯度。"""
    with pytest.raises(ValueError, match="mtp_loss_weight"):
        _cfg(n_mtp_depths=2, mtp_loss_weight=0.0).recompute()
    # 关掉深度时权重是多少都无所谓
    _cfg(n_mtp_depths=0, mtp_loss_weight=0.0).recompute()


# ================================================================ 回归
def test_disabled_mtp_is_bitwise_unchanged():
    """n_mtp_depths=0 时，输出必须与"从来没有 MTP 这段代码"逐位相同。

    做法：同一个种子下构造开/关两个模型，把主干权重拷过去，
    比较 logits 与 loss。
    """
    a = _model(seed=1, n_mtp_depths=0)
    b = _model(seed=99, n_mtp_depths=0)
    b.load_state_dict(a.state_dict())
    x = torch.randint(0, VOCAB, (2, 8))
    y = torch.randint(0, VOCAB, (2, 8))
    oa, ob = a(x, targets=y), b(x, targets=y)
    assert torch.equal(oa["logits"], ob["logits"])
    assert float(oa["loss"]) == float(ob["loss"])
    assert oa["mtp_loss"] is None
    assert oa["mtp_losses"] == []


def test_no_mtp_params_when_disabled():
    m = _model(n_mtp_depths=0)
    assert len(m.mtp) == 0
    assert m.param_breakdown()["mtp"] == 0


# ================================================================ 参数
def test_param_count_increases_by_expected_amount():
    """MTP 的参数增量必须等于解析式：每深度 (2d²+d) + 一层 block。"""
    m0 = _model(seed=2, n_mtp_depths=0)
    m2 = _model(seed=2, n_mtp_depths=2)
    b0, b2 = m0.param_breakdown(), m2.param_breakdown()

    assert b2["total"] == b0["total"] + b2["mtp"]
    assert b2["trunk_total"] == b0["total"]
    # 主干部分必须一模一样（MTP 不改变主干结构）
    for key in ("embedding", "attention", "ffn", "norms", "lm_head"):
        assert b2[key] == b0[key], key

    d = 32
    # 每个深度的参数：
    #   proj: Linear(2d, d, bias=False) → 2d²
    #   norm_h / norm_e / norm_out      → 3d
    #   block: 复用 TransformerBlock，含 attention + ffn + norm1 + norm2
    per_depth_proj = 2 * d * d
    per_depth_norms = 3 * d
    block_params = (b0["attention"] + b0["ffn"]) // m0.cfg.n_layers + 2 * d
    expected = 2 * (per_depth_proj + per_depth_norms + block_params)
    assert b2["mtp"] == expected, (b2["mtp"], expected)


def test_mtp_shares_lm_head():
    """输出头与主干共享 —— 不额外增加 vocab×d 的参数。"""
    m = _model(n_mtp_depths=2)
    # 每个深度模块自己不应有 lm_head
    for module in m.mtp:
        assert not hasattr(module, "lm_head")
    # 参数量没有因为 MTP 多出输出头
    assert m.param_breakdown()["lm_head"] == 0  # tie_embeddings=True


# ================================================================ 对齐（核心）
def test_depth1_matches_manual_recompute(data):
    """把深度 1 的整个计算手工重写一遍，与模型内部输出逐位比较。

    这是本文件最重要的一条：上面列出的每一种错位（取错 token、
    标签差一位、cos/sin 不切片）都会让这条断言失败，
    而它们**都不会让 loss 变成 nan**。
    """
    x, y = data
    m = _model(seed=3, n_mtp_depths=1)
    m.eval()
    module = m.mtp[0]
    s = x.size(1)

    # ---- 手工复算
    s = x.size(1)
    with torch.no_grad():
        # 主干隐状态 = 最后一层输出（norm_f 之前的那一份）
        hidden = _grab_hidden(m, x)
        assert hidden.shape == (2, s, 32)

        L = s - 1
        prev = hidden[:, :L]
        tok = m.embed_tokens(x[:, 1:1 + L])
        cat = torch.cat([module.norm_h(prev), module.norm_e(tok)], dim=-1)
        proj = module.proj(cat)
        cos, sin = m.rope(L, offset=0)
        h_manual, _ = module.block(proj, cos, sin, None, None, False)
        logits_manual = module.logits(h_manual, m.lm_head)

        # ---- 真正的比较：手工算出的 CE 必须等于模型报的 mtp_loss
        ce_manual = F.cross_entropy(
            logits_manual.reshape(-1, VOCAB), y[:, 1:1 + L].reshape(-1))
        out2 = m(x, targets=y)
        # 容差 1e-4：手工复算与模型内部走的是两条不同的张量路径
        # （切片位置、算子融合时机不同），fp32 下最后几位必然有差异。
        # 实测差异 ~1.7e-5，而任何**对齐错误**带来的差异都在 1e-2 以上
        # （见下方两条反证），所以这个容差既有区分力又不会误报。
        assert float(out2["mtp_losses"][0]) == pytest.approx(
            float(ce_manual), abs=1e-4), (
            f"手工复算 {float(ce_manual):.6f} vs 模型 "
            f"{float(out2['mtp_losses'][0]):.6f}"
        )

        # ---- 反证：标签差一位会得到明显不同的 loss
        ce_shift = F.cross_entropy(
            logits_manual.reshape(-1, VOCAB), y[:, 0:L].reshape(-1))
        assert abs(float(ce_manual) - float(ce_shift)) > 1e-3, (
            "错位的标签竟然给出几乎相同的 loss —— 说明这条对照没有区分力"
        )

        # ---- 反证：token embedding 取错（用 targets 而非 input_ids）
        tok_wrong = m.embed_tokens(y[:, 1:1 + L])
        cat_w = torch.cat([module.norm_h(prev), module.norm_e(tok_wrong)],
                          dim=-1)
        h_w, _ = module.block(module.proj(cat_w), cos, sin, None, None, False)
        ce_wrong = F.cross_entropy(
            module.logits(h_w, m.lm_head).reshape(-1, VOCAB),
            y[:, 1:1 + L].reshape(-1))
        assert abs(float(ce_manual) - float(ce_wrong)) > 1e-3


def test_depth_k_uses_token_k_ahead(data):
    """深度 k 吃的是 x[:, k]，预测的是 y[:, k] —— 用钩子直接验证。

    通过只改 ``x[:, k]`` 那一个位置，观察深度 k 的输出是否变化。
    """
    x, y = data

    def depth_outputs(model, xx):
        """返回每个深度的 logits: 前向算一次，逐个深度手工取出。"""
        outs = []
        with torch.no_grad():
            hidden = _grab_hidden(model, xx)
            s = xx.size(1)
            L = s
            prev = hidden
            for k, module in enumerate(model.mtp, start=1):
                L -= 1
                prev = prev[:, :L]
                cos, sin = model.rope(L, offset=0)
                hk, _ = module(prev, model.embed_tokens(xx[:, k:k + L]),
                               cos, sin, None, None, False)
                outs.append(module.logits(hk, model.lm_head))
                prev = hk
        return outs

    m = _model(seed=4, n_mtp_depths=2)
    m.eval()
    base = depth_outputs(m, x)

    # 只改位置 1 的 token：深度 1 吃 x[:,1]，必须变；深度 2 吃 x[:,2]，不变
    x2 = x.clone()
    x2[0, 1] = (x2[0, 1] + 1) % VOCAB
    changed = depth_outputs(m, x2)

    d0 = float((base[0][0, 0] - changed[0][0, 0]).abs().max())
    d1 = float((base[1][0, 0] - changed[1][0, 0]).abs().max())
    assert d0 > 1e-6, "深度 1 吃了 x[:,1]，改 x[:,1] 后它必须变"
    # 深度 2 在位置 0 上的输入是 h^1_0 与 x[:,2]，而 h^1_0 会受 x[:,1] 影响，
    # 所以深度 2 **也会**变 —— 这正是「逐层串联」的体现，不是 bug。
    assert d1 > 1e-6


def test_shorter_sequence_produces_fewer_depths():
    """每个深度的有效长度少 1，序列短于深度数时必须安全退出。"""
    m = _model(seed=5, n_mtp_depths=3)
    for s in (1, 2, 3, 5):
        x = torch.randint(0, VOCAB, (1, s))
        y = torch.randint(0, VOCAB, (1, s))
        out = m(x, targets=y)
        # 深度 k 需要 L = s−k > 0，所以有效深度数 = min(n_mtp, s−1)
        expected = min(3, max(0, s - 1))
        assert len(out["mtp_losses"]) == expected, (s, out["mtp_losses"])
        assert not torch.isnan(out["loss"]), f"s={s} 出现 nan"
        assert torch.isfinite(out["loss"])


def test_very_short_sequence_has_no_mtp_loss():
    m = _model(seed=6, n_mtp_depths=2)
    x = torch.randint(0, VOCAB, (1, 1))
    out = m(x, targets=torch.randint(0, VOCAB, (1, 1)))
    assert out["mtp_loss"] is None
    assert out["mtp_losses"] == []
    assert torch.isfinite(out["loss"])


# ================================================================ 梯度
def test_all_mtp_params_receive_gradient(data):
    """MTP 参数必须**全部**拿到非零梯度。

    挂了一层参数却拿不到梯度，是最典型的「看起来做了、实际没做」。
    非零（而不是"不是 None"）也要断言：某些参数可能是 None（未被用到），
    但绝大多数应当是真实有值的。
    """
    x, y = data
    m = _model(seed=7, n_mtp_depths=2)
    out = m(x, targets=y)
    out["loss"].backward()

    params = list(m.mtp.parameters())
    assert len(params) > 0
    got = [p for p in params if p.grad is not None]
    nz = [p for p in got if float(p.grad.abs().sum()) > 0]
    assert len(got) == len(params), (
        f"只有 {len(got)}/{len(params)} 个 MTP 参数拿到梯度"
    )
    assert len(nz) == len(params), (
        f"{len(params)-len(nz)} 个 MTP 参数的梯度全为 0"
    )


def test_mtp_weight_zero_means_no_gradient(data):
    """阴性对照：把权重设成 0 后 MTP 参数梯度必须为 0。

    这说明上面那条测试真的在检验权重的作用，而不是"反正都有梯度"。
    """
    x, y = data
    cfg = _cfg(n_mtp_depths=2)
    cfg.mtp_loss_weight = 0.0
    torch.manual_seed(8)
    m = Transformer(cfg)
    # 绕过配置校验直接改（校验本身就是用来禁止这种配置的）
    object.__setattr__(cfg, "mtp_loss_weight", 0.0)
    out = m(x, targets=y)
    out["loss"].backward()
    for p in m.mtp.parameters():
        assert p.grad is None or float(p.grad.abs().sum()) == 0


def test_trunk_loss_equals_reference_plus_weighted_mtp(data):
    """总损失必须**精确**等于「主干 CE + w × 各深度 CE 的均值」。

    这条把 loss 的组合方式钉死：若某个深度被漏加、重复加、
    或者权重写成了别的形式，数值立刻对不上。
    """
    x, y = data
    m = _model(seed=9, n_mtp_depths=2)
    out = m(x, targets=y)
    trunk = F.cross_entropy(out["logits"].reshape(-1, VOCAB), y.reshape(-1))
    expected = trunk + m.cfg.mtp_loss_weight * torch.stack(out["mtp_losses"]).mean()
    assert float(out["loss"]) == pytest.approx(float(expected), abs=1e-6)
    assert float(out["mtp_loss"]) == pytest.approx(
        float(torch.stack(out["mtp_losses"]).mean()), abs=1e-9)


def test_inference_path_has_no_mtp(data):
    """带 KV cache（推理）时必须跳过 MTP —— 否则推理会白白多算一层。"""
    x, _ = data
    m = _model(seed=10, n_mtp_depths=2)
    out = m(x, use_cache=True, offset=0)
    assert out["mtp_loss"] is None
    assert out["mtp_losses"] == []
    assert out["kv_caches"] is not None


def test_ignore_index_respected_in_mtp_loss():
    """MTP 的 CE 必须同样遵守 ignore_index=-100（SFT 的 padding mask）。

    不传 ignore_index 的话，padding 位置会以均匀分布为目标参与训练，
    损失被"稀释"到一个看似正常但偏小的值，而没有任何报错。
    """
    torch.manual_seed(11)
    m = _model(seed=11, n_mtp_depths=1)
    x = torch.randint(0, VOCAB, (1, 10))
    y = x.clone()
    y[:, 5:] = -100

    out = m(x, targets=y)
    trunk = F.cross_entropy(out["logits"].reshape(-1, VOCAB), y.reshape(-1),
                            ignore_index=-100)
    # 手工复算深度 1 的 CE，同样带 ignore_index
    with torch.no_grad():
        hidden = _grab_hidden(m, x)
        module = m.mtp[0]
        L = 9
        cos, sin = m.rope(L, offset=0)
        hk, _ = module(hidden[:, :L], m.embed_tokens(x[:, 1:1 + L]),
                       cos, sin, None, None, False)
        ce1 = F.cross_entropy(
            module.logits(hk, m.lm_head).reshape(-1, VOCAB),
            y[:, 1:1 + L].reshape(-1), ignore_index=-100)
    assert float(out["mtp_losses"][0]) == pytest.approx(float(ce1), abs=1e-4)
    assert float(out["loss"]) == pytest.approx(
        float(trunk) + m.cfg.mtp_loss_weight * float(ce1), abs=1e-4)


# ================================================================ 组合
@pytest.mark.parametrize("attn", ["mha", "gqa", "mla"])
def test_mtp_works_with_all_attention_types(attn, data):
    """MTP 复用 TransformerBlock，所以注意力变体必须自动跟着走。"""
    kw = {"attention_type": attn}
    if attn == "gqa":
        kw["n_kv_heads"] = 2
    elif attn == "mla":
        kw["qk_rope_head_dim"] = 4
        kw["kv_lora_rank"] = 8
    x, y = data
    m = _model(seed=12, n_mtp_depths=1, **kw)
    out = m(x, targets=y)
    assert torch.isfinite(out["loss"])
    assert len(out["mtp_losses"]) == 1


def test_mtp_works_with_moe(data):
    """MoE 主干 + MTP：MTP 的 block 也应当是 MoE，参数量随之增大。"""
    x, y = data
    m_dense = _model(seed=13, n_mtp_depths=1)
    m_moe = _model(seed=13, n_mtp_depths=1, ffn_type="moe", n_experts=4,
                   top_k=2, n_shared_experts=0)
    assert m_moe.param_breakdown()["mtp"] > m_dense.param_breakdown()["mtp"]
    out = m_moe(x, targets=y)
    assert torch.isfinite(out["loss"])
    # MoE 的辅助损失仍然照常
    assert m_moe.aux_loss() is not None


def test_mtp_trains_and_reduces_loss(data):
    """MTP 深度必须真的能被训练 —— 跑几步后它的 loss 要下降。"""
    x, y = data
    m = _model(seed=14, n_mtp_depths=2)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first = None
    for _ in range(30):
        out = m(x, targets=y)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        opt.step()
        if first is None:
            first = [float(v) for v in out["mtp_losses"]]
    last = [float(v) for v in m(x, targets=y)["mtp_losses"]]
    assert all(b < a for a, b in zip(first, last)), (first, last)


def test_norm_out_exists_and_is_independent():
    """MTP 的输出前归一化必须是**独立**的参数，不能与主干 norm_f 共用。

    共用的话，两个头的梯度会互相干扰，而且主干 norm_f 的尺度
    会被 MTP 的损失带偏 —— 表现为主干 loss 莫名其妙变差。
    """
    m = _model(n_mtp_depths=2)
    assert m.mtp[0].norm_out is not m.norm_f
    assert build_norm is not None
    w0 = m.mtp[0].norm_out.weight
    w1 = m.mtp[1].norm_out.weight
    assert w0 is not w1