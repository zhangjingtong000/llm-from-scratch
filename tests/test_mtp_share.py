"""共享权重 MTP 的单元测试。

## 守的是什么

`mtp_share_weights=True` 的实现方式是**把同一个 MTPModule
在 ModuleList 里重复 n 次**。它依赖 PyTorch 的一个不那么显眼的行为：

  - `nn.ModuleList` 允许同一个模块出现多次
  - 前向复用同一份参数
  - `state_dict()` 仍为每个位置各存一份键，加载时按序写入同一份参数

**最后一条是最容易出错的地方**：若某些版本的 PyTorch 行为不同，
`load_state_dict` 会静默加载不一致的权重，而**模型照样能跑**。

这与本项目反复遇到的那类问题同形：**不报错但结果错了**。

## 来源

这个选项来自 2026-10-02 的检索（`reports/2026现状核对_MTP_QKNorm_MoE.md` §1.3）：
NVIDIA 的 Nemotron 3 Super 用**共享权重 MTP + 递归套用**
来缓解「固定 offset 训练」与「更长自回归草稿」的不匹配 ——
后者正是本项目实测到的 α 随 k 下降。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model.transformer import ModelConfig, Transformer  # noqa: E402

BASE = dict(vocab_size=1000, d_model=64, n_layers=2, n_heads=4,
            d_ff=128, max_seq_len=64)


def _model(seed=0, depths=3, share=True):
    torch.manual_seed(seed)
    cfg = ModelConfig(**BASE, n_mtp_depths=depths, mtp_share_weights=share)
    m = Transformer(cfg)
    m.eval()
    return m


# ================================================================ 基本结构
def test_share_reduces_parameter_count():
    """共享时参数量应当少 (D−1) 个 MTPModule。"""
    ind = _model(depths=3, share=False)
    shr = _model(depths=3, share=True)
    n_ind = sum(p.numel() for p in ind.parameters())
    n_shr = sum(p.numel() for p in shr.parameters())
    one = sum(p.numel() for p in ind.mtp[0].parameters())
    assert n_ind - n_shr == 2 * one, (n_ind, n_shr, one)


def test_share_keeps_module_list_length():
    """共享时 `self.mtp` 的长度**不变** —— 否则索引与记账全要改。"""
    for depths in (1, 2, 3):
        m = _model(depths=depths, share=True)
        assert len(m.mtp) == depths
        m2 = _model(depths=depths, share=False)
        assert len(m2.mtp) == depths


def test_share_same_object_independent_different():
    """共享时是同一个对象；独立时不是。**两个方向都要测。**"""
    shr = _model(share=True)
    assert shr.mtp[0] is shr.mtp[1]
    ind = _model(share=False)
    assert ind.mtp[0] is not ind.mtp[1]


def test_no_mtp_unaffected():
    """`n_mtp_depths=0` 时开关无影响。"""
    a = _model(depths=0, share=True)
    b = _model(depths=0, share=False)
    assert len(a.mtp) == 0 and len(b.mtp) == 0
    assert (sum(p.numel() for p in a.parameters())
            == sum(p.numel() for p in b.parameters()))


# ================================================================ 梯度
def test_shared_gradient_is_sum_of_depths():
    """共享参数的梯度必须是**各深度之和**。

    判据（有区分度）：
        总损失 = L_next + λ/D · Σ L_k
        → ∂总/∂W = λ/D · Σ (∂L_k/∂W)

    做法：分别对每个深度反传再相加，与"一次反传"对比。

    **容差取 1e-3**：两条路径的浮点运算次序不同，实测相对差 ~3e-4。
    若某个深度被静默跳过，相对差会达 1/3（0.33），大两个数量级 ——
    所以这个容差有区分度。
    """
    m = _model(share=True)
    x = torch.randint(0, 1000, (2, 16))
    y = torch.randint(0, 1000, (2, 16))
    W = m.mtp[0].proj.weight

    # [A] 一次反传
    m.zero_grad(set_to_none=True)
    m(x, targets=y)["loss"].backward()
    g_all = W.grad.detach().clone()

    # [B] 分别反传再相加
    cap: dict = {}

    def hook(_m, _i, o):
        cap["h"] = o[0] if isinstance(o, tuple) else o

    hd = m.layers[-1].register_forward_hook(hook)
    with torch.no_grad():
        m(x, targets=None)
    hd.remove()
    cos, sin = m.rope(x.size(1), offset=0)
    losses = m._mtp_losses(cap["h"], x, y, cos, sin, None)
    assert len(losses) == 3, f"应当有 3 个深度损失，实际 {len(losses)}"

    g_sum = torch.zeros_like(W)
    lam, D = m.cfg.mtp_loss_weight, len(losses)
    for lk in losses:
        m.zero_grad(set_to_none=True)
        (lam / D * lk).backward(retain_graph=True)
        g_sum += W.grad.detach().clone()

    rel = float((g_all - g_sum).abs().sum()) / float(g_all.abs().sum())
    assert rel < 1e-3, f"梯度分解不一致：相对差 {rel:.3e}"


def test_all_depths_contribute_gradient():
    """每个深度都必须有梯度贡献 —— 防止某个深度被静默跳过。"""
    m = _model(share=True)
    x = torch.randint(0, 1000, (2, 16))
    y = torch.randint(0, 1000, (2, 16))
    W = m.mtp[0].proj.weight

    cap: dict = {}

    def hook(_m, _i, o):
        cap["h"] = o[0] if isinstance(o, tuple) else o

    hd = m.layers[-1].register_forward_hook(hook)
    with torch.no_grad():
        m(x, targets=None)
    hd.remove()
    cos, sin = m.rope(x.size(1), offset=0)
    losses = m._mtp_losses(cap["h"], x, y, cos, sin, None)

    for k, lk in enumerate(losses):
        m.zero_grad(set_to_none=True)
        lk.backward(retain_graph=True)
        g = float(W.grad.abs().sum())
        assert g > 0, f"深度 {k+1} 没有给共享参数梯度"


# ================================================================ 往返
def test_state_dict_roundtrip_shared():
    """共享模型的 state_dict 往返后，前向输出必须逐位相同。

    这是**最容易静默出错**的地方：PyTorch 会为 ModuleList 的每个
    位置各存一份键（即使它们是同一个对象），加载时按序写入。
    若行为不符预期，模型照样能跑，只是权重错了。
    """
    m1 = _model(share=True)
    m2 = _model(seed=999, share=True)      # 不同的初始权重
    m2.load_state_dict(m1.state_dict())
    x = torch.randint(0, 1000, (1, 16))
    with torch.no_grad():
        assert torch.equal(m1(x, targets=None)["logits"],
                           m2(x, targets=None)["logits"])


def test_state_dict_keys_match_independent():
    """共享与独立的 state_dict 键集合应当相同。

    否则 `load_state_dict` 在两种配置间转换会失败 ——
    而"共享 vs 独立"的对照实验正需要这种转换。
    """
    ind = _model(share=False)
    shr = _model(share=True)
    assert set(ind.state_dict()) == set(shr.state_dict())


# ================================================================ 前向
def test_forward_runs_with_shared_weights():
    """共享模型的前向必须正常出 loss 与深度损失。"""
    m = _model(share=True)
    x = torch.randint(0, 1000, (2, 16))
    y = torch.randint(0, 1000, (2, 16))
    out = m(x, targets=y)
    assert torch.isfinite(out["loss"]), out["loss"]
    assert len(out["mtp_losses"]) == 3


def test_recursive_application_shapes():
    """共享模块必须能被**递归套用**（这是它存在的理由）。

    Nemotron 的做法就是把同一个模块反复套用来草拟多个 token。
    这里只验证形状与数值正常 —— **不验证质量**（那需要训练）。
    """
    m = _model(share=True)
    s = 16
    h = torch.randn(1, s - 3, 64)
    tok = torch.randint(0, 1000, (1, s - 3))
    cos, sin = m.rope(s - 3, offset=0)
    hh = h
    for k in range(3):
        Lk = s - 3 - k
        if Lk <= 0:
            break
        hh, _ = m.mtp[0](hh[:, :Lk], m.embed_tokens(tok[:, :Lk]),
                         cos[:Lk], sin[:Lk], None, None, False)
        assert hh.shape == (1, Lk, 64), hh.shape
        assert torch.isfinite(hh).all(), f"第 {k+1} 次套用出现非有限值"


def test_independent_and_shared_differ_after_random_init():
    """两种配置的初始输出应当**不同** —— 否则"对照"没有意义。

    注意：参数量不同、初始化不同，所以输出必然不同。
    这条守的是"实验设计有效"，不是"实现正确"。
    """
    ind = _model(seed=0, share=False)
    shr = _model(seed=0, share=True)
    x = torch.randint(0, 1000, (1, 16))
    with torch.no_grad():
        a = ind(x, targets=None)["logits"]
        b = shr(x, targets=None)["logits"]
    assert not torch.equal(a, b), "两种配置输出相同，对照无效"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
