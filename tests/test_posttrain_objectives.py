"""后训练两个主力模块（DPO / GRPO）的目标函数测试。

## 为什么补这个文件

README 把 SFT → DPO → RLVR → GRPO 列为核心能力，DPO（709 行）与
GRPO（741 行）此前**没有任何直接单测**。它们的损失函数出错时不会崩：
log-prob 错位一格、mask 对不齐、优势没标准化、KL 估计器符号写反，
训练照常跑完、loss 照常下降，只是学到的偏好是错的。这正是本项目
反复记录的「静默失效」，所以这里用**形状 + 有限性 + 与手算对照**
把不变量钉住，而不是只断言「能跑」。

本文件只测纯函数/纯前向，不启动训练、不需要 tokenizer 文件、不需要 GPU。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model.transformer import ModelConfig, Transformer  # noqa: E402
from posttrain.dpo import compute_response_logprob  # noqa: E402
from posttrain.grpo import group_advantages, grpo_policy_loss  # noqa: E402

VOCAB = 64


def _tiny_model() -> Transformer:
    """一个极小 Transformer：只用来产出真实形状的 logits。"""
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=VOCAB,
        d_model=32,
        n_layers=1,
        n_heads=2,
        max_seq_len=32,
        dropout=0.0,
    )
    model = Transformer(cfg)
    model.eval()
    return model


# ================================================================ DPO
def test_dpo_response_logprob_is_finite_and_shaped() -> None:
    """形状必须是 (B,)，且每个值都是有限的非正数。"""
    model = _tiny_model()
    ids = torch.randint(0, VOCAB, (3, 16))
    mask = torch.zeros_like(ids, dtype=torch.float32)
    mask[:, 8:] = 1.0                      # 只有后半段算回答

    with torch.no_grad():
        logp = compute_response_logprob(model, ids, mask)

    assert logp.shape == (3,), f"期望 (3,)，实际 {tuple(logp.shape)}"
    assert torch.isfinite(logp).all(), f"出现非有限值: {logp}"
    # 平均对数概率按定义 <= 0；若出现正值说明 gather 取错了目标 token。
    assert (logp <= 0).all(), f"平均 log-prob 不应该为正: {logp}"


def test_dpo_single_token_logprob_matches_manual_shifted_softmax() -> None:
    """错位对齐：mask 打在位置 t 上，用的必须是 logits[t-1] 与 target[t]。

    语言模型预测的是「下一个 token」，所以 `logits[:, i]` 对应
    `input_ids[:, i+1]`。这条对齐错一格不会报错，只会让 DPO 的
    隐式奖励整体偏移，因此必须钉住。
    """
    model = _tiny_model()
    ids = torch.randint(0, VOCAB, (1, 8))
    mask = torch.zeros_like(ids, dtype=torch.float32)
    mask[0, 7] = 1.0                       # 只算最后一个位置

    with torch.no_grad():
        got = compute_response_logprob(model, ids, mask)
        logits = model(ids)["logits"]
        manual = torch.log_softmax(logits[:, 6, :], dim=-1)[0, ids[0, 7]]

    assert got[0].item() == pytest.approx(float(manual), rel=1e-5)


def test_dpo_logprob_is_zero_when_response_mask_is_empty() -> None:
    """没有任何回答 token 时必须是 0（依赖 `clamp(min=1)` 而不是 NaN）。

    DPO 的 pair 可能全被截断（`avail < 4` 时样本会被跳过），
    但 batch 组装仍可能留下空 mask。若这里返回 NaN，整个 batch 的
    损失都会变成 NaN，而症状只是「训练崩了」。
    """
    model = _tiny_model()
    ids = torch.randint(0, VOCAB, (2, 8))
    mask = torch.zeros_like(ids, dtype=torch.float32)

    with torch.no_grad():
        logp = compute_response_logprob(model, ids, mask)

    assert torch.equal(logp, torch.zeros(2))


# ================================================================ GRPO
def test_group_advantages_zero_for_constant_groups() -> None:
    """全对组与全错组都不产生梯度；有差异的组被标准化成均值 0、方差约 1。"""
    rewards = torch.tensor([1.0, 1.0, 1.0, 1.0,      # 全对 → 优势 0
                            0.0, 0.0, 0.0, 0.0,      # 全错 → 优势 0
                            1.0, 0.0, 0.0, 1.0])     # 有差异 → ±1
    adv = group_advantages(rewards, group_size=4)

    assert adv.shape == rewards.shape, f"形状被改变: {tuple(adv.shape)}"
    assert torch.isfinite(adv).all()
    assert torch.allclose(adv[:8], torch.zeros(8), atol=1e-6), (
        f"常数组不应产生优势: {adv[:8]}"
    )
    # 组内 [1,0,0,1]：mean=0.5、std(unbiased=False)=0.5，
    # 优势 = (x-0.5)/(0.5+eps) ⇒ ±0.9998（eps 只防除零）。
    assert adv[8].item() == pytest.approx(1.0, rel=1e-3)
    assert adv[9].item() == pytest.approx(-1.0, rel=1e-3)


def test_grpo_policy_loss_matches_manual_clipped_ppo() -> None:
    """损失必须是 finite，且等于手算的 max(-A·r, -A·clamp(r)) 均值。"""
    log_probs = torch.tensor([[-0.5, -1.0, -0.2]])
    old_log_probs = torch.tensor([[-0.6, -0.9, -0.2]])
    advantages = torch.tensor([1.0])
    mask = torch.ones_like(log_probs)

    loss, diag = grpo_policy_loss(log_probs, old_log_probs, advantages, mask,
                                  clip_ratio=0.2)

    assert torch.isfinite(loss), f"loss 非有限: {loss}"
    ratio = torch.exp(log_probs - old_log_probs)
    manual = torch.max(
        -advantages.unsqueeze(-1) * ratio,
        -advantages.unsqueeze(-1) * torch.clamp(ratio, 0.8, 1.2),
    ).mean()
    assert loss.item() == pytest.approx(float(manual), rel=1e-5)
    assert "ratio_mean" in diag and "clip_frac" in diag


def test_grpo_kl_k3_is_zero_when_policy_equals_reference() -> None:
    """k3 估计器在 π_θ = π_ref 时必须给出 0，否则会平白给损失加偏置。"""
    torch.manual_seed(0)
    log_probs = torch.randn(2, 5)
    old_log_probs = log_probs.clone()
    advantages = torch.tensor([1.0, -1.0])
    mask = torch.ones_like(log_probs)

    loss_no_kl, _ = grpo_policy_loss(log_probs, old_log_probs, advantages, mask)
    loss_kl, diag = grpo_policy_loss(
        log_probs, old_log_probs, advantages, mask,
        ref_log_probs=log_probs.clone(), kl_coef=1.0,
    )

    assert torch.isfinite(loss_kl)
    assert loss_kl.item() == pytest.approx(loss_no_kl.item(), abs=1e-6)
    assert diag["kl"] == pytest.approx(0.0, abs=1e-6)
