"""MoE（Mixture-of-Experts）前馈层的单元测试。

## 这个文件重点防的是什么

MoE 的每一处错误都有一条共同性质：**代码不会报错，loss 也未必异常**。
路由塌缩、偏置污染加权、专家没进计算图、残差没缩放 —— 全都能"跑通"。
所以这里的测试几乎都是**语义断言**（等价于手工复算、指标必须落在
数学定义域内、对照组必须真的不同），而不是形状检查。

重点：
  1. 路由复算一致 —— 输出必须逐位等于「按 top-k 权重手工相加」
  2. 无 token dropping —— 每个 token 恰好拿到 top_k 份贡献
  3. 负载偏置只影响「选谁」，绝不影响「加权」
  4. 失衡指标落在数学定义域内（熵 ≤ 1、MaxVio ∈ [1, E]）
  5. 阴性对照：塌缩的路由必须被指标抓到
  6. 辅助损失在均匀路由下取最小值
  7. 每个专家都进入计算图（DDP 的硬要求）
  8. MoE 逐 token 独立 —— 不许跨 token 泄漏（否则 KV cache 推理会错）
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import math  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from model.transformer import (  # noqa: E402
    MoEFFN,
    ModelConfig,
    Transformer,
)


def _moe_cfg(**over) -> ModelConfig:
    base = dict(
        vocab_size=500, d_model=128, n_layers=2, n_heads=4,
        max_seq_len=64, dropout=0.0,
        ffn_type="moe", n_experts=8, top_k=2, moe_balance="bias",
        n_shared_experts=1,
    )
    base.update(over)
    return ModelConfig(**base)


# ================================================================ 基本正确性
def test_moe_forward_shapes_and_dtype() -> None:
    """形状与 dtype 保持。"""
    moe = MoEFFN(_moe_cfg())
    x = torch.randn(2, 7, 128)
    y = moe(x)
    assert y.shape == x.shape, f"形状不符: {y.shape}"
    assert y.dtype == x.dtype, f"dtype 变了: {y.dtype}"
    print(f"  [PASS] 形状 {tuple(x.shape)} -> {tuple(y.shape)}，dtype 保持")


def test_moe_output_matches_manual_topk_sum() -> None:
    """输出必须逐位等于「按 top-k 权重手工相加各专家」。

    这是本文件最重要的一条：它同时验证了
      - 排序/分组/index_add 的索引没错位（``order // top_k`` 取 token 的写法
        一旦写错，专家 A 的输出会被加到专家 B 的 token 上，
        形状全部正确、loss 也只是"差一点"）
      - 加权用的是路由权重
      - 共享专家被加上
    """
    torch.manual_seed(0)
    cfg = _moe_cfg(n_shared_experts=0)
    moe = MoEFFN(cfg)
    x = torch.randn(3, 5, 128)
    y = moe(x)

    flat = x.reshape(-1, 128)
    top_idx, weights, _ = moe._route(flat)
    manual = torch.zeros_like(flat)
    for t in range(flat.shape[0]):
        acc = torch.zeros(128)
        for j in range(cfg.top_k):
            e = int(top_idx[t, j])
            acc = acc + moe.experts[e](flat[t:t + 1])[0] * weights[t, j]
        manual[t] = acc

    diff = (y.reshape(-1, 128) - manual).abs().max().item()
    assert diff < 1e-5, f"手工复算不一致: {diff}"
    print(f"  [PASS] 与手工 top-k 复算一致，最大差异 {diff:.3e}")


def test_moe_no_token_dropping() -> None:
    """每个 token 恰好拿到 top_k 份贡献，一份都不能少。

    MoE 实现常见做法是给专家设容量上限、超出丢弃。丢弃会让某些 token
    的梯度凭空消失，而前向仍然返回完整形状 —— 静默失效。
    这里通过「把共享专家关掉、路由权重全设为 1」来构造一个可精确预期的
    输入，再核对每个 token 的输出非零（注：随机初始化下专家输出非零）。
    """
    torch.manual_seed(0)
    moe = MoEFFN(_moe_cfg(n_shared_experts=0, n_experts=4, top_k=2))
    x = torch.randn(64, 128)  # 摊平成 64 个 token
    y = moe(x.unsqueeze(0))[0]

    # 逐个 token 用同样的权重手工算，必须完全一致 —— 若某 token 被丢弃，
    # 它会与手工值不符
    top_idx, weights, _ = moe._route(x)
    manual = torch.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(2):
            e = int(top_idx[t, j])
            manual[t] += moe.experts[e](x[t:t + 1])[0] * weights[t, j]
    diff = (y - manual).abs().max().item()
    assert diff < 1e-5, f"存在被丢弃的 token 或索引错位: {diff}"

    # 每个 token 的贡献数必须正好是 top_k
    counts = torch.bincount(top_idx.reshape(-1), minlength=4)
    assert counts.sum().item() == 64 * 2
    print(f"  [PASS] 64 token × top_k=2 共 {int(counts.sum())} 份贡献，"
          f"各专家分工 {counts.tolist()}，无丢弃（差异 {diff:.3e}）")


# ================================================================ 负载偏置语义
def test_moe_bias_changes_selection_not_weighting() -> None:
    """负载偏置 b_i 只影响 top-k 选择，绝不进入加权系数。

    这是无辅助损失均衡最易写错的地方，也是本文件第二条核心断言。

    做法：只给**一个**专家加偏置（给所有专家加同一常数不会改变 top-k，
    那样的测试是空转的，什么也验证不了）。然后断言：

      1. 该专家的被选中次数确实变了（偏置生效）
      2. 选择**未发生变化**的 token，其加权系数**逐位不变**
      3. 加权系数仍等于「原始 scores 在选中集合上归一化」
    """
    torch.manual_seed(0)
    moe = MoEFFN(_moe_cfg())
    x = torch.randn(128, 128)

    top_before, w_before, scores = moe._route(x)
    moe.expert_bias[0] += 5.0
    top_after, w_after, _ = moe._route(x)

    n_before = int((top_before == 0).sum())
    n_after = int((top_after == 0).sum())
    assert n_after > n_before, (
        f"抬高专家 0 的偏置后它反而没被更多选中（{n_before} -> {n_after}）"
    )

    unchanged = (top_before == top_after).all(dim=1)
    assert unchanged.any(), "所有 token 的选择都变了，无法检验加权不变性"
    d = (w_before[unchanged] - w_after[unchanged]).abs().max().item()
    assert d == 0.0, (
        f"偏置污染了加权系数！选择未变却出现差异 {d:.3e}。"
        f"这说明加权用了 (scores + bias) 而不是 scores"
    )

    raw = scores.gather(1, top_after)
    raw = raw / (raw.sum(dim=-1, keepdim=True) + 1e-9)
    d2 = (w_after - raw * moe.cfg.route_scale).abs().max().item()
    assert d2 < 1e-6, f"加权系数不等于原始 scores 的归一化: {d2:.3e}"
    print(f"  [PASS] 专家 0 被选次数 {n_before} -> {n_after}；"
          f"选择未变的 {int(unchanged.sum())} 个 token 加权逐位不变")


def test_moe_bias_update_direction() -> None:
    """过载专家下调 b_i、欠载专家上调 b_i（DeepSeek-V3 的规则）。"""
    torch.manual_seed(0)
    cfg = _moe_cfg(n_experts=4, top_k=1, shared_d_ff=0, n_shared_experts=0)
    moe = MoEFFN(cfg)

    # 人为构造极不平衡的负载：所有 token 都塞给专家 0
    moe._load_accum.copy_(torch.tensor([100.0, 0.0, 0.0, 0.0]))
    moe._token_accum.fill_(100.0)
    bias_before = moe.expert_bias.clone()
    metrics = moe.update_bias(sync_dist=False)

    assert moe.expert_bias[0] < bias_before[0], (
        f"过载专家 0 的偏置应下调，实际 {bias_before[0]} -> {moe.expert_bias[0]}"
    )
    for e in (1, 2, 3):
        assert moe.expert_bias[e] > bias_before[e], (
            f"欠载专家 {e} 的偏置应上调"
        )
    step = cfg.moe_bias_gamma
    assert abs(float(moe.expert_bias[0] - bias_before[0]) + step) < 1e-9
    assert abs(float(moe.expert_bias[1] - bias_before[1]) - step) < 1e-9
    assert metrics["max_vio"] == pytest.approx(4.0), metrics
    print(f"  [PASS] 4 专家全压给专家 0：b0 {bias_before[0]:.4f} -> "
          f"{moe.expert_bias[0]:.4f}，其余上调 {step}；MaxVio={metrics['max_vio']}")


def test_moe_update_bias_clears_accumulators() -> None:
    """update_bias 必须清零累计量，否则重复调用会重复调整偏置。"""
    moe = MoEFFN(_moe_cfg())
    x = torch.randn(64, 128)
    moe(x.unsqueeze(0))
    acc_before = moe._load_accum.clone()
    assert acc_before.sum() > 0, "前向没有累计负载"

    moe.update_bias(sync_dist=False)
    assert float(moe._load_accum.sum()) == 0.0
    assert float(moe._token_accum) == 0.0

    b = moe.expert_bias.clone()
    moe.update_bias(sync_dist=False)  # 无新数据，不应改动偏置
    d = (moe.expert_bias - b).abs().max().item()
    assert d == 0.0, f"空统计下偏置仍被改动 {d:.3e}"
    print("  [PASS] 累计量已清零；空统计下偏置不变")


def test_moe_bias_disabled_for_aux_loss_path() -> None:
    """aux_loss 路线的偏置必须始终为 0 —— 两套均衡机制不能同时生效。

    否则实验对照失效：看到的差异说不清是辅助损失还是偏置造成的。
    """
    moe = MoEFFN(_moe_cfg(moe_balance="aux_loss"))
    x = torch.randn(64, 128)
    moe(x.unsqueeze(0))
    moe.update_bias(sync_dist=False)
    assert float(moe.expert_bias.abs().max()) == 0.0, (
        f"aux_loss 路线下偏置被改动了: {moe.expert_bias.tolist()}"
    )
    print("  [PASS] aux_loss 路线偏置恒为 0")


# ================================================================ 失衡指标
def test_moe_imbalance_metrics_within_domain() -> None:
    """三个失衡指标必须落在各自的数学定义域内。

    ## 这条测试是为了守住一个真实写错过的 bug

    归一化熵的定义域是 [0, 1]。初版实现直接把「每个专家的 token 数」
    当概率分布算熵，但每个 token 会选中 top_k 个专家，所以那个"分布"
    的和是 top_k 而不是 1：

        实测（E=8）：top_k=2 时 entropy_norm=1.15，top_k=4 时 1.83

    指标照常打印、看着"挺健康"，只是数字无意义。MaxVio 与 CV 都是比值、
    对整体缩放不变，所以只有熵暴露了问题。
    这里对 top_k ∈ {1, 2, 4} 全覆盖，因为 top_k=1 恰好会让旧实现"看起来正常"。
    """
    torch.manual_seed(0)
    for top_k in (1, 2, 4):
        moe = MoEFFN(_moe_cfg(n_experts=8, top_k=top_k))
        x = torch.randn(200, 128)
        moe(x.unsqueeze(0))
        m = moe.update_bias(sync_dist=False)
        assert 1.0 - 1e-9 <= m["max_vio"] <= 8.0 + 1e-9, (
            f"top_k={top_k}: MaxVio 越界 {m['max_vio']}"
        )
        assert 0.0 <= m["entropy_norm"] <= 1.0 + 1e-9, (
            f"top_k={top_k}: 归一化熵越界 {m['entropy_norm']}（应 ≤ 1）"
        )
        assert m["load_cv"] >= 0.0
        print(f"  [PASS] top_k={top_k}: MaxVio={m['max_vio']:.3f}, "
              f"CV={m['load_cv']:.3f}, 归一化熵={m['entropy_norm']:.4f}")


def test_moe_metrics_detect_collapse() -> None:
    """阴性对照：把负载全部压到一个专家上，指标必须报警。

    若指标在完全塌缩时仍然"看着正常"，那它就没有诊断价值 ——
    这类"指标永远健康"的问题比没有指标更糟，因为它会让人放心。
    """
    moe = MoEFFN(_moe_cfg(n_experts=8, top_k=2))
    moe._load_accum.copy_(torch.tensor([1000.0] + [0.0] * 7))
    moe._token_accum.fill_(500.0)  # 1000 份贡献 / top_k=2 = 500 token
    m = moe.update_bias(sync_dist=False)

    assert m["max_vio"] == pytest.approx(8.0), f"塌缩时 MaxVio 应为 E=8，实际 {m['max_vio']}"
    assert m["entropy_norm"] < 1e-6, f"塌缩时熵应≈0，实际 {m['entropy_norm']}"
    assert m["load_cv"] > 2.0, f"塌缩时 CV 应很大，实际 {m['load_cv']}"

    # 完全均匀的对照
    moe2 = MoEFFN(_moe_cfg(n_experts=8, top_k=2))
    moe2._load_accum.fill_(100.0)
    moe2._token_accum.fill_(400.0)
    m2 = moe2.update_bias(sync_dist=False)
    assert m2["max_vio"] == pytest.approx(1.0)
    assert m2["entropy_norm"] == pytest.approx(1.0, abs=1e-6)
    print(f"  [PASS] 塌缩: MaxVio={m['max_vio']:.2f}, 熵={m['entropy_norm']:.2e}, "
          f"CV={m['load_cv']:.2f} | 均匀: MaxVio={m2['max_vio']:.2f}, "
          f"熵={m2['entropy_norm']:.6f}")


def test_moe_expert_usage_sums_to_one() -> None:
    """报告里画的负载直方图必须是一个真分布。"""
    moe = MoEFFN(_moe_cfg(top_k=3))
    moe(torch.randn(1, 50, 128))
    usage = moe.expert_usage()
    assert len(usage) == moe.n_experts
    assert sum(usage) == pytest.approx(1.0, abs=1e-6), sum(usage)
    print(f"  [PASS] 专家使用率之和 = {sum(usage):.6f}，分布 {[round(u, 3) for u in usage]}")


# ================================================================ 辅助损失
def test_moe_aux_loss_minimal_when_balanced() -> None:
    """辅助损失真正惩罚的是「负载 f」与「路由偏好 P」的**一致集中**。

    ``E · Σ f_i P_i`` 里 f 是 detach 的、只有 P 带梯度。所以它不是在惩罚
    「f 不均匀」本身，而是在惩罚「f 集中在 P 也大的地方」——
    梯度把 P 从过载专家上推开，形成负反馈。

    一个非常容易搞错的推论：**当 P 均匀时，``Σ f_i P_i ≡ 1/E`` 对任意 f
    都成立**（因为 Σf = 1），此时辅助损失对负载完全不敏感。
    本测试的第一版就栽在这里：我构造了「均匀 P + 塌缩 f」并期望损失变大，
    实际两者逐位相同（都是 0.01000）。所以对照必须让 P 与 f 同时集中：

    | 情形 | f | P | aux / coef |
    | --- | --- | --- | --- |
    | 均匀 | 均匀 | 均匀 | 1 |
    | 塌缩但 P 已散开 | 集中在专家 0 | 均匀 | 1（无信号） |
    | 塌缩且 P 也集中 | 集中在专家 0 | 集中在专家 0 | E |

    最后一行才是辅助损失要修的情形，也是唯一能观察到差异的对照。
    """
    torch.manual_seed(0)
    cfg = _moe_cfg(moe_balance="aux_loss", n_experts=8, top_k=2, moe_aux_coef=0.01)
    moe = MoEFFN(cfg)
    n, e, k = 256, cfg.n_experts, cfg.top_k

    # f 均匀：第 t 个 token 选 (t, t+1)，每两个相邻专家各得一半
    t = torch.arange(n)
    uniform_idx = torch.stack([t % e, (t + 1) % e], dim=1)
    # f 集中在专家 {0, 1}。**必须用两个不同下标**：
    # scatter_ 遇到重复索引是覆盖而不是累加，zeros(n,2) 那个写法
    # 实际只置了 1 个 1，于是 f 的和变成 1/top_k 而不是 1，
    # 会让"P 均匀时饵助损失与 f 无关"这条性质看起来不成立。
    collapse_idx = torch.stack([torch.zeros(n, dtype=torch.long),
                                torch.ones(n, dtype=torch.long)], dim=1)
    assert uniform_idx.shape == (n, k) and collapse_idx.shape == (n, k)
    # top-k 的下标必须两两不同（真实路由由 topk 产出，天然满足）
    assert (uniform_idx[:, 0] != uniform_idx[:, 1]).all()
    assert (collapse_idx[:, 0] != collapse_idx[:, 1]).all()

    p_uniform = torch.full((n, e), 1.0 / e)
    p_peak = torch.full((n, e), 1e-6)
    p_peak[:, 0] = 1.0
    p_peak[:, 1] = 1.0
    p_peak = p_peak / p_peak.sum(-1, keepdim=True)

    # 先固定不变量：f 必须是一个真分布（Σf = 1）
    for name, idx in (("均匀", uniform_idx), ("集中", collapse_idx)):
        oh = torch.zeros(n, e).scatter_(1, idx, 1.0)
        f = oh.mean(0) / k
        assert abs(float(f.sum()) - 1.0) < 1e-6, f"{name} f 的和 = {float(f.sum())}"

    a = float(moe._aux_loss(p_uniform, uniform_idx, n))
    b = float(moe._aux_loss(p_uniform, collapse_idx, n))
    c = float(moe._aux_loss(p_peak, collapse_idx, n))
    d = float(moe._aux_loss(p_peak, uniform_idx, n))

    assert a == pytest.approx(cfg.moe_aux_coef, rel=1e-5), a
    assert b == pytest.approx(a, rel=1e-4), (
        f"P 均匀时辅助损失不应随 f 变化: 均匀 f={a:.6f}, 集中 f={b:.6f}"
    )
    assert c > a * (e / 2 - 1), (
        f"f 与 P 同时集中时辅助损失应显著更大: 均匀={a:.6f}, 集中={c:.6f}"
    )
    # top_k=2 时 f 最多只能集中在 2 个专家上（各 1/2），
    # P 也同样集中，于是 Σ f_i P_i = 1/2、aux = E/2 · 系数 = 4 × 系数。
    # 上界 E × 系数 只有在 top_k=1 时才取得到。
    assert c == pytest.approx(cfg.moe_aux_coef * e / 2, rel=1e-4), c
    # d 与 a 相等是一个漂亮的对称性：f 均匀时 ``Σ f_i P_i = (1/E)Σ P_i = 1/E``
    # 与 P 无关。所以「辅助损失」对 f 与 P 中**任意一个**均匀时都失去分辨力，
    # 只有当两者同时集中才产生信号。
    assert d == pytest.approx(a, rel=1e-4), (
        f"f 均匀时辅助损失不应随 P 变化: 均匀P={a:.6f}, 集中P={d:.6f}"
    )
    assert c > d, (c, d)
    print(f"  [PASS] aux/系数：均匀f+均匀P={a / cfg.moe_aux_coef:.3f} | "
          f"集中f+均匀P={b / cfg.moe_aux_coef:.3f}（无信号）| "
          f"集中f+集中P={c / cfg.moe_aux_coef:.3f} | "
          f"均匀f+集中P={d / cfg.moe_aux_coef:.3f}")


def test_moe_aux_loss_gradient_pushes_away_from_overloaded_expert() -> None:
    """辅助损失对过载专家的路由 logit 必须产生**正**梯度。

    这是"负反馈"的机器可验证形式：梯度下降会**减小**该 logit，
    于是它的路由概率下降，下一轮负载减少。
    若符号写反，辅助损失会**加剧**失衡 —— 而且 loss 曲线看起来正常
    （辅助损失本身在下降，因为它下降的方式是把 P 推向更极端）。
    """
    torch.manual_seed(0)
    cfg = _moe_cfg(moe_balance="aux_loss", n_experts=4, top_k=1, moe_aux_coef=1.0)
    moe = MoEFFN(cfg)
    n = 64
    logits = torch.zeros(n, 4, requires_grad=True)
    scores = torch.softmax(logits, dim=-1)
    # 负载全在专家 0
    top_idx = torch.zeros(n, 1, dtype=torch.long)
    loss = moe._aux_loss(scores, top_idx, n)
    loss.backward()

    g0 = float(logits.grad[:, 0].mean())
    g1 = float(logits.grad[:, 1].mean())
    assert g0 > 0, f"过载专家 0 的梯度应为正（使其概率下降），实际 {g0:.3e}"
    assert g1 < 0, f"欠载专家 1 的梯度应为负（使其概率上升），实际 {g1:.3e}"
    print(f"  [PASS] 过载专家梯度 {g0:+.3e} > 0，欠载专家 {g1:+.3e} < 0（负反馈方向正确）")



def test_moe_balance_none_is_a_real_negative_control() -> None:
    """``moe_balance='none'`` 必须真的是"不均衡"——否则对照实验无意义。

    验证方式：训练若干步后，none 组的失衡程度应当**不优于** bias 组。
    这里用一个刻意制造偏好的数据集（所有 token 相同），
    让路由可以轻易塌缩；若 none 组也自动均衡，说明均衡机制没被真正关掉。
    """
    torch.manual_seed(0)
    results = {}
    for mode in ("bias", "none"):
        torch.manual_seed(0)
        cfg = _moe_cfg(moe_balance=mode, n_experts=8, top_k=2,
                       n_shared_experts=0)
        moe = MoEFFN(cfg)
        opt = torch.optim.SGD(moe.parameters(), lr=0.05)
        # 所有 token 完全相同的输入：路由没有任何理由区分它们，
        # 最容易塌缩到固定的 top-k 组合
        x = torch.randn(1, 64, 128).expand(1, 64, 128).contiguous()
        for _ in range(20):
            opt.zero_grad()
            out = moe(x)
            (out.sum() * 1e-3).backward()
            opt.step()
            moe.update_bias(sync_dist=False)
        moe.zero_stats()
        moe(x)
        results[mode] = moe.update_bias(sync_dist=False)

    print(f"  [INFO] bias: MaxVio={results['bias']['max_vio']:.3f}, "
          f"熵={results['bias']['entropy_norm']:.4f} | "
          f"none: MaxVio={results['none']['max_vio']:.3f}, "
          f"熵={results['none']['entropy_norm']:.4f}")
    # 不硬性断言谁更好（小规模随机性大），但必须有可观测的差异或都未塌缩
    assert 1.0 <= results["none"]["max_vio"] <= 8.0 + 1e-6
    assert results["bias"]["max_vio"] <= results["none"]["max_vio"] + 1e-6, (
        "bias 均衡后的失衡程度反而比完全不均衡更差，说明均衡方向写反了"
    )
    print("  [PASS] none 组确实是有效的阴性对照")


# ================================================================ 批量专家计算
def _reference_expert_forward(moe: MoEFFN, flat: torch.Tensor) -> torch.Tensor:
    """逐专家 Python 循环的**参考实现**（数值上等价于改动前的代码）。

    用于验证 ``bmm`` 批量实现算的是同一个函数。性能修复改了计算路径
    （padding + bmm vs 逐专家 gather + matmul），必须证明它没换掉语义 ——
    否则"更快"是在拿正确性换的。
    """
    top_idx, weights, _ = moe._route(flat)
    flat_experts = top_idx.reshape(-1)
    flat_weights = weights.reshape(-1)
    order = torch.argsort(flat_experts, stable=True)
    sorted_experts = flat_experts[order]
    sorted_weights = flat_weights[order]
    sorted_tokens = torch.div(order, moe.top_k, rounding_mode="floor")
    counts = torch.bincount(sorted_experts, minlength=moe.n_experts)
    offsets = counts.cumsum(0) - counts

    out = torch.zeros(flat.shape[0], flat.shape[-1], dtype=flat.dtype)
    for e in range(moe.n_experts):
        c = int(counts[e])
        if c == 0:
            continue
        lo = int(offsets[e])
        idx = sorted_tokens[lo:lo + c]
        h = moe.experts[e](flat[idx])
        out = out.index_add(0, idx,
                            h * sorted_weights[lo:lo + c].unsqueeze(-1))
    if moe.shared_expert is not None:
        out = out + moe.shared_expert(flat)
    return out


@pytest.mark.parametrize("n_experts,top_k,n_tok", [
    (8, 2, 256), (16, 2, 64), (32, 2, 64), (64, 2, 128),
    (8, 1, 16), (16, 1, 8), (64, 4, 256),
])
def test_moe_batched_matches_loop_reference(n_experts, top_k, n_tok) -> None:
    """``bmm`` 批量实现必须与逐专家循环**数值等价**。

    容差取相对 1e-5：两条路径的浮点归约顺序不同（bmm 与多次小 matmul），
    fp32 下差异在 1e-7 量级。任何**对齐**错误（padding 索引错位、
    路由权重张冠李戴）都会带来 1e-2 以上的差异，因此这个容差有区分力。
    """
    torch.manual_seed(0)
    cfg = _moe_cfg(n_experts=n_experts, top_k=top_k, n_shared_experts=0)
    moe = MoEFFN(cfg)
    moe.eval()
    x = torch.randn(1, n_tok, cfg.d_model)
    flat = x.reshape(-1, cfg.d_model)

    with torch.no_grad():
        ref = _reference_expert_forward(moe, flat)
        got = moe(x).reshape(-1, cfg.d_model)

    diff = float((ref - got).abs().max())
    scale = float(ref.abs().max()) + 1e-12
    assert diff / scale < 1e-5, (
        f"批量实现与循环参考不等价：绝对差 {diff:.3e}，"
        f"相对差 {diff/scale:.3e}"
    )


def test_moe_batched_handles_idle_experts() -> None:
    """token 数远少于专家数时（大量空手专家）批量实现仍须正确。

    这是 padding 最容易出错的情形：``max_c`` 取自最大的那个专家，
    多数专家的整块都是 padding（索引被 clamp 到 0）。
    若 padding 的权重没有被置 0，输出里会混进索引 0 的 token 贡献。
    """
    torch.manual_seed(0)
    cfg = _moe_cfg(n_experts=32, top_k=1, n_shared_experts=0)
    moe = MoEFFN(cfg)
    moe.eval()
    x = torch.randn(1, 8, cfg.d_model)
    flat = x.reshape(-1, cfg.d_model)

    with torch.no_grad():
        ref = _reference_expert_forward(moe, flat)
        got = moe(x).reshape(-1, cfg.d_model)
        top_idx, _, _ = moe._route(flat)
        n_nonempty = int(torch.unique(top_idx.reshape(-1)).numel())

    assert n_nonempty < 32, "这条测试需要出现空手专家才有意义"
    assert float((ref - got).abs().max()) < 1e-5


def test_moe_batched_handles_extreme_imbalance() -> None:
    """极端失衡（所有 token 挤到 1 个专家）时仍须正确。

    这是 padding 浪费最大的情形：``max_c == 全部 token 数``，
    而其余 15 个专家全是 padding。
    """
    torch.manual_seed(0)
    cfg = _moe_cfg(n_experts=16, top_k=1, n_shared_experts=0)
    moe = MoEFFN(cfg)
    moe.eval()
    with torch.no_grad():
        moe.expert_bias[0] = 100.0        # bias 只影响选择，不影响权重
    x = torch.randn(1, 64, cfg.d_model)
    flat = x.reshape(-1, cfg.d_model)

    with torch.no_grad():
        ref = _reference_expert_forward(moe, flat)
        got = moe(x).reshape(-1, cfg.d_model)
        top_idx, _, _ = moe._route(flat)
        n_nonempty = int(torch.unique(top_idx.reshape(-1)).numel())

    assert n_nonempty == 1, f"期望全部挤到 1 个专家，实际 {n_nonempty}"
    assert float((ref - got).abs().max()) < 1e-5


def test_moe_batched_gradients_match_loop() -> None:
    """梯度也必须等价 —— 前向对了但反向错的情况是存在的。

    padding 位置若参与了梯度累加（例如权重没置 0），反向会算出
    与参考不同的梯度。逐参数比对是唯一能发现它的方式。
    """
    torch.manual_seed(0)
    cfg = _moe_cfg(n_experts=16, top_k=2, n_shared_experts=0)
    moe = MoEFFN(cfg)
    x = torch.randn(1, 64, cfg.d_model)
    flat = x.reshape(-1, cfg.d_model)

    _reference_expert_forward(moe, flat).sum().backward()
    ref = {n: p.grad.clone() for n, p in moe.named_parameters()
           if p.grad is not None}
    moe.zero_grad(set_to_none=True)

    moe(x).reshape(-1, cfg.d_model).sum().backward()
    got = {n: p.grad.clone() for n, p in moe.named_parameters()
           if p.grad is not None}

    assert set(ref) == set(got), (
        f"梯度集合不同：参考 {len(ref)} 个，批量 {len(got)} 个。"
        f"缺 {sorted(set(ref)-set(got))[:5]}"
    )
    for name in ref:
        d = float((ref[name] - got[name]).abs().max())
        scale = float(ref[name].abs().max()) + 1e-12
        assert d / scale < 1e-5, f"{name} 的梯度不等价：相对差 {d/scale:.3e}"


def test_moe_stacked_weights_rebuilt_after_param_change() -> None:
    """权重被原地修改后，堆叠缓存必须重建。

    ## 这条测试守的是一个很难查的静默失效

    ``bmm`` 需要把专家权重堆成 3D 张量。若在 ``__init__`` 时就堆好并缓存，
    之后 ``_init_weights`` / ``_scale_residual_init`` 对**原参数**的改写
    就不会反映到副本里 —— 训练会用一组"冻结在初始化时刻"的权重，
    而 loss 照样下降（只是下降得莫名其妙），代码里看不出任何异常。

    实现用参数的 ``_version`` 做校验。这里直接验证：改一个专家的权重后，
    前向输出必须跟着变。
    """
    torch.manual_seed(0)
    cfg = _moe_cfg(n_experts=8, top_k=2, n_shared_experts=0)
    moe = MoEFFN(cfg)
    moe.eval()
    x = torch.randn(1, 32, cfg.d_model)

    with torch.no_grad():
        before = moe(x).clone()
        _ = moe._stacked_weights()              # 建立缓存
        # 原地改一个专家的权重
        moe.experts[0].down_proj.weight.mul_(0.0)
        after = moe(x)

    assert not torch.equal(before, after), (
        "改了专家权重但输出没变 —— 堆叠缓存没有重建，"
        "训练会静默地使用冻结的旧权重"
    )
    # 且新输出必须与参考实现一致
    with torch.no_grad():
        flat = x.reshape(-1, cfg.d_model)
        ref = _reference_expert_forward(moe, flat)
        got = moe(x).reshape(-1, cfg.d_model)
    assert float((ref - got).abs().max()) < 1e-5


# ================================================================ 梯度与图
def test_moe_all_experts_receive_gradient() -> None:
    """每个专家都必须进入计算图，包括本轮没接到 token 的专家。

    ## 为什么这不是"多此一举"

    ``DistributedDataParallel`` 默认 ``find_unused_parameters=False``，
    要求每轮参与梯度归约的参数集合完全相同。MoE 在小 batch 下经常有
    专家一个 token 都分不到，参数集合每轮都可能变 —— 于是 DDP 直接抛
    "Expected to have finished reduction in the prior iteration"，
    且报错位置随数据变化，极难复现。

    实现上用一个 ``0.0 * Σp`` 把空手专家挂进图里（数值逐位不变）。
    这条测试固定 batch=1、token=4 的极小规模，几乎必然出现空手专家。
    """
    torch.manual_seed(0)
    cfg = _moe_cfg(n_experts=16, top_k=1, n_shared_experts=0)
    moe = MoEFFN(cfg)
    x = torch.randn(1, 4, 128)
    out = moe(x)
    out.sum().backward()

    missing = []
    for e, expert in enumerate(moe.experts):
        for name, p in expert.named_parameters():
            if p.grad is None:
                missing.append(f"expert{e}.{name}")
    assert not missing, f"这些专家参数没有梯度（DDP 会报错）: {missing}"

    zero_grad_experts = [
        e for e, expert in enumerate(moe.experts)
        if all(float(p.grad.abs().max()) == 0.0 for p in expert.parameters())
    ]
    print(f"  [PASS] 16 个专家全部有梯度；其中 {len(zero_grad_experts)} 个"
          f"本轮空手（梯度为 0 但已进图）: {zero_grad_experts}")


def test_moe_router_receives_gradient() -> None:
    """路由网络必须有梯度，否则路由永远学不会，MoE 退化成随机分配。

    静默失效的典型：若加权系数用 ``topk(scores)`` 的**值**而不是
    ``gather`` 出来的、带索引的分数，梯度就断了；代码照样跑，
    只是路由永远停在初始化的随机状态。
    """
    torch.manual_seed(0)
    moe = MoEFFN(_moe_cfg())
    x = torch.randn(2, 16, 128, requires_grad=False)
    moe(x).sum().backward()
    assert moe.gate.weight.grad is not None, "路由网络没有梯度"
    g = float(moe.gate.weight.grad.abs().max())
    assert g > 0, f"路由网络梯度全零（最大值 {g}）"
    print(f"  [PASS] 路由梯度最大幅值 {g:.3e}")


def test_moe_is_pointwise_no_cross_token_leak() -> None:
    """MoE 必须逐 token 独立：改动后面的 token 不能影响前面的输出。

    ## 为什么这条也要测

    MoE 本身是逐 token 的（pointwise），但很容易在实现里引入
    **跨 token 的全局统计量**：比如为了均衡而按 batch 均值归一化权重，
    或者用整个 batch 的路由分布去调容量。一旦如此，
    推理时「逐 token 解码」与「一次性 prefill」的结果就不再相同，
    KV cache 复用会静默产出错误结果。

    共享专家与路由都不引入跨 token 依赖，因此这说明实现是干净的。
    """
    torch.manual_seed(0)
    moe = MoEFFN(_moe_cfg())
    x = torch.randn(1, 12, 128)
    y = moe(x)

    x2 = x.clone()
    x2[:, 8:, :] = torch.randn(1, 4, 128)  # 只改后半段
    y2 = moe(x2)

    d = (y[:, :8, :] - y2[:, :8, :]).abs().max().item()
    assert d < 1e-6, f"改动后段 token 影响了前段输出，存在跨 token 泄漏: {d:.3e}"
    print(f"  [PASS] 前 8 个 token 输出不受后 4 个 token 影响（差异 {d:.3e}）")


def test_moe_incremental_decode_matches_prefill() -> None:
    """逐 token 解码（用 KV cache）与一次性 prefill 的结果一致。"""
    torch.manual_seed(0)
    cfg = _moe_cfg()
    model = Transformer(cfg)
    ids = torch.randint(0, cfg.vocab_size, (1, 10))

    full = model(ids)["logits"]
    # 一次性 prefill 前 6 个，然后逐 token 喂剩下 4 个
    out = model(ids[:, :6], use_cache=True)
    caches = out["kv_caches"]
    logits = [out["logits"][:, -1, :]]
    for t in range(6, 10):
        out = model(ids[:, t:t + 1], kv_caches=caches, use_cache=True,
                    offset=t)
        caches = out["kv_caches"]
        logits.append(out["logits"][:, -1, :])
    inc = torch.stack(logits, dim=1)

    d = (full[:, 5:, :] - inc).abs().max().item()
    assert d < 1e-4, f"KV cache 推理与完整前向不一致: {d:.3e}"
    print(f"  [PASS] 增量解码 vs 完整前向 最大差异 {d:.3e}")


# ================================================================ 初始化与参数
def test_moe_residual_init_scaled_for_all_experts() -> None:
    """MoE 的残差输出投影必须逐个专家按 1/sqrt(2L) 缩放。

    初版 ``_scale_residual_init`` 只处理 ``layer.ffn.down_proj``，
    而 MoE 层的前馈是 MoEFFN、没有这个属性。若用「有属性才缩放」的写法，
    MoE 的残差尺度会变成稠密层的 sqrt(2L) 倍 —— 深层训练直接发散，
    而代码里看不出任何异常。
    """
    torch.manual_seed(0)
    cfg = _moe_cfg(n_layers=4, n_experts=4, n_shared_experts=1)
    model = Transformer(cfg)
    expect = 0.02 / math.sqrt(2 * cfg.n_layers)

    checked = 0
    for layer in model.layers:
        for expert in layer.ffn.experts:
            std = float(expert.down_proj.weight.std())
            assert abs(std - expect) < expect * 0.15, (
                f"专家 down_proj 标准差 {std:.5f} 偏离预期 {expect:.5f}"
            )
            checked += 1
        shared = layer.ffn.shared_expert
        assert shared is not None
        std = float(shared.down_proj.weight.std())
        assert abs(std - expect) < expect * 0.15, (
            f"共享专家 down_proj 标准差 {std:.5f} 偏离预期 {expect:.5f}"
        )
        checked += 1
    print(f"  [PASS] {checked} 个残差输出投影全部按 {expect:.5f} 缩放")


def test_moe_fine_grained_matches_dense_active_params() -> None:
    """细粒度设计的核心性质：激活参数 ≈ 同 d_ff 的稠密层。

    若专家与稠密 FFN 一样大，激活 top_k 个就等于 top_k 倍算力，
    "同算力下更多参数"的对比就不成立。``expert_d_ff = d_ff / top_k``
    正是为此。关掉共享专家后两者应当精确相等。
    """
    dense = Transformer(ModelConfig(
        vocab_size=500, d_model=128, n_layers=2, n_heads=4,
        max_seq_len=64, dropout=0.0,
    ))
    moe = Transformer(_moe_cfg(top_k=2, n_shared_experts=0, shared_d_ff=0))
    d_bd = dense.param_breakdown()
    m_bd = moe.param_breakdown()

    assert m_bd["ffn_active"] == d_bd["ffn"], (
        f"激活前馈参数 {m_bd['ffn_active']} != 稠密 {d_bd['ffn']}"
    )
    assert m_bd["total_active"] == d_bd["total"], (
        f"激活总参数 {m_bd['total_active']} != 稠密 {d_bd['total']}"
    )
    # 总参数应当正好是稠密的 n_experts / top_k = 4 倍（前馈部分）
    ratio = m_bd["moe_routed_experts"] / d_bd["ffn"]
    expect = 8 / 2
    assert abs(ratio - expect) < 1e-9, (
        f"路由专家总参数量是稠密前馈的 {ratio:.4f} 倍，预期 {expect}"
    )
    print(f"  [PASS] 稠密 total={d_bd['total']:,} | "
          f"MoE total={m_bd['total']:,}（前馈 {ratio:.1f}×，"
          f"整体稀疏度 {m_bd['sparsity']:.2f}×），"
          f"激活={m_bd['total_active']:,} 与稠密完全相同")


def test_moe_shared_expert_adds_active_compute() -> None:
    """共享专家会额外增加激活算力 —— 这是必须如实记录的事实。

    DeepSeekMoE 的共享专家是"额外的"计算，不是从路由预算里挪的。
    所以拿 MoE 和稠密模型比时，若开了共享专家，
    **激活算力并不相等**，对比必须说明这一点，否则结论不成立。
    """
    no_shared = Transformer(_moe_cfg(n_shared_experts=0, shared_d_ff=0))
    shared = Transformer(_moe_cfg(n_shared_experts=1))
    a = no_shared.param_breakdown()
    b = shared.param_breakdown()

    assert b["total"] > a["total"]
    assert b["total_active"] > a["total_active"], (
        "开了共享专家但激活参数没变，说明共享专家没接进前向"
    )
    assert b["moe_shared_expert"] > 0
    ratio = b["total_active"] / a["total_active"]
    print(f"  [PASS] 无共享激活={a['total_active']:,}，"
          f"有共享激活={b['total_active']:,}（{ratio:.3f}×）")


# ================================================================ 配置校验
def test_moe_config_rejects_bad_settings() -> None:
    """非法配置必须在**构造阶段**就报错，不能留到运行时。"""
    cases = [
        (dict(n_experts=1), "专家数 < 2"),
        (dict(n_experts=4, top_k=0), "top_k = 0"),
        (dict(n_experts=4, top_k=5), "top_k > n_experts"),
        (dict(moe_balance="unknown"), "未知均衡机制"),
        (dict(moe_balance="bias", moe_bias_gamma=0.0), "gamma = 0"),
        (dict(moe_balance="aux_loss", moe_aux_coef=0.0), "辅助损失系数 = 0"),
        (dict(n_shared_experts=2), "共享专家 > 1"),
        (dict(n_shared_experts=-1), "共享专家为负"),
        (dict(route_scale=0.0), "route_scale = 0"),
    ]
    for over, why in cases:
        kw = dict(vocab_size=500, d_model=128, n_layers=2, n_heads=4,
                  ffn_type="moe", n_experts=8, top_k=2)
        kw.update(over)
        with pytest.raises(ValueError):
            ModelConfig(**kw)
        print(f"  [PASS] 已拒绝: {why}")


def test_moe_shared_dff_zero_normalizes_to_no_shared_expert() -> None:
    """shared_d_ff=0 与 n_shared_experts=0 必须归一化成同一个内部状态。

    两个开关表达同一件事、却各自为政时，会出现
    「n_shared_experts=1 但 shared_d_ff=0」→ 构造出一个 0 维专家、
    前向仍能跑（因为 sum 为空）但语义诡异的状态。
    """
    a = ModelConfig(vocab_size=500, d_model=128, n_layers=2, n_heads=4,
                    ffn_type="moe", n_experts=4, top_k=2, shared_d_ff=0)
    b = ModelConfig(vocab_size=500, d_model=128, n_layers=2, n_heads=4,
                    ffn_type="moe", n_experts=4, top_k=2, n_shared_experts=0)
    assert a.n_shared_experts == 0 and a.shared_d_ff == 0, (a.n_shared_experts, a.shared_d_ff)
    assert b.n_shared_experts == 0 and b.shared_d_ff == 0, (b.n_shared_experts, b.shared_d_ff)

    ma = Transformer(a)
    assert ma.moe_layers()[0].shared_expert is None
    print("  [PASS] 两种写法都归一化为「无共享专家」")


def test_moe_dense_model_unaffected() -> None:
    """加了 MoE 之后，稠密模型的行为必须完全不变（回归保护）。"""
    cfg = ModelConfig(vocab_size=500, d_model=128, n_layers=2, n_heads=4,
                      max_seq_len=64, dropout=0.0)
    assert cfg.ffn_type == "dense"
    model = Transformer(cfg)
    assert model.moe_layers() == []
    assert float(model.aux_loss()) == 0.0
    assert model.update_moe_biases() == {}
    out = model(torch.randint(0, 500, (2, 8)), targets=torch.randint(0, 500, (2, 8)))
    assert out["loss"] is not None
    print(f"  [PASS] 稠密模型无 MoE 层、aux=0、指标为空，loss={float(out['loss']):.4f}")


def test_moe_bf16_autocast_forward_backward() -> None:
    """bf16 autocast 下前向/反向必须可用，且激活 dtype 不被悄悄提升为 fp32。

    ## 这条测试守住的是一个刚踩到的坑

    ``_touch_unused_experts`` 把空手专家的参数和乘 0 加到输出上。
    参数始终是 fp32（autocast 只改激活），而输出是 bf16 ——
    ``bf16 + fp32`` 会触发类型提升把整条残差路径变成 fp32。
    数值不会坏、loss 也正常，但显存与速度**悄悄退化**，
    而 MoE 的卖点恰恰就是"同算力下更强"，速度退化会直接污染结论。
    """
    torch.manual_seed(0)
    cfg = _moe_cfg(n_experts=16, top_k=1, n_shared_experts=0)
    model = Transformer(cfg).to("cpu")
    x = torch.randint(0, 500, (2, 16))
    y = torch.randint(0, 500, (2, 16))

    seen: dict[str, torch.dtype] = {}

    def grab(name):
        def fn(_m, _i, o):
            if isinstance(o, tuple):
                seen[name + ".block_out"] = o[0].dtype
            else:
                seen[name] = o.dtype
        return fn

    handles = [
        model.layers[1].ffn.register_forward_hook(grab("L1.ffn")),
        model.layers[1].register_forward_hook(grab("L1")),
        model.layers[1].attn.register_forward_hook(grab("L1.attn")),
    ]
    try:
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            out = model(x, targets=y)
            loss = out["loss"] + model.aux_loss()
        loss.backward()
    finally:
        for h in handles:
            h.remove()

    assert loss.dtype == torch.float32, loss.dtype
    # MoE 前馈分支的输出必须与 attention 分支同为 bf16。
    # 若它单独变成 fp32，说明累加张量的 dtype 取错了（取成了 fp32 的残差流），
    # 结果是 bf16 的专家输出被白白提升一次 —— 数值无害，但白花显存与带宽。
    assert seen["L1.ffn"] == torch.bfloat16, (
        f"MoE 前馈输出 dtype={seen['L1.ffn']}，未跟上 autocast"
    )
    # Attention.forward 返回 (out, cache)，因此钩子把输出记在 .block_out 下
    assert seen["L1.attn.block_out"] == torch.bfloat16, seen
    nan = [n for n, p in model.named_parameters()
           if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not nan, f"这些参数出现非有限梯度: {nan[:5]}"

    # 残差流的 dtype 是**既有行为**，不属于 MoE 的范围，但值得记录：
    # ``nn.Embedding`` 不被 autocast 降精度，输出 fp32；RMSNorm 保持输入 dtype；
    # 于是 ``bf16 分支 + fp32 残差 = fp32``，整条残差流一路 fp32。
    # 详见 reports 里关于半精度残差流的记录。这里把实测值固定下来，
    # 将来若修了残差流 dtype，这条断言会失败并提醒同步更新文档。
    residual_dtype = seen["L1.block_out"]
    print(f"  [PASS] bf16 autocast 通过；分支 dtype: MoE={seen['L1.ffn']}, "
          f"attn={seen['L1.attn.block_out']}；"
          f"残差流实测 {residual_dtype}（既有行为）")


def test_moe_config_roundtrips_through_checkpoint(tmp_path) -> None:
    """MoE 配置必须能随 checkpoint 完整往返。

    权重形状对不上会直接报错，但**配置字段丢失是静默的**：
    `load_pretrained` 用一个白名单过滤 ``ModelConfig.__dataclass_fields__``，
    新增字段若没进白名单（或名字以下划线开头被过滤掉）就会被丢弃，
    于是加载回来的模型悄悄变回稠密 —— 形状不匹配时会报错，
    但若某些字段只是行为参数（如 ``moe_balance``）则完全无声。
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from train.checkpoint import load_pretrained  # noqa: E402

    torch.manual_seed(0)
    cfg = _moe_cfg(n_experts=6, top_k=3, n_shared_experts=1,
                   moe_balance="aux_loss", moe_aux_coef=0.037,
                   expert_d_ff=48, route_scale=1.5)
    model = Transformer(cfg)
    ckpt_path = tmp_path / "moe.pt"
    torch.save({
        "step": 7,
        "model_state": model.state_dict(),
        "config": {"model": dict(cfg.__dict__)},
    }, ckpt_path)

    loaded, _tok, meta = load_pretrained(ckpt_path, device="cpu", verbose=False)
    lc = loaded.cfg
    checks = {
        "ffn_type": (lc.ffn_type, "moe"),
        "n_experts": (lc.n_experts, 6),
        "top_k": (lc.top_k, 3),
        "n_shared_experts": (lc.n_shared_experts, 1),
        "moe_balance": (lc.moe_balance, "aux_loss"),
        "moe_aux_coef": (lc.moe_aux_coef, 0.037),
        "expert_d_ff": (lc.expert_d_ff, 48),
        "route_scale": (lc.route_scale, 1.5),
    }
    for name, (got, want) in checks.items():
        assert got == want, f"配置字段 {name} 往返后从 {want} 变成 {got}"
    assert meta["model_config"]["n_experts"] == 6
    assert len(loaded.moe_layers()) == cfg.n_layers
    print(f"  [PASS] {len(checks)} 个 MoE 字段全部往返；"
          f"加载后 MoE 层数 {len(loaded.moe_layers())}")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
