"""推测解码（speculative decoding）的单元测试。

## 这里守的是什么

推测解码是**无损**加速：输出分布必须与目标模型自己采样完全一致。
这带来一个罕见的好处 —— 正确性可以写成**逐位相等**的断言，
而不是"看起来还行"的统计判断。本文件的断言就建立在这上面：

  1. 贪心模式下，推测解码的输出必须与目标模型单独贪心**逐位相同**
     （``torch.equal``）。这一条同时守住了 cache 截断的记账：
     截断长度差一位不会报错，只会让后续位置整体错位、输出换一段文字。
  2. ``drafter == target`` 时接受率必须**恰为 1.0**。
  3. 拒绝采样核是一个纯函数，可以**枚举** ``(draft_id, u)`` 全组合，
     把诱导出的分布直接和 ``p`` 逐项比较 —— 正确性因此是可验证的，
     不依赖随机数。

## 必须覆盖到"部分接受"这条分支

只测 α=1（全接受）或 α=0（全拒绝）是不够的：真正容易写错的是
``0 < m < k`` —— 一部分草稿被接受、一部分被拒，cache 要截到中间的
某个长度。未训练的小模型贪心输出会塌缩成一个常数 token，导致
草稿要么全对要么全错，**恰好绕开这条分支**。所以这里用
``ScriptedDecoder`` 直接指定每轮要草拟的 token，强制制造出
每一个 ``m ∈ {0, 1, ..., k}``。

## 一个踩过的坑

``ModelConfig.tie_embeddings=True``（默认）时 ``lm_head.weight`` 与
``embed_tokens.weight`` 是**同一个张量**。想用"给 lm_head 取负"来
人为制造一个总是猜错的草稿模型时，如果直接原地取负，输入 embedding
会被一起取负 —— 而"输入输出投影同时取负"几乎是模型的对称性
（attention 的 qk 不变、RMSNorm 是奇的），实测 argmax 一模一样
（44 → 44），强制拒绝根本没生效。必须先赋一个新的 ``Parameter``
打断绑定。
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402
import torch  # noqa: E402

from inference.spec_decode import (  # noqa: E402
    SpeculativeDecoder,
    rejection_sample_step,
    residual_distribution,
    sampling_distribution,
    target_only_generate,
)
from model.transformer import ModelConfig, Transformer  # noqa: E402

VOCAB = 128


def _make(vocab: int = VOCAB, d: int = 48, layers: int = 2, heads: int = 4,
          d_ff: int = 96, seed: int = 0, **kw) -> Transformer:
    torch.manual_seed(seed)
    cfg = ModelConfig(vocab_size=vocab, d_model=d, n_layers=layers,
                      n_heads=heads, d_ff=d_ff, max_seq_len=96, **kw)
    return Transformer(cfg)


@pytest.fixture(scope="module")
def target() -> Transformer:
    return _make(seed=0)


@pytest.fixture(scope="module")
def drafter() -> Transformer:
    """一个故意很差的草稿模型（不同宽度/深度/随机种子）。"""
    return _make(d=32, layers=1, heads=2, d_ff=64, seed=1)


@pytest.fixture(scope="module")
def prompt() -> torch.Tensor:
    torch.manual_seed(42)
    return torch.randint(0, VOCAB, (1, 7))


def _untied_head_copy(model: Transformer, delta: torch.Tensor | None = None,
                      negate: bool = False) -> Transformer:
    """复制模型并**打断 lm_head 与 embedding 的绑定**，再扰动输出头。

    绑定不打断的话，对 ``lm_head.weight`` 的原地修改会同时改掉输入
    embedding（见模块文档）。这里赋一个新的 ``Parameter``，
    ``embed_tokens.weight`` 保持原样。
    """
    m = copy.deepcopy(model)
    w = model.lm_head.weight.detach().clone()
    if negate:
        w = -w
    if delta is not None:
        w = w + delta
    m.lm_head.weight = torch.nn.Parameter(w)
    assert m.lm_head.weight is not m.embed_tokens.weight
    return m


# ================================================================ 接口边界
def test_rejects_mismatched_vocab():
    """词表不同的两个模型之间做推测解码是无意义的，必须在构造时拒绝。"""
    t = _make(vocab=128, seed=0)
    d = _make(vocab=64, seed=1)
    with pytest.raises(ValueError, match="共享词表"):
        SpeculativeDecoder(t, d, device="cpu")


def test_rejects_bad_generate_args(target, drafter):
    dec = SpeculativeDecoder(target, drafter, device="cpu")
    prompt = torch.randint(0, VOCAB, (1, 4))
    with pytest.raises(ValueError):
        dec.generate(prompt, max_new_tokens=0)
    with pytest.raises(ValueError):
        dec.generate(prompt, max_new_tokens=4, k=0)


# ================================================================ 主性质
@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_greedy_matches_target_only_bitwise(target, drafter, prompt, k):
    """贪心推测解码的输出必须与目标单独贪心**逐位相同**。

    这是本模块最重要的一条断言。草稿模型很差（几乎全被拒）也没关系 ——
    正确性与草稿质量无关，草稿质量只影响速度。
    """
    base, bstats = target_only_generate(target, prompt, 24, temperature=0.0)
    out, st = SpeculativeDecoder(target, drafter, device="cpu").generate(
        prompt, 24, k=k, temperature=0.0)

    assert torch.equal(out, base), (
        f"k={k} 推测解码输出与目标单独贪心不一致：\n"
        f"  spec = {out[0].tolist()}\n  base = {base[0].tolist()}"
    )
    assert st.n_output_tokens == bstats["n_output_tokens"] == 24


def test_drafter_equals_target_gives_acceptance_one(target, prompt):
    """``drafter == target`` 时 p ≡ q，接受概率 min(1,p/q)=1，必然全接受。

    这条性质把"实现对不对"变成了一个有确定答案的问题，不需要统计检验。
    """
    same = copy.deepcopy(target)
    out, st = SpeculativeDecoder(target, same, device="cpu").generate(
        prompt, 24, k=4, temperature=0.0)
    base, _ = target_only_generate(target, prompt, 24, temperature=0.0)

    assert st.acceptance_rate == 1.0, st.summary()
    assert st.mean_accepted_per_round == 4.0
    assert torch.equal(out, base)
    # 每次目标前向的产出应当接近 k+1（上界），只因最后一轮被
    # max_new_tokens 截断而略低。
    assert st.tokens_per_target_forward > 3.5


def test_always_wrong_drafter_still_correct(target, prompt):
    """草稿 100% 被拒时 α=0，退化成"每次目标前向产出 1 个 token"。

    输出仍然必须正确 —— 这正是"无损"的含义。
    """
    bad = _untied_head_copy(target, negate=True)
    out, st = SpeculativeDecoder(target, bad, device="cpu").generate(
        prompt, 16, k=4, temperature=0.0)
    base, _ = target_only_generate(target, prompt, 16, temperature=0.0)

    assert st.acceptance_rate == 0.0
    assert st.tokens_per_target_forward == pytest.approx(1.0)
    assert st.n_target_forwards == 16
    assert torch.equal(out, base)


# ================================================================ 部分接受
class ScriptedDecoder(SpeculativeDecoder):
    """按剧本草拟 token，用来强制制造出指定的接受个数 m。

    真实草稿模型的接受个数是随机的，无法保证覆盖到每一个 ``m``。
    这里直接指定每轮草拟哪 k 个 token，于是 ``m`` 完全可控 ——
    ``0 < m < k`` 那条最容易写错的截断分支因此必然被测到。
    """

    def __init__(self, *args, script, **kw):
        super().__init__(*args, **kw)
        self.script = list(script)
        self.round_idx = 0

    def _draft(self, committed, caches, offset, k, temperature, top_k, top_p,
               generator, stats):
        ids = self.script[self.round_idx][:k]
        self.round_idx += 1
        # 真的把 token 喂进草稿模型，让它的 cache 与真实路径一致
        # （否则截断记账的正确性就没被验证到）。
        step = torch.tensor([[committed]], dtype=torch.long, device=self.device)
        for nxt in ids:
            out = self.drafter(step, kv_caches=caches, use_cache=True,
                               offset=offset)
            caches = out["kv_caches"]
            offset = self.drafter.cache_len(caches)
            stats.n_draft_forwards += 1
            stats.n_draft_tokens += 1
            step = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
        # 贪心模式不使用 q，给个占位分布即可
        q = torch.full((self.target.cfg.vocab_size,), 1.0 / VOCAB)
        return list(ids), [q] * len(ids), caches


@pytest.mark.parametrize("n_accept", [0, 1, 2, 3])
@pytest.mark.parametrize("k", [4])
def test_partial_acceptance_keeps_output_bitwise_equal(target, drafter,
                                                       prompt, k, n_accept):
    """强制前 m 个草稿正确、第 m 个错误，验证输出仍然逐位等于基线。

    剧本：第 0 轮草拟 ``true[1..m] + [错] + 填充``，之后每轮草拟真实续写。
    被接受 m 个后拒绝，边界 token 由目标自己给出。
    """
    n_new = 20
    base, _ = target_only_generate(target, prompt, n_new, temperature=0.0)
    truth = base[0, 7:].tolist()          # 位置 7,8,... 的真实贪心续写

    wrong = (int(truth[n_accept]) + 1) % VOCAB
    round0 = [truth[1 + i] for i in range(n_accept)] + [wrong] + [0] * (k - 1 - n_accept)
    round0 = round0[:k]

    # 后续轮次按真实续写草拟（会全部被接受，从而正常结束）
    later = []
    for r in range(1, n_new + 2):
        later.append(truth[1:1 + k] if len(truth) > k else truth)

    dec = ScriptedDecoder(target, drafter, device="cpu",
                          script=[round0] + later)
    out, st = dec.generate(prompt, n_new, k=k, temperature=0.0)

    assert st.accepted_per_round[0] == n_accept, (
        f"期望第 0 轮接受 {n_accept} 个，实际 {st.accepted_per_round[0]}"
    )
    assert torch.equal(out, base), (
        f"m={n_accept} 时输出与基线不一致：\n"
        f"  spec = {out[0].tolist()}\n  base = {base[0].tolist()}"
    )


def test_all_accepted_round_uses_bonus_token(target, drafter, prompt):
    """m == k 时必须额外奖励一个 token —— 否则每次都白跑最后一次前向。"""
    n_new = 20
    base, _ = target_only_generate(target, prompt, n_new, temperature=0.0)
    truth = base[0, 7:].tolist()
    k = 4
    script = [truth[1:1 + k]] * (n_new + 2)
    dec = ScriptedDecoder(target, drafter, device="cpu", script=script)
    out, st = dec.generate(prompt, n_new, k=k, temperature=0.0)

    assert all(m == k for m in st.accepted_per_round)
    assert st.acceptance_rate == 1.0
    assert torch.equal(out, base)
    # 每轮产出 k+1 个 token（k 个草稿 + 1 个奖励）。
    # n_new=20、k=4 恰好整除：4 轮 × 5 = 20。若没有奖励 token，
    # 4 轮只能产出 16 个，必须跑 5 轮 —— 轮数直接就把它暴露了。
    assert st.n_rounds == n_new // (k + 1)
    assert st.n_output_tokens == st.n_rounds * (k + 1)


# ================================================================ 采样核
def test_rejection_kernel_recovers_p_exactly():
    """枚举所有 ``(draft_id, u)``，诱导分布必须等于 p。

    正确性推导：
      接受分支 = Σ_x q_x · min(1, p_x/q_x) · δ_x = min(q_x, p_x)
      拒绝分支 = (1 − Σ min(p,q)) · normalize(max(0,p−q))
      两者相加 = p
    """
    torch.manual_seed(7)
    V, N = 6, 3000
    p = torch.rand(V)
    p = p / p.sum()
    q = torch.rand(V)
    q = q / q.sum()
    res = residual_distribution(p, q)

    induced = torch.zeros(V, dtype=torch.float64)
    for x in range(V):
        for i in range(N):
            u = (i + 0.5) / N
            for y in range(V):
                oid = rejection_sample_step(p, q, x, u, y)
                induced[oid] += (1.0 / N) * float(q[x]) * float(res[y])

    # 枚举用中点法近似 u 的积分，误差 ~1/N；残差分布的 float 求和
    # 也不是精确的 1，所以这里放到 1e-5（真正要守的是 1e-4 量级的逐项误差）。
    assert induced.sum() == pytest.approx(1.0, abs=1e-5)
    assert float((induced - p.double()).abs().max()) < 1e-4


def test_residual_distribution_properties():
    torch.manual_seed(3)
    p = torch.rand(8)
    p = p / p.sum()
    q = torch.rand(8)
    q = q / q.sum()
    r = residual_distribution(p, q)
    assert r.sum() == pytest.approx(1.0)
    assert (r >= 0).all()
    # 残差只在 p > q 的位置有质量
    assert torch.equal(r > 0, p > q)
    # p == q 时不会发生拒绝，但真到了必须退回 p 而不是返回全 0
    same = residual_distribution(p, p)
    assert same.sum() == pytest.approx(1.0)


def test_rejection_step_zero_q_is_safe():
    """q(x)=0 时采不出 x，出现即说明调用方有 bug；必须走拒绝分支而不是接受。"""
    p = torch.tensor([0.5, 0.5])
    q = torch.tensor([0.0, 1.0])
    assert rejection_sample_step(p, q, 0, 0.0, 1) == 1
    assert rejection_sample_step(p, q, 0, 0.99, 1) == 1

    # 这里 p(1)=0.5 < q(1)=1，接受概率 min(1, 0.5) = 0.5：
    # u < 0.5 才接受，u=0.99 必须落到残差重采样上。
    assert rejection_sample_step(p, q, 1, 0.49, 0) == 1
    assert rejection_sample_step(p, q, 1, 0.51, 0) == 0

    # p(x) >= q(x) 时接受概率为 1，任何 u 都接受
    p2 = torch.tensor([0.2, 0.8])
    q2 = torch.tensor([0.6, 0.4])
    assert rejection_sample_step(p2, q2, 1, 0.0, 0) == 1
    assert rejection_sample_step(p2, q2, 1, 0.999999, 0) == 1
    # 反过来 p(0)=0.2 < q(0)=0.6，接受概率 1/3
    assert rejection_sample_step(p2, q2, 0, 0.32, 1) == 0
    assert rejection_sample_step(p2, q2, 0, 0.34, 1) == 1


@pytest.mark.parametrize("top_k,top_p", [(3, None), (None, 0.8), (4, 0.9)])
def test_truncation_still_recovers_p(top_k, top_p):
    """带上 top_k / top_p 截断后，拒绝采样仍然精确还原截断后的 p。

    两边必须用**同一套**截断参数，否则拒绝分支补的是另一个分布，
    输出会偏离 p —— 而代码不报错、文本看起来也完全正常。
    """
    torch.manual_seed(11)
    V, N = 10, 3000
    logits = torch.randn(V) * 3
    p = sampling_distribution(logits.unsqueeze(0), 1.0, top_k, top_p)[0]
    q = sampling_distribution(logits.unsqueeze(0), 1.0, top_k, top_p)[0]
    res = residual_distribution(p, q)

    induced = torch.zeros(V, dtype=torch.float64)
    for x in range(V):
        for i in range(N):
            u = (i + 0.5) / N
            for y in range(V):
                oid = rejection_sample_step(p, q, x, u, y)
                induced[oid] += (1.0 / N) * float(q[x]) * float(res[y])

    assert p.sum() == pytest.approx(1.0)
    assert (p > 0).sum() <= (V if top_k is None else top_k)
    assert float((induced - p.double()).abs().max()) < 1e-4


def test_sampling_distribution_matches_temperature_and_topk():
    logits = torch.tensor([[2.0, 1.0, 0.5, 0.1]])
    p = sampling_distribution(logits, 1.0, None, None)[0]
    assert p.sum() == pytest.approx(1.0)
    assert p.argmax() == 0
    # 极低温度 → 退化成 one-hot
    sharp = sampling_distribution(logits, 0.01, None, None)[0]
    assert float(sharp.max()) > 0.999
    # top_k=2 → 只有 2 个非零
    top2 = sampling_distribution(logits, 1.0, 2, None)[0]
    assert int((top2 > 0).sum()) == 2
    assert float(top2[2:].sum()) == 0.0


def test_sampling_mode_runs_and_is_valid(target, drafter, prompt):
    """采样模式跑得通、token 合法、与贪心结果不同。"""
    gen = torch.Generator().manual_seed(1234)
    dec = SpeculativeDecoder(target, drafter, device="cpu")
    out_s, st_s = dec.generate(prompt, 16, k=4, temperature=1.0, top_k=64,
                               generator=gen)
    out_g, _ = dec.generate(prompt, 16, k=4, temperature=0.0)
    assert out_s.shape == out_g.shape == (1, 7 + 16)
    assert bool((out_s < VOCAB).all())
    assert not torch.equal(out_s, out_g)
    assert 0.0 <= st_s.acceptance_rate <= 1.0


def test_sampling_with_same_model_accepts_everything(target, prompt):
    """采样模式下 drafter == target 也必须全接受。

    注意：这里断言的是**统计上**的近 1 接受率而非精确 1.0 ——
    草稿与目标的前向 batch 形状不同（1 vs k+1 个位置），
    fp32 GEMM 的归约顺序不同，p 与 q 会有 1e-7 量级的差异，
    个别 token 因此可能以约 1e-7 的概率被误拒。
    """
    same = copy.deepcopy(target)
    gen = torch.Generator().manual_seed(5)
    _, st = SpeculativeDecoder(target, same, device="cpu").generate(
        prompt, 24, k=4, temperature=1.0, generator=gen)
    assert st.acceptance_rate > 0.9


# ================================================================ cache 记账
def test_truncate_cache_rejects_growing(target, prompt):
    """截断到更长的长度是编程错误，必须报错而不是静默什么都不做。"""
    out = target(prompt, use_cache=True, offset=0)
    caches = out["kv_caches"]
    n = target.cache_len(caches)
    with pytest.raises(ValueError, match="只能变短"):
        target.truncate_caches(caches, n + 1)
    # 截到当前长度是合法的 no-op
    assert target.cache_len(target.truncate_caches(caches, n)) == n
    with pytest.raises(ValueError):
        target.truncate_caches(caches, -1)


def test_incremental_cache_matches_full_forward(target):
    """增量喂（含中途截断）与一次性全量前向必须给出相同 logits。

    这条直接验证 cache/截断 API 本身：偏移量、RoPE 位置、因果掩码
    任何一处错位都会在这里暴露。
    """
    torch.manual_seed(5)
    ids = torch.randint(0, VOCAB, (1, 18))
    one_shot = target(ids, use_cache=False)["logits"][0]

    def feed(upto: int):
        caches, last = None, None
        for i in range(upto):
            o = target(ids[:, i:i + 1], kv_caches=caches, use_cache=True,
                       offset=i)
            caches, last = o["kv_caches"], o["logits"][0, 0]
        return last, caches

    inc, _ = feed(18)
    assert float((inc - one_shot[17]).abs().max()) < 1e-5

    # 喂到 12 → 截回 8 → 从 8 续喂到 18
    _, caches = feed(12)
    caches = target.truncate_caches(caches, 8)
    assert target.cache_len(caches) == 8
    tail = None
    for i in range(8, 18):
        o = target(ids[:, i:i + 1], kv_caches=caches, use_cache=True, offset=i)
        caches, tail = o["kv_caches"], o["logits"][0, 0]
    assert float((tail - one_shot[17]).abs().max()) < 1e-5


@pytest.mark.parametrize("attn", ["mha", "gqa", "mla"])
def test_truncate_cache_works_for_all_attention_types(attn):
    """MHA/GQA 的 cache 序列维在第 2 维，MLA 在第 1 维 —— 三种都要能截。

    MLA 必须显式给 ``qk_rope_head_dim``：默认 32 大于这个玩具配置的
    ``head_dim``（48/4 = 12），会被配置校验挡下来。
    """
    kw = {"attention_type": attn}
    if attn == "gqa":
        kw["n_kv_heads"] = 2
    elif attn == "mla":
        kw["qk_rope_head_dim"] = 4
        kw["kv_lora_rank"] = 16
    m = _make(layers=2, seed=2, **kw)
    ids = torch.randint(0, VOCAB, (1, 6))
    caches = m(ids, use_cache=True, offset=0)["kv_caches"]
    assert m.cache_len(caches) == 6
    cut = m.truncate_caches(caches, 4)
    assert m.cache_len(cut) == 4
    with pytest.raises(ValueError):
        m.truncate_caches(caches, 7)
    # 截断后的 cache 必须还能继续用，且结果与不截断时一致
    nxt = torch.randint(0, VOCAB, (1, 1))
    a = m(nxt, kv_caches=caches, use_cache=True, offset=6)["logits"][0, 0]
    b = m(nxt, kv_caches=m.truncate_caches(caches, 6), use_cache=True,
          offset=6)["logits"][0, 0]
    assert torch.equal(a, b)


def test_cache_len_only_reads_first_layer(target, prompt):
    """cache_len 从第 0 层读；各层长度必须一致，否则记账本身就是错的。"""
    caches = target(prompt, use_cache=True, offset=0)["kv_caches"]
    lens = {target.layers[i].attn.cache_seq_len(c)
            for i, c in enumerate(caches)}
    assert lens == {7}
    assert target.cache_len(caches) == 7


# ================================================================ 统计量
def test_stats_accounting_is_self_consistent(target, drafter, prompt):
    """统计量必须自洽 —— 报告里的每一个数都从这里来。"""
    dec = SpeculativeDecoder(target, drafter, device="cpu")
    _, st = dec.generate(prompt, 24, k=4, temperature=0.0)
    s = st.summary()

    assert s["n_rounds"] == len(st.accepted_per_round)
    assert s["n_accepted"] == sum(st.accepted_per_round)
    assert s["n_draft_tokens"] == st.n_rounds * 4
    assert s["acceptance_rate"] == pytest.approx(
        s["n_accepted"] / s["n_draft_tokens"])
    # 目标前向次数 = 1 次预填充 + 每轮 1 次验证
    assert st.n_target_forwards == 1 + st.n_rounds
    assert s["tokens_per_target_forward"] == pytest.approx(
        s["n_output_tokens"] / st.n_target_forwards)
    assert s["elapsed_sec"] > 0


def test_draft_cost_ratio_is_reported(target, drafter, prompt):
    """草稿开销必须被记录下来 —— 不测它就会把"上界"当成"实际加速"。"""
    _, st = SpeculativeDecoder(target, drafter, device="cpu").generate(
        prompt, 24, k=8, temperature=0.0)
    # 每轮：k 次草拟 + （全部接受时）1 次补喂；再加 1 次预填充
    assert st.draft_cost_ratio > 1.0
    assert st.n_draft_forwards <= 1 + st.n_rounds * 9


def test_baseline_reports_one_token_per_forward(target, prompt):
    _, st = target_only_generate(target, prompt, 12, temperature=0.0)
    assert st["tokens_per_target_forward"] == 1.0
    assert st["n_target_forwards"] == 12
    assert st["n_output_tokens"] == 12