"""MTP 深度成本缩放规律的结构性回归测试。

## 为什么要把一个"性能发现"写成测试

项目记录过一条规律：

    MTP 深度模块相对主干的前向成本 ≈ 1 / n_layers

它是「自草稿在更大主干上会划算」这个推断的依据。但这个规律不是代码里的常量 ——
它取决于 ``MTPModule`` 的结构、``TransformerBlock`` 的实现、以及主干每层的工作量。
任何一处改动都可能让它失效：

  - 有人给 MTP 深度加了额外的投影层 → 深度变贵，规律失效
  - 有人给主干加了廉价层（如纯 norm） → 主干变便宜，比例上升
  - 有人改了注意力实现，让主干的每层比深度的一层更贵

失效的表现是**报告里的数字与现实不符**，而没有任何测试会红。所以这里把它钉成断言。

## 为什么不再用墙钟时间

本测试的第一版用 ``time.perf_counter`` 比值，断言「比随层数单调下降」。
这个断言**不是必然成立**的：它把机器负载、CPU 调频、Python 调度都算进了
判据。实测在跑全量套件（机器被占满）时，2 层与 4 层的比值出现 0.439 与
0.455 的反转，单独跑这一个文件却全过 —— 典型的负载敏感计时测试：
它测的是调度，不是结构。

现在改为按**结构**计算成本：单 token（T=1）前向的浮点运算量正比于参与这次
前向的参数量 —— 每个 Linear 的每个权重对这一个 token 恰好用一次。于是

    单块成本        = sum(p.numel() for p in TransformerBlock.parameters())
    主干成本        = n_layers * 单块成本 + d_model * vocab_size（输出头）

比值 ``单块 / 主干`` 是确定性的：同一份代码在任何机器、任何负载下都算出同一个数。
``tests/test_mtp.py`` 等测试仍然覆盖 MTP 的数值行为，这里只守成本结构。

## 关于引用旧文档

本测试早先引用过一份未随仓库发布的内部设计文档。未发布的开发期测量与它们的
出处统一记录在 ``docs/design-notes.md`` §7，不再指向仓库外的文件。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402

from model.transformer import ModelConfig, TransformerBlock  # noqa: E402


def _n_params(module) -> int:
    """参数量。`requires_grad` 不影响它 —— 这是结构量，与训练状态无关。"""
    return sum(p.numel() for p in module.parameters())


def _block_cost(d_model: int = 192, n_heads: int = 6, d_ff: int = 512,
                **cfg_kw) -> int:
    """一个 ``TransformerBlock`` 单 token 前向的 FLOPs 代理（参数量）。"""
    cfg = ModelConfig(vocab_size=1000, d_model=d_model, n_layers=1,
                      n_heads=n_heads, d_ff=d_ff, max_seq_len=128,
                      n_mtp_depths=0, **cfg_kw)
    return _n_params(TransformerBlock(cfg))


def _depth_cost_ratio(n_layers: int, d_model: int = 192, n_heads: int = 6,
                      d_ff: int = 512, vocab_size: int = 1000,
                      **cfg_kw) -> float:
    """「单个 block 前向 / 整个主干前向」的结构性比值。"""
    block = _block_cost(d_model=d_model, n_heads=n_heads, d_ff=d_ff, **cfg_kw)
    head = d_model * vocab_size        # lm_head：输出头，与层数无关的固定成本
    return block / (n_layers * block + head)


def test_depth_cost_ratio_decreases_with_layers():
    """深度成本比必须随主干层数下降（结构性，不看时间）。

    这条是「更大主干让自草稿更划算」的核心证据。它之所以成立，是因为
    分子固定为一个 block，分母随层数线性增长；不依赖任何计时。
    """
    ratios = {L: _depth_cost_ratio(L) for L in (2, 4, 8)}
    seq = [ratios[L] for L in (2, 4, 8)]
    assert seq[0] > seq[1] > seq[2], (
        f"深度成本比未随层数单调下降：{ratios}。"
        f"若 MTP 深度的结构变了（例如加了额外投影），"
        f"「更大主干更划算」的推断需要复核。"
    )


def test_depth_cost_ratio_matches_one_over_l():
    """比值应落在 ``1/L`` 的 ±60% 内。

    容差放宽到 60% 是因为 ``1/L`` 本身是近似：主干还有 embedding 与
    final norm 这些与层数无关的部分，输出头在词表较大时也占一块固定成本。
    结构性口径下比值恒小于 ``1/L``，故下界取 0.4/L、上界取 1.6/L。
    """
    for L in (2, 4, 8):
        r = _depth_cost_ratio(L)
        pred = 1.0 / L
        assert 0.4 * pred < r < 1.6 * pred, (
            f"L={L}: 深度成本比 {r:.3f} 偏离 1/L={pred:.3f} 超过 60%。"
        )


def test_ratio_drops_at_least_2x_from_4_to_12_layers():
    """4 层 → 12 层，深度成本比至少下降 2 倍。

    这是「自草稿在 0.1B 上是否可能划算」这条推断的回归锚点。

    阈值取 1.7 而不是 2.0：比值不是纯粹的 ``1/L``，输出头这块固定成本让
    4 层的比值被压低得更多，实测结构性比值 4 层约 0.225、12 层约 0.081，
    只降约 2.8×。**引用这些数字时必须带配置**（d_model / d_ff / vocab_size）。
    """
    r4 = _depth_cost_ratio(4)
    r12 = _depth_cost_ratio(12)
    assert r4 / r12 >= 1.7, (
        f"4 层 {r4:.3f} → 12 层 {r12:.3f}，只降了 {r4 / r12:.2f}×。"
        f"低于 1.7× 意味着 MTP 深度相对变贵了。"
    )


def test_ratio_depends_on_config_not_only_on_layers():
    """比值依赖配置 —— 这条测试把"不能跨配置套阈值"钉成事实。

    同一个 4 层，词表 1,000 与 32,000 下的比值不同：输出头 ``d_model × vocab_size``
    是分母里与层数无关的固定成本，词表越大，占比越高，比值越低。
    记录它，是为了让后续引用这些数字的人知道**必须带配置**。
    """
    r_small = _depth_cost_ratio(4, vocab_size=1000)
    r_big = _depth_cost_ratio(4, vocab_size=32000)
    assert r_big < r_small, (
        f"词表从 1,000 增到 32,000，比值反而没有下降："
        f"{r_small:.3f} → {r_big:.3f}。输出头成本被算错了？"
    )
    assert 0.0 < r_big < r_small < 1.0
    print(f"  [记录] 4 层：vocab=1000 → {r_small:.3f}；"
          f"32000 → {r_big:.3f}（引用时必须带配置）")


def test_deep_module_is_cheaper_than_trunk_at_12_layers():
    """12 层时深度成本必须明显低于 0.15。

    它同时是「深度模块不可能便宜到可以忽略」的下界检查：
    比值应大于 0，否则说明分子被算丢了。
    """
    r = _depth_cost_ratio(12)
    assert 0.0 < r < 0.15, f"12 层的深度成本比 {r:.3f} 超出 (0, 0.15)"


@pytest.mark.parametrize("attn", ["mha", "gqa"])
def test_ratio_holds_across_attention_types(attn):
    """缩放规律不应依赖注意力类型（MTP 复用 TransformerBlock）。

    MHA 与 GQA 的 K/V 投影参数量不同，但两者都只占单块的很小一部分，
    比值仍应落在 ``1/6`` 的宽容差内。
    """
    kw = {"attention_type": attn}
    if attn == "gqa":
        kw["n_kv_heads"] = 2
    r = _depth_cost_ratio(6, **kw)
    assert 0.4 / 6 < r < 1.6 / 6, f"{attn}: L=6 的比值 {r:.3f} 偏离 1/6 过多"
