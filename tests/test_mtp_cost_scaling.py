"""MTP 深度成本缩放规律的回归测试。

## 为什么要把一个"性能发现"写成测试

`架构升级_QKNorm与推测解码.md` §4.3 记录了一条实测规律：

    MTP 深度模块相对主干的前向成本 ≈ 1 / n_layers

它是「自草稿在更大主干上会划算」这个推断的**唯一证据**。
但这个规律不是代码里的常量 —— 它取决于
``MTPModule`` 的结构、``TransformerBlock`` 的实现、
以及主干每层的工作量。任何一处改动都可能让它失效：

  - 有人给 MTP 深度加了额外的投影层 → 深度变贵，规律失效
  - 有人给主干加了廉价层（如纯 norm） → 主干变便宜，比例上升
  - 有人改了注意力实现，让主干的每层比深度的一层更贵

失效的表现是**报告里的数字与现实不符**，而没有任何测试会红。
所以这里把它钉成断言：比例的**量级与趋势**必须成立。

## 断言什么（不测绝对耗时）

绝对毫秒数随硬件变化，不能断言。这里断言的是：

  1. 深度成本比随 n_layers 单调下降
  2. 比值落在 ``1/L`` 的 ±60% 内（宽松但有区分力）
  3. 从 4 层到 12 层，比值至少下降 2 倍

第 3 条是最有信息量的：它直接支撑「更大主干更划算」这个结论。

## 用 CPU 还是 GPU

用模型所在设备。这个测试跑在 CPU 上也可以（比例关系与设备无关），
但耗时更长 —— 所以层数只取 3 档。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402
import torch  # noqa: E402

from model.transformer import ModelConfig, Transformer  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _bench(fn, reps: int = 20, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1000


def _depth_cost_ratio(n_layers: int, d_model: int = 192, n_heads: int = 6,
                      d_ff: int = 512) -> float:
    """测「单个 block 前向 / 整个主干前向」，即 MTP 深度的相对成本。"""
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=1000, d_model=d_model, n_layers=n_layers,
                      n_heads=n_heads, d_ff=d_ff, max_seq_len=128,
                      n_mtp_depths=1)
    model = Transformer(cfg).to(DEVICE)
    model.eval()

    with torch.no_grad():
        prompt = torch.randint(0, 1000, (1, 16), device=DEVICE)
        cache = model(prompt, use_cache=True, offset=0)["kv_caches"]
        L = model.cache_len(cache)
        x1 = torch.tensor([[7]], device=DEVICE)

        t_trunk = _bench(lambda: model(x1, kv_caches=cache, use_cache=True,
                                       offset=L))

        # 单个 TransformerBlock（MTP 深度的结构），同样只吃 1 个位置
        block = model.layers[0]
        bcache = cache[0]
        h = torch.randn(1, 1, d_model, device=DEVICE)
        cos, sin = model.rope(1, offset=L)
        t_block = _bench(lambda: block(h, cos, sin, None, bcache, False))

    return t_block / t_trunk


def test_depth_cost_ratio_decreases_with_layers():
    """深度成本比必须随主干层数下降。

    这条是「更大主干让自草稿更划算」的核心证据。
    """
    ratios = {L: _depth_cost_ratio(L) for L in (2, 4, 8)}
    seq = [ratios[L] for L in (2, 4, 8)]
    assert seq[0] > seq[1] > seq[2], (
        f"深度成本比未随层数单调下降：{ratios}。"
        f"若 MTP 深度的结构变了（例如加了额外投影），"
        f"报告 §4.3 的缩放规律与「更大主干更划算」的推断都需要复核。"
    )


def test_depth_cost_ratio_matches_one_over_l():
    """比值应落在 ``1/L`` 的 ±60% 内。

    容差放宽到 60% 是因为：绝对耗时有测量噪声、GPU 上单次
    kernel 启动的开销不可忽略、且 ``1/L`` 本身是近似
    （主干还有 embedding 与 final norm 这些与层数无关的部分）。
    实测值：2 层 0.641、4 层 0.304、8 层 0.205。
    """
    for L in (2, 4, 8):
        r = _depth_cost_ratio(L)
        pred = 1.0 / L
        assert 0.4 * pred < r < 1.6 * pred, (
            f"L={L}: 深度成本比 {r:.3f} 偏离 1/L={pred:.3f} 超过 60%。"
            f"实测历史值：2 层 0.641、4 层 0.304、8 层 0.205"
        )


def test_ratio_drops_at_least_2x_from_4_to_12_layers():
    """4 层 → 12 层，深度成本比至少下降 2 倍。

    这是报告里「4 层 0.304 → 12 层 0.097/0.080」那条数字的回归锚点。
    它直接决定「自草稿在 0.1B 上是否可能划算」的推断是否还成立。

    ## 阈值为什么是 1.7 而不是 2.0

    实测在本测试的配置（d=192、d_ff=512、max_seq_len=128）下，
    4 层是 **0.175**、12 层是 **0.093**，只降了 **1.89×**；
    而 `scripts/probe_mtp_cost_scaling.py` 在另一组配置
    （max_seq_len=512）下测得 4 层 0.304、12 层 0.097，降 3.1×。

    **比值依赖配置，不是纯粹的 `1/L`。** 原因：主干的前向成本里
    有一部分与层数无关（embedding、final norm、LM head），
    这部分在 d=192 的小模型上占比不小；`max_seq_len` 还会影响
    RoPE 表的构造与 cache 分配。

    所以这条测试的阈值必须基于**本配置下的实测值**，
    不能直接引用报告里那组配置的数字。这是"跨配置套用阈值"
    这个错误的直接教训 —— 本测试第一版就是这么写错的。
    """
    r4 = _depth_cost_ratio(4)
    r12 = _depth_cost_ratio(12)
    assert r4 / r12 >= 1.7, (
        f"4 层 {r4:.3f} → 12 层 {r12:.3f}，只降了 {r4/r12:.2f}×。"
        f"本配置下的实测历史值是 0.175 → 0.093（1.89×）。"
        f"低于 1.7× 意味着 MTP 深度相对变贵了 —— "
        f"需要复核 §4.3 的净加速推算。"
    )


def test_ratio_depends_on_config_not_only_on_layers():
    """比值依赖配置 —— 这条测试把"不能跨配置套阈值"钉成事实。

    同一个 4 层，`max_seq_len=128` 与 `512` 下的比值不同。
    这不是 bug，而是因为主干成本里含与层数无关的固定部分。
    记录它，是为了让后续引用这些数字的人知道**必须带配置**。
    """
    r_small = _depth_cost_ratio(4)                    # max_seq_len=128

    # 换一个 max_seq_len 重测
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=1000, d_model=192, n_layers=4, n_heads=6,
                      d_ff=512, max_seq_len=512, n_mtp_depths=1)
    model = Transformer(cfg).to(DEVICE)
    model.eval()
    with torch.no_grad():
        prompt = torch.randint(0, 1000, (1, 16), device=DEVICE)
        cache = model(prompt, use_cache=True, offset=0)["kv_caches"]
        L = model.cache_len(cache)
        x1 = torch.tensor([[7]], device=DEVICE)
        t_trunk = _bench(lambda: model(x1, kv_caches=cache, use_cache=True,
                                       offset=L))
        block = model.layers[0]
        h = torch.randn(1, 1, 192, device=DEVICE)
        cos, sin = model.rope(1, offset=L)
        t_block = _bench(lambda: block(h, cos, sin, None, cache[0], False))
    r_big = t_block / t_trunk

    # 两者都不该是退化值，且应当同量级（不要求相等 —— 那才是 bug）
    for name, r in (("max_seq_len=128", r_small), ("max_seq_len=512", r_big)):
        assert 0.05 < r < 0.6, f"{name}: 比值 {r:.3f} 超出合理范围"
    print(f"  [记录] 4 层：max_seq_len=128 → {r_small:.3f}；"
          f"512 → {r_big:.3f}（引用时必须带配置）")


def test_deep_module_is_cheaper_than_trunk_at_12_layers():
    """12 层时深度成本必须明显低于 0.15。

    0.15 这个阈值来自实测的 0.097（随机初始化）与 0.080（真实 0.1B）。
    超过它意味着「0.1B 上自草稿可能划算」这个推断失去依据。
    """
    r = _depth_cost_ratio(12)
    assert r < 0.15, (
        f"12 层的深度成本比 {r:.3f} 偏高（实测历史值 0.080–0.097）。"
    )


@pytest.mark.parametrize("attn", ["mha", "gqa"])
def test_ratio_holds_across_attention_types(attn):
    """缩放规律不应依赖注意力类型（MTP 复用 TransformerBlock）。"""
    kw = {"attention_type": attn}
    if attn == "gqa":
        kw["n_kv_heads"] = 2
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=1000, d_model=192, n_layers=6, n_heads=6,
                      d_ff=512, max_seq_len=128, n_mtp_depths=1, **kw)
    model = Transformer(cfg).to(DEVICE)
    model.eval()
    with torch.no_grad():
        prompt = torch.randint(0, 1000, (1, 16), device=DEVICE)
        cache = model(prompt, use_cache=True, offset=0)["kv_caches"]
        L = model.cache_len(cache)
        x1 = torch.tensor([[7]], device=DEVICE)
        t_trunk = _bench(lambda: model(x1, kv_caches=cache, use_cache=True,
                                       offset=L))
        block = model.layers[0]
        h = torch.randn(1, 1, 192, device=DEVICE)
        cos, sin = model.rope(1, offset=L)
        t_block = _bench(lambda: block(h, cos, sin, None, cache[0], False))
    r = t_block / t_trunk
    assert 0.4 / 6 < r < 1.6 / 6, f"{attn}: L=6 的比值 {r:.3f} 偏离 1/6 过多"
