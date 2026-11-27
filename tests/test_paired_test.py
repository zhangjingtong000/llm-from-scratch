"""`paired_test` 的单元测试：把「配对 vs 独立」的区别固化成断言。

## 守的是什么

`run_capability_curve.py` 原先对每个检查点**独立**算 95% CI，
但多个检查点用的是**同一批探针**——相邻两点的差是逐探针配对的。
独立 CI 把配对结构丢掉，标准误大到测不出小幅变化。

实测（2026-10-04 的 6 点训练量阶梯）：混合值的独立 SE 约 0.058，
配对 SE 小一个量级。那个「213M 之后回升」只有配对检验能定性。

## 断言的重点

- **方向约定**：指标是 log10(rank)，所以**负的 Δ 才是改善**
- 三种判定都要能出：显著改善 / 显著变差 / 与噪声不可分
- 退化输入必须**报错**，不能静默给数
- `test_paired_is_more_sensitive_than_independent` 用同一组数据
  同时算两种 SE，固化「配对更灵敏」这个加它的理由
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_capability_curve import paired_test  # noqa: E402


def _base(n: int = 200, mu: float = 2.0, sd: float = 1.0, seed: int = 0):
    rng = random.Random(seed)
    return [rng.gauss(mu, sd) for _ in range(n)]


def test_all_improved_is_significant():
    """每一条探针都改善 ⇒ 显著改善。"""
    b = _base()
    t = paired_test(b, [x - 0.3 for x in b])
    assert t["verdict"] == "显著改善", t
    assert t["delta"] < 0, "log10(rank) 下降才是改善"


def test_all_worsened_is_significant():
    """每一条都变差 ⇒ 显著变差（方向不能写反）。"""
    b = _base()
    t = paired_test(b, [x + 0.2 for x in b])
    assert t["verdict"] == "显著变差", t
    assert t["delta"] > 0


def test_pure_noise_is_indistinguishable():
    """同分布的纯噪声 ⇒ 与噪声不可分。"""
    rng = random.Random(1)
    b = _base()
    t = paired_test(b, [x + rng.gauss(0, 0.05) for x in b])
    assert t["verdict"] == "与噪声不可分", t


def test_direction_convention_is_regression_locked():
    """固化方向：`delta = mean(later − earlier)`，负值 = 改善。

    这条防的是最容易犯的错——把符号写反，于是「改善」被报成「变差」。
    """
    b = [1.0, 2.0, 3.0, 4.0]
    t = paired_test(b, [x - 1.0 for x in b])
    assert t["delta"] == -1.0
    assert t["improved"] == 4 and t["worsened"] == 0


def test_length_mismatch_errors():
    """长度不一致必须报错，不能拿短的那个硬算。"""
    assert "error" in paired_test([1.0, 2.0, 3.0], [1.0, 2.0])


def test_too_few_samples_errors():
    """单点无法给区间 ⇒ 报错。"""
    assert "error" in paired_test([1.0], [2.0])


def test_paired_is_more_sensitive_than_independent():
    """同样是 0.05 的均值差，配对能检出，独立比较不能。

    这正是给 `run_capability_curve.py` 加配对检验的理由：
    探针是同一批，配对结构必须用上。
    """
    b = _base(n=200, sd=1.0, seed=7)
    later = [x - 0.05 for x in b]           # 逐条都降 0.05，无额外噪声

    paired = paired_test(b, later)
    assert paired["verdict"] == "显著改善", paired

    # 独立比较：均值差 0.05，而两组各自的 SE ≈ 1/sqrt(200) ⇒ 差的 SE ≈ 0.1
    se_ind = math.sqrt(2) * (1.0 / math.sqrt(200))
    assert se_ind > 0.05, "独立 SE 大于效应量 ⇒ 独立比较测不出"
    assert paired["se"] < se_ind / 10, (
        f"配对 SE {paired['se']:.5f} 应远小于独立 SE {se_ind:.5f}")
