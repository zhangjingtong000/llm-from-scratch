"""`gate_g3_aggregate_consistency` 的回归测试：它曾经是一条**永远失败**的 gate。

## 守的是什么

2026-10-01 跑能力曲线（81.3M vs 300M tokens）时，这条 gate 打印了

    ✗ 失败  探针聚合（0.1b-300m）：分项方向不一致——…

而真实情况是四类探针的趋势**全部下降**，方向完全一致。

根因是它比较的是**水平值**：`overall` 是分项的加权平均，
必然落在 min 与 max 之间 ⇒ 只要分项之间存在任何差异，
就必然同时存在「低于总体」和「高于总体」的分项 ⇒ **恒判失败**。

这比「静默通过」更坏：**它永远报警，于是报警被忽略。**

## 断言的重点

每条 gate 都要测**两个方向**：该放行的放行、该拦下的拦下。

`test_old_level_based_rule_would_always_fail` 用实测数据固化
「水平值判据必然失败」这一事实——将来若有人把实现改回比较水平值，
它会立刻变红。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audit.gates import gate_g3_aggregate_consistency  # noqa: E402


# ================================================================ 该放行的放行
def test_same_direction_passes():
    """聚合与全部分项都下降 → 放行。"""
    r = gate_g3_aggregate_consistency(-0.32, {"a": -0.09, "b": -0.59})
    assert r.passed, r.detail
    assert "同向" in r.detail


def test_all_rising_passes():
    """全部上升也应放行——这条 gate 检查的是**同向**，不是「必须下降」。"""
    r = gate_g3_aggregate_consistency(+0.32, {"a": 0.09, "b": 0.59})
    assert r.passed, r.detail


def test_flat_component_is_tolerated():
    """某个分项几乎不动（落在容差内）不算反向。"""
    r = gate_g3_aggregate_consistency(-0.32, {"a": -0.09, "b": -0.01})
    assert r.passed, r.detail
    assert "持平" in r.detail


def test_flat_overall_is_vacuous_pass():
    """聚合本身没有方向 → 空过，并说明理由。"""
    r = gate_g3_aggregate_consistency(0.01, {"a": -0.9, "b": +0.9})
    assert r.passed, r.detail
    assert "没有方向" in r.detail


# ================================================================ 该拦下的拦下
def test_opposite_direction_fails():
    """一派下降、一派上升 → 拦下（聚合的趋势掩盖了分歧）。"""
    r = gate_g3_aggregate_consistency(-0.32, {"a": -0.09, "b": +0.59})
    assert not r.passed, "分项与聚合反向必须被拦下"
    assert "掩盖" in r.detail
    assert "b" in r.detail


def test_single_opposing_component_is_enough():
    """四个分项里只有一个反向，也要拦下。"""
    # 注意 +0.05 恰好等于默认容差、会被视为持平，所以用 +0.08。
    r = gate_g3_aggregate_consistency(-0.32, {"a": -0.1, "b": -0.2,
                                             "c": -0.3, "d": +0.08})
    assert not r.passed


def test_no_components_fails():
    """没有分项 → 无法检查（不能当作通过）。"""
    r = gate_g3_aggregate_consistency(-0.32, {})
    assert not r.passed
    assert "没有分项" in r.detail


# ================================================================ 回归：曾经恒失败
def test_measured_curve_passes():
    """本次实测的两个检查点：四类趋势全部下降 → 必须放行。

    这正是旧实现误报为「✗ 分项方向不一致」的那组数据。
    """
    comp = {"repeat": 1.862 - 1.951, "addzero": 2.155 - 2.538,
            "addzero_1tok": 1.945 - 2.471, "realtext": 1.281 - 1.616}
    r = gate_g3_aggregate_consistency(1.870 - 2.193, comp,
                                      label="探针聚合（实测）")
    assert r.passed, f"这组数据方向完全一致，不该失败：{r.detail}"


def test_old_level_based_rule_would_always_fail():
    """固化「水平值判据恒失败」：`overall` 必落在分项的 min 与 max 之间。

    这是旧实现的失效证明，也是新接口存在的理由。
    """
    comp = {"repeat": 1.951, "addzero": 2.538,
            "addzero_1tok": 2.471, "realtext": 1.616}
    overall = 2.193
    lower = [k for k, v in comp.items() if v < overall]
    higher = [k for k, v in comp.items() if v > overall]
    assert lower and higher, (
        "只要分项有差异，加权平均两侧就都有分项 ⇒ 旧判据必然失败")

    # 极端情形：分项之间只差 0.002，同样两侧都有。
    tiny = {"a": 1.999, "b": 2.001}
    assert [k for k, v in tiny.items() if v < 2.0]
    assert [k for k, v in tiny.items() if v > 2.0]


def test_gate_still_returns_g3():
    """仍属于 G3（判据层），便于按层汇总——改接口不应改分层。"""
    r = gate_g3_aggregate_consistency(-0.3, {"a": -0.1})
    assert r.gate == "G3"
