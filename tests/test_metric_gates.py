"""三个新 gate 的单元测试：把本夜发现的测量学问题固化成可执行的检查。

## 守的是什么

2026-09-30 夜在推测解码上发现的三个问题，共同点是
**「把两个不同的东西当成同一个」，且都不报错、只在结论里留下隐性偏差**：

  1. 一致率 ≠ 接受率 α（跨度可达 0.8557）
  2. 对照组的水平随训练下降 → 禁止跨档比比值
  3. λ=0 不等于"关闭 MTP"（它建成模块却不训练）

它们此前只写在文档与探针脚本里 —— 而 `gate_g0_eval_disjoint` 的
注释已经指出过这个结构性风险：

> **检查散落在脚本里，就不会被当成 gate 集的一部分去维护，
> 也就不会有人问「还有哪一类没检查」。**

因此把它们提升为 gate。

## 断言的重点

每条 gate 都要测**两个方向**：该放行的放行、该拦下的拦下。
只测"拦下"会让 gate 退化成橡皮图章；只测"放行"则等于没测。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audit.gates import (  # noqa: E402
    gate_g5_control_stability,
    gate_g5_lambda_zero_is_not_off,
    gate_g5_metric_independence,
)


# ================================================================ 指标独立性
def test_metric_independence_passes_when_reported_separately():
    """分别报告一致率与 α（未声称等价）→ 放行。"""
    r = gate_g5_metric_independence(0.6549, 0.6071, claimed_equivalent=False)
    assert r.passed, r.detail
    assert "分别报告" in r.detail


def test_metric_independence_fails_when_claimed_equivalent():
    """声称「一致率印证 α」→ 拦下。

    这正是报告原先的写法，触发它是这个 gate 的存在理由。
    """
    r = gate_g5_metric_independence(0.6549, 0.6071, claimed_equivalent=True)
    assert not r.passed, "声称两者等价必须被拦下"
    assert "不是同一个量" in r.detail


def test_metric_independence_allows_large_gap():
    """两者差距大**不是**错误 —— 它们本来就不同。

    这条守的是「不要把它写成必须接近」。
    """
    r = gate_g5_metric_independence(1.00, 0.079, claimed_equivalent=False)
    assert r.passed, "差距大本身不应判失败"
    assert "本就不同" in r.detail


# ================================================================ 对照稳定性
def test_control_stability_passes_when_stable():
    """对照在各档间基本不变 → 可视为稳定基准。"""
    r = gate_g5_control_stability([0.4783, 0.4700, 0.4750], [2e6, 4e6, 8e6],
                                  crosses_budgets=True)
    assert r.passed, r.detail


def test_control_stability_fails_on_cross_budget_compare():
    """对照随训练量大幅变化 + 跨档比较 → 拦下。

    用的是本夜实测的三个值（训练越充分对照越低）。
    """
    r = gate_g5_control_stability([0.4783, 0.2800, 0.0422],
                                  [2e6, 4e6, 81e6], crosses_budgets=True)
    assert not r.passed, "跨档比较必须被拦下"
    assert "同一训练量内" in r.detail


def test_control_stability_passes_when_not_crossing():
    """同样的数据，但报告**没有**跨档比较 → 放行。

    这条是关键：数据本身没问题，问题在于怎么用。
    """
    r = gate_g5_control_stability([0.4783, 0.2800, 0.0422],
                                  [2e6, 4e6, 81e6], crosses_budgets=False)
    assert r.passed, "不跨档比较就不该拦"
    assert "未做跨档比较" in r.detail


def test_control_stability_single_budget_is_vacuous_pass():
    """只有一个训练量时不涉及跨档比较 —— 放行并说明理由。"""
    r = gate_g5_control_stability([0.4783], [2e6], crosses_budgets=True)
    assert r.passed
    assert "只有一个训练量" in r.detail


# ================================================================ λ=0 的陷阱
def test_lambda_zero_passes_without_false_claim():
    """λ=0 但没把它称为"关闭" → 放行（只是不能让 0 当基准）。"""
    r = gate_g5_lambda_zero_is_not_off(2, 0.0, claims_disabled=False)
    assert r.passed, r.detail


def test_lambda_zero_fails_when_called_disabled():
    """把 λ=0 称为"关闭 MTP" → 拦下。"""
    r = gate_g5_lambda_zero_is_not_off(2, 0.0, claims_disabled=True)
    assert not r.passed, "λ=0 不是关闭"
    assert "真正的「关闭」是 n_mtp_depths=0" in r.detail


def test_real_off_passes():
    """n_mtp_depths=0 才是真正的关闭 → 放行。"""
    r = gate_g5_lambda_zero_is_not_off(0, 0.0, claims_disabled=True)
    assert r.passed, r.detail
    assert "真正的「关闭 MTP」" in r.detail


def test_positive_lambda_passes():
    """λ>0 时深度模块正常训练 → 放行。"""
    r = gate_g5_lambda_zero_is_not_off(2, 0.1, claims_disabled=False)
    assert r.passed, r.detail


def test_all_three_gates_return_g5():
    """三条都属于 G5（协议层），便于按层汇总。"""
    rs = [
        gate_g5_metric_independence(0.6, 0.6, claimed_equivalent=False),
        gate_g5_control_stability([0.5, 0.5], [1, 2], crosses_budgets=False),
        gate_g5_lambda_zero_is_not_off(0, 0.0, claims_disabled=False),
    ]
    assert all(r.gate == "G5" for r in rs), [r.gate for r in rs]
