"""盲测第二轮（I15–I22）的设计约束。

## 守的是什么

盲测组的**全部价值**来自一条纪律：

    只用现有 gate 去抓，**不为盲测变异写 gate**。

一旦有人顺手给新变异补一条 gate，检出率就变成 100%，
而那个数字不再包含任何信息——它测的是「照答案写检查」，
不是「检查有效」。

这条纪律此前只写在注释里，而注释拦不住任何人。
所以这里把它变成可执行断言。

## 另一件事：对照组

第二轮里 `I20` 是**对照组**——它落在 `gate_g2_supervision_coverage`
的职责内，现有 gate 应该抓得到。它的用途是证明**注入构造本身有效**：
若连它都漏检，说明是注入写得不对，而不是 gate 集有空白。

没有这个对照，一个「0/8」无法区分「真的没覆盖」和「注入是假的」。
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "scripts"))

import pytest  # noqa: E402

from audit.injections import (  # noqa: E402
    BLIND_IDS,
    BLIND_IDS_ROUND2,
    build_all,
)
from paths import REPORTS_DIR  # noqa: E402
from run_injection_experiment import assert_not_archive  # noqa: E402

ROUND2 = sorted(BLIND_IDS_ROUND2, key=lambda s: int(s[1:]))
CONTROL = "I20"          # 唯一的对照组：允许配 gate


def test_round2_has_eight_members():
    """第二轮固定 8 个——数字变了要同步 CI 与报告里的 1/8。"""
    assert len(BLIND_IDS_ROUND2) == 8, ROUND2


def test_rounds_are_disjoint():
    """两轮 ID 不能重叠。

    重叠会让「第一轮 1/4」与「第二轮 1/8」把同一个变异算两次。
    """
    assert not (BLIND_IDS & BLIND_IDS_ROUND2)


def test_no_gate_written_for_blind_variants():
    """**纪律检查**：除对照组外，盲测变异不得配 gate。

    这是整个盲测机制的前提。若这条失败，说明有人给盲测变异补了 gate
    ——那么「盲测检出率」就不再是覆盖估计，而是自我实现的预言。
    真补了 gate 的正确做法是：把它移出 `BLIND_IDS_ROUND2` 并单独报。
    """
    built = {inj.id: inj for inj in build_all(ROUND2)}
    offenders = [i for i in ROUND2 if i != CONTROL and built[i].checks]
    assert not offenders, (
        f"这些盲测变异配了 gate：{offenders}。"
        f"盲测组只能用手上已有的 gate 去抓。"
    )


def test_control_variant_has_a_gate():
    """对照组必须配 gate——它的用途就是证明注入构造可被判定。"""
    built = {inj.id: inj for inj in build_all([CONTROL])}
    assert built[CONTROL].checks, "对照组没有 gate，无法验证注入构造"


def test_all_round2_are_marked_silent():
    """8 个变异都必须声明静默，且写清「污染什么」与「空白在哪」。

    不静默的注入要单独归档、**不计入静默检出率的分母**，
    所以 `no_exception` 是必填项而不是装饰。
    """
    built = {inj.id: inj for inj in build_all(ROUND2)}
    for i in ROUND2:
        assert built[i].silence.get("no_exception") is True, i
        assert built[i].claims, f"{i} 没写「未检出会污染什么」"
        assert built[i].note, f"{i} 没写暴露的空白"


def test_round2_spans_multiple_layers_and_mechanisms():
    """8 个变异应覆盖多个层与机制，否则「覆盖率」只探了一个角落。

    实测分布：L1/L2/L3/L4/L5 共 5 层，B2/B5/B6/B8 共 4 种机制。
    """
    built = list(build_all(ROUND2))
    layers = {inj.layer for inj in built}
    mechs = {m for inj in built for m in inj.mechanism}
    assert len(layers) >= 5, layers
    assert len(mechs) >= 4, mechs


# ================================================================ 归档守卫
def test_refuses_to_write_report_into_archive():
    """把报告写进 `reports/archive/` 必须被拒绝。

    ## 回归测试的由来

    这个脚本原先**固定**重写 `archive/静默失效注入实验.md`，
    于是每跑一次就破坏一次归档完整性——而检查一直都在
    （`verify_archive_integrity.py` 的 A4），只是它跑在脚本**之后**：
    **能发现破坏，却拦不住破坏**。

    2026-10-04 实跑时被 A4 抓到（1 份内容有差异，129 行改动）。
    现在由一道前置守卫拦截，这条测试守住它。
    """
    with pytest.raises(SystemExit):
        assert_not_archive(REPORTS_DIR / "archive" / "静默失效注入实验.md")


def test_allows_report_outside_archive():
    """归档之外的路径必须放行——守卫不能误伤正常用法。"""
    assert_not_archive(REPORTS_DIR / "静默失效注入实验.md")
    assert_not_archive(_ROOT / "experiments" / "injection_report.md")
