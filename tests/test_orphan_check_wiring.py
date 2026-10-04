"""把孤立检查收进验证链 —— 及「为什么不是所有检查都能自动跑」。

## 这个文件守的是什么

2026-10-04 发现 `audit_record_completeness.py` 的处境：

    存在、能跑、诊断写得很清楚，但**不在 CI、验收、最终检查的
    任何一条链里**。于是它每次都正确地把问题打印出来，然后没人看。

这与本项目的归档 bug 是同一个形态：

    检查一直都在，只是跑在错的位置。

那次是「跑在脚本之后」（能发现破坏、拦不住破坏）；
这次是「根本没跑」。两者都让检查等于不存在。

`check_test_coverage_gaps.py` 里曾经列过三项「可以进 CI」的建议，
它们都已执行；记录可重跑性是同处境的**第四个**。

## 为什么判据是「不得恶化」而不是「必须为零」

107 条训练记录里只有 7 条完整可重跑。根因是**训练超参从未入
`config`**（只存在于脚本 argparse 默认值里），这是历史事实。

它**补不回来**：回填推断值（「按默认值应该是 500 步」）会与
真正实测过的记录混在一起，之后再也分不清哪个是实测、哪个是推断。
那是把「可追溯性缺口」变成「可追溯性污染」——比缺口更糟。

所以判据只能是「WEAK 条数不得增加」：历史缺口如实保留，
新记录不允许再欠。这与可复现性那项（无种子脚本 ≤ 1）同款设计。
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS = _ROOT / "scripts"
_AUDIT = _SCRIPTS / "audit_record_completeness.py"


def _run(script: Path) -> str:
    r = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True, text=True, cwd=str(_ROOT),
        encoding="utf-8", errors="replace",
    )
    return (r.stdout or "") + (r.stderr or "")


# ================================================================ 脚本输出契约

class TestAuditRecordCompletenessOutput:
    """CI 用正则从输出里取数，所以输出格式是**契约**。"""

    def test_script_exists(self):
        assert _AUDIT.exists(), "审计脚本不存在"

    def test_output_has_weak_line(self):
        """CI 用 ``WEAK\\s+(\\d+)`` 取 WEAK 条数。"""
        out = _run(_AUDIT)
        m = re.search(r"WEAK\s+(\d+)", out)
        assert m, "输出里找不到 WEAK 行——CI 会解析失败"
        assert int(m.group(1)) >= 0

    def test_output_has_rerunnable_line(self):
        """CI 用「完整可重跑 N 条」取完整条数。"""
        out = _run(_AUDIT)
        m = re.search(r"完整可重跑\s+(\d+)\s+条", out)
        assert m, "输出里找不到「完整可重跑 N 条」——CI 会解析失败"

    def test_weak_count_matches_json(self):
        """打印的 WEAK 条数必须与 JSON 产物一致。

        两处数字不一致时，报告引用哪一个都可能错。
        """
        import json

        out = _run(_AUDIT)
        n_printed = int(re.search(r"WEAK\s+(\d+)", out).group(1))

        doc = json.loads(
            (_ROOT / "experiments" / "record_completeness.json")
            .read_text(encoding="utf-8"))
        n_json = sum(1 for r in doc["records"] if r["grade"] == "WEAK")
        assert n_printed == n_json, (
            f"打印 {n_printed} 条 vs JSON {n_json} 条")


# ================================================================ 「不回填」原则

class TestNoBackfillPrinciple:
    """审计脚本**只审计、不修改记录**——这条必须被守住。"""

    def test_note_states_no_backfill(self):
        import json

        doc = json.loads(
            (_ROOT / "experiments" / "record_completeness.json")
            .read_text(encoding="utf-8"))
        note = doc.get("note", "")
        assert "不回填" in note, "产物里必须写明不回填的原则"

    def test_recoverable_is_empty_for_weak(self):
        """WEAK 的定义就是「无从推断」。

        若 WEAK 里出现可恢复项，说明判据把「可推断」误判成了
        「不可推断」——那会让报告里的缺口听起来比实际严重。
        """
        import json

        doc = json.loads(
            (_ROOT / "experiments" / "record_completeness.json")
            .read_text(encoding="utf-8"))
        bad = [r["exp_id"] for r in doc["records"]
               if r["grade"] == "WEAK" and r["recoverable"]]
        assert not bad, f"WEAK 记录不该有可恢复项：{bad[:5]}"

    def test_partial_has_recoverable_hint(self):
        """PARTIAL 的定义是「能从别处补齐」，应当给出依据。"""
        import json

        doc = json.loads(
            (_ROOT / "experiments" / "record_completeness.json")
            .read_text(encoding="utf-8"))
        partial = [r for r in doc["records"] if r["grade"] == "PARTIAL"]
        if not partial:
            pytest.skip("本次没有 PARTIAL 记录")
        no_hint = [r["exp_id"] for r in partial if not r["recoverable"]]
        assert not no_hint, (
            f"PARTIAL 却没给恢复依据：{no_hint[:5]}——"
            f"那么它与 WEAK 的区别是什么？")

    def test_json_does_not_contain_inferred_config_values(self):
        """产物里**不得**出现回填的超参值。

        它只该记录缺口（缺哪些字段），不该记录「推断应该是多少」——
        后者一旦被别的脚本读走就等于污染。
        """
        import json

        doc = json.loads(
            (_ROOT / "experiments" / "record_completeness.json")
            .read_text(encoding="utf-8"))
        for r in doc["records"]:
            assert set(r) == {"exp_id", "module", "name", "grade",
                              "missing", "recoverable"}, (
                f"{r['exp_id']} 的字段集变了：{sorted(r)}——"
                f"若新增了推断值字段，就违反「不回填」原则")


# ================================================================ CI 接入

class TestWiredIntoCI:
    """脚本必须真的在链里——否则等于不存在。"""

    @pytest.fixture(scope="class")
    def ci_source(self) -> str:
        return (_SCRIPTS / "ci_local.py").read_text(encoding="utf-8")

    def test_ci_invokes_the_audit(self, ci_source):
        assert "audit_record_completeness.py" in ci_source

    def test_ci_has_a_baseline_not_a_zero_requirement(self, ci_source):
        """判据必须是基线，不是 0。

        要求「WEAK 必须为 0」会让 CI 恒红，而恒红的检查会被无视
        （与「恒报警的 gate」同一个失败模式）。
        """
        assert "WEAK_BASELINE" in ci_source, "缺少基线常量"
        m = re.search(r"WEAK_BASELINE\s*=\s*(\d+)", ci_source)
        assert m, "无法解析基线值"

    def test_baseline_matches_current_reality(self, ci_source):
        """基线必须与当前实测一致——否则判据要么恒红要么形同虚设。"""
        import json

        m = re.search(r"WEAK_BASELINE\s*=\s*(\d+)", ci_source)
        baseline = int(m.group(1))
        doc = json.loads(
            (_ROOT / "experiments" / "record_completeness.json")
            .read_text(encoding="utf-8"))
        n_weak = sum(1 for r in doc["records"] if r["grade"] == "WEAK")
        assert baseline == n_weak, (
            f"基线 {baseline} 与实测 {n_weak} 不符——"
            f"基线松动会让新欠的债不被发现")

    def test_layer_name_mentions_the_new_item(self, ci_source):
        """层名要如实反映它守什么。"""
        assert "记录可重跑性" in ci_source


# ================================================================ 孤立检查的清单

class TestOrphanedChecksInventory:
    """记住还有哪些检查**没在链里**——而不是假装已经收干净了。

    这个测试故意**不**要求「孤立脚本为零」。理由：

      1. 有些脚本是**手工审阅工具**（如 `audit_number_qualifiers.py`
         刻意只给清单、把判断留给人），它们**不该**自动跑
      2. 有些需要 GPU
      3. 真正的问题不是「有没有孤立脚本」，而是
         **「孤立脚本里的告警有没有人看」**

    所以这里只把**已知且已记录**的孤立项固定下来，
    新增孤立项时要显式更新这张表——那就等于承认了它。
    """

    #: 已确认「手工用」或「需要 GPU」，不进 CI 是**有意**的
    INTENTIONALLY_MANUAL = {
        "audit_failure_modes.py",
        "audit_number_qualifiers.py",
        "audit_perf_protocol_from_reports.py",
        "audit_trivial_solutions.py",
        "audit_inference_pattern.py",
        "audit_measurement_hygiene.py",
    }

    def test_intentionally_manual_set_is_documented(self):
        """这些脚本的存在理由必须写在源码里，而不是只在这里断言。"""
        src = (_SCRIPTS / "check_test_coverage_gaps.py").read_text(
            encoding="utf-8")
        assert "手工" in src or "人工" in src, (
            "check_test_coverage_gaps.py 应说明哪些检查是手工用的")

    def test_audit_is_not_in_the_manual_set(self):
        """记录完整性审计**不**属于「手工用」——它已进 CI。"""
        assert "audit_record_completeness.py" not in self.INTENTIONALLY_MANUAL
