"""静默失效注入实验：把「我们的验证有效吗」变成数字。

## 这个实验回答什么

项目的 23 条静默失效记录都是**回顾性**的——它们说明「我们曾经错过什么」，
但不能说明「我们现在能抓住什么」。后者的答案只能由注入实验给出：
把已知失效重新注入，测量现行 gate 的检出率。

## 三个不能省的环节

**一、Silence Gate 必须先过。**

注入要先通过静默性验证才计入分母（见 `src/audit/injections.py` 的说明）。
不满足的注入单独归档、不计入静默检出率——否则检出率会被
大量廉价易检的 bug 抬到虚高，而**这本身就是一次元层面的静默失效**。

**二、必须同时测假警报率。**

对**参照实现**（未注入）跑同一套 gate。如果 gate 在正确实现上
也报警，那它给出的是噪声而不是检出。检出率与假警报率必须成对报告。

**三、必须报告「唯一捕获数」。**

表 C 里最有信息量的一列。它同时找出一共只有它抓得住那些注入的
**不可删除的 gate**，以及唯一捕获数为 0 的**橡皮图章**。

## 指标定义

| 指标 | 定义 |
| --- | --- |
| 检出率 D | 被至少一个 gate 捕获的静默注入数 / 静默注入数 |
| 捕获数 | 某 gate 在全部注入上报出的次数 |
| **唯一捕获数** | 某 gate **单独**捕获的注入数（去掉它就漏检） |
| 假警报率 F | 对参照实现跑同一 gate 时的报警比例 |
| 检出等级 | D0 漏检 / D2 被自动 gate 捕获 / D5 捕获且固化为回归测试 |

## 一个必须承认的局限

本实验的注入多数是**数据层/对象层**的，不是端到端训练级的
（理由：为每个注入跑完整训练不可行）。它验证的是 gate 的**判别力**，
不能替代训练级注入。`I6` 的注入更是构造的计数变化量，
而非端到端跑坏 BPE——这一点在报告里必须明写。

用法::

    llm audit                                  # 全部注入，结果写 runs/audit.json
    llm audit --only I1,I4,I5                  # 只跑指定注入
    llm audit --report runs/audit_report.md    # 同时渲染 markdown 报告

也可以不经 `llm`，直接跑脚本::

    python src/run_injection_experiment.py
    python src/run_injection_experiment.py --only I1,I4,I5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR.parent / "src"))

from audit.gates import GATE_DESCRIPTIONS, GateResult  # noqa: E402
from audit.injections import (  # noqa: E402
    BUILDERS,
    RECHECK_CHECKS,
    RECHECK_CHECKS_ROUND2,
    build_all,
)
from experiment import ExperimentStore  # noqa: E402
from paths import REPORTS_DIR, ROOT  # noqa: E402


def assert_not_archive(path: Path) -> None:
    """守卫：报告**不得**写进 `reports/archive/`。

    ## 为什么需要一道硬守卫

    归档目录（若存在）放的是冻结的历史原件，有逐字节校验。

    这个脚本原先固定重写归档目录下的那份报告，
    于是每跑一次就破坏一次归档——**而校验一直都在**，
    只是它跑在脚本之后：校验能发现破坏，却拦不住破坏。

    「默认不写报告」降低了概率，但拦不住显式传
    `--report reports/archive/xxx.md`。所以这里直接拒绝。
    """
    arch = (REPORTS_DIR / "archive").resolve()
    try:
        Path(path).resolve().relative_to(arch)
    except ValueError:
        return
    raise SystemExit(
        f"拒绝把报告写进归档目录：{path}\n"
        f"归档是冻结的历史原件，请换一个路径（例如 runs/audit_report.md）。"
    )


def render_markdown(d: dict) -> str:
    """生成中文报告。

    报告是**纯函数输出**：同样的结果字典渲染出逐字节相同的 markdown。
    这样它可以被差别比对（diff），也就能被当作回归基线——
    结果变了报告才该变，报告变了必须能指出是哪一格变了。
    """
    A = d["aggregate"]
    L = [
        "# 静默失效注入实验：验证能力的量化",
        "",
        "<!-- doc-status -->",
        "",
        "> 🟢 **文档状态：current** ｜ 类别：审计",
        f"> 检出率 {A['detection_rate']:.1%}"
        f"（{A['n_detected']}/{A['n_silent']} 个静默注入被检出）、"
        f"假警报率 {A['false_alarm_rate']:.1%}",
        "",
        "> 本文件由 `src/run_injection_experiment.py` 自动生成，请勿手工编辑。",
        "> 数据：`runs/audit.json`（默认输出路径）。",
        "> 配套：`src/audit/gates.py`（检测器）、`src/audit/injections.py`（注入算子）。",
        "",
        "---",
        "",
        "## 〇、结论摘要",
        "",
        f"- 注入总数 **{A['n_injections']}**，其中通过 Silence Gate 的静默注入 "
        f"**{A['n_silent']}** 个（非静默 {A['n_non_silent']} 个，单独归档不计入分母）",
        f"- **检出率 D = {A['detection_rate']:.1%}**"
        f"（{A['n_detected']} / {A['n_silent']} 被至少一个 gate 捕获）",
        f"- 假警报率 F = {A['false_alarm_rate']:.1%}"
        f"（{A['n_false_alarms']} / {A['n_gate_checks']} 次检查）",
        f"- gate 共 {len(GATE_DESCRIPTIONS)} 层、{A['n_gate_checks']} 条断言，"
        f"实际被触发 {A['n_gates_triggered']} 条",
        "",
        "**读法**：检出率高说明 gate 有判别力；假警报率必须同时看——",
        "一个对所有输入都报警的 gate 检出率是 100%，价值是 0。",
        "",
        "---",
        "",
        "## 一、注入登记表",
        "",
        "| ID | 层 | 机制 | 标题 | 静默 | 捕获它的 gate | 未检出会污染 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in d["rows"]:
        mech = "/".join(r["mechanism"]) or "—"
        caught = "、".join(r["caught_by"]) if r["caught_by"] else "**全部漏检**"
        claims = r["claims"]
        if len(claims) > 34:
            claims = claims[:32] + "…"
        silent = "是" if r["is_silent"] else "否（立即报错）"
        L.append(f"| {r['id']} | {r['layer']} | {mech} | {r['title']} | "
                 f"{silent} | {caught} | {claims} |")

    L += [
        "",
        "---",
        "",
        "## 二、检出矩阵（注入 × gate）",
        "",
        "单元格含义：**捕获** = 该 gate 报出异常；`·` = 未报出（漏检）。",
        "",
    ]
    gate_names = d["gate_names"]
    header = "| 注入 \\ Gate | " + " | ".join(
        g.split(".")[0] for g in gate_names) + " |"
    L.append(header)
    L.append("| --- | " + " | ".join("---:" for _ in gate_names) + " |")
    for r in d["rows"]:
        cells = []
        for g in gate_names:
            st = r["check_results"].get(g)
            if st is None:
                cells.append("—")
            elif st["caught"]:
                cells.append("**捕获**")
            else:
                cells.append("·")
        L.append(f"| {r['id']} {r['title'][:16]} | " + " | ".join(cells) + " |")

    L += [
        "",
        "> `—` 表示该注入没有配这条 gate（不是漏检）。",
        "",
        "---",
        "",
        "## 三、gate 效率表",
        "",
        "**「唯一捕获数」是这里最有信息量的一列**：",
        "",
        "- 唯一捕获数 > 0 的 gate 是**不可删除的**——去掉它就漏检",
        "- 唯一捕获数 = 0 的 gate 是候选的**橡皮图章**：它从未单独起到作用",
        "  （这不必然意味着它无用，也可能是它的职责被别的 gate 覆盖了，",
        "  或它防的是**回归**而非当前这批注入）",
        "",
        "| Gate | 名称 | 捕获数 | **唯一捕获数** | 假警报 | 检出的注入 |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for g in gate_names:
        s = d["gate_stats"][g]
        L.append(
            f"| {g.split('.')[0]} | {s['gate']} {s['description']} | "
            f"{s['n_caught']} | **{s['n_unique']}** | {s['n_false_alarms']} | "
            f"{'、'.join(s['caught_injections']) or '—'} |"
        )

    L += [
        "",
        "---",
        "",
        "## 四、逐条证据",
        "",
    ]
    for r in d["rows"]:
        L.append(f"### {r['id']}　{r['title']}")
        L.append("")
        L.append(f"- **层 / 机制**：{r['layer']} / {'、'.join(r['mechanism']) or '—'}")
        L.append(f"- **未检出会污染**：{r['claims']}")
        if r["note"]:
            L.append(f"- **实测**：{r['note']}")
        L.append(f"- **Silence Gate**：{'全部通过' if r['is_silent'] else '未通过（非静默）'}")
        for k, v in r["silence"].items():
            if k.startswith("_"):
                L.append(f"  - 说明：{v}")
            else:
                L.append(f"  - {k}: {'✓' if v else '✗'}")
        L.append("- **gate 结果**：")
        for g, st in r["check_results"].items():
            mark = "捕获" if st["caught"] else "未报出"
            L.append(f"  - `{g}` **{mark}**：{st['detail']}")
        L.append("")

    L += [
        "---",
        "",
        "## 五、已知局限",
        "",
        "1. **注入多为数据层/对象层，非端到端训练级。**",
        "   它验证的是 gate 的判别力，不能替代训练级注入。",
        "2. **`I6` 的注入是构造的计数变化量**，不是端到端跑坏 BPE；",
        "   参照侧同时跑了真实的小规模 BPE 训练以验证 gate 不误报。",
        "3. **注入者不盲。** 注入与评审由同一方完成，检出率可能偏高。",
        "   缓解方式是盲化评审：只给产物与指标，不给注入清单。",
        "4. **已知失效与未知变异的检出率不同，后者才是真实覆盖。**",
        "   前 10 个注入来自项目自己的历史缺陷（**复现组**，10/10 检出）。",
        "   盲测**第一轮** 4 个（I11–I14）当时给出 1/4，暴露的三个空白已补",
        "   （见 `gates.py` 的「盲测后补的 gate」，复检 3/3 有效）——",
        "   **所以第一轮已经不再是未知变异，它的 1/4 只作历史记录。**",
        "   盲测**第二轮** 8 个（I15–I22）是为此重新设计的：",
        "   其中 I20 是**对照组**（落在 `G2.supervision_coverage` 职责内，已检出，",
        "   用来证明注入构造有效），其余 7 个全部漏检",
        "   ⇒ **当前 25 条 gate 只覆盖 8 个新形态中的 1 个**。",
        "   这一组的 1/8 才是当前覆盖估计。",
        "   三组数字必须**分开报**，合成一个就等于用「照答案写检查」冒充「检查有效」。",
        "5. **假警报率只在 22 个参照实现上估计**，样本量仍小。",
        "6. **注入框架自身出过一次静默失效**（记为 SF-25）：",
        "   `except Exception` 曾把「检查器抛异常」记成「检查通过」，",
        "   于是 I11 被误判为漏检。已修：异常现在记为未通过。",
        "   这件事的教训是——**检出率这个数字本身也需要被审计**。",
        "",
        "---",
        "",
        "## 六、复现",
        "",
        "```bash",
        "llm audit                        # 全部注入，写到 runs/audit.json",
        "llm audit --only I1,I4,I5,I9     # 只跑指定注入",
        "llm audit --report runs/audit_report.md   # 同时渲染本报告",
        "```",
        "",
    ]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description="静默失效注入实验")
    ap.add_argument("--only", default="", help="逗号分隔的注入 ID，默认全部")
    ap.add_argument("--out", default="runs/audit.json",
                    help="结果 json 输出路径（默认 runs/audit.json）")
    ap.add_argument("--no-record", action="store_true",
                    help="不写实验记录（默认写 experiments/ 下的实验库）")
    ap.add_argument("--report", default="",
                    help="把 markdown 报告写到该路径；"
                         "默认只打印摘要，不写报告文件")
    args = ap.parse_args()

    only = [x.strip() for x in args.only.split(",") if x.strip()] or None

    # ---- 非法 ID 必须在**跑之前**报错
    #
    # 原实现把 `--only` 当过滤器用：拼错的 ID 谁都不匹配，于是构造出 0 个注入，
    # 汇总打印「注入总数 0、检出率 0.0% (0/0)」并 exit 0 ——
    # 一个失败的调用看起来像一次成功的空实验。这正是本脚本要审计的那类静默失效。
    if only is not None:
        known = [key for key, _ in BUILDERS]
        unknown = [x for x in only if x not in known]
        if unknown:
            print(f"未知注入 ID: {', '.join(unknown)}", file=sys.stderr)
            print(f"可用 ID: {', '.join(known)}", file=sys.stderr)
            return 2

    print("=" * 96)
    print("静默失效注入实验")
    print("=" * 96)

    t0 = time.perf_counter()
    injections = build_all(only)
    print(f"构造 {len(injections)} 个注入，耗时 {time.perf_counter()-t0:.1f}s")
    print()

    rows: list[dict] = []
    gate_names: list[str] = []
    gate_stats: dict[str, dict] = {}
    n_reference_checks = 0
    n_false_alarms = 0

    for inj in injections:
        # ---- 参照侧：假警报检测
        ref_results: list[GateResult] = []
        for name, fn in inj.checks:
            if name not in gate_names:
                gate_names.append(name)
            try:
                ref_results.append(fn(inj.reference, inj.reference))
            except Exception as exc:  # noqa: BLE001
                # 检查器异常必须记为「未通过」，不能记为通过。
                # 原实现记成 passed=True，于是「检查器崩溃」被显示为
                # 「检查通过」——这是注入框架自身的一次静默失效：
                # 唯一症状是检出率偏低，而低检出率很容易被解释成
                # 「这个注入确实难抓」。实测就是这样漏掉了 I11。
                ref_results.append(GateResult(
                    name.split(".")[0], name, False,
                    f"**检查器异常**（参照侧，需修 gate）: {exc!r}"))
        # ---- 注入侧：检出检测
        inj_results: list[GateResult] = []
        for name, fn in inj.checks:
            try:
                inj_results.append(fn(inj.reference, inj.injected))
            except Exception as exc:  # noqa: BLE001
                inj_results.append(GateResult(
                    name.split(".")[0], name, False,
                    f"**检查器异常**（注入侧，按捕获计）: {exc!r}"))

        check_results = {}
        caught_by = []
        for name, rr, ir in zip([n for n, _ in inj.checks], ref_results, inj_results):
            check_results[name] = {
                "caught": not ir.passed,
                "detail": ir.detail,
                "reference_passed": rr.passed,
                "reference_detail": rr.detail,
            }
            if not ir.passed:
                caught_by.append(name)
            if not rr.passed:
                n_false_alarms += 1
            n_reference_checks += 1

            st = gate_stats.setdefault(name, {
                "gate": GATE_DESCRIPTIONS.get(name.split(".")[0], ""),
                "description": name.split(".", 1)[1] if "." in name else name,
                "n_caught": 0, "n_unique": 0, "n_false_alarms": 0,
                "caught_injections": [],
            })
            if not ir.passed:
                st["n_caught"] += 1
                st["caught_injections"].append(inj.id)
            if not rr.passed:
                st["n_false_alarms"] += 1

        rows.append({
            "id": inj.id,
            "layer": inj.layer,
            "mechanism": inj.mechanism,
            "title": inj.title,
            "claims": inj.claims,
            "note": inj.note,
            "is_silent": inj.is_silent,
            "silence": inj.silence,
            "caught_by": caught_by,
            "detected": bool(caught_by),
            "check_results": check_results,
        })

        status = "检出" if caught_by else "**漏检**"
        print(f"  {inj.id:<4} {inj.title[:34]:<36} "
              f"[{inj.layer}/{'/'.join(inj.mechanism) or '-':<8}] {status}"
              + (f"  by {', '.join(caught_by)}" if caught_by else ""))

    # ---- 唯一捕获数
    for name, st in gate_stats.items():
        uniq = 0
        for r in rows:
            if r["caught_by"] == [name]:
                uniq += 1
        st["n_unique"] = uniq

    # ---- 补 gate 后的复检
    #
    # 这一节回答的是**另一个问题**：盲测暴露的空白，补的 gate 有没有效？
    #
    # 它与上面的检出率**必须分开报**。补 gate 之后的「全中」不是
    # 「检出率提高了」，而是「照着答案写检查」——把两者合成一个数字，
    # 就等于用后者冒充前者。
    #
    # 两轮各报各的，因为它们是两次独立的「发现空白 → 补」循环。
    recheck: dict[str, dict] = {}
    for round_name, table in (
        ("第一轮", RECHECK_CHECKS),
        ("第二轮", RECHECK_CHECKS_ROUND2),
    ):
        by_id = {i.id: i for i in injections}
        details = []
        for iid, checks in sorted(table.items()):
            inj = by_id.get(iid)
            if inj is None:
                details.append({"id": iid, "caught": None,
                                "detail": "该注入不在本次运行集合内"})
                continue
            caught = False
            why = []
            for name, fn in checks:
                try:
                    rr = fn(inj.reference, inj.reference)
                    ir = fn(inj.reference, inj.injected)
                except Exception as exc:  # noqa: BLE001
                    why.append(f"{name}: 检查器异常 {exc!r}")
                    continue
                if not ir.passed:
                    caught = True
                if not rr.passed:
                    why.append(f"{name}: **参照侧误报** {rr.detail}")
            details.append({
                "id": iid, "caught": caught,
                "detail": "；".join(why) if why else "参照侧通过、注入侧捕获",
            })
        n_caught = sum(1 for d in details if d["caught"])
        recheck[round_name] = {
            "n": len(details), "n_caught": n_caught,
            "rate": n_caught / max(len(details), 1),
            "details": details,
        }

    silent_rows = [r for r in rows if r["is_silent"]]
    detected = [r for r in silent_rows if r["detected"]]
    aggregate = {
        "n_injections": len(rows),
        "n_silent": len(silent_rows),
        "n_non_silent": len(rows) - len(silent_rows),
        "n_detected": len(detected),
        "detection_rate": len(detected) / max(len(silent_rows), 1),
        "n_gate_checks": n_reference_checks,
        "n_false_alarms": n_false_alarms,
        "false_alarm_rate": n_false_alarms / max(n_reference_checks, 1),
        "n_gates_triggered": sum(1 for s in gate_stats.values() if s["n_caught"] > 0),
    }

    payload = {
        "aggregate": aggregate,
        "gate_names": gate_names,
        "gate_stats": gate_stats,
        "rows": rows,
        "recheck": recheck,
    }

    print()
    print("=" * 96)
    print("汇总")
    print("=" * 96)
    print(f"  注入总数      : {aggregate['n_injections']}")
    print(f"  静默注入      : {aggregate['n_silent']} "
          f"（非静默 {aggregate['n_non_silent']}）")
    print(f"  检出率 D      : {aggregate['detection_rate']:.1%} "
          f"({aggregate['n_detected']}/{aggregate['n_silent']})")
    print(f"  假警报率 F    : {aggregate['false_alarm_rate']:.1%} "
          f"({aggregate['n_false_alarms']}/{aggregate['n_gate_checks']})")
    print()
    print(f"  {'Gate':<28} {'捕获':>5} {'唯一':>5} {'假警报':>6}  检出的注入")
    print("  " + "-" * 86)
    for name in gate_names:
        s = gate_stats[name]
        print(f"  {name:<28} {s['n_caught']:>5} {s['n_unique']:>5} "
              f"{s['n_false_alarms']:>6}  "
              f"{'、'.join(s['caught_injections']) or '—'}")

    # ---- 补 gate 后的复检（与检出率分开报）
    print()
    print("  补 gate 后的复检（**不是检出率**：空白已填，测的是记忆）")
    print("  " + "-" * 86)
    for round_name, rc in recheck.items():
        print(f"  {round_name}  {rc['n_caught']}/{rc['n']} = {rc['rate']:.1%}")
        for d in rc["details"]:
            mark = "捕获" if d["caught"] else ("—" if d["caught"] is None else "漏检")
            print(f"      {d['id']:<5}{mark:<6}{d['detail']}")

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n结果: {out}")

    # ## 不能写进 archive/（2026-10-04 修）
    #
    # 原先这里固定重写归档目录下的报告文件。
    # 但归档的 91 份是**冻结的历史原件**，有逐字节校验
    # （归档完整性校验的 A4 项：须与归档原件逐字节一致）。
    #
    # 于是每跑一次这个脚本就**破坏一次归档完整性**——
    # 2026-10-04 实跑时被 A4 抓到（1 份内容有差异）。
    #
    # 这是两条原则打架：「报告跟随最新结果」vs「归档一字不改」。
    # 后者是硬约束（归档的价值就在于它是当时的样子），所以改成：
    # **默认不写报告文件**；需要新的渲染时显式传 `--report <路径>`，
    # 写到 archive/ 之外。归档那份保持冻结。
    md_path: Path | None = None
    if args.report:
        md_path = Path(args.report)
        if not md_path.is_absolute():
            md_path = ROOT / md_path
        assert_not_archive(md_path)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown(payload), encoding="utf-8")
        print(f"报告: {md_path}")
    else:
        print("报告: （未写文件——归档里那份是冻结快照；"
              "需要渲染请传 --report <路径>）")

    if not args.no_record:
        store = ExperimentStore()
        exp = store.start(
            module="silent-failure",
            name="injection-experiment",
            hypothesis=(
                "把已知静默失效重新注入后，现行 gate 能捕获其中大部分；"
                "检出率与假警报率必须成对报告，且每条 gate 都应有唯一捕获数"
            ),
            config={
                "n_injections": aggregate["n_injections"],
                "only": only or "all",
            },
            tags=["silent-failure", "injection", "mutation-testing"],
        )
        exp.record(
            n_injections=float(aggregate["n_injections"]),
            n_silent=float(aggregate["n_silent"]),
            detection_rate=float(aggregate["detection_rate"]),
            false_alarm_rate=float(aggregate["false_alarm_rate"]),
            n_gate_checks=float(aggregate["n_gate_checks"]),
            n_gates_triggered=float(aggregate["n_gates_triggered"]),
            elapsed_sec=float(time.perf_counter() - t0),
        )
        for name, s in gate_stats.items():
            key = name.replace(".", "_")
            exp.record(**{
                f"caught_{key}": float(s["n_caught"]),
                f"unique_{key}": float(s["n_unique"]),
                f"falsealarm_{key}": float(s["n_false_alarms"]),
            })
        exp.artifact("json", str(out))
        if md_path is not None:
            exp.artifact("report", str(md_path))
        exp.conclude(
            f"{aggregate['n_silent']} 个静默注入中检出 {aggregate['n_detected']} 个"
            f"（{aggregate['detection_rate']:.1%}），"
            f"假警报率 {aggregate['false_alarm_rate']:.1%}。"
        )
        exp.finish()
        store.save(exp)
        print(f"实验记录: {exp.exp_id}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
