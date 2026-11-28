"""pytest 配置：可选目录缺失时的条件忽略。

本仓库有 7 个测试文件依赖**未随公开版发布**的目录与产物：
`scripts/`（一次性实验脚本）与 `experiments/tokenizers/vocab-32k.json`
（开发期 tokenizer）。缺了它们，这些文件在 collection 阶段就会
ImportError / FileNotFoundError，拖垮整个套件。

这里做条件忽略：目标不存在时跳过对应测试文件，恢复目录后自动重新生效。

**跳过必须是可见的。** 静默跳过的测试与通过的测试在输出里长得一样，
于是「300 全过」可能掩盖「7 个文件压根没跑」——这正是本仓库反复讲的
静默失效。所以被忽略的清单在两处打印：

  - `pytest_report_header`：头部（`pyproject.toml` 不能带 `--no-header`）
  - `pytest_terminal_summary`：末尾（即使有人加了 `--no-header` 也看得到）
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

collect_ignore: list[str] = []

# scripts/ 是一次性实验脚本目录，公开版不发布。
if not (ROOT / "scripts").is_dir():
    collect_ignore += [
        "test_chain_connectivity.py",
        "test_injection_round2.py",
        "test_mutation_harness.py",
        "test_orphan_check_wiring.py",
        "test_paired_test.py",
        "test_scripts_utils.py",
    ]

# experiments/ 是运行产物（tokenizer 等），公开版不发布。
#
# 注意这里判断的是**具体产物文件**，不是目录是否存在：
# `ExperimentStore.__init__` 会 `mkdir(exist_ok=True)` 建出 experiments/，
# 于是「跑过一次 `llm info`」就会让目录出现。若按目录判断，
# 跳过会静默失效，随后 test_target_shift 在 collection 后因缺 tokenizer
# 直接 FileNotFoundError —— 而用户只是跑了一下项目体检。
if not (ROOT / "experiments" / "tokenizers" / "vocab-32k.json").exists():
    collect_ignore.append("test_target_shift.py")


def _skip_notice() -> str:
    return (
        "公开版裁剪：已跳过依赖可选目录的 "
        f"{len(collect_ignore)} 个测试文件"
        f"（{', '.join(collect_ignore)}）"
    )


def pytest_report_header(config) -> list[str]:
    """头部打印（`-q` 保留，`--no-header` 会屏蔽本函数）。"""
    if collect_ignore:
        return [_skip_notice()]
    return []


def pytest_terminal_summary(terminalreporter, exitstatus, config) -> None:
    """末尾兜底打印：即使头部被 `--no-header` 屏蔽，这段仍在。"""
    if not collect_ignore:
        return
    terminalreporter.write_sep("-", "跳过的测试文件（可选目录缺失）")
    terminalreporter.write_line(_skip_notice())
    terminalreporter.write_line(
        "把 `scripts/` 与 `experiments/tokenizers/vocab-32k.json` 放回来，"
        "这些文件会自动重新收集。"
    )
