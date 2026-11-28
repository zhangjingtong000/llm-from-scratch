"""pytest 配置：公开版裁剪后的可选依赖处理。

公开仓库不包含内部目录（`scripts/` 的一次性实验脚本、`experiments/`
的 tokenizer 与运行产物）。部分测试直接 import 或读取这些目录，
缺了它们会在 collection 阶段报错，让整个套件跑不起来。

这里做条件忽略：目录不存在时跳过对应测试文件，恢复目录后自动重新生效。
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

collect_ignore: list[str] = []

# scripts/ 是内部一次性实验脚本，公开版不发布。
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
# 于是「跑过一次 `python -m src.cli info`」就会让目录出现。若按目录判断，
# 跳过会静默失效，随后 test_target_shift 在 collection 后因缺 tokenizer
# 直接 FileNotFoundError —— 而用户只是跑了一下项目体检。
if not (ROOT / "experiments" / "tokenizers" / "vocab-32k.json").exists():
    collect_ignore.append("test_target_shift.py")


def pytest_report_header(config) -> list[str]:
    if collect_ignore:
        return [
            "公开版裁剪：已跳过依赖内部目录的 "
            f"{len(collect_ignore)} 个测试文件（{', '.join(collect_ignore)}）"
        ]
    return []
