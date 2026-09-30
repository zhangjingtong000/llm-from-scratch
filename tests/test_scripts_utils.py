"""scripts/ 下共享工具模块的单元测试。

## 为什么需要

`scripts/` 下有三个被多个实验脚本依赖的共享模块，但**此前都没有测试**，
且 `tests/` 里完全没引用它们：

  - `paths.py`          路径常量（所有脚本的第一行依赖）
  - `artifact_guard.py` 防产物被更少数据覆盖（为修一次真实事故而加）
  - `live_output.py`    行缓冲 + 启动标记（为修"日志看不到"而加）

**风险的具体形态**：

  1. `artifact_guard` 的判定规则带一条**必要的豁免**
     （"请求数只有 1 时允许覆盖"）。若有人改坏了这条豁免，
     所有单变体实验都会开始静默拒写 —— 而那看起来像"脚本没输出"，
     不是像"guard 有 bug"。
  2. `live_output` 依赖 `stream.reconfigure`，而它在被重定向、
     被 pytest 捕获、被替换成自定义对象时行为不同。没有测试就
     只能靠"跑一次看看"。
  3. `paths` 是**所有脚本的第一行依赖**，路径错会让每个脚本都报
     同一个含糊的错误。

## 断言什么

`artifact_guard` 的三条边界（这是它存在的全部意义）：

    A. 已有 3 条 + 请求 2 + 只写 1  → **拒绝**（防覆盖）
    B. 已有 3 条 + 请求 1 + 写 1    → **放行**（用户显式要的小规模）
    C. 已有 3 条 + 请求 3 + 写 3    → **放行**（正常覆盖）

外加：文件不存在时正常写、损坏的 JSON 不阻塞、父目录自动创建。

`live_output` 断言：调用后不抛异常、启动行被打印、
且**不改变已有输出**（它只是可见性优化，不该有副作用）。

`paths` 断言：关键路径存在且指向仓库内。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from artifact_guard import count_items, safe_write_json  # noqa: E402
from live_output import enable_live_output  # noqa: E402


# ================================================================ artifact_guard
def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _rows(path: Path) -> int:
    return len(json.loads(path.read_text(encoding="utf-8"))["rows"])


def test_count_items_handles_known_fields():
    """能数出 rows / results / points / records / trajectory。"""
    assert count_items({"rows": [1, 2]}) == 2
    assert count_items({"results": [1]}) == 1
    assert count_items({"points": []}) == 0
    assert count_items({"records": [1, 2, 3]}) == 3
    assert count_items({"trajectory": [1, 2]}) == 2


def test_count_items_returns_none_when_unknown():
    """数不出来时返回 None —— 而不是 0。

    这个区分很重要：0 会被当成"已有 0 条"，从而放行一切覆盖。
    """
    assert count_items({"foo": 1}) is None
    assert count_items({}) is None
    assert count_items("not a dict") is None
    assert count_items(None) is None
    assert count_items({"rows": "not a list"}) is None


def test_guard_rejects_fewer_items(tmp_path):
    """边界 A：已有 3 条、请求 2、只写 1 → 拒绝。"""
    p = tmp_path / "out.json"
    _write(p, {"rows": [{}, {}, {}]})
    wrote = safe_write_json(p, {"rows": [{}]}, requested=2)
    assert wrote is False, "必须拒绝写入"
    assert _rows(p) == 3, "原文件不能被改动"


def test_guard_allows_smaller_when_fully_requested(tmp_path):
    """边界 B：已有 3 条、请求 1、写 1 → 放行。

    **这条豁免是必要的**：用户显式要求只跑 1 个变体时，
    写 1 行是正确的，不该被当成覆盖事故拦下。
    """
    p = tmp_path / "out.json"
    _write(p, {"rows": [{}, {}, {}]})
    wrote = safe_write_json(p, {"rows": [{}]}, requested=1)
    assert wrote is True, "用户显式要求的小规模应当放行"
    assert _rows(p) == 1


def test_guard_allows_equal_items(tmp_path):
    """边界 C：已有 3 条、请求 3、写 3 → 放行（正常覆盖）。"""
    p = tmp_path / "out.json"
    _write(p, {"rows": [{}, {}, {}]})
    wrote = safe_write_json(p, {"rows": [{}, {}, {}]}, requested=3)
    assert wrote is True
    assert _rows(p) == 3


def test_guard_allows_more_items(tmp_path):
    """条目变多永远放行（那是补数据，不是丢数据）。"""
    p = tmp_path / "out.json"
    _write(p, {"rows": [{}]})
    assert safe_write_json(p, {"rows": [{}, {}]}, requested=2) is True
    assert _rows(p) == 2


def test_guard_writes_when_file_missing(tmp_path):
    """文件不存在时正常写。"""
    p = tmp_path / "sub" / "new.json"
    assert safe_write_json(p, {"rows": [{}]}, requested=1) is True
    assert p.exists(), "父目录应当被自动创建"
    assert _rows(p) == 1


def test_guard_without_requested_only_blocks_strictly_fewer(tmp_path):
    """未给 requested 时，只在已有条目**严格更多**时拦。"""
    p = tmp_path / "out.json"
    _write(p, {"rows": [{}, {}]})
    assert safe_write_json(p, {"rows": [{}]}) is False
    assert safe_write_json(p, {"rows": [{}, {}]}) is True


def test_guard_ignores_corrupt_existing_file(tmp_path):
    """已有文件损坏时不应阻塞写入（否则事故后无法恢复）。"""
    p = tmp_path / "out.json"
    p.write_text("{ this is not valid json", encoding="utf-8")
    assert safe_write_json(p, {"rows": [{}]}, requested=1) is True
    assert _rows(p) == 1


def test_guard_payload_without_countable_field(tmp_path):
    """payload 里没有可数的字段时，不参与比较（直接写）。"""
    p = tmp_path / "out.json"
    _write(p, {"rows": [{}, {}, {}]})
    assert safe_write_json(p, {"summary": 1}, requested=1) is True


# ================================================================ live_output
def test_enable_live_output_does_not_raise(capsys):
    """调用不应抛异常，且会打印启动标记。

    `enable_live_output` 在重定向/被 pytest 捕获时都要能安全工作 ——
    它是可见性优化，**不该让实验因它而挂掉**。
    """
    enable_live_output("unit-test")
    out = capsys.readouterr().out
    assert "unit-test" in out
    assert "启动于" in out


def test_enable_live_output_is_idempotent(capsys):
    """重复调用不应出错。"""
    enable_live_output("a")
    enable_live_output("b")
    out = capsys.readouterr().out
    assert "a" in out and "b" in out


def test_enable_live_output_preserves_normal_prints(capsys):
    """它只是重配缓冲，不该吃掉后续的普通 print。"""
    enable_live_output("x")
    print("hello after enable")
    out = capsys.readouterr().out
    assert "hello after enable" in out


def test_enable_live_output_without_tag(capsys):
    """tag 可选。"""
    enable_live_output()
    out = capsys.readouterr().out
    assert "启动于" in out


# ================================================================ paths
def test_paths_point_inside_repo():
    """关键路径必须存在且指向仓库内。

    `paths` 是所有实验脚本的第一行依赖 —— 它错了会让每个脚本
    都报同一个含糊的错误。
    """
    from paths import EXPERIMENTS_DIR, ROOT, TOKENIZED_DIR

    assert Path(ROOT).exists(), f"ROOT 不存在: {ROOT}"
    assert Path(ROOT) == ROOT
    # 这两个目录应当已存在（实验产物与数据）
    assert Path(EXPERIMENTS_DIR).exists(), "EXPERIMENTS_DIR 不存在"
    assert Path(TOKENIZED_DIR).exists(), "TOKENIZED_DIR 不存在"
    # 都应当在仓库内
    for p in (EXPERIMENTS_DIR, TOKENIZED_DIR):
        assert Path(p).is_relative_to(Path(ROOT)), f"{p} 不在仓库内"


def test_paths_are_absolute():
    """必须是绝对路径 —— 相对路径会随 cwd 变化而失效。"""
    from paths import EXPERIMENTS_DIR, ROOT, TOKENIZED_DIR

    for p in (ROOT, EXPERIMENTS_DIR, TOKENIZED_DIR):
        assert Path(p).is_absolute(), f"{p} 不是绝对路径"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
