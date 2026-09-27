"""`strict_verifier` 三级判定的语义测试。

## 为什么需要

`first_match` 原本只提取**数字**，于是对字母答案（如 `Repeat: a` 期望 `a`）
**结构性返回 False** —— 判定失效，而不是判定严格。

这个缺陷不会报错，只会让所有字母任务在该级别下的正确率恒为 0，
进而衍生出错误的结论（`能力矩阵完整分析.md` §4.3 的「复制比加法难」
就是被它和采样 padding bug 两个独立缺陷一起误导的）。

本项目已经出现过三个"静默失效"的实现缺陷（右 padding、
目标缺右移、first_match 字母答案），所以每一处都配一个语义测试。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from posttrain.strict_verifier import verify_true  # noqa: E402


class _Task:
    def __init__(self, answer: str) -> None:
        self.answer = answer


# ================================================================ exact_only
def test_exact_only_numeric() -> None:
    """数字答案：去空白后完全相等才算对。"""
    assert verify_true(_Task("8"), "8", level="exact_only")[0]
    assert verify_true(_Task("8"), " 8 ", level="exact_only")[0]
    assert not verify_true(_Task("8"), "8x", level="exact_only")[0]
    assert not verify_true(_Task("8"), "18", level="exact_only")[0]
    print("  [PASS] exact_only 数字：严格全等")


def test_exact_only_alpha() -> None:
    """字母答案：同样适用，不依赖数字解析。"""
    assert verify_true(_Task("a"), "a", level="exact_only")[0]
    assert verify_true(_Task("a"), " A ", level="exact_only")[0]
    assert not verify_true(_Task("a"), "a a", level="exact_only")[0]
    print("  [PASS] exact_only 字母：严格全等")


# ================================================================ first_match
def test_first_match_numeric_takes_first_number() -> None:
    """数字答案：取输出中的**第一个数字**，不要求它出现在开头。"""
    assert verify_true(_Task("8"), "8 xyz", level="first_match")[0]
    assert verify_true(_Task("8"), "8, then 9", level="first_match")[0]
    # 注意：'x 8' 的第一个数字就是 8，因此**应当**命中 ——
    # first_match 的语义是「先给出答案」，不是「答案必须在最前面」
    assert verify_true(_Task("8"), "x 8", level="first_match")[0]
    # 第一个数字不是答案 → 不命中
    assert not verify_true(_Task("8"), "9 8", level="first_match")[0], \
        "'9 8' 的第一个数字是 9，不应判为命中"
    # 完全没有数字 → 不命中
    assert not verify_true(_Task("8"), "abc", level="first_match")[0], \
        "无数字输出不应判为命中"
    print("  [PASS] first_match 数字：取输出中的第一个数字")


def test_first_match_alpha_regression() -> None:
    """**回归测试**：字母答案不能被结构性判否。

    修复前 `first_match` 只 `re.findall(r"-?\\d+...")`，
    对 `'a'` 这类答案 `nums` 恒为空 → 恒返回 False。
    """
    ok, reward = verify_true(_Task("a"), "a", level="first_match")
    assert ok, (
        "字母答案 'a' 被 first_match 判否 —— 说明仍只解析数字，"
        "判定对字母任务结构性失效")
    assert reward == 1.0

    # 「先给出答案、再输出尾部噪声」应算命中
    assert verify_true(_Task("a"), "a a a", level="first_match")[0]
    assert verify_true(_Task("a"), "a then b", level="first_match")[0]
    # 答案出现在后面 → 不算
    assert not verify_true(_Task("a"), "b a", level="first_match")[0]
    # 空输出 → 不算
    assert not verify_true(_Task("a"), "", level="first_match")[0]
    print("  [PASS] first_match 字母：不再结构性判否（回归点）")


# ================================================================ starts_with
def test_starts_with() -> None:
    """以答案开头即算命中（允许尾部噪声）。"""
    assert verify_true(_Task("8"), "8 xyz", level="starts_with")[0]
    assert verify_true(_Task("12"), "12abc", level="starts_with")[0]
    assert not verify_true(_Task("8"), "x8", level="starts_with")[0]
    assert not verify_true(_Task("8"), "", level="starts_with")[0]
    print("  [PASS] starts_with：前缀匹配")


# ================================================================ 一致性
def test_level_strictness_ordering() -> None:
    """三级判定应满足 exact_only ⊆ starts_with，exact_only ⊆ first_match。"""
    cases = [
        ("8", "8"), ("8", "8 xyz"), ("8", "x 8"), ("8", "18"),
        ("a", "a"), ("a", "a a"), ("a", "b a"), ("12", "12abc"),
    ]
    for ans, resp in cases:
        t = _Task(ans)
        ex = verify_true(t, resp, level="exact_only")[0]
        sw = verify_true(t, resp, level="starts_with")[0]
        fm = verify_true(t, resp, level="first_match")[0]
        if ex:
            assert sw and fm, (
                f"exact_only 命中但更宽松的级别未命中: "
                f"answer={ans!r} resp={resp!r} sw={sw} fm={fm}")
    print(f"  [PASS] 严格度包含关系正确（{len(cases)} 个用例）")


def main() -> int:
    print("=" * 74)
    print("strict_verifier 三级判定语义测试")
    print("=" * 74)

    tests = [
        ("exact_only 数字", test_exact_only_numeric),
        ("exact_only 字母", test_exact_only_alpha),
        ("first_match 数字", test_first_match_numeric_takes_first_number),
        ("first_match 字母（回归）", test_first_match_alpha_regression),
        ("starts_with", test_starts_with),
        ("严格度包含关系", test_level_strictness_ordering),
    ]

    passed = failed = 0
    for name, fn in tests:
        print(f"\n[{name}]")
        try:
            fn()
            passed += 1
        except AssertionError as e:
            print(f"  [FAIL] {e}")
            failed += 1
        except Exception as e:  # noqa: BLE001
            import traceback
            print(f"  [ERROR] {type(e).__name__}: {e}")
            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 74)
    print(f"结果: {passed} 通过, {failed} 失败")
    print("=" * 74)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
