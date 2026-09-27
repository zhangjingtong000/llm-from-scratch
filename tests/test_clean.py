"""清洗策略的单元测试。

测试重点：
  1. 每个策略单独工作正确
  2. 策略组合后行为符合预期
  3. 边界情况（空文本、纯符号、超长文本）

设计原则：测试不仅要验证"正确路径"，还要验证"该丢弃的确实被丢弃"。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from collections import Counter  # noqa: E402

from data.clean import (  # noqa: E402
    AnomalyFilter,
    LengthFilter,
    OversizeHandler,
    ScriptFilter,
    TemplateLineRemover,
    UnicodeNormalizer,
    build_pipeline,
    collect_line_frequencies,
    normalize_whitespace,
)


def test_unicode_normalizer() -> None:
    """Unicode 规范化：NFKC 应转换全角字符，NFC 不应。"""
    text = "ＡＢＣ１２３ ｆｉ  ﬁ"  # 全角字母数字 + 连字

    none_norm = UnicodeNormalizer("none")
    nfc = UnicodeNormalizer("NFC")
    nfkc = UnicodeNormalizer("NFKC")

    out_none, _ = none_norm.apply(text, {})
    out_nfc, _ = nfc.apply(text, {})
    out_nfkc, _ = nfkc.apply(text, {})

    assert "ＡＢＣ" in out_none, "none 不应改变全角字符"
    assert "ＡＢＣ" in out_nfc, "NFC 不应转换全角字符（这是与 NFKC 的关键差异）"
    assert out_nfkc.startswith("ABC123"), f"NFKC 应转换全角字符，实际: {out_nfkc!r}"
    assert "fi" in out_nfkc, f"NFKC 应转换连字 ﬁ，实际: {out_nfkc!r}"
    print(f"  [PASS] Unicode: none={out_none[:8]!r} nfc={out_nfc[:8]!r} "
          f"nfkc={out_nfkc[:8]!r}")


def test_zero_width_removal() -> None:
    """零宽字符应被移除。"""
    text = "hello\u200bworld\ufeff test"
    out, _ = UnicodeNormalizer("none").apply(text, {})
    assert "\u200b" not in out and "\ufeff" not in out, "零宽字符未移除"
    print(f"  [PASS] 零宽字符移除: {out!r}")


def test_length_filter() -> None:
    """长度过滤：过短丢弃，过长按配置处理。"""
    f = LengthFilter(min_chars=100)
    _, reason = f.apply("short", {})
    assert reason == "too_short", f"过短文本应被丢弃，实际: {reason}"

    _, reason = f.apply("x" * 200, {})
    assert reason is None, f"合格文本不应被丢弃，实际: {reason}"
    print("  [PASS] 长度过滤: 短文本丢弃，合格文本保留")


def test_length_filter_boundary() -> None:
    """边界：恰好等于阈值应保留。"""
    f = LengthFilter(min_chars=100)
    _, reason = f.apply("x" * 100, {})
    assert reason is None, f"恰好 100 字符应保留，实际: {reason}"
    _, reason = f.apply("x" * 99, {})
    assert reason == "too_short", "99 字符应丢弃"
    print("  [PASS] 长度过滤边界: 100 保留, 99 丢弃")


def test_template_remover() -> None:
    """模板行移除：应移除跨文档高频行。"""
    # 模拟语料：3 篇文档都含同样的导航行
    docs = [
        {"text": "See also\n这是第一篇的真正内容，需要足够长才能通过过滤。"},
        {"text": "See also\n这是第二篇的真正内容，也同样需要足够的长度。"},
        {"text": "See also\n这是第三篇的真正内容，长度也应该是够的才行。"},
    ]
    freq = collect_line_frequencies(docs, min_line_len=8)

    tr = TemplateLineRemover("all_lines")
    tr.fit(freq, threshold=2)
    out, reason = tr.apply("See also\n真正的正文内容在这里。", {})
    assert reason is None
    assert not out.startswith("See also"), f"模板行未被移除: {out!r}"
    assert "真正的正文" in out

    # first_line 也应处理
    tr2 = TemplateLineRemover("first_line")
    tr2.fit(freq, threshold=2)
    out2, _ = tr2.apply("See also\n正文内容。", {})
    assert not out2.startswith("See also"), f"first_line 未生效: {out2!r}"
    print(f"  [PASS] 模板行移除: all_lines -> {out!r}")


def test_template_none() -> None:
    """none 模式不应改变文本。"""
    tr = TemplateLineRemover("none")
    tr.fit(Counter({"See also": 10}), threshold=2)
    out, _ = tr.apply("See also\n正文。", {})
    assert out.startswith("See also"), "none 模式不应移除任何行"
    print("  [PASS] 模板行 none 模式保持不变")


def test_oversize_truncate() -> None:
    """超长截断：应在段落边界截断。"""
    # 构造超长文本，含段落边界
    para = "这是一段用来测试截断行为的内容。" * 10
    text = "\n\n".join([para] * 100)
    assert len(text) > 1000

    oh = OversizeHandler("truncate", max_chars=1000)
    ctx: dict = {}
    out, reason = oh.apply(text, ctx)
    assert reason is None
    assert len(out) <= 1000, f"截断后长度 {len(out)} 超过限制"
    assert ctx.get("truncated"), "应标记 truncated"
    print(f"  [PASS] 超长截断: {len(text):,} -> {len(out):,} 字符")


def test_oversize_drop() -> None:
    """超长丢弃。"""
    oh = OversizeHandler("drop", max_chars=100)
    _, reason = oh.apply("x" * 500, {})
    assert reason == "too_long", f"应丢弃，实际: {reason}"
    _, reason = oh.apply("x" * 50, {})
    assert reason is None, "未超限不应丢弃"
    print("  [PASS] 超长丢弃: 500 字符丢弃, 50 字符保留")


def test_oversize_split() -> None:
    """超长切分：应产出多段且内容不丢失。"""
    paras = [f"段落{i} " + "内容" * 100 for i in range(20)]
    text = "\n\n".join(paras)
    oh = OversizeHandler("split", max_chars=200, split_target=500)
    ctx: dict = {}
    out, reason = oh.apply(text, ctx)
    assert reason is None
    chunks = ctx.get("split_into", [])
    assert len(chunks) > 1, f"应切分为多段，实际 {len(chunks)} 段"
    # 验证内容完整性：拼接后应包含所有段落标记
    joined = "\n\n".join(chunks)
    for i in range(20):
        assert f"段落{i}" in joined, f"切分后丢失段落 {i}"
    print(f"  [PASS] 超长切分: 1 篇 -> {len(chunks)} 段，内容完整")


def test_anomaly_filter() -> None:
    """异常过滤：连续重复字符应被检出。"""
    af = AnomalyFilter("strict", max_char_run=20)
    _, reason = af.apply("a" * 50 + "正常内容", {})
    assert reason == "repeated_chars", f"应检出重复字符，实际: {reason}"

    _, reason = af.apply("这是正常的文本内容，没有异常。" * 3, {})
    assert reason is None or reason == "low_alpha_ratio", f"实际: {reason}"

    # 纯符号应触发字母比例过低
    _, reason = af.apply("!@#$%^&*()" * 10, {})
    assert reason == "low_alpha_ratio", f"纯符号应被过滤，实际: {reason}"
    print("  [PASS] 异常过滤: 重复字符与低字母比例均检出")


def test_script_filter() -> None:
    """语言过滤：比例低于阈值应丢弃。"""
    sf = ScriptFilter("latin", min_ratio=0.5)
    _, reason = sf.apply("This is normal English text for testing.", {})
    assert reason is None, f"英文文本不应被过滤，实际: {reason}"

    _, reason = sf.apply("这是中文文本，拉丁字母比例很低。" * 5, {})
    assert reason == "low_latin", f"中文应被过滤，实际: {reason}"
    print("  [PASS] 语言过滤: 英文保留，中文丢弃")


def test_pipeline_combination() -> None:
    """策略组合：管线应按顺序应用并在首次丢弃时终止。"""
    p = build_pipeline(normalize="NFKC", template="none", min_len=100)
    assert len(p.strategies) == 6, f"应有 6 个策略，实际 {len(p.strategies)}"

    out, reason, _ = p.process("ＡＢＣ" + "x" * 200)
    assert reason is None
    assert out[0].startswith("ABC"), "NFKC 应在管线中生效"

    out, reason, _ = p.process("short")
    assert reason == "too_short", f"短文本应被丢弃，实际: {reason}"
    assert out == [], "被丢弃时应返回空列表"
    print("  [PASS] 管线组合: 顺序生效，丢弃时返回空列表")


def test_pipeline_single_strategy() -> None:
    """单策略管线。"""
    p = build_pipeline(normalize="none", template="none", min_len=0,
                       oversize="keep", anomaly="none", script="none")
    # min_len=0 时不应丢弃任何非空文本
    out, reason, _ = p.process("a")
    assert reason is None, f"实际: {reason}"
    print("  [PASS] 单策略管线: min_len=0 不丢弃非空文本")


def test_empty_input() -> None:
    """空输入的处理。"""
    p = build_pipeline(min_len=10)
    out, reason, _ = p.process("")
    assert reason == "too_short", f"空文本应丢弃，实际: {reason}"
    print("  [PASS] 空输入: 正确丢弃")


def test_whitespace_normalization() -> None:
    """空白规范化。"""
    text = "line1   \n\n\n\n  line2\t\tline3  "
    out = normalize_whitespace(text)
    assert "\n\n\n" not in out, "连续换行未压缩"
    assert "  " not in out, "连续空格未压缩"
    assert out.startswith("line1"), f"首部空白未去除: {out!r}"
    print(f"  [PASS] 空白规范化: {out!r}")


def main() -> int:
    print("=" * 70)
    print("清洗策略单元测试")
    print("=" * 70)

    tests = [
        ("Unicode 规范化", test_unicode_normalizer),
        ("零宽字符移除", test_zero_width_removal),
        ("长度过滤", test_length_filter),
        ("长度过滤边界", test_length_filter_boundary),
        ("模板行移除", test_template_remover),
        ("模板行 none 模式", test_template_none),
        ("超长截断", test_oversize_truncate),
        ("超长丢弃", test_oversize_drop),
        ("超长切分", test_oversize_split),
        ("异常过滤", test_anomaly_filter),
        ("语言过滤", test_script_filter),
        ("管线组合", test_pipeline_combination),
        ("单策略管线", test_pipeline_single_strategy),
        ("空输入", test_empty_input),
        ("空白规范化", test_whitespace_normalization),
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
            print(f"  [ERROR] {type(e).__name__}: {e}")
            failed += 1

    print("\n" + "=" * 70)
    print(f"结果: {passed} 通过, {failed} 失败")
    print("=" * 70)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
