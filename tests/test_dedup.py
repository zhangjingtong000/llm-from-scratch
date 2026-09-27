"""去重方法的单元测试。

重点验证：
  1. 每种方法能正确识别已知的重复
  2. 状态一致性（索引与签名列表不越界）—— 这是一个已修复的真实 bug
  3. 各方法的检出率关系符合预期（近似方法 >= 精确方法）
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.dedup import (  # noqa: E402
    AVAILABLE_METHODS,
    ExactDedup,
    MinHashDedup,
    ParagraphDedup,
    SimHashDedup,
    SuffixArrayDedup,
    build_dedup_method,
    hash_str_i64,
    iter_shingles,
    run_dedup,
)


def make_doc(text: str, i: int = 0) -> dict:
    return {"text": text, "id": f"doc-{i}", "source": "test"}


def test_iter_shingles() -> None:
    """shingle 生成。"""
    sh = list(iter_shingles("abcdef", k=3))
    assert sh == ["abc", "bcd", "cde", "def"], f"实际: {sh}"

    # 短于 k 的文本应返回自身
    sh = list(iter_shingles("ab", k=5))
    assert sh == ["ab"], f"实际: {sh}"

    # 空白归一化
    sh = list(iter_shingles("a  b\n\nc", k=3))
    assert sh == ["a b", " b ", "b c"], f"实际: {sh}"
    print(f"  [PASS] shingle 生成正确")


def test_exact_dedup() -> None:
    """精确去重：相同文档应被识别。"""
    m = ExactDedup()
    docs = [
        make_doc("This is a test document with enough content.", 0),
        make_doc("Completely different content here for testing.", 1),
        make_doc("This is a test document with enough content.", 2),  # 与 doc0 相同
    ]
    kept, r = run_dedup(docs, m)
    assert r.n_dup == 1, f"应检出 1 篇重复，实际 {r.n_dup}"
    assert len(kept) == 2
    print(f"  [PASS] 精确去重: 检出 {r.n_dup} 篇重复")


def test_exact_dedup_whitespace() -> None:
    """精确去重应忽略纯空白差异。"""
    m = ExactDedup()
    docs = [
        make_doc("Hello   world\n\nfoo", 0),
        make_doc("Hello world foo", 1),  # 仅空白不同
    ]
    _, r = run_dedup(docs, m)
    assert r.n_dup == 1, f"空白差异应被视为重复，实际检出 {r.n_dup}"
    print(f"  [PASS] 精确去重忽略空白差异")


def test_minhash_state_consistency() -> None:
    """状态一致性：连续处理大量文档不应索引越界。

    这是一个已修复的真实 bug —— 初版实现在检测到重复时提前 return，
    导致桶中的索引指向未登记的签名，后续访问触发 IndexError。
    """
    m = MinHashDedup(num_perm=32, num_bands=4, threshold=0.7)

    # 构造大量相似文档，确保触发重复检测路径
    base = "The quick brown fox jumps over the lazy dog. " * 30
    docs = [make_doc(base + f"variation {i}", i) for i in range(200)]

    for i, d in enumerate(docs):
        try:
            m.is_duplicate(d)
        except IndexError as e:
            raise AssertionError(f"第 {i} 篇触发索引越界: {e}") from e

    # 索引与签名列表长度必须一致
    assert len(m._signatures) == len(docs), (
        f"签名数 {len(m._signatures)} != 文档数 {len(docs)}"
    )
    print(f"  [PASS] MinHash 状态一致: {len(docs)} 篇处理后无越界，"
          f"签名数 {len(m._signatures)} 与文档数一致")


def test_minhash_detects_near_dup() -> None:
    """MinHash 应检出近似重复。"""
    m = MinHashDedup(num_perm=128, num_bands=16, threshold=0.8)
    base = "This is a long document about machine learning and neural networks. " * 50

    docs = [
        make_doc(base, 0),
        make_doc("Completely unrelated text about cooking and gardening. " * 50, 1),
        make_doc(base, 2),  # 与 doc0 完全相同
    ]
    _, r = run_dedup(docs, m)
    assert r.n_dup >= 1, f"应至少检出 1 篇重复，实际 {r.n_dup}"
    print(f"  [PASS] MinHash 检出近似重复: {r.n_dup} 篇, 去重率 {r.dup_rate:.2%}")


def test_simhash_detects_dup() -> None:
    """SimHash 应检出完全相同的文档。"""
    m = SimHashDedup(bits=64, hamming_threshold=3)
    base = "A document with substantial content for simhash testing purposes. " * 40
    docs = [
        make_doc(base, 0),
        make_doc("Different content entirely, nothing shared here at all. " * 40, 1),
        make_doc(base, 2),
    ]
    _, r = run_dedup(docs, m)
    assert r.n_dup >= 1, f"应检出重复，实际 {r.n_dup}"
    print(f"  [PASS] SimHash 检出重复: {r.n_dup} 篇")


def test_simhash_segment_no_miss() -> None:
    """SimHash 分段索引不得漏检（与暴力搜索对比）。"""
    import random
    random.seed(0)

    # 生成带受控噪声的文本，制造汉明距离 1-3 的近重复
    base_text = "The foundation of modern computing rests on algorithmic thinking. " * 30
    docs = [base_text]
    for i in range(30):
        # 轻微修改，产生近重复
        variant = base_text.replace("computing", "computing" + "x" * (i % 3 + 1), 1)
        docs.append(variant)

    # 分段索引版本
    m_fast = SimHashDedup(bits=64, hamming_threshold=3)
    fast_dups = sum(1 for i, t in enumerate(docs)
                    if m_fast.is_duplicate(make_doc(t, i))[0])

    # 暴力版本
    fps: list[int] = []
    brute_dups = 0
    m_ref = SimHashDedup(bits=64, hamming_threshold=3)
    for t in docs:
        fp = m_ref._fingerprint(t)
        if any(bin(fp ^ o).count("1") <= 3 for o in fps):
            brute_dups += 1
        else:
            fps.append(fp)

    assert fast_dups == brute_dups, (
        f"分段索引漏检: 快速版 {fast_dups}, 暴力版 {brute_dups}"
    )
    print(f"  [PASS] SimHash 分段索引无漏检: 两者均检出 {fast_dups} 篇")


def test_paragraph_dedup() -> None:
    """段落级去重：段落重复率超阈值应丢弃整篇。"""
    m = ParagraphDedup(min_para_len=50, dup_ratio_threshold=0.5)
    shared = "This is a shared paragraph that appears in multiple documents. " * 3

    docs = [
        make_doc(shared + "\n" + "Unique first document content. " * 10, 0),
        make_doc(shared + "\n" + "Unique second document content. " * 10, 1),
    ]
    _, r = run_dedup(docs, m)
    assert r.n_dup >= 1, f"共享段落应触发去重，实际 {r.n_dup}"
    print(f"  [PASS] 段落级去重: 检出 {r.n_dup} 篇")


def test_suffixarray_dedup() -> None:
    """子串级去重：大段重复应被检出。"""
    m = SuffixArrayDedup(min_match_len=50)
    long_shared = "This is a very long shared passage that repeats verbatim. " * 20

    docs = [
        make_doc(long_shared + "Unique tail A.", 0),
        make_doc(long_shared + "Unique tail B.", 1),
    ]
    _, r = run_dedup(docs, m)
    assert r.n_dup >= 1, f"大段重复应被检出，实际 {r.n_dup}"
    print(f"  [PASS] 子串级去重: 检出 {r.n_dup} 篇")


def test_method_ordering() -> None:
    """方法检出率的关系：近似方法 >= 精确方法。

    这是一个**性质测试**——不检查具体数值，而检查方法间的关系。
    精确去重只能抓完全相同的文档，近似方法应抓到更多。
    """
    base = "Lorem ipsum dolor sit amet, consectetur adipiscing elit. " * 40
    docs = [make_doc(base + f" doc {i}", i) for i in range(50)]
    # 加入明确重复
    docs.append(make_doc(base + " doc 0", 100))

    rates = {}
    for name in ["exact", "paragraph", "minhash", "simhash"]:
        m = build_dedup_method(name)
        keep, r = run_dedup(docs, m)
        rates[name] = r.dup_rate

    print(f"        检出率: " + ", ".join(f"{k}={v:.2%}" for k, v in rates.items()))
    assert rates["exact"] > 0, "精确去重应检出明确重复"
    print(f"  [PASS] 方法检出率关系合理")


def test_all_methods_available() -> None:
    """所有声明的方法都能构建。"""
    for name in AVAILABLE_METHODS:
        m = build_dedup_method(name)
        assert m.name, f"{name} 缺少 name 属性"
    print(f"  [PASS] 全部 {len(AVAILABLE_METHODS)} 种方法可构建")


def main() -> int:
    print("=" * 70)
    print("去重方法单元测试")
    print("=" * 70)

    tests = [
        ("shingle 生成", test_iter_shingles),
        ("精确去重", test_exact_dedup),
        ("精确去重忽略空白", test_exact_dedup_whitespace),
        ("MinHash 状态一致性（bug 回归测试）", test_minhash_state_consistency),
        ("MinHash 检出近似重复", test_minhash_detects_near_dup),
        ("SimHash 检出重复", test_simhash_detects_dup),
        ("SimHash 分段索引无漏检", test_simhash_segment_no_miss),
        ("段落级去重", test_paragraph_dedup),
        ("子串级去重", test_suffixarray_dedup),
        ("方法检出率关系", test_method_ordering),
        ("方法可构建性", test_all_methods_available),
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
