"""BPE Tokenizer 的正确性验证。

测试目标：
  1. round-trip: encode -> decode 必须还原原文
  2. 训练后词表大小符合预期
  3. 压缩率随词表增大而提升
  4. 保存/加载后行为一致
  5. 特殊 token 不被拆解
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tokenizer.bpe import BPETokenizer, compression_ratio  # noqa: E402

SPECIAL = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"]

# 一段混合中英文与代码的测试语料，覆盖多种字符类型
CORPUS = [
    "The quick brown fox jumps over the lazy dog.",
    "The quick brown fox jumps over the lazy dog again and again.",
    "Machine learning models require large amounts of training data.",
    "深度学习模型需要大量的训练数据来进行训练。",
    "深度学习模型的训练需要大量的数据。",
    "def train(model, data): return model.fit(data)",
    "def evaluate(model, data): return model.score(data)",
    "Attention is all you need, according to the seminal paper.",
    "Transformers have revolutionized natural language processing.",
    "1234567890 and 3.14159 and 2024-01-01",
    "Hello, world! Hello, world? Hello, world...",
] * 20


def test_roundtrip() -> None:
    """encode -> decode 必须无损还原。"""
    tok = BPETokenizer(special_tokens=SPECIAL)
    tok.train(CORPUS, vocab_size=400, verbose=False)

    failures = 0
    for text in CORPUS:
        ids = tok.encode(text)
        back = tok.decode(ids)
        if back != text:
            failures += 1
            if failures <= 3:
                print(f"  [FAIL] 原文: {text!r}")
                print(f"         还原: {back!r}")
    assert failures == 0, f"{failures} 条样本 round-trip 失败"
    print(f"  [PASS] round-trip: {len(CORPUS)} 条样本全部无损还原")


def test_vocab_size() -> None:
    """训练后的词表大小应等于目标值。"""
    target = 500
    tok = BPETokenizer(special_tokens=SPECIAL)
    tok.train(CORPUS, vocab_size=target, verbose=False)
    assert tok.vocab_size == target, f"期望 {target}，实际 {tok.vocab_size}"
    print(f"  [PASS] vocab_size: {tok.vocab_size} == {target}")


def test_compression_scaling() -> None:
    """词表越大，压缩率应越高（单调性检查）。"""
    results = []
    for vs in (300, 400, 500, 600):
        tok = BPETokenizer(special_tokens=SPECIAL)
        tok.train(CORPUS, vocab_size=vs, verbose=False)
        ratio = compression_ratio(tok, CORPUS)
        results.append((vs, ratio))
        print(f"         vocab={vs:>4}  compression_ratio={ratio:.3f}")

    ratios = [r for _, r in results]
    assert ratios[-1] >= ratios[0], "压缩率未随词表增大而提升"
    print(f"  [PASS] 压缩率随词表单调不降 ({ratios[0]:.3f} -> {ratios[-1]:.3f})")


def test_save_load(tmp_path: Path) -> None:
    """保存后加载，编码结果必须一致。

    ## 一个从未被执行过的测试

    这个函数原本的参数名是 ``tmp_dir`` —— pytest 并不提供这个 fixture
    （内置的是 ``tmp_path`` / ``tmpdir``）。因此它一直以
    ``fixture 'tmp_dir' not found`` 报 ERROR，**从未真正运行过**。

    它之所以长期没被发现，是因为项目此前靠手工逐个跑测试，
    而 ``test_bpe.py`` 里打印 ``[PASS]`` 的前几个用例看起来都过了。

    这正是引入 ``scripts/ci_local.py`` 的直接原因：
    没有统一入口时，失败会被"顺序执行到一半就以为跑完了"掩盖。
    """
    tok = BPETokenizer(special_tokens=SPECIAL)
    tok.train(CORPUS, vocab_size=450, verbose=False)

    path = tmp_path / "test_bpe.json"
    tok.save(path)
    tok2 = BPETokenizer.load(path)

    assert tok2.vocab_size == tok.vocab_size, "加载后词表大小不一致"
    for text in CORPUS[:5]:
        assert tok.encode(text) == tok2.encode(text), f"编码不一致: {text!r}"
    print(f"  [PASS] save/load: 词表 {tok2.vocab_size}，编码结果一致")


def test_special_tokens() -> None:
    """特殊 token 应被识别为单个 id，不参与 BPE 拆解。"""
    tok = BPETokenizer(special_tokens=SPECIAL)
    tok.train(CORPUS, vocab_size=400, verbose=False)

    text = "<|bos|>hello<|eos|>"
    ids = tok.encode(text)
    assert ids[0] == SPECIAL.index("<|bos|>"), "bos 未被识别"
    assert ids[-1] == SPECIAL.index("<|eos|>"), "eos 未被识别"

    decoded = tok.decode(ids, skip_special=False)
    assert "<|bos|>" in decoded and "<|eos|>" in decoded, "特殊 token 解码丢失"
    print(f"  [PASS] 特殊 token: ids={ids[:8]}... 解码含特殊符号")


def test_determinism() -> None:
    """相同输入训练两次，结果必须完全一致。"""
    tok_a = BPETokenizer(special_tokens=SPECIAL)
    tok_a.train(CORPUS, vocab_size=400, verbose=False)
    tok_b = BPETokenizer(special_tokens=SPECIAL)
    tok_b.train(CORPUS, vocab_size=400, verbose=False)

    assert tok_a.merge_order == tok_b.merge_order, "两次训练结果不一致"
    print(f"  [PASS] 确定性: 两次训练得到相同 {len(tok_a.merge_order)} 条 merge")


def main() -> int:
    print("=" * 70)
    print("BPE Tokenizer 正确性验证")
    print("=" * 70)

    tmp_dir = Path(__file__).resolve().parents[1] / ".cache" / "test"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    tests = [
        ("round-trip 无损还原", test_roundtrip),
        ("词表大小", test_vocab_size),
        ("压缩率单调性", test_compression_scaling),
        ("保存/加载一致性", lambda: test_save_load(tmp_dir)),
        ("特殊 token 处理", test_special_tokens),
        ("训练确定性", test_determinism),
    ]

    passed = 0
    failed = 0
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
