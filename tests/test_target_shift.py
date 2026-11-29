"""目标张量右移（shift）的回归测试。

## 为什么需要这个文件

`Transformer.forward` 的损失是 ``cross_entropy(logits[i], targets[i])``，
而 ``logits[j]`` 表示「给定 x[0..j]，预测下一个 token」。
因此 **``targets[j]`` 必须等于 ``x[j+1]``** —— 右移这一步由调用方负责。

这是一个**极易被漏掉、且漏掉后完全静默**的约定：

  - 若把与输入同值的 labels 直接当 targets，因果 mask 下
    ``logits[j]`` 能看到 ``x[j]`` 本身，「复制当前输入」成为平凡最优解；
  - 交叉熵迅速降到接近 0，**训练曲线看起来完美**；
  - 但真正该被训练的第一个生成位置（``<|assistant|>``，其 label 是 -100）
    从未被监督，推理时输出退化为同一 token 的无限重复。

项目里真实发生过：`SFTDataset.get_batch` 与 `train_rlvr` 都漏了移位，
`TokenDataset.get_batch`（预训练）则是对的。后果实测数据：

    sft-decladd.pt   未右移损失 0.000001   复制输入比例 100.0%
    基座              未右移损失 10.2195    复制输入比例   0.0%

（一次对照实验的实测记录；产生它的诊断脚本未随仓库发布，
见 `docs/design-notes.md` §7。本文件不依赖那份记录，它靠自己构造的数据断言约定。）

这类 bug 不会被任何形状断言捕捉，只能靠**语义测试**防住 —— 就是本文件。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from data.token_dataset import TokenDataset, write_token_shards  # noqa: E402
from paths import SPECIAL_TOKENS  # noqa: E402
from posttrain.sft import SFTDataset, SFTExample, format_conversation  # noqa: E402
from tokenizer.bpe import BPETokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# 不依赖未发布的 `experiments/tokenizers/vocab-32k.json`：
# 在本文件里现场训一个小 tokenizer（几百字语料，毫秒级）。
# 这些测试只关心「移位约定」，与词表大小无关，所以自造词表反而更独立。
_CORPUS = "\n".join([
    "从零实现一个大语言模型，需要先解决三件事：分词、数据、训练循环。",
    "Tokenizer 采用 byte-level BPE，把 UTF-8 字节当作初始字母表。",
    "训练数据被切成固定长度的块，每块右移一位作为目标。",
    "Transformer 由多头注意力、前馈网络、残差连接与归一化组成。",
    "预训练使用交叉熵损失，配合 AdamW 与余弦退火。",
    "3 + 5 = 8",
    "7 + 2 = 9",
    "0 + 1 = 1",
    "1 + 1 = 2",
    "The quick brown fox jumps over the lazy dog.",
    "A language model predicts the next token given previous tokens.",
] * 4)

_TOK: BPETokenizer | None = None


def _tok() -> BPETokenizer:
    """懒训练一个小 tokenizer（避免每个测试重复训练）。"""
    global _TOK
    if _TOK is None:
        tok = BPETokenizer(special_tokens=SPECIAL_TOKENS)
        tok.train(_CORPUS, vocab_size=512, verbose=False)
        _TOK = tok
    return _TOK


def _release_memmaps(ds: TokenDataset) -> None:
    """显式关闭 numpy memmap 的文件句柄。

    Windows 上 memmap 会一直持有文件句柄，导致
    ``TemporaryDirectory`` 清理时报 ``WinError 32``。Linux 上无此问题，
    但显式释放对两边都无害。
    """
    for arr in getattr(ds, "arrays", []):
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            mm.close()
    ds.arrays = []


# ================================================================ SFT 链路
def test_sft_dataset_shifts_targets() -> None:
    """SFTDataset 的 y 必须等于 labels 右移一位，且末位为 -100。"""
    tok = _tok()
    ex = SFTExample(user="3 + 5 =", assistant="8")
    ds = SFTDataset([ex], tok, max_len=64)
    x, y = ds.get_batch(1, torch.device("cpu"), np.random.default_rng(0))

    ids, labels = format_conversation(tok, ex)
    n = len(ids)

    assert x[0, :n].tolist() == ids, "x 的前 n 位应与 ids 相同"
    assert y[0, :n - 1].tolist() == labels[1:n], (
        "y[j] 必须等于 labels[j+1]（右移一位）\n"
        f"  期望 {labels[1:n]}\n  实际 {y[0, :n - 1].tolist()}")
    assert y[0, n - 1].item() == -100, (
        f"末位应为 -100（没有下一个 token 可预测），实际 {y[0, n - 1].item()}")

    # 超出真实长度的位置必须仍是 -100
    assert (y[0, n:] == -100).all(), "padding 位置的 target 必须是 -100"

    print(f"  [PASS] SFTDataset 右移：y[j] == labels[j+1]，末位 -100，"
          f"长度 {n}")


def test_first_generation_position_is_supervised() -> None:
    """**最强判别测试**：第一个生成位置必须有监督信号，且指向答案首 token。

    推理时第一个被用到的 logits 就是 ``<|assistant|>`` 那个位置。
    右移后它的目标恰好是答案的首 token；未右移时它是 -100（无监督），
    模型在该位置只能输出任意高频 token —— 这正是退化的起点。
    """
    tok = _tok()
    special = tok.special_to_id
    ex = SFTExample(user="3 + 5 =", assistant="8")
    ds = SFTDataset([ex], tok, max_len=64)
    x, y = ds.get_batch(1, torch.device("cpu"), np.random.default_rng(0))

    ids, _ = format_conversation(tok, ex)
    p = ids.index(special["<|assistant|>"])
    ans_first = tok.encode("8")[0]

    got = int(y[0, p].item())
    assert got != -100, (
        f"第一个生成位置（索引 {p}，即 <|assistant|>）的 target 是 -100，"
        "说明目标没有右移 —— 该位置从未被监督！\n"
        "  正确做法：y[j] 应等于 labels[j+1]，于是此处应为答案首 token "
        f"{ans_first}")
    assert got == ans_first, (
        f"第一个生成位置的 target 应为答案首 token {ans_first}，实际 {got}")

    # 下一个位置应监督 EOS
    eos_id = special["<|eos|>"]
    assert int(y[0, p + 1].item()) == eos_id, (
        f"答案之后的 target 应为 <|eos|> ({eos_id})，"
        f"实际 {int(y[0, p + 1].item())}")

    print(f"  [PASS] 第一个生成位置（{p}）被监督为答案首 token {ans_first}，"
          f"其后监督 EOS {eos_id}")


def test_sft_targets_are_not_identity() -> None:
    """目标不能等于输入本身 —— 否则『复制』成为平凡解。

    这是对 bug 现象本身的直接断言：旧实现下可监督位置的 target
    与其输入完全相同（复制率 100%）。
    """
    tok = _tok()
    examples = [
        SFTExample(user="0 + 1 =", assistant="1"),
        SFTExample(user="3 + 5 =", assistant="8"),
        SFTExample(user="7 + 2 =", assistant="9"),
    ]
    ds = SFTDataset(examples, tok, max_len=64)
    x, y = ds.get_batch(3, torch.device("cpu"), np.random.default_rng(0))

    sup = y != -100
    n_sup = int(sup.sum().item())
    assert n_sup > 0, "没有任何可监督位置"

    same = int(((y == x) & sup).sum().item())
    ratio = same / n_sup
    assert ratio < 0.5, (
        f"可监督位置中 {ratio:.1%} 的 target 与输入相同（{same}/{n_sup}）——"
        "疑似未右移，模型会学到复制输入而非生成")

    print(f"  [PASS] 目标非恒等：可监督位置 {n_sup} 个，"
          f"与输入相同仅 {same} 个（{ratio:.1%}）")


# ================================================================ 预训练链路
def test_token_dataset_shifts_targets() -> None:
    """TokenDataset 的 y 必须是 x 右移一位（递增序列上即 y == x + 1）。"""
    with tempfile.TemporaryDirectory() as tmp:
        ids = np.arange(0, 1000, dtype=np.uint16)
        write_token_shards(ids, Path(tmp), prefix="train",
                           shard_size=100_000, dtype="uint16")
        ds = TokenDataset(tmp, seq_len=8, prefix="train")
        x, y = ds.get_batch(4, "cpu", np.random.default_rng(0))
        _release_memmaps(ds)

    # 数据是 0,1,2,... 的递增序列，所以 x[j+1] == x[j] + 1
    assert torch.equal(y, x + 1), (
        "TokenDataset 的 y 应为 x 右移一位（递增序列上即 x+1）\n"
        f"  x[0] = {x[0].tolist()}\n  y[0] = {y[0].tolist()}")

    print(f"  [PASS] TokenDataset 右移：x[0]={x[0].tolist()} → "
          f"y[0]={y[0].tolist()}")


def test_both_datasets_use_same_convention() -> None:
    """两条链路的移位约定必须一致 —— 这是文档里写明的『调用方负责』。"""
    tok = _tok()
    # ---- SFT 链路
    ex = SFTExample(user="1 + 1 =", assistant="2")
    ds = SFTDataset([ex], tok, max_len=64)
    xs, ys = ds.get_batch(1, torch.device("cpu"), np.random.default_rng(0))
    ids, labels = format_conversation(tok, ex)
    n = len(ids)
    # 注意与 labels 比而不是 ids：非 assistant 区域的 label 是 -100
    sft_ok = (xs[0, :n].tolist() == ids
              and ys[0, :n - 1].tolist() == labels[1:n]
              and int(ys[0, n - 1].item()) == -100)

    # ---- 预训练链路
    with tempfile.TemporaryDirectory() as tmp:
        write_token_shards(np.arange(0, 500, dtype=np.uint16), Path(tmp),
                           prefix="train", shard_size=100_000)
        pt = TokenDataset(tmp, seq_len=16, prefix="train")
        xp, yp = pt.get_batch(1, "cpu", np.random.default_rng(0))
        _release_memmaps(pt)
    pt_ok = torch.equal(yp, xp + 1)

    assert sft_ok, (f"SFT 链路移位不正确:\n  x={xs[0, :n].tolist()}\n"
                    f"  y={ys[0, :n].tolist()}\n  期望 y == labels[1:]+[-100]")
    assert pt_ok, f"预训练链路移位不正确: x={xp[0].tolist()} y={yp[0].tolist()}"

    print("  [PASS] SFT 与预训练两条链路的移位约定一致（y[j] == x[j+1]）")


# ================================================================ 运行器
def main() -> int:
    print("=" * 74)
    print("目标张量右移（shift）回归测试")
    print("=" * 74)
    print("\n约定：Transformer.forward 里 logits[j] 对齐 targets[j]，")
    print("      而 logits[j] 预测 x[j+1] → targets 必须右移一位。")

    tests = [
        ("SFTDataset 右移一位", test_sft_dataset_shifts_targets),
        ("第一个生成位置被监督", test_first_generation_position_is_supervised),
        ("目标非恒等（防复制退化解）", test_sft_targets_are_not_identity),
        ("TokenDataset 右移一位", test_token_dataset_shifts_targets),
        ("两条链路约定一致", test_both_datasets_use_same_convention),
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
