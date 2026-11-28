"""最小可运行的数据准备脚本：纯文本 / jsonl -> uint16 token 分片。

这是 README「已知限制」第一条（不含数据处理管线）的补齐：不追求成为完整的
语料工程，只把「一堆文本文件」变成 `TokenDataset` 能直接吃的二进制分片。

流程：

    文本文件(.txt) / jsonl(.jsonl) 列表
        -> 用仓库自带的 BPE（src/tokenizer/bpe.py）训练或加载 tokenizer
        -> encode 成 token id
        -> 按 ``{prefix}_{i:05d}.bin`` 写 uint16 分片（复用
           ``src/data/token_dataset.py`` 的 ``write_token_shards``）
        -> 当场用 ``TokenDataset`` 回读一个 batch，确认格式能被消费

用法（在仓库根目录执行）::

    # 第一次：用语料训练一个 2048 词表的 tokenizer，并写到 data/demo/
    python tools/prepare_corpus.py --input corpus.txt \
        --out-dir data/demo --prefix train \
        --tokenizer data/demo/tokenizer.json --vocab-size 2048

    # 语料只有几百字、想凑够 200 万 token 做冒烟训练：用 --target-tokens 重复
    python tools/prepare_corpus.py --input corpus.txt \
        --out-dir data/demo --prefix train --target-tokens 2_000_000 \
        --tokenizer data/demo/tokenizer.json --vocab-size 2048

    # 切出 val 分片：--val-ratio 0.05 --val-prefix val
    # 第二次起 tokenizer 文件已存在，会自动加载（不再训练）

输出目录里的分片格式与预训练入口 ``src/train/pretrain.py --data-dir`` 一致：
纯 uint16 数组、无头信息、文件名 ``{prefix}_{i:05d}.bin``、``np.memmap`` 可读。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

# 仓库根目录：tools/ 的上一级。src/ 下是顶层包（model/、data/、tokenizer/ …）。
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.token_dataset import TokenDataset, write_token_shards  # noqa: E402
from paths import SPECIAL_TOKENS as ALL_SPECIAL_TOKENS  # noqa: E402
from tokenizer.bpe import BPETokenizer  # noqa: E402

# 特殊 token 的**唯一真相源**是 `src/paths.py` 的 `SPECIAL_TOKENS`（共 7 个：
# pad/bos/eos/unk + SFT 的 user/assistant/system）。
#
# 语料准备阶段只写前 4 个（占 id 0..3），因为预训练语料里不会出现对话角色标记；
# 多写 3 个会让词表里多出 3 个永远用不到的 id，且与 SFT 侧的 id 编号错位。
# 因此这里取子集，而不是另抄一份常量 —— 两边各写一份的结果是
# 改了一边、另一边静默地继续用旧编号。
PREPARE_SPECIAL_TOKENS = ALL_SPECIAL_TOKENS[:4]
SPECIAL_TOKENS = PREPARE_SPECIAL_TOKENS
TEXT_KEYS = ("text", "content", "raw", "document")


# ---------------------------------------------------------------- 输入读取
def read_texts(paths: list[str]) -> list[str]:
    """读取一组文本文件，返回非空文本行列表。

    - ``.jsonl``：逐行 ``json.loads``，取字符串本身或第一个文本字段
    - ``.json``：整文件解析，支持数组或 ``{"data": [...]}``
    - 其他后缀：按 UTF-8 文本逐行读

    坏行会被跳过并计数（最小实现：不为坏数据中断整批准备）。
    """
    texts: list[str] = []
    skipped = 0

    for raw in paths:
        path = Path(raw)
        if not path.exists():
            raise SystemExit(f"输入文件不存在: {path}")
        suffix = path.suffix.lower()

        if suffix in {".jsonl", ".ndjson"}:
            with path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        skipped += 1
                        continue
                    text = _extract_text(obj)
                    if text:
                        texts.append(text)
                    else:
                        skipped += 1
        elif suffix == ".json":
            try:
                obj = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"JSON 解析失败 {path}: {exc}") from exc
            if isinstance(obj, dict) and isinstance(obj.get("data"), list):
                obj = obj["data"]
            items = obj if isinstance(obj, list) else [obj]
            for item in items:
                text = _extract_text(item)
                if text:
                    texts.append(text)
                else:
                    skipped += 1
        else:
            with path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        texts.append(line)

        print(f"[输入] {path} -> 累计 {len(texts):,} 条文本")

    if skipped:
        print(f"[输入] 跳过 {skipped:,} 条无法解析出文本的记录")
    if not texts:
        raise SystemExit("没有读到任何文本，检查 --input 指定的是不是文本 / jsonl 文件")
    return texts


def _extract_text(obj: object) -> str:
    """从一个 json 记录里取出文本；取不到返回空串。"""
    if isinstance(obj, str):
        return obj.strip()
    if isinstance(obj, dict):
        for key in TEXT_KEYS:
            value = obj.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


# ---------------------------------------------------------------- tokenizer
def get_tokenizer(
    tokenizer_path: Path,
    texts: list[str],
    vocab_size: int,
    quiet: bool,
) -> BPETokenizer:
    """加载已有 tokenizer；不存在则用给定语料训练一个并保存。"""
    if tokenizer_path.exists():
        tok = BPETokenizer.load(tokenizer_path)
        print(f"[Tokenizer] 加载 {tokenizer_path}（词表 {tok.vocab_size:,}）")
        return tok

    minimum = len(SPECIAL_TOKENS) + 256 + 1
    if vocab_size < minimum:
        raise SystemExit(f"--vocab-size 至少要 {minimum}")

    print(f"[Tokenizer] 未找到 {tokenizer_path}，用当前语料训练 "
          f"vocab_size={vocab_size} 的 BPE ...")
    tok = BPETokenizer(special_tokens=SPECIAL_TOKENS)
    tok.train(texts, vocab_size=vocab_size, verbose=not quiet)
    tokenizer_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(tokenizer_path)
    print(f"[Tokenizer] 已保存 {tokenizer_path}（词表 {tok.vocab_size:,}）")
    return tok


def encode_texts(tok: BPETokenizer, texts: list[str], quiet: bool) -> np.ndarray:
    """把文本编码成一维 uint16 token 数组。"""
    ids: list[int] = []
    for i, text in enumerate(texts, 1):
        ids.extend(tok.encode(text))
        if not quiet and i % 1000 == 0:
            print(f"[编码] {i:,}/{len(texts):,} 条, 已产出 {len(ids):,} token")
    if not ids:
        raise SystemExit("编码后没有任何 token")
    arr = np.asarray(ids, dtype=np.uint16)
    print(f"[编码] {len(texts):,} 条文本 -> {len(arr):,} token "
          f"（{sum(len(t) for t in texts) / len(arr):.2f} 字符/token）")
    return arr


def repeat_to_target(
    base: np.ndarray,
    repeat: int,
    target_tokens: int | None,
) -> tuple[np.ndarray, int]:
    """按次重复或重复到目标 token 数。返回 (数组, 实际重复次数)。"""
    if target_tokens is not None:
        reps = max(1, math.ceil(target_tokens / len(base)))
    else:
        reps = max(1, repeat)

    data = np.tile(base, reps)
    if target_tokens is not None and len(data) > target_tokens:
        data = data[:target_tokens]
    return data, reps


def verify(dataset_dir: Path, prefix: str, seq_len: int) -> None:
    """用 TokenDataset 回读，确认分片能被训练入口直接消费。"""
    try:
        ds = TokenDataset(dataset_dir, seq_len=seq_len, prefix=prefix)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[自检] 跳过：{exc}")
        return

    rng = np.random.default_rng(0)
    x, y = ds.get_batch(2, "cpu", rng)
    if x.shape != (2, seq_len) or y.shape != (2, seq_len):
        raise SystemExit(f"自检失败：batch 形状 {tuple(x.shape)} != (2, {seq_len})")
    if not bool((y[:, :-1] == x[:, 1:]).all()):
        raise SystemExit("自检失败：y 不是 x 右移一位的目标")
    # 措辞要和实现一致：块边界不重叠，但 get_batch 是**有放回**抽样，
    # 所以不能说「每个 epoch 只过一次」。
    print(f"[自检] TokenDataset 可读：{len(ds):,} 个等长块（有放回采样）, "
          f"{ds.total_tokens:,} token, batch={tuple(x.shape)}, "
          f"样本 token 前 8 个 {x[0, :8].tolist()}")


# ---------------------------------------------------------------- 主流程
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="文本/jsonl -> uint16 token 分片（prepare_corpus）",
    )
    ap.add_argument("--input", nargs="+", required=True,
                    help="输入文件列表（.txt / .jsonl / .json）")
    ap.add_argument("--out-dir", default="data/corpus",
                    help="分片输出目录（默认 data/corpus）")
    ap.add_argument("--prefix", default="train", help="训练分片前缀（默认 train）")
    ap.add_argument("--tokenizer", default="",
                    help="tokenizer JSON 路径；默认 <out-dir>/tokenizer.json，"
                         "不存在则用输入语料训练")
    ap.add_argument("--vocab-size", type=int, default=2048,
                    help="训练 tokenizer 时的目标词表大小（默认 2048）")
    ap.add_argument("--repeat", type=int, default=1,
                    help="整份语料重复次数（默认 1）")
    ap.add_argument("--target-tokens", type=int, default=None,
                    help="重复语料到至少这么多个 token（优先于 --repeat）")
    ap.add_argument("--val-ratio", type=float, default=0.0,
                    help="从尾部切出多少比例作为验证分片（默认 0，不切）")
    ap.add_argument("--val-prefix", default="val",
                    help="验证分片前缀（默认 val）")
    ap.add_argument("--shard-size", type=int, default=50_000_000,
                    help="每个分片的 token 数上限（默认 50M）")
    ap.add_argument("--seq-len", type=int, default=128,
                    help="自检用的序列长度（默认 128）")
    ap.add_argument("--no-verify", action="store_true", help="跳过 TokenDataset 自检")
    ap.add_argument("--quiet", action="store_true", help="减少日志")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    tokenizer_path = (Path(args.tokenizer) if args.tokenizer
                      else out_dir / "tokenizer.json")

    texts = read_texts(args.input)
    tok = get_tokenizer(tokenizer_path, texts, args.vocab_size, args.quiet)
    if tok.vocab_size > 65536:
        raise SystemExit(f"tokenizer 词表 {tok.vocab_size} 超出 uint16 上限")

    base_ids = encode_texts(tok, texts, args.quiet)
    data, reps = repeat_to_target(base_ids, args.repeat, args.target_tokens)
    if reps > 1:
        print(f"[重复] 语料重复 {reps} 次 -> {len(data):,} token")

    # val 切分：从尾部取，保证 train/val 不重叠
    n_val = int(len(data) * args.val_ratio) if args.val_ratio > 0 else 0
    if n_val:
        if n_val < 2 or len(data) - n_val < 2:
            raise SystemExit("--val-ratio 太小或语料太短，切不出有效的 train/val")
        train_data = data[:-n_val]
        val_data = data[-n_val:]
    else:
        train_data, val_data = data, None

    train_paths = write_token_shards(
        train_data, out_dir, prefix=args.prefix, shard_size=args.shard_size,
    )
    print(f"[输出] {args.prefix}: {len(train_data):,} token -> "
          f"{len(train_paths)} 个分片")

    val_paths: list[Path] = []
    if val_data is not None:
        val_paths = write_token_shards(
            val_data, out_dir, prefix=args.val_prefix, shard_size=args.shard_size,
        )
        print(f"[输出] {args.val_prefix}: {len(val_data):,} token -> "
              f"{len(val_paths)} 个分片")

    for p in train_paths + val_paths:
        print(f"       {p}  ({p.stat().st_size / 1024**2:.1f} MB)")

    if not args.no_verify:
        verify(out_dir, args.prefix, args.seq_len)
        if val_paths:
            verify(out_dir, args.val_prefix, args.seq_len)

    print("\n[完成] 可直接用于训练：")
    print(f"  python src/train/pretrain.py --data-dir {out_dir} "
          f"--vocab-size {tok.vocab_size} --preset tiny --max-steps 20")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
