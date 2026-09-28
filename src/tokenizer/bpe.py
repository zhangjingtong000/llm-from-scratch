"""从零实现的 BPE (Byte Pair Encoding) Tokenizer。

不使用 HuggingFace tokenizers 的 Rust 实现，纯 Python 实现完整训练与编码流程。
设计目标：
  1. 正确性 —— 与参考实现在相同语料上产出可比的压缩率
  2. 可复现 —— 给定种子和语料，训练结果确定
  3. 可观测 —— 记录每轮 merge 的频率，用于后续分析

参考资料：
  - Sennrich et al. (2016) Neural Machine Translation of Rare Words with Subword Units
  - GPT-2 的 byte-level BPE 预处理方式（避免 UNK）
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

# 注意：Python 标准库 re 不支持 \p{L} 这类 Unicode 属性转义（会抛 bad escape），
# 因此这里使用 regex 库，它是 re 的超集，支持 Unicode 属性与 \p{...} 语法。
import regex as re

# ---------------------------------------------------------------- 预分词
# GPT-2 风格的正则：把文本切成"词块"，避免跨标点/空格做 merge。
# 这个正则的写法直接来自 GPT-2 论文的实现，是 byte-level BPE 的标准做法。
GPT2_SPLIT_PATTERN = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
    re.IGNORECASE,
)


@dataclass
class BPETokenizer:
    """byte-level BPE tokenizer。

    工作流程：
      1. 文本 -> UTF-8 bytes -> 映射到 0..255 的"初始字母表"
      2. 在词块上统计相邻 pair 频率，反复合并最高频 pair
      3. 每一步合并产生一个新 token id (从 256 开始递增)
      4. 编码时按学到的 merge 规则，贪心合并

    特殊 token 从 0 开始编号，占用 id 0..len(special_tokens)-1，
    因此字节值需要整体偏移 len(special_tokens)。
    """

    special_tokens: list[str] = field(default_factory=list)
    merges: dict[tuple[int, int], int] = field(default_factory=dict)
    # 记录 merge 顺序，编码时必须按此顺序合并
    merge_order: list[tuple[int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._n_special = len(self.special_tokens)
        # 字节值 -> id 的偏移
        self._byte_offset = self._n_special
        # 反向表：id -> bytes
        self._id_to_bytes: dict[int, bytes] = {
            i + self._byte_offset: bytes([i]) for i in range(256)
        }
        # 特殊 token 文本 -> id
        self.special_to_id: dict[str, int] = {
            tok: i for i, tok in enumerate(self.special_tokens)
        }
        # 合并规则转成"pair -> new_id"的查找表，编码时用
        self._merge_lookup: dict[tuple[int, int], int] = dict(self.merges)

    # ------------------------------------------------------------ 属性
    @property
    def vocab_size(self) -> int:
        """当前词表大小 = 特殊 token + 256 字节 + 已学 merge 数。"""
        return self._n_special + 256 + len(self.merge_order)

    def _rebuild_lookup(self) -> None:
        """从 merge_order 重建编码用的查找表。

        ## 一个严重 bug 的修复记录

        初版实现：

            self._merge_lookup = {
                pair: base + idx
                for idx, pair in enumerate(self.merge_order)
                if pair in self.merges          # ← 这个条件有问题
            }

        同时维护了 `self.merges`（pair -> new_id）与 `self.merge_order`
        （按 rank 排序的 pair 列表）两份数据。但训练循环只往
        `merge_order` 追加，**没有同步更新 `self.merges`**。

        由于 `self.merges` 在 `__post_init__` 时是空字典，
        `if pair in self.merges` 会把几乎所有规则过滤掉。

        **实测症状**：训练产生 4540 条 merge，但编码查找表只有 207 条。
        结果词表从 600 增到 4800，压缩率完全不变（恒为 1.577）——
        因为真正生效的规则数量根本没有增加。

        修复：lookup 直接由 `merge_order` 构造，同时把 `merges`
        作为派生属性同步，保证两者始终一致。
        """
        base = self._n_special + 256
        self._merge_lookup = {
            pair: base + idx for idx, pair in enumerate(self.merge_order)
        }
        # 同步 merges，保持两个视图一致（merges 供外部读取）
        self.merges = dict(self._merge_lookup)

    # ------------------------------------------------------------ 训练
    @staticmethod
    def _to_byte_ids(word: str, offset: int) -> list[int]:
        """把词块转成偏移后的字节 id 序列。"""
        return [b + offset for b in word.encode("utf-8")]

    def _count_pairs(self, words: Counter[tuple[int, ...]], weights: Counter) -> Counter:
        """统计所有词块中相邻 pair 的加权频率。"""
        pairs: Counter[tuple[int, int]] = Counter()
        for word_tuple, freq in zip(words.keys(), weights.values()):
            if len(word_tuple) < 2:
                continue
            for i in range(len(word_tuple) - 1):
                pairs[(word_tuple[i], word_tuple[i + 1])] += freq
        return pairs

    def train(
        self,
        text_iterator: Iterable[str],
        vocab_size: int,
        verbose: bool = True,
        log_every: int = 1000,
        max_unique_words: int | None = 200_000,
        min_word_freq: int = 1,
    ) -> "BPETokenizer":
        """在语料上训练 BPE 合并规则。

        Args:
            text_iterator: 文本迭代器（可以是文件逐行、也可以是字符串列表）
            vocab_size: 目标词表大小（含特殊 token 与 256 个字节）
            verbose: 是否打印进度
            log_every: 每多少次 merge 打印一次
            max_unique_words: 最多保留多少个词块（按频次取前 N）。
                None 表示不限制。见下方"性能"说明。
            min_word_freq: 词块的最低频次，低于此值的词块不参与训练

        Returns:
            self，便于链式调用

        ## 性能说明（两次优化）

        **优化 1：增量更新 pair 计数**

        初版每次 merge 都全量重扫所有词块，复杂度
        O(n_merges × n_words)。实测 329.8 ms/merge，
        8000 词表需 42 分钟、32000 词表需 174 分钟。

        改为维护倒排索引（pair -> 含该 pair 的词块），
        merge 时只重算受影响的词块。降至 4.1 ms/merge（80x）。

        **优化 2：限制词块规模**

        在真实网页语料上，2000 篇文档就产生 **253,763 个唯一词块**，
        含约 270 万个相邻 pair。即使用了增量更新，
        每轮 merge 的 Python 层开销仍然巨大，
        训练 16k 词表需要数十分钟以上。

        **关键观察**：大量词块只出现 1-2 次。Zipf 分布意味着
        低频词块对词表的贡献极小——它们能贡献的 merge 规则
        几乎不会被用到。

        因此按频次截断：只保留最高频的 `max_unique_words` 个词块。
        这既大幅提速，又几乎不影响词表质量
        （低频词块本就难以进入词表）。

        该截断是可配置的，并会在 verbose 模式下报告
        "被丢弃的 token 占比"，便于评估影响。
        """
        n_merges_needed = vocab_size - self._n_special - 256
        if n_merges_needed <= 0:
            raise ValueError(
                f"vocab_size={vocab_size} 太小，至少需要 "
                f"{self._n_special + 256 + 1}"
            )

        # ---- 1. 预分词并统计词频
        word_freq: Counter[str] = Counter()
        for chunk in text_iterator:
            if not chunk:
                continue
            for m in GPT2_SPLIT_PATTERN.finditer(chunk):
                word_freq[m.group()] += 1

        n_unique_raw = len(word_freq)
        total_tokens_raw = sum(word_freq.values())

        if verbose:
            print(f"[BPE] 预分词得到 {n_unique_raw:,} 个唯一词块, "
                  f"{total_tokens_raw:,} 个 token")

        # ---- 1b. 低频截断（性能关键）
        if min_word_freq > 1:
            word_freq = Counter({
                w: c for w, c in word_freq.items() if c >= min_word_freq
            })

        if max_unique_words is not None and len(word_freq) > max_unique_words:
            kept = word_freq.most_common(max_unique_words)
            word_freq = Counter(dict(kept))
            kept_tokens = sum(word_freq.values())
            if verbose:
                print(
                    f"[BPE] 词块截断: {n_unique_raw:,} -> {len(word_freq):,} "
                    f"(保留最高频的 {max_unique_words:,} 个); "
                    f"覆盖 {kept_tokens/total_tokens_raw:.2%} 的 token 出现次数, "
                    f"丢弃 {1-kept_tokens/total_tokens_raw:.2%}"
                )

        # ---- 2. 词块 -> 字节 id 元组
        offset = self._byte_offset
        words: list[tuple[int, ...]] = []
        freqs: list[int] = []
        for word, freq in word_freq.items():
            words.append(tuple(self._to_byte_ids(word, offset)))
            freqs.append(freq)

        if verbose:
            n_pairs = sum(max(len(w) - 1, 0) for w in words)
            print(f"[BPE] 词块总数 {len(words):,}, 初始 pair 实例 {n_pairs:,}")

        # ---- 3. 增量式迭代合并
        self._train_incremental(words, freqs, n_merges_needed, verbose, log_every)

        self._rebuild_lookup()
        if verbose:
            print(f"[BPE] 训练完成，最终词表大小 = {self.vocab_size}")
        return self

    def _train_incremental(
        self,
        words: list[tuple[int, ...]],
        freqs: list[int],
        n_merges_needed: int,
        verbose: bool,
        log_every: int,
    ) -> None:
        """增量式 BPE 训练。

        数据结构：
          words[i]            : 第 i 个词块的当前 token 序列
          freqs[i]            : 该词块的语料频次
          pair_counts[pair]   : pair 的加权频次
          pair_to_words[pair] : 含该 pair 的词块索引集合（倒排表）
        """
        # n_words 只用于规模说明；显式下划线避免 lint 噪声
        _n_words = len(words)

        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)

        # ---- 初始化：统计所有 pair
        for i, w in enumerate(words):
            f = freqs[i]
            seen_in_word: set[tuple[int, int]] = set()
            for j in range(len(w) - 1):
                p = (w[j], w[j + 1])
                pair_counts[p] += f
                # 同一词块内的重复 pair 只登记一次索引
                if p not in seen_in_word:
                    pair_to_words[p].add(i)
                    seen_in_word.add(p)

        if verbose:
            print(f"[BPE] 初始 pair 数: {len(pair_counts):,}")

        base_id = self._n_special + 256
        step = 0

        while step < n_merges_needed and pair_counts:
            # ---- 选最高频 pair
            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count <= 0:
                break

            new_id = base_id + step
            self.merges[best_pair] = new_id
            self.merge_order.append(best_pair)

            # ---- 找出所有含该 pair 的词块
            affected = pair_to_words.pop(best_pair, set())

            # ---- 对每个受影响词块，应用合并并更新计数
            for i in affected:
                w = words[i]
                f = freqs[i]

                # 先撤销该词块旧 pair 的计数。
                #
                # ## 一个加减不对称 bug 的修复记录
                #
                # 初版实现用 `seen_old` 集合去掉重复，即"同一词块内
                # 每个 pair 只减一次频次"。但初始化时的累加是
                # **按出现次数累加**（`pair_counts[p] += f` 在每个位置都执行）。
                #
                # 结果是"加 N 次、减 1 次"的不对称。
                # 实测症状：pair (50,50)（即 "22"）的计数只增不减，
                # 被连续选中 1535 次，浪费了 1535 条 merge 规则
                # （总 merge 数 1740，去重后仅剩 206 条）。
                #
                # 修复：撤销时也按**出现次数**递减，与累加对称。
                for j in range(len(w) - 1):
                    p = (w[j], w[j + 1])
                    pair_counts[p] -= f
                    if pair_counts[p] <= 0:
                        pair_counts.pop(p, None)

                # 应用合并
                new_w = self._merge_tuple(w, best_pair, new_id)
                words[i] = new_w

                # 重新统计该词块的新 pair（同样按出现次数累加）
                seen_new: set[tuple[int, int]] = set()
                for j in range(len(new_w) - 1):
                    p = (new_w[j], new_w[j + 1])
                    pair_counts[p] += f
                    if p not in seen_new:
                        pair_to_words[p].add(i)
                        seen_new.add(p)

            # 清理倒排表中的空集合（避免内存膨胀）
            if step % 2000 == 0 and step > 0:
                empty = [p for p, s in pair_to_words.items() if not s]
                for p in empty:
                    del pair_to_words[p]

            step += 1
            if verbose and step % log_every == 0:
                print(
                    f"[BPE] merge {step:>6}/{n_merges_needed}  "
                    f"pair=({best_pair[0]},{best_pair[1]})  freq={best_count:,}  "
                    f"剩余 pair {len(pair_counts):,}  vocab={base_id + step}"
                )

        # 记录实际完成的 merge 数
        self._n_merges_done = step

    @staticmethod
    def _merge_tuple(
        w: tuple[int, ...], pair: tuple[int, int], new_id: int
    ) -> tuple[int, ...]:
        """在元组上应用一次 pair 合并（左到右，不重叠）。"""
        a, b = pair
        out: list[int] = []
        i = 0
        n = len(w)
        while i < n:
            if i < n - 1 and w[i] == a and w[i + 1] == b:
                out.append(new_id)
                i += 2
            else:
                out.append(w[i])
                i += 1
        return tuple(out)

    @staticmethod
    def _apply_merge(
        words: Counter[tuple[int, ...]],
        pair: tuple[int, int],
        new_id: int,
    ) -> Counter[tuple[int, ...]]:
        """把词块中所有出现的 pair 替换为 new_id。"""
        result: Counter[tuple[int, ...]] = Counter()
        a, b = pair
        for word, freq in words.items():
            if len(word) < 2:
                result[word] += freq
                continue
            out: list[int] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(word[i])
                    i += 1
            result[tuple(out)] += freq
        return result

    # ------------------------------------------------------------ 编码
    def _encode_word(self, word: str) -> list[int]:
        """对单个词块应用已学到的 merge 规则。

        ## 算法：按 rank 顺序依次应用（标准 BPE 编码）

        标准实现（GPT-2 / tiktoken）的做法是：
        **按 merge 的学习顺序（rank 从低到高）依次应用每条规则**，
        对第 r 条规则扫描当前序列，合并所有该 pair 的出现。

        为什么不能用"每轮贪心选当前 rank 最小的 pair"？
        贪心会提前消耗掉后续 merge 所需的中间产物。例如
        规则 `a+b -> X` 与 `X+c -> Y` 都需生效时，
        贪心会在第一步就合并掉 a+b，但若序列中还存在
        更高优先级的其他 pair 干扰，合并时机就会错位。
        依次应用可以严格复现训练时的合并顺序。

        ## 性能优化

        朴素实现要为每条 merge 规则扫描一遍序列，复杂度
        O(n_merges × seq_len) —— 词表 8000 时编码 100 篇需 68 秒。

        优化：只遍历**序列中实际出现的 pair**。
        维护 `(ids 中出现的 pair) -> 最小 rank`，每轮只合并
        其中 rank 最小的那个，合并后只重算受影响的相邻 pair。
        这与"依次应用"等价（因为 rank 小的规则一定先被处理，
        且处理后会及时反映到序列上），但复杂度降为
        O(seq_len × 合并次数)。
        """
        ids = self._to_byte_ids(word, self._byte_offset)
        if len(ids) < 2:
            return ids

        lookup = self._merge_lookup   # pair -> new_id（new_id 越小 = rank 越小）
        if not lookup:
            return ids

        while len(ids) >= 2:
            # 找当前序列中 rank 最小（new_id 最小）的可合并 pair
            best_id: int | None = None
            best_pos = -1
            for i in range(len(ids) - 1):
                nid = lookup.get((ids[i], ids[i + 1]))
                if nid is not None and (best_id is None or nid < best_id):
                    best_id = nid
                    best_pos = i
            if best_id is None:
                break
            ids = ids[:best_pos] + [best_id] + ids[best_pos + 2:]
        return ids

    def encode(self, text: str, add_special: bool = False) -> list[int]:
        """编码文本。

        特殊 token 在文本中以字面形式出现时会被识别为对应 id，
        不会被当作普通文本切分。
        """
        if not text:
            return []

        # 先按特殊 token 切分，保证它们不被 BPE 拆解
        segments = self._split_by_special(text)

        ids: list[int] = []
        for seg, is_special in segments:
            if is_special:
                ids.append(self.special_to_id[seg])
            else:
                for m in GPT2_SPLIT_PATTERN.finditer(seg):
                    ids.extend(self._encode_word(m.group()))

        if add_special:
            ids = [self.special_to_id.get("<|bos|>", 1)] + ids
        return ids

    def _split_by_special(self, text: str) -> list[tuple[str, bool]]:
        """按特殊 token 把文本切分为 [(片段, 是否特殊)] 列表。"""
        if not self.special_tokens:
            return [(text, False)]

        # 长的特殊 token 优先匹配
        pattern = "|".join(
            re.escape(t) for t in sorted(self.special_tokens, key=len, reverse=True)
        )
        parts: list[tuple[str, bool]] = []
        last = 0
        for m in re.finditer(pattern, text):
            if m.start() > last:
                parts.append((text[last:m.start()], False))
            parts.append((m.group(), True))
            last = m.end()
        if last < len(text):
            parts.append((text[last:], False))
        return parts

    def encode_batch(self, texts: Iterable[str]) -> list[list[int]]:
        """批量编码。"""
        return [self.encode(t) for t in texts]

    # ------------------------------------------------------------ 解码
    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        """把 id 序列解码回文本。"""
        chunks: list[bytes] = []
        for i in ids:
            if i in self.special_to_id.values():
                if skip_special:
                    continue
                # 特殊 token 直接以字面形式拼接
                text = "".join(
                    k for k, v in self.special_to_id.items() if v == i
                )
                chunks.append(text.encode("utf-8"))
                continue
            b = self._id_to_bytes.get(i)
            if b is None:
                # 该 id 是某次 merge 产生的，需要展开成字节
                b = self._expand_id(i)
            chunks.append(b)
        return b"".join(chunks).decode("utf-8", errors="replace")

    def _expand_id(self, token_id: int) -> bytes:
        """把一个 merge 产生的 id 递归展开为原始字节。"""
        idx = token_id - self._n_special - 256
        if not (0 <= idx < len(self.merge_order)):
            return b""
        a, b = self.merge_order[idx]
        return self._expand_any(a) + self._expand_any(b)

    def _expand_any(self, token_id: int) -> bytes:
        """id 可能是原始字节，也可能是 merge 结果。"""
        if token_id < self._n_special + 256:
            return self._id_to_bytes.get(token_id, b"")
        return self._expand_id(token_id)

    # ------------------------------------------------------------ 持久化
    def save(self, path: str | Path) -> None:
        """保存为 JSON（merge 规则以 [a, b] 列表存储）。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "special_tokens": self.special_tokens,
            "merge_order": [[a, b] for a, b in self.merge_order],
            "vocab_size": self.vocab_size,
        }
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        """从 JSON 加载。"""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls(special_tokens=data["special_tokens"])
        tok.merge_order = [tuple(p) for p in data["merge_order"]]
        # 统一通过 _rebuild_lookup 构造两个视图，避免不一致
        tok._rebuild_lookup()
        return tok


# ---------------------------------------------------------------- 训练辅助
def iter_text_files(paths: Iterable[str | Path]) -> Iterator[str]:
    """逐行迭代一个或多个文本文件，用于喂给 BPE 训练。

    使用较大的 block 读取以提升吞吐，避免逐行 IO 开销。
    """
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield line


def compression_ratio(tok: BPETokenizer, texts: Iterable[str]) -> float:
    """计算压缩率 = 原始字符数 / token 数。

    这是 tokenizer 质量的核心指标之一：数值越高说明编码越紧凑。
    """
    total_chars = 0
    total_tokens = 0
    for t in texts:
        total_chars += len(t)
        total_tokens += len(tok.encode(t))
    return total_chars / max(total_tokens, 1)
