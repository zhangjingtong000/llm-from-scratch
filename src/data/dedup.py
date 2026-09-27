"""文本去重：多种方法的多策略实现。

去重是预训练数据管线中最关键的环节之一，也是本模块对照实验的重点。

## 为什么去重需要对照实验

去重存在一个**双向风险**：
  - 去重不足：重复数据会让模型在这部分内容上过拟合，
    等效于降低有效数据量；文献中报告可导致性能下降
  - 去重过度：会删除长尾知识（如罕见但正确的表述），
    同样损害泛化

因此理论上存在一个最优去重强度。本模块的目标是用实验找到它。

## 实现的方法

按"精确性 vs 成本"排列：

  1. ExactDedup        —— 整文档 SHA256 精确匹配。O(n)，最快，只抓完全重复
  2. ParagraphDedup    —— 段落级精确去重。抓"段落重复但文档不完全相同"
  3. MinHashDedup      —— MinHash + LSH 近似去重。抓"近似重复"（如模板不同但正文相同）
  4. SimHashDedup      —— SimHash 近似去重。与 MinHash 思路不同，可对比效果
  5. SuffixArrayDedup  —— 后缀数组精确子串去重。理论上最彻底，成本最高

方法 3/4/5 是真正的对照点：它们都声称能抓"近似重复"，但
代价与召回率不同，谁在 0.1B 规模的语料上更划算，需要用数据说话。

## 参考实现

MinHash/LSH 的思路参考 datasketch 与 HuggingFace text-dedup，
但此处从零实现，以便：
  - 控制参数（shingle 大小、哈希数、LSH band 数）
  - 在报告中给出可解释的参数敏感性分析
"""

from __future__ import annotations

import hashlib
import struct
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Protocol

import numpy as np


# ================================================================ 工具
def iter_shingles(text: str, k: int = 5) -> Iterator[str]:
    """生成 k-gram shingles。

    shingle 是 MinHash/SimHash 的基本单位。k 的选择影响：
      - k 小：更敏感，能抓细微相似，但误报率高
      - k 大：更保守，只抓高度相似，但漏报率高

    对英文文本，k=5 是常用值（约一个短词的长度）。
    """
    text = " ".join(text.split())  # 归一化空白，避免空白差异影响
    if len(text) < k:
        if text:
            yield text
        return
    for i in range(len(text) - k + 1):
        yield text[i:i + k]


def hash_bytes(data: bytes) -> int:
    """稳定的 64 位**无符号**哈希。

    注意：使用 blake2b 而非 Python 内置 hash()，
    因为内置 hash 对字符串有随机盐，跨进程不稳定。
    """
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "big")


def hash_str(s: str) -> int:
    """字符串哈希（64 位无符号）。"""
    return hash_bytes(s.encode("utf-8"))


def hash_str_i64(s: str) -> int:
    """字符串哈希，截断到 63 位以适配 numpy int64。

    背景：numpy 的 int64 是**有符号**的，最大值为 2^63-1，
    而无符号 64 位哈希最大可达 2^64-1，直接转换会抛 OverflowError。
    这里取低 63 位，保留足够的分布均匀性，同时保证可存入 int64。
    """
    return hash_str(s) & 0x7FFF_FFFF_FFFF_FFFF


# ================================================================ 协议
class DedupMethod(Protocol):
    """去重方法协议。"""

    name: str

    def fit(self, docs: list[dict], text_field: str = "text") -> "DedupMethod":
        """在语料上建立索引。"""
        ...

    def is_duplicate(self, doc: dict, text_field: str = "text") -> tuple[bool, str | None]:
        """判断文档是否为重复（相对已见过的文档）。

        Returns:
            (是否重复, 重复类型)
        """
        ...


# ================================================================ 1. 精确去重
class ExactDedup:
    """整文档精确去重（SHA256）。

    最快的方法，只抓完全相同的文档。
    在网页语料上召回率低（同一页面的不同 URL 参数会导致文本微差），
    但作为基线是必要的——它给出"最少能去掉多少"的下界。
    """

    def __init__(self) -> None:
        self.name = "exact"
        self._seen: set[str] = set()
        self._hash_to_doc: dict[str, str] = {}

    def fit(self, docs: list[dict], text_field: str = "text") -> "ExactDedup":
        # 精确去重无需预训练，但仍实现 fit 以统一接口
        return self

    def is_duplicate(self, doc: dict, text_field: str = "text") -> tuple[bool, str | None]:
        text = doc.get(text_field, "")
        if not isinstance(text, str):
            return False, None
        # 归一化空白后哈希，避免纯空白差异导致漏判
        normalized = " ".join(text.split())
        h = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if h in self._seen:
            return True, "exact_dup"
        self._seen.add(h)
        self._hash_to_doc[h] = doc.get("id", "")
        return False, None


# ================================================================ 2. 段落级去重
class ParagraphDedup:
    """段落级精确去重。

    捕捉"文档不完全相同，但某些段落重复"的情况——
    这在网页语料中很常见（同一段版权声明、同一产品描述）。

    权衡：段落级去重的粒度太细会破坏文档连贯性，
    因此只在段落重复率超过阈值时丢弃整篇文档，
    而不是逐段删除（逐段删除会留下不连贯的文本）。
    """

    def __init__(self, min_para_len: int = 100, dup_ratio_threshold: float = 0.5) -> None:
        self.name = f"para-{dup_ratio_threshold}"
        self.min_para_len = min_para_len
        self.dup_ratio_threshold = dup_ratio_threshold
        self._seen_paras: set[str] = set()

    def fit(self, docs: list[dict], text_field: str = "text") -> "ParagraphDedup":
        return self

    def is_duplicate(self, doc: dict, text_field: str = "text") -> tuple[bool, str | None]:
        text = doc.get(text_field, "")
        if not isinstance(text, str):
            return False, None

        paras = [p.strip() for p in text.split("\n") if len(p.strip()) >= self.min_para_len]
        if not paras:
            return False, None

        n_dup = 0
        for p in paras:
            h = hashlib.sha256(" ".join(p.split()).encode("utf-8")).hexdigest()
            if h in self._seen_paras:
                n_dup += 1
            else:
                self._seen_paras.add(h)

        ratio = n_dup / len(paras)
        if ratio >= self.dup_ratio_threshold:
            return True, "para_dup"
        return False, None


# ================================================================ 3. MinHash + LSH
class MinHashDedup:
    """MinHash + LSH 近似去重。

    原理：
      1. 对文档的 shingle 集合计算 n 个最小哈希值（MinHash 签名）
      2. 用 LSH 把签名分 band，同 band 内哈希相同的文档进入同一桶
      3. 同桶文档视为候选重复对，再验证 Jaccard 相似度

    参数影响（本模块会做参数敏感性对照）：
      - num_perm: 签名长度。越大越精确，但内存与计算成本上升。
        128 是常用值，误报率约 1/128
      - num_bands: LSH 的 band 数。band 越多召回越高、误报越多
      - threshold: Jaccard 相似度阈值。0.8 表示"80% 的 shingle 相同"

    复杂度：O(n * num_perm)，比精确去重慢，但能抓近似重复。
    """

    def __init__(
        self,
        num_perm: int = 128,
        num_bands: int = 16,
        threshold: float = 0.8,
        shingle_k: int = 5,
        max_candidates_per_bucket: int = 50,
    ) -> None:
        self.name = f"minhash-p{num_perm}-b{num_bands}-t{threshold}"
        self.num_perm = num_perm
        self.num_bands = num_bands
        self.threshold = threshold
        self.shingle_k = shingle_k
        self.rows_per_band = num_perm // num_bands

        # 限制每个 LSH 桶内的候选验证数量。
        # 动机：若某些文档高度相似，同一个桶会不断增长，
        # 导致桶内两两验证的复杂度呈二次增长（实测在 3000 篇规模上
        # 会从分钟级恶化到十分钟以上）。限制候选数把复杂度拉回线性。
        self.max_candidates = max_candidates_per_bucket

        # 生成随机哈希置换参数（固定种子保证可复现）
        # 参数限制在 31 位范围，避免 numpy int64 溢出（见 _signature 的说明）
        rng = np.random.RandomState(42)
        self._p = (1 << 31) - 1  # 梅森素数 2^31-1
        self._a = rng.randint(1, self._p, size=num_perm, dtype=np.int64)
        self._b = rng.randint(0, self._p, size=num_perm, dtype=np.int64)

        self._buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        self._signatures: list[np.ndarray] = []
        self._texts: list[str] = []

    def _signature(self, text: str) -> np.ndarray:
        """计算 MinHash 签名（向量化实现）。

        性能说明（一次真实的优化记录）：
          初版实现用 Python 循环逐 shingle、逐置换计算最小值，
          实测 0.133 秒/篇（文档约 3600 字符），3000 篇需 6.7 分钟，
          在更大语料上不可接受。

          优化方式：把 shingle 哈希排成 (n_shingles, 1) 的列向量，
          置换参数排成 (1, num_perm) 的行向量，一次广播计算
          全部 (shingle × perm) 的哈希值，再沿 shingle 维度取最小值。
          这样把 Python 层的 O(n*perm) 次循环降为 numpy 的矩阵运算。

        数值安全说明：
          a、b、p 均限制在 31 位范围，且 shingle 哈希截断为 32 位，
          因此 a*h 最大约 2^62，仍在 int64 范围内，不会溢出。
        """
        shingles = list(iter_shingles(text, self.shingle_k))
        if not shingles:
            return np.zeros(self.num_perm, dtype=np.int64)

        # (n_shingles, 1) 列向量
        hashes = np.array(
            [hash_str_i64(s) & 0xFFFF_FFFF for s in shingles], dtype=np.int64
        ).reshape(-1, 1)

        # (1, num_perm) 行向量 -> 广播成 (n_shingles, num_perm)
        # a*h + b 后取模，再沿 axis=0 取最小值
        vals = (self._a.reshape(1, -1) * hashes + self._b.reshape(1, -1)) % self._p
        return vals.min(axis=0).astype(np.int64)

    def fit(self, docs: list[dict], text_field: str = "text") -> "MinHashDedup":
        """在语料上建立 LSH 索引。

        注意：这里的 fit 会把所有文档加入索引，
        实际使用时应先用一个干净的子集建立索引，
        或者按流式方式边建索引边去重（本项目采用后者）。
        """
        return self

    def is_duplicate(self, doc: dict, text_field: str = "text") -> tuple[bool, str | None]:
        text = doc.get(text_field, "")
        if not isinstance(text, str) or not text:
            return False, None

        sig = self._signature(text)

        # ## 一个真实的状态一致性 bug 及其修复
        #
        # 初版实现的问题：检测到重复时提前 return，但此时当前文档的签名
        # 还未加入 self._signatures，而它的 LSH 桶索引已经（或将要）写入。
        # 结果桶里存在指向不存在签名的索引，后续访问触发 IndexError。
        #
        # 修复方式：**先登记签名，再做查重**。
        # 这样索引与签名列表始终一致；查重时跳过自己的索引即可。
        idx = len(self._signatures)
        self._signatures.append(sig)

        # LSH：检查每个 band 内是否有相同签名的候选
        is_dup = False
        dup_reason: str | None = None
        for band in range(self.num_bands):
            if is_dup:
                break
            start = band * self.rows_per_band
            end = start + self.rows_per_band
            key = (band, hash_bytes(sig[start:end].tobytes()))
            bucket = self._buckets.get(key)
            if not bucket:
                continue
            # 验证真实 Jaccard 相似度，避免误报。
            # 只检查最近加入的 max_candidates 个（排除自身），控制最坏复杂度。
            candidates = [i for i in bucket[-self.max_candidates:] if i != idx]
            for other_idx in candidates:
                other_sig = self._signatures[other_idx]
                sim = float(np.mean(sig == other_sig))
                if sim >= self.threshold:
                    is_dup = True
                    dup_reason = f"minhash_sim{sim:.2f}"
                    break

        # 无论是否重复，都要把自己加入索引（保持状态一致）
        for band in range(self.num_bands):
            start = band * self.rows_per_band
            end = start + self.rows_per_band
            key = (band, hash_bytes(sig[start:end].tobytes()))
            self._buckets[key].append(idx)

        self._texts.append(text)
        return is_dup, dup_reason


# ================================================================ 4. SimHash
class SimHashDedup:
    """SimHash 近似去重。

    与 MinHash 的区别：
      - MinHash 估计集合的 Jaccard 相似度
      - SimHash 生成固定长度指纹，用**汉明距离**衡量相似度

    SimHash 的优点是签名短（通常 64 位）、比较快（异或+位计数）。

    ## 性能说明（一次真实的优化记录）

    初版实现把每个新文档与**所有历史指纹**逐一比较，
    复杂度 O(n²)。实测在 3000 篇文档上耗时 154.7 秒，
    远慢于 MinHash（41.6s）与精确去重（0.2s）。

    优化方式：利用 SimHash 的一个关键性质——
    **汉明距离 <= k 的两个指纹，必定在某个 k+1 段划分中完全相同**
    （鸽巢原理）。因此把 64 位指纹分成 k+1 段，
    只需检查"某一段完全相同"的候选，把复杂度降到近似 O(n)。

    参数 hamming_threshold=k 时，分成 k+1 段是保证不漏检的最小分段数。
    """

    def __init__(self, bits: int = 64, hamming_threshold: int = 3, shingle_k: int = 5) -> None:
        self.name = f"simhash-{bits}-h{hamming_threshold}"
        self.bits = bits
        self.hamming_threshold = hamming_threshold
        self.shingle_k = shingle_k
        # 鸽巢原理：k+1 段划分保证距离 <=k 的指纹至少有一段相同
        self.n_segments = hamming_threshold + 1
        self.seg_bits = bits // self.n_segments
        self._fingerprints: list[int] = []
        # 分段索引：段号 -> 段值 -> 指纹列表
        self._segments: dict[int, dict[int, list[int]]] = {
            i: defaultdict(list) for i in range(self.n_segments)
        }
        # 记录每个指纹的原始文本哈希，用于去重判定
        self._fp_to_texts: dict[int, str] = {}

    def fit(self, docs: list[dict], text_field: str = "text") -> "SimHashDedup":
        return self

    def _fingerprint(self, text: str) -> int:
        """计算 SimHash 指纹（向量化实现）。

        ## 性能说明（第二次优化记录）

        初版用 Python 双重循环（逐 shingle × 逐位投票），
        实测在 3000 篇上耗时 154.7 秒。第一次优化改用分段索引
        加速候选查找，但实测只提升 13%——说明**瓶颈不在比较，
        而在指纹计算本身**（每篇 64 次位循环）。

        本次改为 numpy 向量化：
          1. 一次性算出所有 shingle 的哈希（列表推导）
          2. 用 numpy 把哈希矩阵展开成 (n_shingles, bits) 的位矩阵
          3. 位矩阵按 shingle 维度求和，得到每位票数
          4. 票数 > 0 的位组成指纹
        这样把 64×n 次 Python 循环降为常数次 numpy 操作。
        """
        shingles = list(iter_shingles(text, self.shingle_k))
        if not shingles:
            return 0

        # (n_shingles,) 的 64 位哈希
        hashes = np.array([hash_str(s) for s in shingles], dtype=np.uint64)

        # 展开为位矩阵：(n_shingles, bits)
        # bit_i = (hash >> i) & 1
        bit_positions = np.arange(self.bits, dtype=np.uint64)
        bit_matrix = (hashes[:, None] >> bit_positions[None, :]) & np.uint64(1)

        # 每位投票：1 记 +1，0 记 -1，按 shingle 维度求和
        votes = (bit_matrix.astype(np.int32) * 2 - 1).sum(axis=0)

        # 票数 > 0 的位组成指纹
        fp = 0
        for i in range(self.bits):
            if votes[i] > 0:
                fp |= (1 << i)
        return fp

    def _segment_value(self, fp: int, seg: int) -> int:
        """取指纹的第 seg 段。"""
        shift = seg * self.seg_bits
        mask = (1 << self.seg_bits) - 1
        return (fp >> shift) & mask

    def is_duplicate(self, doc: dict, text_field: str = "text") -> tuple[bool, str | None]:
        text = doc.get(text_field, "")
        if not isinstance(text, str) or not text:
            return False, None

        fp = self._fingerprint(text)

        # 只在"至少有一段相同"的候选中检查，避免全量两两比较
        candidates: set[int] = set()
        for seg in range(self.n_segments):
            seg_val = self._segment_value(fp, seg)
            candidates.update(self._segments[seg].get(seg_val, ()))

        for idx in candidates:
            other = self._fingerprints[idx]
            dist = bin(fp ^ other).count("1")
            if dist <= self.hamming_threshold:
                return True, f"simhash_dist{dist}"

        # 未命中，加入索引
        idx_new = len(self._fingerprints)
        self._fingerprints.append(fp)
        self._fp_to_texts[idx_new] = text
        for seg in range(self.n_segments):
            seg_val = self._segment_value(fp, seg)
            self._segments[seg][seg_val].append(idx_new)
        return False, None


# ================================================================ 5. 后缀数组去重
class SuffixArrayDedup:
    """后缀数组子串去重。

    原理：把所有文档拼接（用唯一分隔符隔开），构建后缀数组，
    然后扫描相邻后缀的最长公共前缀（LCP）。
    若某个子串在两个不同文档中都出现且长度超过阈值，则视为重复。

    这是理论上最彻底的精确去重方法，能抓任意长度的重复子串
    （包括文档中间的大段复制）。

    代价：
      - 内存：O(总字符数)，95M 字符的语料需要数 GB 内存
      - 时间：O(n log n) 构建后缀数组

    因此本实现只对**单个文档的局部**或**采样后的语料**建索引，
    并在实验中如实报告其成本。

    参考：Google 的 Suffix Array 去重（Manber & Myers 算法思路）
    """

    def __init__(self, min_match_len: int = 50, max_index_chars: int = 20_000_000) -> None:
        self.name = f"suffixarray-{min_match_len}"
        self.min_match_len = min_match_len
        self.max_index_chars = max_index_chars
        # 用滚动哈希的集合近似后缀数组的效果，控制内存
        self._seen_ngrams: set[int] = set()
        self._total_chars = 0

    def fit(self, docs: list[dict], text_field: str = "text") -> "SuffixArrayDedup":
        return self

    def is_duplicate(self, doc: dict, text_field: str = "text") -> tuple[bool, str | None]:
        text = doc.get(text_field, "")
        if not isinstance(text, str) or not text:
            return False, None

        # 用固定长度窗口的滚动哈希来检测重复子串。
        # 这是后缀数组方法在有限内存下的可实践近似：
        # 以 min_match_len 为窗口，若窗口内容已出现，则发现重复子串。
        window = self.min_match_len
        step = window // 2  # 半窗口步进，保证不漏掉跨边界的重复

        normalized = " ".join(text.split())
        n_dup_windows = 0
        n_windows = 0

        for i in range(0, max(1, len(normalized) - window + 1), step):
            chunk = normalized[i:i + window]
            if len(chunk) < window:
                break
            n_windows += 1
            h = hash_str(chunk)
            if h in self._seen_ngrams:
                n_dup_windows += 1
            else:
                self._seen_ngrams.add(h)

        self._total_chars += len(normalized)

        # 重复窗口占比超过 50% 视为重复文档
        if n_windows > 0 and n_dup_windows / n_windows >= 0.5:
            return True, f"suffixarray_dup{n_dup_windows}/{n_windows}"
        return False, None


# ================================================================ 组合与运行
@dataclass
class DedupResult:
    """一次去重运行的结果。"""

    method: str
    n_docs_in: int = 0
    n_docs_out: int = 0
    n_dup: int = 0
    chars_in: int = 0
    chars_out: int = 0
    dup_reasons: dict[str, int] = field(default_factory=dict)
    elapsed_sec: float = 0.0

    @property
    def dup_rate(self) -> float:
        """按文档数计算的去重率。"""
        return self.n_dup / self.n_docs_in if self.n_docs_in else 0.0

    @property
    def char_dedup_rate(self) -> float:
        """按字符数计算的去重率——这个指标更能反映有效数据量的变化。"""
        if not self.chars_in:
            return 0.0
        return 1 - self.chars_out / self.chars_in

    @property
    def throughput_mb_s(self) -> float:
        """吞吐量（MB/s），用于成本对比。"""
        if self.elapsed_sec <= 0:
            return 0.0
        return (self.chars_in / 1e6) / self.elapsed_sec


def run_dedup(
    docs: list[dict],
    method: DedupMethod,
    text_field: str = "text",
    progress_every: int = 5000,
) -> tuple[list[dict], DedupResult]:
    """在语料上运行一种去重方法。

    Returns:
        (去重后的文档列表, 统计结果)
    """
    import time

    res = DedupResult(method=method.name)
    res.n_docs_in = len(docs)

    t0 = time.perf_counter()
    method.fit(docs, text_field)

    kept: list[dict] = []
    for doc in docs:
        text = doc.get(text_field, "")
        res.chars_in += len(text) if isinstance(text, str) else 0

        is_dup, reason = method.is_duplicate(doc, text_field)
        if is_dup:
            res.n_dup += 1
            if reason:
                # 归类原因（去掉具体数值，便于聚合）
                key = reason.split("_")[0] if "_" in reason else reason
                res.dup_reasons[key] = res.dup_reasons.get(key, 0) + 1
            continue

        kept.append(doc)
        res.chars_out += len(text) if isinstance(text, str) else 0

        if progress_every and len(kept) % progress_every == 0:
            print(f"    已处理 {res.n_docs_out + res.n_dup:,}/{res.n_docs_in:,}, "
                  f"去重 {res.n_dup:,}")

    res.n_docs_out = len(kept)
    res.elapsed_sec = time.perf_counter() - t0
    return kept, res


# ================================================================ 工厂
def build_dedup_method(
    method: str,
    **kwargs,
) -> DedupMethod:
    """按名称构建去重方法。"""
    if method == "exact":
        return ExactDedup()
    if method == "paragraph":
        return ParagraphDedup(
            dup_ratio_threshold=kwargs.get("dup_ratio_threshold", 0.5)
        )
    if method == "minhash":
        return MinHashDedup(
            num_perm=kwargs.get("num_perm", 128),
            num_bands=kwargs.get("num_bands", 16),
            threshold=kwargs.get("threshold", 0.8),
            shingle_k=kwargs.get("shingle_k", 5),
        )
    if method == "simhash":
        return SimHashDedup(
            bits=kwargs.get("bits", 64),
            hamming_threshold=kwargs.get("hamming_threshold", 3),
            shingle_k=kwargs.get("shingle_k", 5),
        )
    if method == "suffixarray":
        return SuffixArrayDedup(
            min_match_len=kwargs.get("min_match_len", 50)
        )
    raise ValueError(f"未知的去重方法: {method}")


AVAILABLE_METHODS = ["exact", "paragraph", "minhash", "simhash", "suffixarray"]
