"""污染检测：训练数据与评测集的去重。

## 为什么需要污染检测

预训练语料可能包含评测集的内容。如果模型在训练时见过评测题，
评测分数会虚高，无法反映真实能力。

这在用 Common Crawl 这类网页数据时尤其重要——
评测集（如 MMLU、HellaSwag）本身就可能来自网页。

## 检测方法

  1. **精确匹配**：文档与评测样本完全相同的 n-gram
  2. **n-gram 重叠**：检查是否有足够长的公共 n-gram
     （标准做法是 13-gram，参考 GPT-3 论文）
  3. **模糊匹配**：允许少量编辑的近似匹配

本项目实现 1 和 2（方法 3 成本高，收益有限）。

## 本项目的特殊考虑

本项目的模型规模小（0.1B），无法在真正的 benchmark 上取得有意义的分数
（如 MMLU 会接近随机）。因此污染检测的**实际意义**是：

  1. 建立完整的数据管线（任务书要求）
  2. 验证检测方法本身的有效性（用合成污染做受控实验）
  3. 为后续可能的评测提供保障

因此本模块的对照实验设计为：
**人为注入已知污染，测试检测器的召回率与误报率**。
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import regex


@dataclass
class ContaminationResult:
    """一次污染检测的结果。"""

    method: str
    n_docs_checked: int = 0
    n_docs_contaminated: int = 0
    n_test_samples: int = 0
    # 命中详情：评测样本 -> 命中的训练文档数
    hits: dict[str, int] = field(default_factory=dict)
    elapsed_sec: float = 0.0

    @property
    def contamination_rate(self) -> float:
        return (self.n_docs_contaminated / self.n_docs_checked
                if self.n_docs_checked else 0.0)


# ================================================================ 方法
class NgramContaminationDetector:
    """基于 n-gram 重叠的污染检测。

    标准做法（GPT-3 论文）：用 13-gram。
    若某评测样本的任意 13-gram 出现在训练语料中，视为污染。

    13 的选择理由：足够长以避免偶然匹配，
    又足够短以捕捉局部抄录。

    ## 实现要点

    朴素实现是"对每个评测 n-gram 扫描全部训练语料"，复杂度 O(n×m)。

    本实现用**倒排索引**：
      1. 先扫一遍训练语料，建立 n-gram -> 文档集合 的索引
      2. 对每个评测样本，查它的 n-gram 是否在索引中

    ## 两个已修复的实现问题

    **问题 1：索引截断导致召回率被低估**

    初版在索引达到 max_index_entries 时**直接停止建立索引**，
    结果是"只索引了部分文档"。实测在 6,000 篇语料上，
    索引到 5,218 篇就截断，导致被注入样本的源文档可能未被索引，
    召回率被系统性低估（83~93% 而非接近 100%）。

    **修复**：改为 `index_mode` 参数提供三种策略：
      - "truncate"  : 达到上限即停止（旧行为，保留用于对照）
      - "sample"    : 按文档采样，索引均匀覆盖（推荐）
      - "full"      : 不限制（内存占用大）

    **问题 2：内存估算缺失**

    初版没有预估内存占用，用户可能在不知情的情况下耗尽内存。
    现增加 `estimate_memory_mb()` 方法与建索引前的估算输出。
    """

    def __init__(
        self,
        n: int = 13,
        max_index_entries: int = 5_000_000,
        normalize_whitespace: bool = True,
        index_mode: str = "sample",
    ) -> None:
        """
        Args:
            n: n-gram 长度
            max_index_entries: 索引条目上限（仅在 index_mode != "full" 时生效）
            normalize_whitespace: 是否归一化空白
            index_mode: 索引策略（truncate / sample / full）
        """
        self.n = n
        self.max_index_entries = max_index_entries
        self.normalize_whitespace = normalize_whitespace
        self.index_mode = index_mode
        self.name = f"ngram-{n}"

        # n-gram -> 文档 id 集合
        self._index: dict[int, set[int]] = defaultdict(set)
        self._n_indexed_docs = 0
        self._n_seen_docs = 0
        self._index_truncated = False
        self._sample_step = 1

    def estimate_memory_mb(self, docs: list[dict],
                           text_field: str = "text",
                           sample_size: int = 200) -> dict:
        """估算建索引的内存需求。

        抽样若干文档，统计其 n-gram 数量与唯一比例，
        外推到全量。这是一个**粗略估计**，用于提前预警。
        """
        import random
        if not docs:
            return {"estimated_mb": 0, "n_estimated_entries": 0}

        rng = random.Random(42)
        sample = rng.sample(docs, min(sample_size, len(docs)))

        total_grams = 0
        unique_grams: set[int] = set()
        chars = 0
        for doc in sample:
            text = doc.get(text_field, "")
            if not isinstance(text, str):
                continue
            chars += len(text)
            tokens = self._tokenize(text)
            grams = list(self._ngram_hashes(tokens))
            total_grams += len(grams)
            unique_grams.update(grams)

        if chars == 0:
            return {"estimated_mb": 0, "n_estimated_entries": 0}

        # 外推：唯一 n-gram 数按字符数线性估计（粗略）
        total_chars = sum(len(d.get(text_field, "")) for d in docs)
        scale = total_chars / max(chars, 1)
        est_entries = int(len(unique_grams) * scale)

        # 每个条目的内存：dict key(8B) + set 对象开销(~200B 保守估计)
        # 这个估计偏保守，实际取决于文档重复度
        est_mb = est_entries * 200 / 1024**2

        return {
            "estimated_mb": est_mb,
            "n_estimated_entries": est_entries,
            "sample_chars": chars,
            "total_chars": total_chars,
        }

    def _tokenize(self, text: str) -> list[str]:
        """分词。

        对污染检测而言，用**词**级 n-gram 比字符级更合适：
        字符级会因标点差异产生假阴性。
        """
        if self.normalize_whitespace:
            text = " ".join(text.split())
        # 保留词与数字，丢弃标点
        return regex.findall(r"\p{L}+|\p{N}+", text.lower())

    def _ngram_hashes(self, tokens: list[str]) -> Iterable[int]:
        """生成 n-gram 的哈希值。"""
        n = self.n
        if len(tokens) < n:
            return
        for i in range(len(tokens) - n + 1):
            gram = " ".join(tokens[i:i + n])
            yield hash(gram) & 0x7FFF_FFFF_FFFF_FFFF

    def build_index(self, docs: Iterable[dict], text_field: str = "text",
                    verbose: bool = True) -> "NgramContaminationDetector":
        """在训练语料上建立 n-gram 索引。"""
        docs = list(docs)
        t0 = time.perf_counter()
        self._n_seen_docs = 0
        self._n_indexed_docs = 0
        self._index_truncated = False

        # ---- 采样模式：预先确定步长，保证均匀覆盖
        if self.index_mode == "sample" and docs:
            # 粗估：先看 doc 平均 n-gram 数，反推能索引多少篇
            probe = docs[:min(50, len(docs))]
            probe_grams = 0
            for d in probe:
                t = d.get(text_field, "")
                if isinstance(t, str):
                    probe_grams += max(len(self._tokenize(t)) - self.n + 1, 0)
            avg_grams = probe_grams / max(len(probe), 1)

            if avg_grams > 0:
                max_docs = int(self.max_index_entries / avg_grams)
                if max_docs < len(docs):
                    self._sample_step = max(1, len(docs) // max_docs)
                    if verbose:
                        print(
                            f"[污染检测] 采样模式: 每 {self._sample_step} 篇取 1 篇 "
                            f"(可索引约 {max_docs:,} / {len(docs):,} 篇, "
                            f"平均 {avg_grams:.0f} n-gram/篇)"
                        )

        for doc_idx, doc in enumerate(docs):
            self._n_seen_docs += 1

            # 采样跳过
            if (self.index_mode == "sample"
                    and doc_idx % self._sample_step != 0):
                continue

            text = doc.get(text_field, "")
            if not isinstance(text, str) or not text:
                continue

            tokens = self._tokenize(text)
            for h in self._ngram_hashes(tokens):
                self._index[h].add(doc_idx)
                if (self.index_mode != "full"
                        and len(self._index) >= self.max_index_entries):
                    self._index_truncated = True
                    break

            self._n_indexed_docs += 1

            if self._index_truncated:
                break

        if verbose:
            coverage = (self._n_indexed_docs / self._n_seen_docs
                        if self._n_seen_docs else 0)
            print(f"[污染检测] 索引完成: {len(self._index):,} 个唯一 "
                  f"{self.n}-gram, 已索引 {self._n_indexed_docs:,} / "
                  f"{self._n_seen_docs:,} 篇 ({coverage:.1%}), "
                  f"{time.perf_counter()-t0:.1f}s")
            if self._index_truncated:
                print(f"  ⚠ 索引达到上限 {self.max_index_entries:,}，已截断。"
                      f"召回率将被低估 —— 建议增大上限或改用 sample 模式。")
        return self

    def check(self, test_samples: Iterable[dict],
              text_field: str = "text") -> ContaminationResult:
        """检测评测样本是否与训练语料重叠。"""
        t0 = time.perf_counter()
        res = ContaminationResult(method=self.name)
        contaminated_docs: set[int] = set()

        for sample in test_samples:
            text = sample.get(text_field, "")
            if not isinstance(text, str) or not text:
                continue
            res.n_test_samples += 1
            tokens = self._tokenize(text)

            hit_docs: set[int] = set()
            for h in self._ngram_hashes(tokens):
                if h in self._index:
                    hit_docs.update(self._index[h])

            if hit_docs:
                key = sample.get("id", f"sample-{res.n_test_samples}")
                res.hits[key] = len(hit_docs)
                contaminated_docs.update(hit_docs)

        res.n_docs_checked = self._n_indexed_docs
        res.n_docs_contaminated = len(contaminated_docs)
        res.elapsed_sec = time.perf_counter() - t0
        return res


class ExactMatchDetector:
    """精确文档级匹配检测。

    作为基线：只能抓"整篇完全相同的文档"。
    预期召回率远低于 n-gram 方法，但可用于对比。
    """

    def __init__(self) -> None:
        self.name = "exact"
        self._hashes: set[str] = set()
        self._n = 0

    @staticmethod
    def _hash_text(text: str) -> str:
        normalized = " ".join(text.split())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def build_index(self, docs: Iterable[dict], text_field: str = "text",
                    verbose: bool = True) -> "ExactMatchDetector":
        for doc in docs:
            text = doc.get(text_field, "")
            if isinstance(text, str) and text:
                self._hashes.add(self._hash_text(text))
                self._n += 1
        if verbose:
            print(f"[污染检测/精确] 索引 {len(self._hashes):,} 篇文档")
        return self

    def check(self, test_samples: Iterable[dict],
              text_field: str = "text") -> ContaminationResult:
        t0 = time.perf_counter()
        res = ContaminationResult(method=self.name)
        for sample in test_samples:
            text = sample.get(text_field, "")
            if not isinstance(text, str) or not text:
                continue
            res.n_test_samples += 1
            if self._hash_text(text) in self._hashes:
                key = sample.get("id", f"sample-{res.n_test_samples}")
                res.hits[key] = 1
                res.n_docs_contaminated += 1
        res.n_docs_checked = self._n
        res.elapsed_sec = time.perf_counter() - t0
        return res


# ================================================================ 受控实验
def inject_contamination(
    train_docs: list[dict],
    n_inject: int = 20,
    mode: str = "verbatim",
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """在训练语料中注入已知污染，用于测试检测器。

    Args:
        train_docs: 训练文档（会被修改）
        n_inject: 注入多少条
        mode: 注入方式
              verbatim  - 直接把训练文档当作评测样本（完全污染）
              truncated - 取训练文档的前半段（部分污染）
              shuffled  - 打乱句子顺序（难以检测的污染）

    Returns:
        (修改后的训练文档, 注入的评测样本)
    """
    rng = random.Random(seed)
    docs = [dict(d) for d in train_docs]
    test_samples: list[dict] = []

    indices = rng.sample(range(len(docs)), min(n_inject, len(docs)))

    for i, idx in enumerate(indices):
        text = docs[idx].get("text", "")
        if mode == "verbatim":
            sample_text = text
        elif mode == "truncated":
            # 取前半段
            half = len(text) // 2
            sample_text = text[:half]
        elif mode == "shuffled":
            # 打乱句子顺序：局部 n-gram 保留，整体结构变化
            sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
            rng.shuffle(sentences)
            sample_text = " ".join(sentences)
        else:
            raise ValueError(f"未知注入模式: {mode}")

        test_samples.append({
            "id": f"injected-{mode}-{i}",
            "text": sample_text,
            "source_doc_idx": idx,
        })

    return docs, test_samples


def make_clean_samples(n: int, seed: int = 42) -> list[dict]:
    """生成**不含污染**的评测样本（用于测误报率）。

    这些样本与训练语料无关，检测器不应报告任何污染。
    """
    rng = random.Random(seed)
    # 用随机词序列构造"不像训练语料"的文本
    vocab = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta",
             "eta", "theta", "iota", "kappa", "lambda", "mu"]
    samples = []
    for i in range(n):
        words = [rng.choice(vocab) for _ in range(200)]
        samples.append({
            "id": f"clean-{i}",
            "text": " ".join(words),
        })
    return samples
