"""质量过滤：多策略实现。

质量过滤是数据管线中"最主观"的环节——没有唯一正确答案，
因此特别适合用对照实验来支撑决策。本模块实现三类方法：

  A. 启发式规则过滤 (HeuristicFilter)
     基于字符统计、词频、重复度等可解释规则。
     优点：快、可解释、无依赖。缺点：规则需人工设计，覆盖不全。

  B. 词表打分过滤 (WordListFilter)
     用高频词/停用词表判断文本是否像自然语言。
     参考 Gopher 论文的规则集。
     优点：对"导航文本堆砌"效果显著（这类文本实词密度异常）。

  C. NSFW / 垃圾内容过滤 (NSFWFilter)
     基于关键词规则过滤色情、赌博等垃圾站点。
     这是预训练数据的必要环节——CC 原始数据中含大量此类内容。

  D.（可选）分类器打分 (ClassifierFilter)
     用轻量分类器（如 fastText 或朴素贝叶斯）打分。
     本项目从零训练一个简单的线性分类器，用于对比规则法与学习法。

## 为什么质量过滤需要对照

不同过滤强度会显著改变数据量与质量，存在权衡：
  - 过滤弱：保留垃圾数据，模型学到噪声模式
  - 过滤强：删除长尾但有效的内容，降低多样性

因此本模块的对照实验目标与去重模块一致：找到强度与保留率的权衡曲线。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Protocol

import regex


# ================================================================ 协议
class QualityFilter(Protocol):
    """质量过滤器协议。"""

    name: str

    def score(self, text: str) -> float:
        """给文本打质量分（0-1，越高越好）。"""
        ...

    def passes(self, text: str, threshold: float = 0.5) -> tuple[bool, str | None]:
        """判断是否通过过滤。"""
        ...


# ================================================================ A. 启发式
# Gopher 风格的停用词（英文）
ENGLISH_STOPWORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i",
    "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
    "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
    "or", "an", "will", "my", "one", "all", "would", "there", "their",
    "what", "so", "up", "out", "if", "about", "who", "get", "which", "go",
    "me", "when", "make", "can", "like", "time", "no", "just", "him", "know",
    "take", "people", "into", "year", "your", "good", "some", "could", "them",
    "see", "other", "than", "then", "now", "look", "only", "come", "its",
    "over", "think", "also", "back", "after", "use", "two", "how", "our",
    "work", "first", "well", "way", "even", "new", "want", "because", "any",
    "these", "give", "day", "most", "us", "is", "are", "was", "were", "been",
    "has", "had", "does", "did", "should", "may", "must", "might", "shall",
}

# 中文常用停用词（用于判断中文文本是否像自然语言）
CHINESE_STOPWORDS = {
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都",
    "一", "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会",
    "着", "没有", "看", "好", "自己", "这", "那", "他", "她", "它",
    "们", "个", "中", "为", "以", "于", "与", "对", "从", "但", "而",
    "并", "或", "等", "被", "把", "让", "使", "可以", "这个", "那个",
}


@dataclass
class HeuristicConfig:
    """启发式过滤的阈值配置。

    阈值取自通用启发式（Gopher 等）与语料探查，可按实际语料调整。
    """

    # 最小/最大文档长度
    min_chars: int = 200
    max_chars: int = 200_000
    # 平均词长（Gopher 建议 3-10）
    min_mean_word_len: float = 3.0
    max_mean_word_len: float = 10.0
    # 行平均长度下限（过滤导航文本：这类文本行极短）
    min_mean_line_len: float = 20.0
    # 重复行比例上限
    max_dup_line_ratio: float = 0.30
    # 重复字符 n-gram 比例上限（衡量"模板化"程度）
    max_top_ngram_ratio: float = 0.20
    # 字母占比下限
    min_alpha_ratio: float = 0.50
    # 数字占比上限
    max_digit_ratio: float = 0.20
    # 停用词占比下限（自然语言应有足够功能词）
    min_stopword_ratio: float = 0.02


class HeuristicFilter:
    """启发式规则质量过滤。

    这些规则参考 Gopher (Rae et al. 2021) 与 C4 (Raffel et al. 2020)
    的清洗规则，并针对本语料做了调整。
    """

    def __init__(self, cfg: HeuristicConfig | None = None) -> None:
        self.cfg = cfg or HeuristicConfig()
        self.name = "heuristic"

    def score(self, text: str) -> float:
        """综合打分：各子指标通过率的平均值。"""
        cfg = self.cfg
        checks: list[bool] = []

        # 长度
        checks.append(cfg.min_chars <= len(text) <= cfg.max_chars)

        words = text.split()
        # 平均词长
        if words:
            mean_wl = sum(len(w) for w in words) / len(words)
            checks.append(cfg.min_mean_word_len <= mean_wl <= cfg.max_mean_word_len)
        else:
            checks.append(False)

        # 行平均长度（导航文本的行极短）
        lines = [ln for ln in text.split("\n") if ln.strip()]
        if lines:
            mean_ll = sum(len(ln) for ln in lines) / len(lines)
            checks.append(mean_ll >= cfg.min_mean_line_len)
        else:
            checks.append(False)

        # 重复行比例
        if lines:
            stripped = [ln.strip() for ln in lines if len(ln.strip()) >= 20]
            if stripped:
                dup_ratio = 1 - len(set(stripped)) / len(stripped)
                checks.append(dup_ratio <= cfg.max_dup_line_ratio)
            else:
                checks.append(True)

        # 字母与数字占比
        visible = len(regex.findall(r"\S", text))
        if visible:
            letters = len(regex.findall(r"\p{L}", text))
            digits = len(regex.findall(r"\p{N}", text))
            checks.append(letters / visible >= cfg.min_alpha_ratio)
            checks.append(digits / visible <= cfg.max_digit_ratio)

        # 停用词比例
        if words:
            low = [w.lower().strip(".,!?;:\"'()[]{}") for w in words]
            n_stop = sum(1 for w in low if w in ENGLISH_STOPWORDS)
            n_stop += sum(1 for w in words if w in CHINESE_STOPWORDS)
            checks.append(n_stop / len(words) >= cfg.min_stopword_ratio)

        return sum(checks) / len(checks) if checks else 0.0

    def passes(self, text: str, threshold: float = 0.5) -> tuple[bool, str | None]:
        if len(text) < self.cfg.min_chars:
            return False, "too_short"
        if len(text) > self.cfg.max_chars:
            return False, "too_long"

        words = text.split()
        if not words:
            return False, "no_words"

        mean_wl = sum(len(w) for w in words) / len(words)
        if mean_wl < self.cfg.min_mean_word_len:
            return False, "low_mean_word_len"
        if mean_wl > self.cfg.max_mean_word_len:
            return False, "high_mean_word_len"

        lines = [ln for ln in text.split("\n") if ln.strip()]
        if not lines:
            return False, "no_lines"
        mean_ll = sum(len(ln) for ln in lines) / len(lines)
        if mean_ll < self.cfg.min_mean_line_len:
            return False, "low_mean_line_len"

        stripped = [ln.strip() for ln in lines if len(ln.strip()) >= 20]
        if stripped:
            dup_ratio = 1 - len(set(stripped)) / len(stripped)
            if dup_ratio > self.cfg.max_dup_line_ratio:
                return False, "high_dup_line_ratio"

        visible = len(regex.findall(r"\S", text))
        if visible:
            letters = len(regex.findall(r"\p{L}", text))
            if letters / visible < self.cfg.min_alpha_ratio:
                return False, "low_alpha_ratio"
            digits = len(regex.findall(r"\p{N}", text))
            if digits / visible > self.cfg.max_digit_ratio:
                return False, "high_digit_ratio"

        low = [w.lower().strip(".,!?;:\"'()[]{}") for w in words]
        n_stop = sum(1 for w in low if w in ENGLISH_STOPWORDS)
        n_stop += sum(1 for w in words if w in CHINESE_STOPWORDS)
        if n_stop / len(words) < self.cfg.min_stopword_ratio:
            return False, "low_stopword_ratio"

        return True, None


# ================================================================ C. NSFW
class NSFWFilter:
    """NSFW 与垃圾内容过滤。

    背景：Common Crawl 原始数据中混杂大量色情、赌博、诈骗站点。
    实测样本中，单文件内即可见多个色情站点页面。这类数据必须过滤。

    实现方式：基于多语言关键词规则的快速匹配。
    优点：快、可解释、无需额外模型。缺点：可能误伤正常讨论。

    设计考虑：
      - 使用词边界匹配（对英文）与直接子串匹配（对中文）避免误伤
      - 分为"强信号"（直接判定）与"弱信号"（累计计分）两级
      - 阈值可调，便于做过滤强度对照实验

    说明：本模块的实现用于数据清洗技术目的，
    报告中只汇报统计数字，不展示具体垃圾内容。
    """

    # 强信号：出现即判定（这些词几乎只出现在垃圾站点）
    STRONG_PATTERNS = [
        # 英文成人内容站点常见词
        r"\b(porn|xxx|milf|hentai|escort|webcam\s+sex)\b",
        # 中文成人内容站点常见词
        "色情", "淫水", "肉棒", "自慰", "做爱", "约炮", "嫖娼",
        # 赌博
        r"\b(casino|betting\s+site|online\s+slots)\b",
        "赌博网站", "博彩", "六合彩",
        # 诈骗/钓鱼常见
        r"\b(viagra|cialis|payday\s+loan)\b",
        "办证", "代开发票",
    ]

    # 弱信号：累计出现多次才判定
    WEAK_PATTERNS = [
        r"\b(sex|adult|nude|naked|dating)\b",
        r"\bbet\b", r"\bjackpot\b", r"\bcasino\b",
        "成人", "情色", "裸", "激情",
    ]

    def __init__(self, strong_weight: float = 1.0, weak_weight: float = 0.15,
                 threshold: float = 1.0) -> None:
        self.name = "nsfw"
        self.strong_weight = strong_weight
        self.weak_weight = weak_weight
        self.threshold = threshold

        self._strong = [regex.compile(p, regex.IGNORECASE) if p.startswith(r"\b")
                        else None for p in self.STRONG_PATTERNS]
        self._weak = [regex.compile(p, regex.IGNORECASE) if p.startswith(r"\b")
                      else None for p in self.WEAK_PATTERNS]

    def score(self, text: str) -> float:
        """返回 NSFW 得分（越高越可能是不良内容）。"""
        s = 0.0
        # 强信号
        for pat, txt in zip(self._strong, self.STRONG_PATTERNS):
            if pat is not None:
                n = len(pat.findall(text))
            else:
                n = text.count(txt)
            s += n * self.strong_weight

        # 弱信号
        for pat, txt in zip(self._weak, self.WEAK_PATTERNS):
            if pat is not None:
                n = len(pat.findall(text))
            else:
                n = text.count(txt)
            s += n * self.weak_weight

        return s

    def passes(self, text: str, threshold: float | None = None) -> tuple[bool, str | None]:
        """得分达到阈值则判定为不良内容。"""
        th = self.threshold if threshold is None else threshold
        s = self.score(text)
        if s >= th:
            return False, "nsfw"
        return True, None


# ================================================================ D. 分类器
class NaiveBayesQualityFilter:
    """朴素贝叶斯质量分类器（从零实现）。

    动机：规则法需要人工设计阈值，且难以捕捉复杂模式。
    本实现用**学习**的方式：先用规则法标注一批训练数据，
    再训练一个轻量分类器，对比学习法是否优于规则法。

    这是一个"规则 vs 学习"的对照实验载体。

    实现：多项朴素贝叶斯，基于字符/词 unigram 计数。
    训练数据来自：规则法判定为高质量的文档（正例）
                 与规则法判定为低质量的文档（负例）
    """

    def __init__(self, alpha: float = 1.0, max_features: int = 20_000) -> None:
        self.alpha = alpha  # 拉普拉斯平滑
        self.max_features = max_features
        self.name = "naive-bayes"

        self._pos_counts: Counter[str] = Counter()
        self._neg_counts: Counter[str] = Counter()
        self._pos_total = 0
        self._neg_total = 0
        self._pos_docs = 0
        self._neg_docs = 0
        self._vocab: set[str] = set()
        self._log_prior_pos = 0.0
        self._log_prior_neg = 0.0
        self._fitted = False

    @staticmethod
    def _tokenize(text: str, max_len: int = 2000) -> list[str]:
        """分词：用词 unigram + 字符二元组混合特征。

        - 词特征捕捉词汇模式
        - 字符二元组对中文和噪声文本更鲁棒
        """
        text = text[:max_len]
        words = regex.findall(r"\p{L}+", text.lower())
        chars = list(text)
        bigrams = [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
        return words + bigrams

    def fit(self, pos_texts: Iterable[str], neg_texts: Iterable[str]) -> "NaiveBayesQualityFilter":
        """训练分类器。"""
        for text in pos_texts:
            for tok in self._tokenize(text):
                self._pos_counts[tok] += 1
                self._pos_total += 1
            self._pos_docs += 1

        for text in neg_texts:
            for tok in self._tokenize(text):
                self._neg_counts[tok] += 1
                self._neg_total += 1
            self._neg_docs += 1

        total = self._pos_docs + self._neg_docs
        if total == 0:
            raise ValueError("训练数据为空")
        self._log_prior_pos = math.log(self._pos_docs / total)
        self._log_prior_neg = math.log(self._neg_docs / total)

        # 词表：取频次最高的特征
        all_counts = self._pos_counts + self._neg_counts
        self._vocab = {w for w, _ in all_counts.most_common(self.max_features)}
        self._fitted = True
        return self

    def score(self, text: str) -> float:
        """返回"高质量"的后验概率（近似）。"""
        if not self._fitted:
            raise RuntimeError("分类器未训练，请先调用 fit()")

        log_pos = self._log_prior_pos
        log_neg = self._log_prior_neg
        v = max(len(self._vocab), 1)

        for tok in self._tokenize(text):
            if tok not in self._vocab:
                continue
            log_pos += math.log(
                (self._pos_counts.get(tok, 0) + self.alpha) /
                (self._pos_total + self.alpha * v)
            )
            log_neg += math.log(
                (self._neg_counts.get(tok, 0) + self.alpha) /
                (self._neg_total + self.alpha * v)
            )

        # 用 log-sum-exp 转成概率
        m = max(log_pos, log_neg)
        p_pos = math.exp(log_pos - m)
        p_neg = math.exp(log_neg - m)
        return p_pos / (p_pos + p_neg)

    def passes(self, text: str, threshold: float = 0.5) -> tuple[bool, str | None]:
        if not self._fitted:
            raise RuntimeError("分类器未训练，请先调用 fit()")
        s = self.score(text)
        if s < threshold:
            return False, f"nb_score_{s:.2f}"
        return True, None


# ================================================================ 组合
@dataclass
class QualityPipeline:
    """质量过滤管线：依次应用多个过滤器。"""

    filters: list = field(default_factory=list)
    name: str = "quality"

    def add(self, f) -> "QualityPipeline":
        self.filters.append(f)
        self.name = "+".join(getattr(x, "name", "?") for x in self.filters)
        return self

    def check(self, text: str) -> tuple[bool, str | None, list[str]]:
        """依次检查所有过滤器。

        Returns:
            (是否通过, 首个拒绝原因, 所有触发的过滤器名)
        """
        triggered = []
        for f in self.filters:
            ok, reason = f.passes(text)
            if not ok:
                triggered.append(getattr(f, "name", "?"))
                return False, reason, triggered
        return True, None, triggered


def build_quality_pipeline(
    mode: str = "heuristic",
    nsfw: bool = True,
    cfg: HeuristicConfig | None = None,
) -> QualityPipeline:
    """构建质量过滤管线。

    Args:
        mode: heuristic / nsfw / both / none
        nsfw: 是否启用 NSFW 过滤
        cfg: 启发式过滤配置
    """
    p = QualityPipeline()
    if mode in ("heuristic", "both"):
        p.add(HeuristicFilter(cfg))
    if mode in ("nsfw", "both") or nsfw:
        p.add(NSFWFilter())
    return p
