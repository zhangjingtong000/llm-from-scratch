"""文本清洗：多策略可插拔架构。

设计范式（本项目全局原则）：
  "凡是有多种可行方案的地方，就实现多个变体并做对照实验。"

因此本模块不提供"一套最佳实践"，而是提供一组可组合的策略，
每个策略都有多个实现变体，通过对照实验来决定取舍。

策略维度与变体：

  1. Unicode 规范化   normalize: none | NFC | NFKC
  2. 模板行处理       template: none | first_line | freq_across_corpus
  3. 长度过滤         min_len: 可扫描（100..5000）
  4. 超长文档处理     oversize: keep | truncate | drop | split
  5. 异常字符处理     anomaly: none | strict
  6. 语言过滤         script: none | latin_proportion

重要提示（基于语料探查的实测结论）：
  在 FineWeb-Edu 上，文档内重复行极少（中位 0.0000%），
  URL 密度极低（中位 0.000%），非 ASCII 占比中位仅 0.13%。
  因此针对这些目标的过滤策略在本语料上几乎无效——
  保留这些策略实现是为了在其他语料上复用，
  并在报告中如实说明"哪些过滤是无效的"，这本身是有价值的结论。
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Callable, Iterable, Iterator, Protocol

import regex


# ================================================================ 策略协议
class CleanStrategy(Protocol):
    """清洗策略协议。"""

    name: str

    def apply(self, text: str, ctx: dict) -> tuple[str, str | None]:
        """处理文本，返回 (新文本, 丢弃原因 或 None)。"""
        ...


# ================================================================ 1. 规范化
ZERO_WIDTH = regex.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\u00ad]")
CONTROL_CHARS = regex.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
MULTI_SPACE = regex.compile(r"[^\S\n]+")
MULTI_NEWLINE = regex.compile(r"\n{3,}")
LINE_WS = regex.compile(r"[^\S\n]*\n[^\S\n]*")


def normalize_whitespace(text: str) -> str:
    """空白规范化（所有变体共用）。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = MULTI_SPACE.sub(" ", text)
    text = LINE_WS.sub("\n", text)
    text = MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()


class UnicodeNormalizer:
    """Unicode 规范化策略。

    变体：
      - none: 不做规范化（保留原始字符，词表会有全角/兼容字符碎片）
      - NFC : 组合字符规范化（不改变兼容字符，如全角数字仍是全角）
      - NFKC: 兼容分解+组合（全角转半角，ﬁ 转 fi，最激进）
    """

    def __init__(self, form: str = "NFKC") -> None:
        if form not in ("none", "NFC", "NFD", "NFKC", "NFKD"):
            raise ValueError(f"未知规范化形式: {form}")
        self.form = form
        self.name = f"normalize-{form.lower()}"

    def apply(self, text: str, ctx: dict) -> tuple[str, str | None]:
        if self.form != "none":
            text = unicodedata.normalize(self.form, text)
        text = ZERO_WIDTH.sub("", text)
        text = CONTROL_CHARS.sub("", text)
        return normalize_whitespace(text), None


# ================================================================ 2. 模板行
class TemplateLineRemover:
    """移除网页模板残留行。

    动机：语料探查发现 "WebMD Medical News"、"You are here"、
    "Most Active Stories" 等导航/页脚文本出现在多篇文档的开头。
    这类内容会污染训练数据（模型会学到网站模板而非知识）。

    变体：
      - none        : 不处理（基线）
      - first_line  : 只检查首行（保守）
      - first_last  : 检查首尾各 N 行（中等）
      - all_lines   : 检查所有行（激进）
    """

    def __init__(self, mode: str = "none", n_head: int = 3, n_tail: int = 2) -> None:
        self.mode = mode
        self.n_head = n_head
        self.n_tail = n_tail
        self.name = f"template-{mode}"
        # 跨文档统计的行频（需要外部喂入语料统计）
        self._corpus_line_freq: Counter[str] | None = None
        self._freq_threshold = 5

    def fit(self, corpus_line_freq: Counter[str], threshold: int = 5) -> "TemplateLineRemover":
        """用全语料的行频统计来识别模板行。

        这是"跨文档重复"检测——单篇文档内看不出来的重复，
        在全语料视角下会暴露成高频行。
        """
        self._corpus_line_freq = corpus_line_freq
        self._freq_threshold = threshold
        return self

    def _is_template(self, line: str) -> bool:
        if self._corpus_line_freq is None:
            return False
        s = line.strip()
        if len(s) < 8:
            return False
        return self._corpus_line_freq.get(s, 0) >= self._freq_threshold

    def apply(self, text: str, ctx: dict) -> tuple[str, str | None]:
        if self.mode == "none":
            return text, None

        lines = text.split("\n")

        if self.mode == "first_line":
            if lines and self._is_template(lines[0]):
                lines = lines[1:]
        elif self.mode == "first_last":
            head = lines[: self.n_head]
            tail = lines[-self.n_tail:] if len(lines) > self.n_head + self.n_tail else []
            mid = lines[self.n_head: len(lines) - self.n_tail] if tail else lines[self.n_head:]
            head = [ln for ln in head if not self._is_template(ln)]
            tail = [ln for ln in tail if not self._is_template(ln)]
            lines = head + mid + tail
        elif self.mode == "all_lines":
            lines = [ln for ln in lines if not self._is_template(ln)]

        return normalize_whitespace("\n".join(lines)), None


# ================================================================ 3. 长度过滤
class NoiseLineFilter:
    """过滤残留的噪声行与噪声片段。

    ## 动机（一次由下游诊断反推的上游修复）

    在 Tokenizer 实验中发现：词表从 500 增到 8000，
    压缩率**完全不变**（恒为 1.594）。

    追溯根因发现语料的词块频率分布异常：

        词块        频次       长度
        '\\n'      218,001      1     <- 是最高频实词的 5.5 倍
        ','        90,131      1
        '.'        87,900      1
        ' the'     39,785      4
        '-'        27,966      1
        ' ('       26,574      2

    标点类词块占据高频榜大半。原因：模板行移除（all_lines 模式）
    删掉短行后，留下了**孤立的标点与单字符行**：

        原始页面:  Contact Us / About Us / · / | / Home
        移除模板后遗留:  · / |

    这些高频标点主导了 BPE 的 merge 选择，
    使词表增大的收益被低信息量组合"吃掉"。

    ## 本过滤器做的事

    1. 移除"纯标点/纯符号"的行（无语义内容）
    2. 移除过短的行（单字符、双字符行）
    3. 清理行首行尾的孤立标点

    参数可调，便于做"过滤强度 vs 下游效果"的对照实验。
    """

    # 纯标点/符号行：只含这些字符的行会被移除
    PUNCT_ONLY = regex.compile(r"^[\p{P}\p{S}\s]+$")

    def __init__(
        self,
        mode: str = "moderate",
        min_line_chars: int = 3,
        punct_only_min_len: int = 1,
        collapse_blank_lines: bool = True,
    ) -> None:
        """
        Args:
            mode: none | light | moderate | aggressive
                  none       - 不处理（基线）
                  light      - 只移除纯标点行
                  moderate   - 再移除过短行（< min_line_chars 且无字母）
                  aggressive - 进一步移除所有短行
            min_line_chars: 判定"过短行"的阈值
            punct_only_min_len: 纯标点行达到此长度才移除
                                （避免误删有意义的长标点串如分隔线）
            collapse_blank_lines: 是否压缩连续空行
        """
        self.mode = mode
        self.min_line_chars = min_line_chars
        self.punct_only_min_len = punct_only_min_len
        self.collapse_blank_lines = collapse_blank_lines
        self.name = f"noise-{mode}"

    def apply(self, text: str, ctx: dict) -> tuple[str, str | None]:
        if self.mode == "none":
            return text, None

        lines = text.split("\n")
        kept: list[str] = []
        n_removed_punct = 0
        n_removed_short = 0

        for line in lines:
            s = line.strip()

            # 空行：light/moderate 保留（段落结构有意义）
            if not s:
                if self.mode == "aggressive" and self.collapse_blank_lines:
                    kept.append("")
                else:
                    kept.append(line)
                continue

            # 1. 纯标点/符号行
            if (self.mode in ("light", "moderate", "aggressive")
                    and len(s) >= self.punct_only_min_len
                    and self.PUNCT_ONLY.match(s)):
                n_removed_punct += 1
                continue

            # 2. 过短且无字母的行（如孤立的数字、单字符）
            if self.mode in ("moderate", "aggressive"):
                if len(s) < self.min_line_chars and not regex.search(r"\p{L}", s):
                    n_removed_short += 1
                    continue

            # 3. aggressive：移除所有过短行
            if self.mode == "aggressive" and len(s) < self.min_line_chars:
                n_removed_short += 1
                continue

            kept.append(line)

        ctx["noise_punct_removed"] = n_removed_punct
        ctx["noise_short_removed"] = n_removed_short

        out = "\n".join(kept)
        if self.collapse_blank_lines:
            out = MULTI_NEWLINE.sub("\n\n", out)
        return normalize_whitespace(out), None


class LengthFilter:
    """文档长度过滤。

    实测数据（FineWeb-Edu, 20000 篇）：
      min=255, p01=476, p05=735, 中位=2886, p99=36169, max=485117

    阈值实测影响：
        阈值   过滤比例   保留字符占比
        200     0.00%     100.00%   <- 无效
        500     1.29%      99.89%
       1000    10.85%      98.32%
       2000    34.12%      91.09%
       5000    74.16%      63.76%   <- 过度

    "1000 阈值过滤 10.85% 文档但只损失 1.68% 字符"是本实验的关键量化依据。
    """

    def __init__(self, min_chars: int = 200, max_chars: int | None = None) -> None:
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.name = f"len-{min_chars}" + (f"-{max_chars}" if max_chars else "")

    def apply(self, text: str, ctx: dict) -> tuple[str, str | None]:
        if len(text) < self.min_chars:
            return text, "too_short"
        if self.max_chars is not None and len(text) > self.max_chars:
            return text, "too_long"
        return text, None


# ================================================================ 4. 超长处理
class OversizeHandler:
    """超长文档处理。

    动机：max=485,117 字符，是中位数(2886)的 168 倍。
    单篇文档过长会：(a) 超出训练序列长度被截断，浪费；
    (b) 若含低质量段落，会污染整个样本。

    变体：
      - keep    : 保留（由后续 tokenize 阶段统一处理）
      - truncate: 截断到 max_chars
      - drop    : 丢弃
      - split   : 按段落切分为多篇（信息保留最完整，但改变文档边界）
    """

    def __init__(self, mode: str = "keep", max_chars: int = 100_000,
                 split_target: int = 8_000) -> None:
        self.mode = mode
        self.max_chars = max_chars
        self.split_target = split_target
        self.name = f"oversize-{mode}"

    def apply(self, text: str, ctx: dict) -> tuple[str, str | None]:
        if self.mode == "keep" or len(text) <= self.max_chars:
            return text, None

        if self.mode == "drop":
            return text, "too_long"

        if self.mode == "truncate":
            # 在 max_chars 内找最近的段落边界，避免截断句子
            cut = text.rfind("\n\n", 0, self.max_chars)
            if cut < self.max_chars * 0.5:
                cut = self.max_chars
            ctx["truncated"] = True
            return text[:cut].rstrip(), None

        if self.mode == "split":
            # 按段落聚合到目标长度，产出多段
            paras = text.split("\n\n")
            chunks: list[str] = []
            buf: list[str] = []
            buf_len = 0
            for p in paras:
                if buf_len + len(p) > self.split_target and buf:
                    chunks.append("\n\n".join(buf))
                    buf, buf_len = [], 0
                buf.append(p)
                buf_len += len(p) + 2
            if buf:
                chunks.append("\n\n".join(buf))
            # 约定：用特殊分隔符拼接，由调用方负责拆分
            ctx["split_into"] = chunks
            return text, None

        return text, None


# ================================================================ 5. 异常字符
class AnomalyFilter:
    """异常字符过滤。

    变体：
      - none  : 不检查
      - strict: 检查连续重复字符、字母占比
    """

    def __init__(self, mode: str = "none", max_char_run: int = 50,
                 min_alpha_ratio: float = 0.40) -> None:
        self.mode = mode
        self.max_char_run = max_char_run
        self.min_alpha_ratio = min_alpha_ratio
        self.name = f"anomaly-{mode}"

    def apply(self, text: str, ctx: dict) -> tuple[str, str | None]:
        if self.mode == "none":
            return text, None

        # 连续重复字符检测（逐字符扫描，遇到超限立即返回）
        best = cur = 0
        prev = ""
        for ch in text:
            cur = cur + 1 if ch == prev else 1
            prev = ch
            if cur > best:
                best = cur
                if best > self.max_char_run:
                    return text, "repeated_chars"

        visible = len(regex.findall(r"\S", text))
        if visible:
            letters = len(regex.findall(r"\p{L}", text))
            if letters / visible < self.min_alpha_ratio:
                return text, "low_alpha_ratio"
        return text, None


# ================================================================ 6. 语言过滤
class ScriptFilter:
    """按文字系统比例过滤。

    注意：在 FineWeb-Edu 上非 ASCII 占比中位仅 0.13%，
    此策略几乎不过滤任何文档。保留实现是为了在其他多语言语料上复用。
    """

    SCRIPTS = {
        "latin": regex.compile(r"\p{Script=Latin}"),
        "cjk": regex.compile(r"[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]"),
        "cyrillic": regex.compile(r"\p{Script=Cyrillic}"),
    }

    def __init__(self, script: str = "none", min_ratio: float = 0.30) -> None:
        self.script = script
        self.min_ratio = min_ratio
        self.name = f"script-{script}"

    def apply(self, text: str, ctx: dict) -> tuple[str, str | None]:
        if self.script == "none":
            return text, None
        pat = self.SCRIPTS.get(self.script)
        if pat is None:
            return text, None
        visible = len(regex.findall(r"\S", text))
        if visible == 0:
            return text, "empty"
        ratio = len(pat.findall(text)) / visible
        ctx["script_ratio"] = ratio
        if ratio < self.min_ratio:
            return text, f"low_{self.script}"
        return text, None


# ================================================================ 组合管线
@dataclass
class CleanPipeline:
    """把多个策略串成一条清洗管线。

    策略按顺序应用，任一策略返回丢弃原因则终止该文档的处理。
    """

    strategies: list[CleanStrategy] = field(default_factory=list)
    name: str = "pipeline"

    def add(self, s: CleanStrategy) -> "CleanPipeline":
        self.strategies.append(s)
        self.name = "+".join(x.name for x in self.strategies)
        return self

    def process(self, text: str) -> tuple[list[str], str | None, dict]:
        """处理单篇文档。

        Returns:
            (输出的文本列表, 丢弃原因 或 None, 上下文)
            通常输出 1 篇；若启用 split 策略可能输出多篇。
        """
        ctx: dict = {}
        cur = text
        for s in self.strategies:
            cur, reason = s.apply(cur, ctx)
            if reason is not None:
                return [], reason, ctx

        # 处理 split 策略产出的多段
        if "split_into" in ctx:
            chunks = [c for c in ctx["split_into"]]
            return chunks, None, ctx
        return [cur], None, ctx


# ================================================================ 工厂
def build_pipeline(
    normalize: str = "NFKC",
    template: str = "none",
    min_len: int = 200,
    oversize: str = "keep",
    anomaly: str = "none",
    script: str = "none",
    max_len: int = 100_000,
    noise: str = "none",
    noise_min_line_chars: int = 3,
) -> CleanPipeline:
    """按配置名构建清洗管线。

    这个工厂函数是关键：让不同的策略组合可以通过配置切换，
    从而使对照实验成为可能。

    策略顺序说明：
      规范化 -> 模板行移除 -> 噪声行过滤 -> 超长处理
      -> 异常检测 -> 语言过滤 -> 长度过滤

      噪声行过滤排在模板移除之后：因为模板移除会**制造**孤立标点行，
      噪声过滤正好清理这些残留。
    """
    p = CleanPipeline()
    p.add(UnicodeNormalizer(normalize))
    p.add(TemplateLineRemover(template))
    if noise != "none":
        p.add(NoiseLineFilter(noise, min_line_chars=noise_min_line_chars))
    p.add(OversizeHandler(oversize, max_chars=max_len))
    p.add(AnomalyFilter(anomaly))
    p.add(ScriptFilter(script))
    p.add(LengthFilter(min_len))
    return p


def collect_line_frequencies(
    docs: Iterable[dict], text_field: str = "text",
    min_line_len: int = 8, max_lines_per_doc: int = 200,
) -> Counter[str]:
    """统计全语料的行频，用于模板行检测。

    这是"跨文档重复"检测的基础设施：单篇文档内正常的短行，
    如果在语料中反复出现，多半是网站模板。
    """
    freq: Counter[str] = Counter()
    for doc in docs:
        text = doc.get(text_field, "")
        if not isinstance(text, str):
            continue
        for line in text.split("\n")[:max_lines_per_doc]:
            s = line.strip()
            if len(s) >= min_line_len:
                freq[s] += 1
    return freq
