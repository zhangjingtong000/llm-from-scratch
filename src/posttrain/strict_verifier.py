"""精确 verifier：只认可"输出就是答案"的样本。

## 问题

上一版 `strict_verifier` 的"候选段提取"过于宽松：

| 标准 | 正样本数 | 精确匹配占比 |
| --- | --- | --- |
| contains | 19 | **0.0%** |
| strict | 26（**更多**！） | **0.0%** |

**`strict` 比 `contains` 还宽松** —— 因为它从输出中提取任意数字作为候选，
而 `contains` 至少要求完整答案串出现。

**真实情况**：384 次采样中，**正确的样本数是 0**。
所谓"4.95% 的正样本率"完全是"偶然含数字"的假象。

## 本模块的设计

提供**真正严格**的判定，用于得到可信的"真实正确率"。

| 级别 | 判定 |
| --- | --- |
| `exact_only` | 去空白后**完全等于**答案 |
| `starts_with` | 输出**以答案开头**（允许尾部噪声） |
| `first_match` | 输出的**第一个数字**等于答案；答案非数字时退化为「去空白后以答案开头」 |

`first_match` 是最实用的一级：它模拟"模型先给出答案，然后继续生成"的
常见情形，同时排除"答案出现在中间/末尾"的偶然命中。

用法::

    from posttrain.strict_verifier import verify_true
    ok, reward = verify_true(task, response, level="first_match")
"""

from __future__ import annotations

import re

import regex


def _norm(s: str) -> str:
    """归一化：去所有空白、转小写。"""
    return regex.sub(r"\s+", "", str(s)).lower()


def _norm_num(s: str) -> str:
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(f)
    except (ValueError, OverflowError):
        return s


def verify_true(task, response: str, level: str = "first_match"
                ) -> tuple[bool, float]:
    """严格判定：只认可真正正确的输出。

    Args:
        task: 含 answer 的任务
        response: 模型输出
        level:
          - "exact_only" : 去空白后完全等于答案（最严）
          - "first_match": 输出的第一个数字等于答案
          - "starts_with": 输出以答案开头

    Returns:
        (是否正确, 奖励)
    """
    ans = _norm(_norm_num(str(task.answer)))
    resp_raw = response.strip()
    if not resp_raw:
        return False, 0.0

    if level == "exact_only":
        ok = _norm(_norm_num(resp_raw)) == ans
        return ok, (1.0 if ok else 0.0)

    if level == "first_match":
        # ---- 数字答案：取输出中的第一个数字
        if re.fullmatch(r"-?\d+(?:\.\d+)?", ans):
            nums = re.findall(r"-?\d+(?:\.\d+)?", resp_raw)
            if not nums:
                return False, 0.0
            ok = _norm_num(nums[0]) == ans
            return ok, (1.0 if ok else 0.0)

        # ---- 非数字答案（如 `Repeat: a` 期望 `a`）
        #
        # 原实现只提取数字，所以对字母答案是**结构性返回 False** ——
        # 这不是"判定严格"，而是判定失效：任何字母任务在这个级别下
        # 正确率恒为 0，与模型行为无关。
        #
        # 后果（由独立复核发现）：`能力矩阵完整分析.md` §4.3 的
        # 「复制比加法难」这条结论，即使修好采样 padding bug，
        # **仍然不成立** —— 它有两个互相独立的缺陷。
        #
        # 修复：退化为「去空白后以答案开头」，保留 first_match
        # 「先给出答案、再输出尾部噪声」的原语义。
        ok = bool(ans) and _norm(resp_raw).startswith(ans)
        return ok, (1.0 if ok else 0.0)

    if level == "starts_with":
        ok = _norm(resp_raw).startswith(ans) and ans
        return bool(ok), (1.0 if ok else 0.0)

    raise ValueError(f"未知 level: {level}")


def verify_true_multi(task, response: str) -> dict:
    """在三个严格级别下判定，用于分析。"""
    out = {}
    for lv in ("exact_only", "first_match", "starts_with"):
        ok, _ = verify_true(task, response, level=lv)
        out[lv] = ok
    # 附加特征
    nums = re.findall(r"-?\d+(?:\.\d+)?", response)
    out["n_numbers"] = len(nums)
    out["first_number"] = nums[0] if nums else None
    out["length"] = len(response)
    # 是否纯数字+空白
    out["digit_only"] = bool(re.fullmatch(r"[\d\s.,\-]+", response.strip()))
    return out


# ================================================================ 向后兼容
# 早期脚本引用了 verify_strict / verify_multi_level / build_easy_add_tasks，
# 保留这些接口，但它们 **不是** 严格判定，仅用于历史对照。
ANSWER_TAGS = ("ANSWER", "Answer", "answer", "Result", "Output")


def _extract_candidates(text: str) -> list[str]:
    """从输出中提取候选答案段（宽松策略，仅用于历史对照）。"""
    candidates: list[str] = []
    t = text.strip()
    for tag in ANSWER_TAGS:
        m = re.search(rf"{tag}\s*[:：]?\s*(.+)", t, re.IGNORECASE)
        if m:
            seg = re.split(r"[\n.。]", m.group(1))[0].strip()
            if seg:
                candidates.append(seg)
    for m in re.finditer(r"\b(\d+(?:\s+\d+){1,})\b", t):
        candidates.append(m.group(1).strip())
    nums = re.findall(r"-?\d+", t)
    if nums:
        candidates.append(nums[-1])
        candidates.append(nums[0])
    stripped = re.sub(r"[^\w\s]", " ", t).strip()
    if stripped:
        candidates.append(stripped)
    seen, out = set(), []
    for c in candidates:
        k = _norm(c)
        if k and k not in seen:
            seen.add(k)
            out.append(c)
    return out


def verify_strict(task, response: str, level: str = "strict"
                  ) -> tuple[bool, float]:
    """四级严格度的验证（历史接口，**不建议用于新实验**）。

    ⚠️ 实测发现 `strict` 级别**比 `contains` 更宽松**
    （因为它提取任意数字作为候选）。新实验请用 `verify_true`。

    Args:
        level: contains | answer_tag | strict | exact
    """
    ans = _norm(_norm_num(str(task.answer)))
    resp = _norm(response)
    if not resp:
        return False, 0.0

    if level == "contains":
        return (ans in resp), (1.0 if ans in resp else 0.0)
    if level == "answer_tag":
        has_tag = any(tag.lower() in resp for tag in ANSWER_TAGS)
        ok = has_tag and (ans in resp)
        return ok, (1.0 if ok else 0.0)
    if level == "strict":
        for c in _extract_candidates(response):
            if _norm(_norm_num(c)) == ans:
                return True, 1.0
        return False, 0.0
    if level == "exact":
        cleaned = _norm(re.sub(r"[^\w\s]", " ", response))
        ok = _norm(_norm_num(cleaned)) == ans
        return ok, (1.0 if ok else 0.0)
    raise ValueError(f"未知的 level: {level}")


def verify_multi_level(task, response: str) -> dict:
    """在四个历史级别下验证（用于对照）。"""
    out = {}
    for lv in ("contains", "answer_tag", "strict", "exact"):
        ok, _ = verify_strict(task, response, level=lv)
        out[lv] = ok
    out["n_numeric_tokens"] = len(re.findall(r"\d+", response))
    out["n_chars"] = len(response)
    # 同时给出真正严格的判定
    for lv in ("exact_only", "first_match", "starts_with"):
        ok, _ = verify_true(task, response, level=lv)
        out[f"true_{lv}"] = ok
    return out


def build_easy_add_tasks():
    """构造个位数加法任务（供历史脚本使用）。"""
    from posttrain.rlvr import VerifiableTask
    return [
        VerifiableTask(f"a-{a}-{b}", f"What is {a} + {b}?",
                       str(a + b), "arithmetic")
        for a in range(1, 4) for b in range(1, 4)
    ]
