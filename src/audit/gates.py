"""静默失效检测 gate 库。

把「规格」变成可执行断言，而不是把「数值」变成断言。

## 两条设计原则

**原则一：断言必须针对规格，而不是针对数值。**

不要断言 `loss < 0.01`。这类断言会**奖励**错误——
登记册里 SF-01 的 loss 是 1e-6，在任何数值阈值下都完美通过，
而那个模型连一个 token 都生成不出来。

要断言的是：
  - 「logits 的时间维必须与 labels 错开一位」
  - 「每个 pad 位都必须被 attention mask 屏蔽」
  - 「参数总量必须等于公式推导值」
  - 「偏置矩阵必须随距离单调递减」

数值达标不能推出规格满足；规格满足才能推出数值可信。

**原则二：「更好看」必须报警，不只是「变差」要报警。**

对进入结论的关键指标设**双向阈值**。理由很直接：
在正确的实现里，指标的改善应当有机制解释；
无法解释的改善与无法解释的恶化同样是警报。

这条单规范就能拦下登记册里的 SF-11（sort 从 0% 虚高到 67%）、
SF-10（judge accuracy 100%）、SF-20（R² 0.9982）、SF-15（loss 0.000597）。

## gate 分层（成本从低到高）

| Gate | 时机 | 内容 |
| --- | --- | --- |
| G0 契约层 | 每次提交 | shape/dtype/device + **语义契约** |
| G1 不变量层 | 每次提交 | 性质测试：守恒、单调、对称 |
| G2 审计层 | 每次训练启动 | 覆盖率、requires_grad 清单、派生量重算、退化检测 |
| G3 判据层 | 每次评测 | 全混淆矩阵、分母检查、三层 oracle 差值 |
| G4 统计层 | 每次实验 | 设计矩阵秩、可辨识性、等价检验 |
| G5 协议层 | 每次性能结论 | 计时规范 + 协议敏感性分析 |
| G6 元层 | 每版本 | 注入测试，量化 G0–G5 的检出率 |

每个函数返回 `GateResult`。`passed=False` 表示**该 gate 捕获了这个失效**。

## 与登记册的对应

每条 gate 的 docstring 里标注它对应哪几条静默失效案例。
没有案例对应的 gate 是候选的「橡皮图章」——它在注入实验里
唯一捕获数会是 0，应当被删除或加强。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

# 参数量公式的容差：允许 0（逐位精确）。
# 这里刻意不用相对容差——「差异 < 1%」正是把 gate 变成橡皮图章的第一步。
PARAM_TOLERANCE = 0


@dataclass
class GateResult:
    """一个 gate 在某个注入上的判定结果。"""

    gate: str            # "G0" .. "G5"
    name: str            # 具体断言名
    passed: bool         # True = 未发现异常（漏检）
    detail: str = ""

    @property
    def grade(self) -> str:
        """通过 → D0（未检出）；未通过 → D2（被自动 gate 捕获）。"""
        return "D0" if self.passed else "D2"

    def __str__(self) -> str:
        mark = "通过" if self.passed else "**捕获**"
        tail = f" — {self.detail}" if self.detail else ""
        return f"[{self.gate}] {self.name}: {mark}{tail}"


def _ok(gate: str, name: str, detail: str = "") -> GateResult:
    return GateResult(gate=gate, name=name, passed=True, detail=detail)


def _fail(gate: str, name: str, detail: str) -> GateResult:
    return GateResult(gate=gate, name=name, passed=False, detail=detail)


GATE_DESCRIPTIONS: dict[str, str] = {
    "G0": "契约层：shape/dtype/device + 语义契约（错位、掩码、配对）",
    "G1": "不变量层：性质测试（计数守恒、单调性、参数量公式）",
    "G2": "审计层：覆盖率、可训练参数清单、派生量重算、退化检测",
    "G3": "判据层：全混淆矩阵、分母检查、三层 oracle 差值、扰动稳健性、聚合一致性",
    "G4": "统计层：设计矩阵秩与条件数、等价检验（TOST）",
    "G5": "协议层：计时协议声明 + 协议敏感性分析",
    "G6": "元层：注入测试，量化 G0–G5 的检出率",
}


# ================================================================ G0 契约层

def gate_g0_target_shift(
    input_ids: Any,
    labels: Any,
    ignore_index: int = -100,
) -> GateResult:
    """语义契约：``labels[j] == input_ids[j+1]``。

    对应 **SF-01**（SFT 目标张量未右移一位）。

    这条契约破坏后，模型学的是「复制输入」而不是「预测下一个 token」。
    它的 loss 会单调降到 1e-6，**任何数值阈值都拦不住**。
    唯一的检测方式是直接检查错位关系。
    """
    x = np.asarray(input_ids)
    y = np.asarray(labels)
    if x.shape != y.shape:
        return _fail("G0", "target_shift",
                     f"形状不一致 input_ids{x.shape} vs labels{y.shape}")

    # 只比较两侧都不是 ignore_index 的位置
    valid = (y[:, :-1] != ignore_index) & (x[:, 1:] != ignore_index)
    if not valid.any():
        return _ok("G0", "target_shift", "无可比较位置（全为 ignore_index）")

    mismatch = int((y[:, :-1][valid] != x[:, 1:][valid]).sum())
    total = int(valid.sum())
    if mismatch == 0:
        return _ok("G0", "target_shift", f"{total:,} 个位置全部错位一致")
    return _fail(
        "G0", "target_shift",
        f"{mismatch:,}/{total:,} 个位置违反 labels[j]==input_ids[j+1]"
        f"（未右移或右移量错误）",
    )


def gate_g0_padding_mask(
    attention_mask: Any,
    pad_positions: Sequence[Sequence[int]],
    logits_argmax: Any | None = None,
) -> GateResult:
    """语义契约：pad 位必须被屏蔽。

    对应 **SF-02**（批量采样使用右 padding）。

    padding 位上是合法 token，形状与 dtype 全部正确，取 top-1 不报错。
    唯一的证据是「pad 位仍参与了注意力」。
    """
    m = np.asarray(attention_mask)
    if m.ndim != 2:
        return _fail("G0", "padding_mask", f"attention_mask 维度应为 2，实为 {m.ndim}")

    violations = []
    for row, pads in enumerate(pad_positions):
        for p in pads:
            if p < m.shape[1] and m[row, p] != 0:
                violations.append((row, p))

    if not violations:
        n = sum(len(p) for p in pad_positions)
        return _ok("G0", "padding_mask", f"{n} 个 pad 位全部被屏蔽")
    return _fail(
        "G0", "padding_mask",
        f"{len(violations)} 个 pad 位未被屏蔽（前几个：{violations[:5]}）",
    )


def gate_g0_tokenizer_pair(
    checkpoint_vocab: int,
    tokenizer_vocab: int,
    checkpoint_source: str = "",
    tokenizer_source: str = "",
) -> GateResult:
    """语义契约：模型与分词器必须来自同一次训练。

    对应 **SF-21**（分词器错配导致 bpb 虚高 39.1%、ppl 虚高 69.5%）。

    错配时所有 id 仍在词表范围内（词表是前缀关系），
    所有形状正确、所有断言通过——只有指标全面变差。
    """
    if checkpoint_vocab == tokenizer_vocab:
        return _ok("G0", "tokenizer_pair",
                   f"词表一致（{checkpoint_vocab:,}）")
    return _fail(
        "G0", "tokenizer_pair",
        f"模型词表 {checkpoint_vocab:,} ≠ 分词器词表 {tokenizer_vocab:,}"
        f"{f'（模型来自 {checkpoint_source}）' if checkpoint_source else ''}",
    )


# ================================================================ G1 不变量层

def gate_g1_bpe_count_symmetry(
    pair_counts_before: dict[Any, int],
    pair_counts_after: dict[Any, int],
    merged_pair: Any,
    occurrences: int,
    delta: int,
) -> GateResult:
    """性质测试：BPE 增量计数的加减必须对称。

    对应 **SF-05**（计数加减不对称，pair (50,50) 被连续选中 1535 次，
    浪费 88% 的 merge 预算）。

    不对称不产生异常，只让 merge 预算空转，
    表现为「词表增大无收益」这一看似合理的研究结论。
    """
    if occurrences <= 0:
        return _ok("G1", "bpe_count_symmetry", "该 pair 无出现位置")

    # 合并 k 个出现位置后，计数应当减少 k * delta，而不是 1 * delta
    expected_drop = occurrences * delta
    actual_drop = pair_counts_before.get(merged_pair, 0) - pair_counts_after.get(
        merged_pair, 0
    )
    if abs(actual_drop - expected_drop) <= 0:
        return _ok("G1", "bpe_count_symmetry",
                   f"{merged_pair} 计数下降 {actual_drop}（期望 {expected_drop}）")
    return _fail(
        "G1", "bpe_count_symmetry",
        f"{merged_pair} 出现 {occurrences} 次，计数应下降 {expected_drop}，"
        f"实际下降 {actual_drop} —— 加减不对称，该 pair 会被反复选中",
    )


def gate_g1_alibi_monotonic(bias_matrix: Any) -> GateResult:
    """性质测试：ALiBi 的距离惩罚必须随距离单调递减。

    对应 **SF-04**（距离方向写反后 clamp 成 0，偏置矩阵整体退化为全 0）。

    全 0 矩阵是合法张量，模型照常训练，只是失去了距离归纳偏置；
    性能损失会被归因到「超参没调好」。
    """
    b = np.asarray(bias_matrix, dtype=np.float64)
    if b.ndim != 3:
        return _fail("G1", "alibi_monotonic", f"偏置矩阵维度应为 3，实为 {b.ndim}")

    # 未来位置会被填成 -inf，统计前必须先排除，否则 std 变成 nan
    # （nan != 0，会让下面的常量检测失效——这正是「检查器自己静默失效」的形态）
    finite = b[np.isfinite(b)]
    if finite.size == 0:
        return _fail("G1", "alibi_monotonic", "偏置矩阵全部为非有限值")

    # 退化为常量是最强信号，先查它
    uniq = int(np.unique(finite).size)
    if uniq <= 1:
        return _fail(
            "G1", "alibi_monotonic",
            f"偏置矩阵退化为常量 {float(finite.flat[0])}"
            f"（唯一值 {uniq} 个）——距离信息完全丢失",
        )

    # 因果可见范围：只有 j <= i 的偏置会被模型真正用到。
    #
    # 这一点至关重要。SF-04 的注入把**过去位置**的偏置截成 0、
    # 只在未来位置留下负值，而未来位置恰好被 causal mask 屏蔽——
    # 模型实际看到的是全 0。若不先取因果范围，注入看起来「非常量」，
    # gate 反而会漏检。**检查必须站在使用者的视角，
    # 而不是张量的视角。**
    n = b.shape[-1]
    causal = np.tril(np.ones((n, n), dtype=bool))
    visible = b[0][causal]

    if visible.size == 0:
        return _ok("G1", "alibi_monotonic", "因果范围内无位置")
    if int(np.unique(visible).size) <= 1:
        return _fail(
            "G1", "alibi_monotonic",
            f"因果可见范围内的偏置退化为常量 {float(visible.flat[0])}——"
            f"距离信息在 causal mask 下完全丢失",
        )

    # 对固定的 query 位置 i，随 key 位置 j 增大（距离 i-j 减小），
    # 惩罚应当减弱，因此 bias 沿 j 单调**递增**（趋向 0）。
    violations = 0
    total = 0
    for row in range(b.shape[-2]):
        for j in range(1, min(n, row + 1)):
            if b[0, row, j] < b[0, row, j - 1] - 1e-9:
                violations += 1
            total += 1
    if total == 0:
        return _ok("G1", "alibi_monotonic", "无可比较位置")
    if violations == 0:
        return _ok("G1", "alibi_monotonic",
                   f"{total} 对位置全部满足「距离越远惩罚越大」")
    return _fail(
        "G1", "alibi_monotonic",
        f"{violations}/{total} 对位置违反「距离越远惩罚越大」——方向可能写反",
    )


def gate_g1_param_formula(
    actual_params: int,
    expected_params: int,
    formula: str = "",
) -> GateResult:
    """性质测试：参数量必须与手算公式逐位一致。

    对应 **SF-07**（ModelConfig 派生字段未更新，
    GQA/MQA 变体与 baseline 参数量逐位相同 4,262,144）。

    **刻意使用零容差**。「差异 < 1%」正是把 gate 变成橡皮图章的第一步：
    派生字段没重算造成的差异通常远小于 1%。
    """
    diff = abs(actual_params - expected_params)
    if diff <= PARAM_TOLERANCE:
        return _ok("G1", "param_formula",
                   f"参数量 {actual_params:,} 与公式一致")
    return _fail(
        "G1", "param_formula",
        f"参数量 {actual_params:,} ≠ 公式值 {expected_params:,}"
        f"（差 {diff:,}）{f'　公式：{formula}' if formula else ''}",
    )


def gate_g1_variant_distinct(
    variant_params: dict[str, int],
    label: str = "消融变体",
) -> GateResult:
    """不变量：消融变体的参数量必须**互不相同**。

    对应 **SF-31**（GQA 的派生规则 `max(1, n_heads // 4)` 在
    **n_heads < 8** 时等于 1，与 MQA 的 `n_kv_heads=1` 完全相同）。

    ## 为什么这是一个「不变量」而不是「检查」

    消融实验的前提是**变体之间真的不同**。若两个变体的参数量逐位相同，
    那么它们**必然**给出相同的 loss——这不是"发现了两者无差异"，
    而是**实验根本没做**。

    实测：`architecture` 模块的 `attn-gqa` 与 `attn-mqa`
    参数量均为 **3,868,928**、loss 均为 **1.1317**，
    而那份「GQA 与 MQA 无影响」的结论**测的根本不是 GQA**。

    ## 与 SF-07 的关系

    SF-07 是「派生字段不随源更新」（更新**没发生**）；
    这里是「更新发生了，但结果与另一个变体**撞车**」。
    两者同族——都因变体没真正区分开而产出假结论，
    但机制不同，所以需要**不同的检查**。
    """
    if len(variant_params) < 2:
        return _ok("G1", "variant_distinct",
                   f"{label}：只有 {len(variant_params)} 个变体，无需区分")

    seen: dict[int, list[str]] = {}
    for name, n in variant_params.items():
        seen.setdefault(int(n), []).append(name)

    dupes = {n: names for n, names in seen.items() if len(names) > 1}
    if dupes:
        detail = "；".join(
            f"{n:,} 参数被 {names} 共用" for n, names in dupes.items())
        return _fail(
            "G1", "variant_distinct",
            f"{label}：**有变体的参数量完全相同**——{detail}。"
            f"这意味着它们必然给出相同结果，"
            f"所谓「无差异」是**实验没做**，不是发现",
        )
    return _ok("G1", "variant_distinct",
               f"{label}：{len(variant_params)} 个变体的参数量互不相同"
               f"（{min(variant_params.values()):,} – "
               f"{max(variant_params.values()):,}）")


# ================================================================ G2 审计层

def gate_g2_trainable_ratio(
    n_trainable: int,
    n_total: int,
    expected_max_ratio: float,
    method: str = "",
) -> GateResult:
    """审计：可训练参数占比必须有上界断言。

    对应 **SF-08**（LoRA 冻结不全，可训练参数占比 95.55%，应为 <1%）。

    全参微调当然能收敛，效果还「看起来不错」——
    BitFit 等工作证明只训极少参数也有竞争力，
    所以缺少的不是性能信号，而是**显式的参数清单断言**。
    """
    if n_total <= 0:
        return _fail("G2", "trainable_ratio", "参数量为 0，不可计算")
    ratio = n_trainable / n_total
    if ratio <= expected_max_ratio:
        return _ok("G2", "trainable_ratio",
                   f"可训练占比 {ratio:.4%} ≤ 上界 {expected_max_ratio:.4%}")
    return _fail(
        "G2", "trainable_ratio",
        f"{method or '该微调方法'} 可训练占比 {ratio:.4%} "
        f"（{n_trainable:,}/{n_total:,}），超过上界 {expected_max_ratio:.4%}——"
        f"冻结没有生效",
    )


def gate_g2_param_breakdown_recompute(
    actual: dict[str, int],
    recomputed: dict[str, int],
    keys: Sequence[str] = ("embedding", "attention", "ffn", "norms", "total"),
) -> GateResult:
    """审计：派生状态必须能从 source of truth 重算并**逐位**比对。

    对应 **SF-06**（lookup 表与 merge 列表不一致）
    与 **SF-07**（配置变更后参数量没跟着变）。

    「重算一致」是这两类失效的通用解药：
    只要能从源头重算一遍并逐位比较，陈旧的派生量立刻暴露。
    """
    bad = []
    for k in keys:
        if k not in actual or k not in recomputed:
            continue
        if int(actual[k]) != int(recomputed[k]):
            bad.append(f"{k}: 实际 {int(actual[k]):,} vs 重算 {int(recomputed[k]):,}")
    if not bad:
        return _ok("G2", "param_breakdown_recompute",
                   f"{len(keys)} 项派生量全部逐位一致")
    return _fail("G2", "param_breakdown_recompute",
                 "派生量与重算结果不一致：" + "；".join(bad))


def gate_g2_degenerate(
    tensor: Any,
    name: str = "tensor",
    max_unique: int = 1,
) -> GateResult:
    """审计：退化检测——常量 / 零方差 / 秩亏。

    对应 **SF-04**（偏置矩阵全 0）与 **SF-20**（设计矩阵秩亏）。

    退化后的对象是**合法的**：全 0 是合法张量，秩亏矩阵也能求出最小二乘解。
    所以形状检查永远抓不住它们，只有直接检验「它还有没有变化」。
    """
    a = np.asarray(tensor, dtype=np.float64)
    if a.size == 0:
        return _fail("G2", "degenerate", f"{name} 为空")
    # 非有限值（如 ALiBi 给未来位置填的 -inf）必须先排除：
    # 含 nan 时 std 变成 nan，而 nan != 0 会让常量检测悄悄失效。
    # 检查器自己静默失效，正是本项目反复踩到的同一类问题。
    a = a[np.isfinite(a)]
    if a.size == 0:
        return _fail("G2", "degenerate", f"{name} 全部为非有限值")
    uniq = int(np.unique(a).size)
    std = float(a.std())
    if uniq <= max_unique:
        return _fail(
            "G2", "degenerate",
            f"{name} 只有 {uniq} 个唯一值（std={std:.3e}，形状 {a.shape}）——已退化",
        )

    if a.ndim == 2:
        rank = int(np.linalg.matrix_rank(a))
        if rank < min(a.shape):
            return _fail(
                "G2", "degenerate",
                f"{name} 秩 {rank} < min{a.shape}——秩亏，存在不可辨识方向",
            )
        return _ok("G2", "degenerate",
                   f"{name} 唯一值 {uniq}，std={std:.4f}，秩 {rank} 满")

    return _ok("G2", "degenerate",
               f"{name} 唯一值 {uniq}，std={std:.4f}（非退化）")


def gate_g2_supervision_coverage(
    labels: Any,
    expected_mask: Any,
    ignore_index: int = -100,
) -> GateResult:
    """审计：有效覆盖率——每一份监督信号都必须有「被触及」的计数。

    对应 **SF-01**（SFT 首位置监督覆盖率 0%）。
    这条 gate 是 SF-01 的**决定性检测器**：
    即使 loss 降到 1e-6，覆盖率审计也会立刻显示首位置从未被监督。
    """
    y = np.asarray(labels)
    m = np.asarray(expected_mask, dtype=bool)
    if y.shape != m.shape:
        return _fail("G2", "supervision_coverage",
                     f"形状不一致 labels{y.shape} vs mask{m.shape}")

    actual = (y != ignore_index)
    should = m
    missing = int((should & ~actual).sum())
    extra = int((~should & actual).sum())
    if missing == 0 and extra == 0:
        return _ok("G2", "supervision_coverage",
                   f"覆盖率 100%（{int(actual.sum()):,} 个被监督位置与规格一致）")
    return _fail(
        "G2", "supervision_coverage",
        f"规格要求 {int(should.sum()):,} 个位置被监督，"
        f"实际 {int(actual.sum()):,} 个；"
        f"漏监督 {missing:,}，多监督 {extra:,}",
    )


# ================================================================ G3 判据层

def gate_g3_confusion(
    tp: int, fp: int, fn: int, tn: int, metric_name: str = "指标",
) -> GateResult:
    """判据：必须输出全混淆矩阵，且**分母必须非零**。

    对应 **SF-10**（45 个任务全失败时，judge 只要「从不报完成」
    就有 accuracy=100%；而 precision 的分母为 0，不可计算）
    与 **SF-11**（关键词命中率把 sort 从 0% 虚高到 67%）。

    accuracy 在不平衡数据上会**奖励退化的判据**。
    分母为 0 是「不可计算」，不是「0」，更不是「完美」。
    """
    total = tp + fp + fn + tn
    if total == 0:
        return _fail("G3", "confusion",
                     f"{metric_name}：混淆矩阵全为 0，没有任何样本")

    acc = (tp + tn) / total
    problems = []
    if tp + fp == 0:
        problems.append("precision 分母为 0（判据从未报正）")
    if tp + fn == 0:
        problems.append("recall 分母为 0（样本中从无正例）")
    if tp + fp > 0 and tp == 0:
        problems.append(f"precision=0（判定 {tp+fp:,} 次全错）")
    if tp + fn > 0 and tp == 0:
        problems.append(f"recall=0（{tp+fn:,} 个正例一个没抓到）")
    if tn + fp > 0 and fp == 0 and (tp + fp) == 0:
        problems.append("判据恒报负类——在不平衡数据上 accuracy 仍然很高")
    if acc >= 0.99 and (tp + fp == 0 or tp == 0):
        problems.append(f"accuracy={acc:.2%} 但正类从未被正确检出（指标反而更好看）")

    if not problems:
        return _ok("G3", "confusion",
                   f"TP={tp} FP={fp} FN={fn} TN={tn}，acc={acc:.4f}，分母均非零")
    return _fail("G3", "confusion",
                 f"TP={tp} FP={fp} FN={fn} TN={tn}，acc={acc:.4f}——"
                 + "；".join(problems))


def gate_g3_oracle_spread(
    loose: float, strict: float, gold: float,
    tolerance: float = 0.02,
) -> GateResult:
    """判据：三层 oracle 的差值本身就是信号。

    对应 **SF-03**（first_match 对字母答案结构性判否）
    与 **SF-11**。

    同时跑「宽松 / 严格 / 金标」三种判据并监控它们的 spread，
    可以让「第二版严格 verifier 反而比第一版更宽松」这类漂移无法隐藏。
    """
    vals = {"宽松": loose, "严格": strict, "金标": gold}
    spread = max(vals.values()) - min(vals.values())
    if spread <= tolerance:
        return _ok("G3", "oracle_spread",
                   f"三层判据差值 {spread:.4f} ≤ {tolerance}，口径一致")
    # 只在「宽松判据显著高于金标」时判为失效——这是高估的方向
    if loose - gold > tolerance:
        return _fail(
            "G3", "oracle_spread",
            f"宽松判据 {loose:.4f} 比金标 {gold:.4f} 高 {loose-gold:.4f}"
            f"（严格 {strict:.4f}）——宽松判据在系统性地虚高",
        )
    return _fail(
        "G3", "oracle_spread",
        f"三层判据差值 {spread:.4f} 超过容差 {tolerance}："
        + "，".join(f"{k}={v:.4f}" for k, v in vals.items()),
    )


def gate_g3_perturbation_invariance(
    before: float,
    after: float,
    invariance_expected: bool,
    label: str = "扰动对照",
    tolerance: float = 0.05,
) -> GateResult:
    """判据的扰动稳健性：语义保持的变换不应改变结论。

    ## 这条 gate 是从什么教训里提炼的

    项目反复撞上同一个模式：

    | 案例 | 判据声称测什么 | 实际测什么 | 症状 |
    | --- | --- | --- | --- |
    | SF-11 | 格式遵循能力 | 关键词是否出现 | sort 从 0% 虚高到 **67%** |
    | SF-27 | 多项选择的常识 | 哪句话更常见（流畅度） | 60% 高于随机基线 |
    | SF-29 | 模型是否跟随位置 | **恒等判定** | 100% 假偏差，修正后 **0%** |

    **共同点**：指标**方向看起来正常或更好**，因此极难被怀疑。

    而三者都有一个**同样的暴露方式**：
    **对输入做一次「语义上不该改变答案」的变换，看结论是否改变。**

    ## 两种用法，含义相反

    | `invariance_expected` | 扰动语义 | 期望 | 失败意味着 |
    | --- | --- | --- | --- |
    | `True`  | 不该改变答案 | `|Δ| <= tol` | 判据对**无关表面特征**敏感 |
    | `False` | **应当**翻转答案 | `|Δ| > tol` | 判据测的是**位置/流畅度**而非内容 |

    **SF-27 与 SF-29 都属于第二种用法**——而它们恰好是最危险的，
    因为「没变」这一侧的失败**不会产生任何异常**。

    ## 一个必须注意的递归陷阱

    **SF-29 的教训是：扰动对照本身也会实现错。**
    那个「翻转判定」写成 `if pick2_orig != pick`，
    而 `pick2_orig = 1 - pick2` 把下标映射回去，使条件**恒为假**。

    因此本 gate 要求调用者**显式传入期望方向**，
    而不是让实现自己判断——至少「期望」是被写下来的，
    而不是藏在一个可能写错的比较里。
    """
    d = abs(float(after) - float(before))

    if invariance_expected:
        if d <= tolerance:
            return _ok("G3", "perturbation_invariance",
                       f"{label}：扰动前后 {before:.4f} → {after:.4f}"
                       f"（Δ={d:.4f} ≤ {tolerance}），语义保持的变换"
                       f"确实没改变结论")
        return _fail(
            "G3", "perturbation_invariance",
            f"{label}：扰动前后 {before:.4f} → {after:.4f}（Δ={d:.4f}）——"
            f"**语义上不该改变答案的变换改变了结论**，"
            f"说明判据对无关表面特征敏感",
        )

    if d > tolerance:
        return _ok("G3", "perturbation_invariance",
                   f"{label}：扰动前后 {before:.4f} → {after:.4f}"
                   f"（Δ={d:.4f} > {tolerance}），结论确实随语义翻转——"
                   f"判据在测内容而非位置/流畅度")
    return _fail(
        "G3", "perturbation_invariance",
        f"{label}：扰动前后 {before:.4f} → {after:.4f}（Δ={d:.4f}）——"
        f"**语义上应当翻转答案的变换没有改变结论**，"
        f"说明判据测的是位置或表面流畅度，而不是内容。"
        f"（SF-27 与 SF-29 都是这一侧失败）",
    )


def gate_g3_aggregate_consistency(
    overall_trend: float,
    component_trends: dict[str, float],
    label: str = "聚合指标",
    tolerance: float = 0.05,
) -> GateResult:
    """聚合量的**趋势**不能掩盖分项的趋势分歧。

    ## 从什么事故提炼

    今晚整合第四类探针时发现：

    | 类别 | n | 4.66M | 12.7M | 26.5M | 109.5M | 方向 |
    | --- | ---: | ---: | ---: | ---: | ---: | --- |
    | addzero | 137 | 2.354 | 1.532 | 1.815 | 1.760 | 非单调 |
    | addzero_1tok | 99 | 3.128 | 2.359 | 2.943 | 2.736 | 非单调 |
    | **realtext** | 174 | 1.815 | 1.633 | 1.518 | 1.463 | **单调** |
    | repeat | 87 | 1.657 | 2.275 | 1.485 | 1.316 | 非单调 |
    | **混合值** | 497 | 1.98 | 1.78 | 1.57 | 1.58 | **看似单调** |

    **混合值显示单调，而四类各自全部非单调。**

    更直接的证据：扩样本前后，混合值的**方向翻转了**——
    扩样本前 `realtext` 占 2/3 时混合值单调；
    扩样本后合成类占多数时混合值非单调。

    > **混合值的方向取决于哪一类样本多。**

    ## 这条 gate 检查什么

    传入的是**趋势量**（各序列的净变化，如首尾之差），不是水平值：

      - 聚合趋势与每个分项趋势**同向** → 通过
      - 存在分项与聚合**反向**（且超出 `tolerance`）→ **失败**
        （聚合的趋势掩盖了分项的分歧，聚合量不能作为结论）
      - 聚合趋势本身落在容差内 → 空过。聚合没有方向，
        谈不上「被它掩盖」；此时不做方向比较

    ## 第一版实现是错的（2026-10-01 修）

    第一版比较的是**水平值**：

    ```python
    lower  = [k for k, v in components.items() if v <  overall]
    higher = [k for k, v in components.items() if v >  overall]
    if lower and higher:      # → 失败
        ...
    ```

    而 `overall` 是分项的（加权）平均，**必然落在 min 与 max 之间**。
    于是只要分项之间存在任何差异，`lower` 与 `higher` 就同时非空
    ⇒ **这条 gate 从写下来那天起就永远失败，且不可能通过。**

    实测（`tests/test_aggregate_consistency.py` 固化）：

    | 分项 | 总体 | 判定 |
    | --- | ---: | --- |
    | `{a: 1.999, b: 2.001}` | 2.0 | 失败（差异只有 0.002） |
    | `{a: 2.0, b: 2.0}` | 2.0 | 通过（**唯一**能通过的情形） |

    这比「静默通过」更坏：**它永远报警，于是报警被忽略。**
    本次能力曲线运行时它就打印了「✗ 聚合掩盖了分歧」，
    而真实情况是四类趋势方向**完全一致**（全部下降）。

    修复方式：让参数与意图对齐——检查**趋势**，而不是水平。

    ## 与规则一（扰动稳健性）的区别

    | gate | 检查什么 |
    | --- | --- |
    | `perturbation_invariance` | 判据是否在测它**声称**的东西 |
    | **`aggregate_consistency`** | **聚合是否掩盖了分项分歧** |

    两者同族（都是「指标层面的可信度」），但角度不同。
    """
    if not component_trends:
        return _fail("G3", "aggregate_consistency",
                     f"{label}：没有分项，无法检查")

    # ## 命名要精确（这里曾写反）
    #
    # 第一版用 `above` / `below` 命名，但 detail 里说成「在总体之上/之下」，
    # 而实际含义是「数值小于/大于总体」——**文字与变量名方向相反**。
    #
    # 改用 `lower` / `higher`，直接对应数值大小，避免歧义。
    # 现在改为按趋势符号比较，命名同步改成 `oppose` / `flat`。
    def _sign(x: float) -> int:
        if abs(x) <= tolerance:
            return 0
        return 1 if x > 0 else -1

    s_overall = _sign(overall_trend)
    arrow = "下降" if overall_trend < 0 else "上升"

    if s_overall == 0:
        return _ok(
            "G3", "aggregate_consistency",
            f"{label}：聚合趋势 {overall_trend:+.4f} 落在容差 "
            f"{tolerance} 内（视为持平）——聚合本身没有方向，"
            f"谈不上被它掩盖；不做方向比较",
        )

    flat = [k for k, v in component_trends.items() if _sign(v) == 0]
    oppose = [k for k, v in component_trends.items() if _sign(v) == -s_overall]

    if not oppose:
        tail = f"；{flat} 在容差内视为持平" if flat else ""
        return _ok(
            "G3", "aggregate_consistency",
            f"{label}：{len(component_trends)} 个分项的趋势与聚合量"
            f"（{arrow} {overall_trend:+.4f}）同向{tail}，方向一致",
        )

    # 最反向的那一个：聚合上升时取最小的分项趋势，反之取最大的。
    edge = (min(component_trends[k] for k in oppose) if s_overall > 0
            else max(component_trends[k] for k in oppose))
    return _fail(
        "G3", "aggregate_consistency",
        f"{label}：聚合量{arrow} {overall_trend:+.4f}（{s_overall:+d}），"
        f"但 {oppose} 反向（最反向 {edge:+.4f}）——"
        f"**聚合的趋势掩盖了分项的趋势分歧，不能作为结论。**"
        f"（实证：混合值单调而四类各自非单调；"
        f"且扩样本后混合值方向翻转）",
    )


# ================================================================ G4 统计层

def gate_g4_design_rank(
    design_matrix: Any, name: str = "设计矩阵", cond_warn: float = 1e8,
) -> GateResult:
    """统计：拟合的设计矩阵必须满秩，且条件数不能失控。

    对应 **SF-20**（Scaling law 在 D 恒定时 B 与 β 不可辨识，
    却仍然返回点估计 B=137.3、β=0.2793，且 **R²=0.9982 反而更好看**）。

    秩亏意味着存在**零代价的等高线**：参数可以任意滑动而损失不变。
    此时报告的置信区间在数学上必然无限宽。
    R² 对参数个数单调不降，因此「R² 更高」不构成任何证据。
    """
    X = np.asarray(design_matrix, dtype=np.float64)
    if X.ndim != 2:
        return _fail("G4", "design_rank", f"{name} 应为二维，实为 {X.ndim} 维")
    n, p = X.shape
    if n < p:
        return _fail("G4", "design_rank",
                     f"{name} 样本数 {n} < 参数数 {p}——欠定")
    rank = int(np.linalg.matrix_rank(X))
    if rank < p:
        # 定位是哪一列（或哪几列）造成秩亏
        # 逐列秩曾用于定位是哪一列造成秩亏，最终改用常量列检测；
        # 保留计算是为了在需要时能直接打印，不影响逻辑。
        _col_rank = [int(np.linalg.matrix_rank(X[:, i:i + 1])) for i in range(p)]
        const_cols = [i for i in range(p)
                      if float(X[:, i].std()) == 0.0]
        hint = (f"（第 {const_cols} 列为常量）" if const_cols else "")
        return _fail(
            "G4", "design_rank",
            f"{name} 秩 {rank} < {p}——存在不可辨识方向{hint}；"
            f"此时报告点估计与置信区间都无效",
        )
    cond = float(np.linalg.cond(X))
    if cond > cond_warn:
        return _fail("G4", "design_rank",
                     f"{name} 满秩但条件数 {cond:.3e} > {cond_warn:.0e}——病态")
    return _ok("G4", "design_rank",
               f"{name} 形状 {X.shape}，秩 {rank} 满，条件数 {cond:.3e}")


def gate_g4_equivalence(
    mean_a: float, std_a: float, n_a: int,
    mean_b: float, std_b: float, n_b: int,
    margin: float, label: str = "A vs B",
) -> GateResult:
    """统计：「无差异」的结论必须由**等价性检验**支持，而不是「未拒绝零假设」。

    对应 **SF-07**（「GQA 无影响」实为「变体根本没生效」——
    absence of evidence 被当成了 evidence of absence）。

    这里用 TOST 的正态近似（单侧 95%，即双侧 90% 区间）：
    只有整个置信区间都落在 ±margin 内，才能声称「等价」。
    """
    if n_a <= 1 or n_b <= 1:
        return _fail("G4", "equivalence",
                     f"{label}：样本量不足（{n_a}, {n_b}），无法做等价检验")
    se = math.sqrt(std_a ** 2 / n_a + std_b ** 2 / n_b)
    if se <= 0:
        return _fail("G4", "equivalence",
                     f"{label}：标准误为 0，无法构造置信区间")
    diff = mean_a - mean_b
    z = 1.645  # 单侧 95% 临界值（正态近似）
    lo, hi = diff - z * se, diff + z * se
    if -margin < lo and hi < margin:
        return _ok("G4", "equivalence",
                   f"{label}：90% 置信区间 [{lo:.4f}, {hi:.4f}] "
                   f"完全落在 ±{margin} 内，等价性成立")
    return _fail(
        "G4", "equivalence",
        f"{label}：90% 置信区间 [{lo:.4f}, {hi:.4f}] 未完全落在 "
        f"±{margin} 内——「无差异」的结论证据不足（这不等价于「有差异」）",
    )


# ================================================================ G5 协议层

def gate_g5_protocol_declared(report: dict[str, Any]) -> GateResult:
    """协议：任何阈值/交叉点/加速比结论都必须声明测量协议。

    对应 **SF-17**（dry-run 的 30 步吞吐 8,994 tok/s 外推到长时间训练，
    实际稳态只有 4,883 tok/s，时间低估 85%）。
    """
    required = ("timing_method", "warmup", "n_repeat", "statistic")
    missing = [k for k in required if not report.get(k)]
    if not missing:
        return _ok("G5", "protocol_declared",
                   f"协议完整：{report.get('timing_method')}，"
                   f"warmup={report['warmup']}，n={report['n_repeat']}，"
                   f"统计量={report['statistic']}")
    return _fail("G5", "protocol_declared",
                 f"性能结论缺少协议声明：{missing}")


def gate_g5_protocol_sensitivity(
    value_a: float, value_b: float,
    method_a: str, method_b: str,
    protocol_declared: bool,
    ratio_threshold: float = 1.5,
) -> GateResult:
    """协议敏感性：两种测量方法差异显著时，报告必须声明以哪个为准。

    对应 **SF-17**，以及 M5 kernel 实验里
    墙钟 2.39 ms vs CUDA event 0.44 ms（5.4×）造成的 crossover 位移。

    这条 gate 的判据**不是**「两种方法必须一致」——它们本来就可以不一致，
    而且不一致本身就是有用的信息。判据是：
    **当差异足以改变结论时，报告里必须写明以哪个为准。**
    """
    if value_a == 0 or value_b == 0:
        return _fail("G5", "protocol_sensitivity", "存在 0 值，不可比")
    ratio = max(value_a, value_b) / min(value_a, value_b)
    if ratio < ratio_threshold:
        return _ok("G5", "protocol_sensitivity",
                   f"{method_a}={value_a:.4g} vs {method_b}={value_b:.4g}"
                   f"（差 {ratio:.2f}×），方法差异不足以改变结论")
    if protocol_declared:
        return _ok("G5", "protocol_sensitivity",
                   f"{method_a}={value_a:.4g} vs {method_b}={value_b:.4g}"
                   f"（差 {ratio:.2f}×）——差异显著，但已声明协议，"
                   f"使用者可判断以哪个为准")
    return _fail(
        "G5", "protocol_sensitivity",
        f"{method_a}={value_a:.4g} vs {method_b}={value_b:.4g}"
        f"（差 {ratio:.2f}×）——差异足以改变结论，却未声明测量协议",
    )


# ================================================================ 盲测后补的 gate
#
# ## 这三条为什么是「补」出来的
#
# 上面的 gate 集是用项目**已发生**的失效构造的。为了检验它有没有覆盖空白，
# 又加了一组**从未出现过**的变异体（I12 / I13 / I14），并立了一条纪律：
#
#     不为它们写 gate，只用**现有** gate 去抓。
#
# 结果：三条全部漏检，检出率从 100% 掉到 **78.6%（11/14）**。
#
# 下面三条就是补上这些空白的 gate。把它们单独标记出来，是因为
# **「盲测发现空白 → 补 gate」这个过程本身**比一个 100% 的检出率更值得留下：
# 前者说明检查集在被主动检验，后者只说明检查集是照着已知答案写的。

def gate_g4_lr_schedule_honored(
    steps: Sequence[int],
    lrs: Sequence[float],
    declared: str = "cosine + warmup",
    warmup_frac: float = 0.1,
) -> GateResult:
    """配置声明了学习率调度，实际 lr 序列必须与之一致。

    来自盲测注入 **I12**。这类失效的形态值得单独记住：

    > **配置是对的，代码也是对的，只是代码没有读那个配置。**

    形状检查、数值检查、参数量检查都不会响，因为**分开看两边都正常**。
    只有把「声明」与「实际执行」放在一起比才能发现。
    """
    vals = [float(v) for v in lrs]
    if len(vals) < 2:
        return _fail("G4", "lr_schedule_honored", "lr 序列过短，不足以判断")

    if len({round(v, 12) for v in vals}) <= 1:
        return _fail(
            "G4", "lr_schedule_honored",
            f"lr 全程为常数 {vals[0]:.3e}——声明了「{declared}」但未被应用",
        )

    n_warm = max(1, int(len(vals) * warmup_frac))
    if max(vals[:n_warm]) <= vals[0]:
        return _fail(
            "G4", "lr_schedule_honored",
            f"前 {n_warm} 步未出现 warmup（lr 从 {vals[0]:.3e} 起没有上升）",
        )

    if vals[-1] >= max(vals) * 0.99:
        return _fail(
            "G4", "lr_schedule_honored",
            f"末尾 lr {vals[-1]:.3e} 未衰减（峰值 {max(vals):.3e}）——"
            f"声明了「{declared}」但衰减段缺失",
        )

    return _ok("G4", "lr_schedule_honored",
               f"lr 由 {vals[0]:.3e} 经峰值 {max(vals):.3e} 衰减到 "
               f"{vals[-1]:.3e}，与「{declared}」一致")


def gate_g0_eval_disjoint(
    train_ids: Sequence[int],
    eval_ids: Sequence[int],
) -> GateResult:
    """评估集与训练集必须有零交集。

    来自盲测注入 **I13**。而项目**真的发生过这件事**：
    `test-cc-v1.jsonl` 的来源（raw 前 8,000 篇）被训练集的来源
    （raw 前 60,000 篇）完全包含，7.10% 的文档逐字相同。

    当时是靠一个**独立脚本** `check_eval_overlap.py` 发现的，
    而它不在 gate 集里。这暴露了一个结构性问题：

    > **检查散落在脚本里，就不会被当成 gate 集的一部分去维护，
    > 也就不会有人问「还有哪一类没检查」。**

    注意：本函数只做**索引级**判断。真实场景要按文档内容做
    n-gram 或 hash 比对——见 `scripts/check_eval_overlap.py`。
    """
    a = {int(x) for x in train_ids}
    b = {int(x) for x in eval_ids}
    inter = a & b
    if inter:
        return _fail(
            "G0", "eval_disjoint",
            f"评估集与训练集有 {len(inter)} 个共同文档"
            f"（前几个：{sorted(inter)[:5]}）——held-out 不成立",
        )
    return _ok("G0", "eval_disjoint",
               f"训练 {len(a)} 篇 / 评估 {len(b)} 篇，交集为空")


def gate_g1_kv_cache_consistency(
    rel_diff: float,
    tolerance: float = 1e-4,
) -> GateResult:
    """增量解码与完整前向的 logits 必须一致（相对容差）。

    来自盲测注入 **I14**。验证此前只存在于 `scripts/generate.py` 与
    `scripts/verify_resume.py` 里，不在 gate 集中。

    **为什么用容差而不是逐位相等**：完整前向把 n 个 query 一起做矩阵乘，
    增量解码只做 1 个，BLAS 的归约顺序不同，会带来 ~1e-7 相对量级的差异。
    判据必须带容差，但容差必须有区分度——实测错误 offset 是 **0.573**，
    比容差大三个数量级。
    """
    d = abs(float(rel_diff))
    if d <= tolerance:
        return _ok("G1", "kv_cache_consistency",
                   f"增量解码 vs 完整前向相对偏差 {d:.3e} ≤ {tolerance:.0e}")
    return _fail(
        "G1", "kv_cache_consistency",
        f"相对偏差 {d:.3e} 超出容差 {tolerance:.0e}——"
        f"cache 的位置或写入有误（错误 offset 实测约 0.573）",
    )


# ================================================================ G5：指标语义
#
# 下面三条 gate 来自 2026-09-30 夜在推测解码上发现的**测量学问题**。
# 它们的共同点：都源于「把两个不同的东西当成同一个」，
# 而且**都不报错**，只在结论里留下隐性偏差。
#
# 与 SF-17（协议敏感性）同类，但针对的是**指标本身的语义**，
# 而不是测量方法的选择。
#
# 详见 `reports/推测解码_测量方法学.md`。


def gate_g5_metric_independence(
    agreement: float,
    alpha: float,
    *,
    claimed_equivalent: bool,
    tolerance: float = 0.10,
) -> GateResult:
    """一致率与接受率 α **不是同一个量**，不能互相推算。

    对应 2026-09-30 夜的发现：报告曾写「α=0.607 与一致率 0.6549
    **吻合**，两个独立测量互相印证」——这是把未验证的等价关系
    当成了事实。

    严格地说：

        一致率 = P( argmax q == argmax p )    ← 只看两个分布的**众数**
        α      = Σ_x min(p(x), q(x))          ← 看 p 与 q 的**整个形状**

    `scripts/probe_hitrate_hypothesis.py` 构造出反例：
    一致率恒为 1 时 α 的跨度可达 **0.8557**；
    「错过众数但分布接近」的 α 反超「命中众数但分布差」**12 倍**
    （0.9764 vs 0.0790）。

    判据**不是**「两者必须接近」（它们本来就可以差很远），
    而是：**当报告声称两者等价时，必须给出直接测得的 α**。
    本 gate 的作用是把这句话变成可检查的条件。

    Args:
        agreement: 一致率（仅用于报告，不参与判据）
        alpha: **直接测得**的接受率
        claimed_equivalent: 报告是否声称「一致率可推算/印证 α」
        tolerance: 允许的差距（仅用于提示，不用于放行）
    """
    if claimed_equivalent:
        return _fail(
            "G5", "metric_independence",
            f"报告声称一致率（{agreement:.4f}）与 α（{alpha:.4f}）互相印证，"
            f"但两者不是同一个量：一致率只看众数，α 看整个分布。"
            f"反例：一致率恒为 1 时 α 跨度可达 0.8557。"
            f"要么给出直接测得的 α，要么改写措辞。",
        )
    gap = abs(agreement - alpha)
    note = "（差距大是正常的，两者本就不同）" if gap > tolerance else ""
    return _ok(
        "G5", "metric_independence",
        f"一致率 {agreement:.4f} 与直接测得的 α {alpha:.4f} 分别报告，"
        f"未声称等价{note}",
    )


def gate_g5_control_stability(
    control_values: Sequence[float],
    budgets: Sequence[float],
    *,
    crosses_budgets: bool,
) -> GateResult:
    """对照组水平随训练量显著变化时，**禁止跨档比较比值**。

    对应 2026-09-30 夜的发现（`probe_control_drift.py`）：

        训练充分的 0.1B（80M tokens）  跨位置一致率 0.0422
        本项目 4M tokens                          0.2800
        本项目 2M tokens                          0.4783

    **训练越充分，对照越低。** 原因是训练不足的模型输出接近均匀，
    相邻位置的 argmax 碰巧容易相同。

    后果：`MTP / 对照` 这个比值**只在同一训练量内有效**。
    跨档比较会把"对照变差"误读成"MTP 变好"。

    Args:
        control_values: 对照组在各训练量下的值
        budgets: 对应的训练量（仅用于提示）
        crosses_budgets: 报告是否做了跨档比较
    """
    vals = [float(v) for v in control_values]
    if len(vals) < 2:
        return _ok("G5", "control_stability",
                   "只有一个训练量，不涉及跨档比较")
    lo, hi = min(vals), max(vals)
    spread = hi - lo
    if spread <= 0.05:
        return _ok("G5", "control_stability",
                   f"对照组在 {len(vals)} 档训练量间变化仅 {spread:.4f}，"
                   f"可视为稳定基准")
    if crosses_budgets:
        return _fail(
            "G5", "control_stability",
            f"对照组随训练量变化 {spread:.4f}"
            f"（{lo:.4f}–{hi:.4f}），却做了跨档比较。"
            f"训练不足的模型输出接近均匀，相邻位置 argmax 容易碰巧相同，"
            f"所以对照会随训练下降 —— 跨档比比值会把「对照变差」"
            f"误读成「MTP 变好」。只应在**同一训练量内**做配对比较。",
        )
    return _ok(
        "G5", "control_stability",
        f"对照组随训练量变化 {spread:.4f}（{lo:.4f}–{hi:.4f}），"
        f"报告未做跨档比较 —— 正确用法",
    )


def gate_g5_lambda_zero_is_not_off(
    n_mtp_depths: int,
    mtp_loss_weight: float,
    *,
    claims_disabled: bool,
) -> GateResult:
    """``λ=0`` **不等于**关闭 MTP，而是"挂着一层不训练的模块"。

    对应 2026-09-30 夜的发现（`probe_lambda_zero_trap.py`）：

        loss = ce1 + 0.0 * ce2

    `0.0 * ce2` 不是"跳过这一项"，而是让**整条梯度路径归零** ——
    包括 `ce2` 内部深度模块自己的参数。实测：

        λ=0    时 V.weight.grad 绝对值之和 = 0.000000e+00
        λ=0.01 时 V.weight.grad 绝对值之和 ≠ 0

    这**独立复现了** `ModelConfig._resolve_derived` 里那条校验
    所描述的现象（"MTP 模块的参数拿不到任何梯度，等于白挂一层参数"）。

    本 gate 守的是**实验设计**层面：做 λ 扫描时不能拿 λ=0 当基准，
    基准应当是"完全不建 MTP 模块"。

    Args:
        n_mtp_depths: 深度数
        mtp_loss_weight: λ
        claims_disabled: 报告是否把 λ=0 称为"关闭 MTP"
    """
    if n_mtp_depths <= 0:
        return _ok("G5", "lambda_zero_is_not_off",
                   "深度数为 0 —— 这才是真正的「关闭 MTP」")
    if mtp_loss_weight > 0:
        return _ok("G5", "lambda_zero_is_not_off",
                   f"λ={mtp_loss_weight:g} > 0，深度模块正常参与训练")
    if claims_disabled:
        return _fail(
            "G5", "lambda_zero_is_not_off",
            f"报告把 λ=0（深度数={n_mtp_depths}）称为「关闭 MTP」，"
            f"但实际上建了模块却不训练它 —— `0.0 * ce2` 会让整条梯度"
            f"路径归零（实测 V.weight.grad 恒为 0）。"
            f"真正的「关闭」是 n_mtp_depths=0。",
        )
    return _ok("G5", "lambda_zero_is_not_off",
               f"λ=0 且深度数={n_mtp_depths} —— 报告未把它称为「关闭」")
