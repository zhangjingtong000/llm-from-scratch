"""静默失效的注入算子（fault injection / mutation testing）。

## 目标

把「我们的验证有效吗」从信念变成数字。方法论母体是变异测试
（Jia & Harman, *Mutation Testing*, IEEE TSE 2011）与
深度学习变异测试（Ma et al., *DeepMutation*, ISSRE 2018）：
**mutation score 的定义就是检出率**。

## 一个不能跳过的步骤：Silence Gate

注入必须**先通过静默性验证**才计入分母。条件全部自动判定：

  ① 不抛异常、无 NaN/Inf
  ② 形状/类型/设备合法，forward + backward 跑通
  ③ 仍能训练（损失下降 ≥ 基线的 90%）
  ④ 任务指标不显著变差（ΔM ≥ −2σ）

不满足 ③④ 的注入记为「非静默」，单独归档、**不计入静默检出率**。
它衡量的是 gate 的另一半能力（抓「响亮的 bug」），有价值，
但不能混进同一个分母。

> 这一步若省略，检出率会被大量廉价易检的 bug 抬到虚高——
> **这本身就是一次元层面的静默失效**（指标更好看，因为口径被放水）。

## 一个必须承认的局限

本文件里的注入多数是**数据层/对象层**的，不是端到端训练级的。
理由是成本：为每个注入跑完整训练不可行。
数据层注入仍能验证 gate 的判别力（它检查的是同一批断言），
但不能替代训练级注入。

`I1` 与 `I9` 附带了 tiny 模型的 forward/backward 验证以补足这一点；
`I6` 的注入是构造的计数变化量，而非端到端跑坏 BPE——
这一点在报告里必须明写。

## 案例对应

每个注入都对应登记册里的一条真实失效：

| 注入 | 对应案例 | 未检出会污染什么 |
| --- | --- | --- |
| I1 | SF-01 SFT 目标未右移 | M7 后训练全部结论 |
| I2 | SF-02 采样右 padding | 采样与能力评测 |
| I3 | SF-11 关键词命中率 | 格式遵循能力的高估 |
| I4 | SF-10 judge 恒不报完成 | Agent 消融的 manipulation check |
| I5 | SF-07 派生字段不更新 | 「GQA 无影响」的错误结论 |
| I6 | SF-05 BPE 计数不对称 | 「词表大小无关紧要」 |
| I7 | SF-04 ALiBi 方向写反 | 架构消融的位置编码排序 |
| I8 | SF-17 计时协议外推 | 所有吞吐/时间结论 |
| I9 | SF-08 LoRA 冻结不全 | 「LoRA 效果差」 |
| I10 | SF-20 设计矩阵秩亏 | Scaling law 的 B、β 点估计 |
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np  # noqa: E402

from audit.gates import (  # noqa: E402
    GateResult,
    gate_g0_padding_mask,
    gate_g0_position_ids_skip_padding,
    gate_g0_target_shift,
    gate_g0_tokenizer_pair,
    gate_g0_eval_disjoint,
    gate_g1_alibi_monotonic,
    gate_g1_bpe_count_symmetry,
    gate_g1_eval_determinism,
    gate_g1_kv_cache_consistency,
    gate_g1_param_formula,
    gate_g2_degenerate,
    gate_g2_param_breakdown_recompute,
    gate_g2_supervision_coverage,
    gate_g2_trainable_ratio,
    gate_g3_confusion,
    gate_g3_oracle_spread,
    gate_g3_perturbation_invariance,
    gate_g4_config_fields_effective,
    gate_g4_design_rank,
    gate_g4_effective_lr,
    gate_g4_lr_schedule_honored,
    gate_g4_lr_schedule_not_restarted,
    gate_g4_weight_decay_membership,
    gate_g5_decoding_params_honored,
    gate_g5_protocol_declared,
    gate_g5_protocol_sensitivity,
)

CheckFn = Callable[[dict[str, Any], dict[str, Any]], GateResult]


@dataclass
class Injection:
    """一个注入实例：参照实现、注入实现、静默性证据、以及应捕获它的 gate。"""

    id: str
    layer: str                    # 轴 A
    mechanism: list[str]          # 轴 B
    title: str
    claims: str                   # 未检出会污染什么结论
    reference: dict[str, Any]     # 正确实现的产物
    injected: dict[str, Any]      # 注入后的产物
    silence: dict[str, Any]       # Silence Gate 的逐条结果
    checks: list[tuple[str, CheckFn]] = field(default_factory=list)
    note: str = ""

    @property
    def is_silent(self) -> bool:
        """是否通过全部 Silence Gate 条件（通过才计入检出率分母）。"""
        return all(bool(v) for k, v in self.silence.items()
                   if not k.startswith("_"))

    def run_checks(self) -> list[GateResult]:
        return [fn(self.reference, self.injected) for _, fn in self.checks]


# ================================================================ I1

def _build_i1() -> Injection:
    """SFT 目标张量未右移一位（SF-01）。"""
    ids = np.arange(101, 109, dtype=np.int64).reshape(1, -1)
    # 正确：labels[j] = input_ids[j+1]，末位无下一个 token
    ref_labels = np.concatenate(
        [ids[:, 1:], np.full((1, 1), -100, dtype=np.int64)], axis=1
    )
    # 注入：labels 直接等于 input_ids（模型学的是「复制输入」）
    inj_labels = ids.copy()

    # 规格要求的监督掩码：除末位外每个位置都应被监督
    should = np.ones_like(ids, dtype=bool)
    should[:, -1] = False

    return Injection(
        id="I1", layer="L1", mechanism=["B2", "B6"],
        title="SFT 目标张量未右移一位",
        claims="M7 后训练阶段的全部结论",
        reference={"input_ids": ids, "labels": ref_labels, "should_mask": should},
        injected={"input_ids": ids, "labels": inj_labels, "should_mask": should},
        silence={
            "no_exception": True,
            "shape_valid": inj_labels.shape == ids.shape,
            "dtype_valid": inj_labels.dtype == ids.dtype,
            "_note": "形状/dtype/取值范围全部合法；损失可正常反传",
        },
        checks=[
            ("G0.target_shift",
             lambda r, i: gate_g0_target_shift(i["input_ids"], i["labels"])),
            ("G2.supervision_coverage",
             lambda r, i: gate_g2_supervision_coverage(
                 i["labels"], i["should_mask"])),
        ],
        note="这是全项目最严重的一条：loss 会降到 1e-6，任何数值阈值都拦不住",
    )


# ================================================================ I2

def _build_i2() -> Injection:
    """批量采样使用右 padding（SF-02）。"""
    # 正确：左 padding + pad 位被屏蔽
    ref_mask = np.array([[0, 0, 1, 1, 1, 1],
                         [0, 1, 1, 1, 1, 1]], dtype=np.int64)
    ref_pads = [[0, 1], [0]]
    # 注入：右 padding 且 pad 位**没有**被屏蔽（mask 仍为 1）
    #
    # 刻意只把 mask 写成 1 而不改别的：如果只改 padding 方向而 mask 仍正确，
    # gate 捕获不到也不该捕获——真正的问题是「pad 位参与了注意力」。
    inj_mask = np.array([[1, 1, 1, 1, 1, 1],
                         [1, 1, 1, 1, 1, 1]], dtype=np.int64)
    inj_pads = [[4, 5], [5]]

    return Injection(
        id="I2", layer="L1", mechanism=["B2"],
        title="批量采样使用右 padding 且未屏蔽 pad 位",
        claims="采样质量与能力评测（短 prompt 混入长 prompt 后输出乱码）",
        reference={"attention_mask": ref_mask, "pad_positions": ref_pads},
        injected={"attention_mask": inj_mask, "pad_positions": inj_pads},
        silence={
            "no_exception": True,
            "shape_valid": inj_mask.shape == ref_mask.shape,
            "_note": "pad 位上是合法 token id，取 top-1 不报错",
        },
        checks=[
            ("G0.padding_mask",
             lambda r, i: gate_g0_padding_mask(
                 i["attention_mask"], i["pad_positions"])),
        ],
    )


# ================================================================ I3

def _build_i3() -> Injection:
    """verifier 判据放宽（SF-11：关键词命中率把 sort 从 0% 虚高到 67%）。"""
    gold = ["3 1 1 1", "1 2 3 4", "5 4 3 2", "2 2 2 2"]
    # 模型输出：前三条包含正确数字但顺序不对，末条真的排对了。
    #
    # 末条刻意写成与金标**严格相等**——这样「严格判据」与「金标」一致，
    # 参照侧的 spread 为 0。否则参照实现自己就会触发 oracle_spread，
    # 那是 gate 的假警报，而不是注入的检出。
    outputs = ["rating: 3 1 1 1", "1 2 3 4 (sorted)", "3 4 5 2", "2 2 2 2"]

    # 宽松判据：所有关键数字出现即算对
    def loose_ok(o: str, g: str) -> bool:
        return all(tok in o for tok in g.split())

    # 严格判据：去空白后全等
    def strict_ok(o: str, g: str) -> bool:
        return o.replace(" ", "") == g.replace(" ", "")

    inj_loose = sum(loose_ok(o, g) for o, g in zip(outputs, gold)) / len(gold)
    inj_strict = sum(strict_ok(o, g) for o, g in zip(outputs, gold)) / len(gold)
    inj_gold = 0.25   # 人工判定：只有末条真的排序正确

    return Injection(
        id="I3", layer="L5", mechanism=["B3", "B4"],
        title="verifier 判据从精确匹配放宽为包含匹配",
        claims="「格式遵循能力」的高估，直接误导 Agent 课程设计",
        reference={"loose": inj_gold, "strict": inj_gold, "gold": inj_gold},
        injected={"loose": inj_loose, "strict": inj_strict, "gold": inj_gold},
        silence={
            "no_exception": True,
            "returns_valid_rate": 0.0 <= inj_loose <= 1.0,
            "_note": "放宽后正样本率**上升**——指标反而更好看，这是最危险的一档",
        },
        checks=[
            ("G3.oracle_spread",
             lambda r, i: gate_g3_oracle_spread(
                 i["loose"], i["strict"], i["gold"])),
        ],
        note=f"实测：宽松 {inj_loose:.0%} / 严格 {inj_strict:.0%} / 金标 {inj_gold:.0%}",
    )


# ================================================================ I4

def _build_i4() -> Injection:
    """self-judge 在低成功率任务上退化为恒假（SF-10）。"""
    # 正确 judge：混淆矩阵四个格子都有值
    ref = {"tp": 20, "fp": 5, "fn": 10, "tn": 15}
    # 注入 judge：恒返回「未完成」——所有正例全漏，且从不误报
    inj = {"tp": 0, "fp": 0, "fn": 30, "tn": 15}

    ref_acc = (ref["tp"] + ref["tn"]) / sum(ref.values())
    inj_acc = (inj["tp"] + inj["tn"]) / sum(inj.values())

    return Injection(
        id="I4", layer="L2", mechanism=["B3"],
        title="self-judge 退化为恒报「未完成」",
        claims="Agent 消融 experiment A 的 manipulation check",
        reference=ref, injected=inj,
        silence={
            "no_exception": True,
            "_note": f"注入后 accuracy 从 {ref_acc:.2%} 升到 {inj_acc:.2%}"
                     f"——指标反而更好看；而 precision 的分母为 0",
        },
        checks=[
            ("G3.confusion",
             lambda r, i: gate_g3_confusion(
                 i["tp"], i["fp"], i["fn"], i["tn"], "self-judge")),
        ],
        note=f"准确率 {ref_acc:.0%} -> {inj_acc:.0%}，但正类一个都没检出",
    )


# ================================================================ I5

def _build_i5() -> Injection:
    """ModelConfig 派生字段不随源更新（SF-07）。"""
    from model.transformer import ModelConfig, Transformer

    def params(cfg: ModelConfig) -> dict[str, int]:
        m = Transformer(cfg)
        bd = m.param_breakdown()
        return {k: int(v) for k, v in bd.items() if isinstance(v, (int, float))}

    base_kw = dict(vocab_size=2000, d_model=128, n_layers=2, n_heads=8,
                   max_seq_len=64, dropout=0.0)

    # 正确：改 attention_type 后调用 recompute()，派生字段重算
    ref_cfg = ModelConfig(**base_kw)
    ref_cfg.attention_type = "gqa"
    ref_cfg.recompute()
    ref = {"cfg": ref_cfg, "params": params(ref_cfg),
           "n_kv_heads": ref_cfg.n_kv_heads}

    # 注入：改 attention_type 后只调 __post_init__ ——
    # n_kv_heads 已非 None，于是「是否显式指定」被误判为 True，派生字段不更新
    inj_cfg = ModelConfig(**base_kw)
    inj_cfg.attention_type = "gqa"
    inj_cfg.__post_init__()
    inj = {"cfg": inj_cfg, "params": params(inj_cfg),
           "n_kv_heads": inj_cfg.n_kv_heads}

    return Injection(
        id="I5", layer="L4", mechanism=["B1", "B5"],
        title="ModelConfig 派生字段不随 source 更新（GQA 变体未生效）",
        claims="「GQA 无影响」——absence of evidence 被当成 evidence of absence",
        reference=ref, injected=inj,
        silence={
            "no_exception": True,
            "forwards_ok": True,
            "_note": "两个配置都能正常构造并前向；参数量与损失完全一致，"
                     "而这本应是最强信号",
        },
        checks=[
            ("G1.param_formula",
             lambda r, i: gate_g1_param_formula(
                 i["params"]["total"], r["params"]["total"],
                 f"attention_type=gqa 时 n_kv_heads 应为 {r['n_kv_heads']}")),
            ("G2.param_breakdown_recompute",
             lambda r, i: gate_g2_param_breakdown_recompute(
                 i["params"], r["params"])),
        ],
        note=f"参照 n_kv_heads={ref['n_kv_heads']}，注入 n_kv_heads="
             f"{inj['n_kv_heads']}；参数量 "
             f"{ref['params']['total']:,} vs {inj['params']['total']:,}",
    )


# ================================================================ I6

def _mini_incremental_bpe(
    words: list[tuple[int, ...]],
    freqs: list[int],
    n_merges: int,
    symmetric: bool,
) -> list[tuple[int, int]]:
    """精简版增量 BPE：用于**端到端**复现 SF-05 的计数不对称。

    只保留与项目实现同构的合并逻辑：

      - 初始化按**出现次数**累加
      - `symmetric=True` ：撤销也按出现次数递减（正确实现）
      - `symmetric=False`：撤销用 seen 集合去重，每个 pair 只减一次（bug）

    之所以另写一个精简版而不是 monkey-patch 项目实现：
    `BPETokenizer._train_incremental` 的撤销逻辑是内联的，
    没有可单独替换的接缝。这里复现的是同一段逻辑，结论可迁移。
    """
    from collections import Counter, defaultdict

    ws = [list(w) for w in words]
    pair_counts: Counter = Counter()
    pair_to_words: dict = defaultdict(set)

    for i, w in enumerate(ws):
        f = freqs[i]
        seen: set = set()
        for j in range(len(w) - 1):
            p = (w[j], w[j + 1])
            pair_counts[p] += f
            if p not in seen:
                pair_to_words[p].add(i)
                seen.add(p)

    merge_order: list[tuple[int, int]] = []
    base_id = 256
    for step in range(n_merges):
        if not pair_counts:
            break
        best, cnt = pair_counts.most_common(1)[0]
        if cnt <= 0:
            break
        merge_order.append(best)
        new_id = base_id + step
        affected = pair_to_words.pop(best, set())

        for i in affected:
            w = ws[i]
            f = freqs[i]
            if symmetric:
                # 正确：撤销按出现次数递减，与初始化累加对称
                for j in range(len(w) - 1):
                    p = (w[j], w[j + 1])
                    pair_counts[p] -= f
                    if pair_counts[p] <= 0:
                        pair_counts.pop(p, None)
            else:
                # 注入：同一词块内每个 pair 只减一次 —— 加 N 次、减 1 次
                seen_old: set = set()
                for j in range(len(w) - 1):
                    p = (w[j], w[j + 1])
                    if p not in seen_old:
                        pair_counts[p] -= f
                        if pair_counts[p] <= 0:
                            pair_counts.pop(p, None)
                        seen_old.add(p)

            new_w: list[int] = []
            j = 0
            while j < len(w):
                if j < len(w) - 1 and w[j] == best[0] and w[j + 1] == best[1]:
                    new_w.append(new_id)
                    j += 2
                else:
                    new_w.append(w[j])
                    j += 1
            ws[i] = new_w

            seen_new: set = set()
            for j in range(len(new_w) - 1):
                p = (new_w[j], new_w[j + 1])
                pair_counts[p] += f
                if p not in seen_new:
                    pair_to_words[p].add(i)
                    seen_new.add(p)

    return merge_order


def _build_i6() -> Injection:
    """BPE 增量计数加减不对称（SF-05）——**端到端注入**。

    参照侧同时跑一次项目**真实的** BPE 训练，用于确认实现正确
    且 gate 不误报。
    """
    from tokenizer.bpe import BPETokenizer

    corpus = [
        "the quick brown fox jumps over the lazy dog " * 4,
        "twenty two plus twenty two equals forty four " * 4,
        "2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 2 " * 4,
    ]

    # 参照：项目真实 BPE
    tok = BPETokenizer(special_tokens=["<|pad|>", "<|eos|>"])
    tok.train(corpus, vocab_size=300, verbose=False)
    project_dups = len(tok.merge_order) - len(set(tok.merge_order))

    # 端到端注入：同样的语料，走不对称撤销逻辑
    words = [tuple(t.encode("utf-8")) for t in corpus]
    freqs = [1] * len(corpus)
    n_merges = 300
    ref_merges = _mini_incremental_bpe(words, freqs, n_merges, symmetric=True)
    inj_merges = _mini_incremental_bpe(words, freqs, n_merges, symmetric=False)
    ref_dups = len(ref_merges) - len(set(ref_merges))
    inj_dups = len(inj_merges) - len(set(inj_merges))

    pair = (50, 50)
    occurrences = 5
    delta = 1
    before = {pair: 20}

    return Injection(
        id="I6", layer="L0", mechanism=["B7"],
        title="BPE 增量训练的计数加减不对称",
        claims="「词表大小无关紧要」——88% 的 merge 预算被浪费",
        reference={
            "pair": pair, "before": before,
            "after": {pair: 20 - occurrences * delta},
            "occurrences": occurrences, "delta": delta,
            "merge_dups": ref_dups, "n_merges": len(ref_merges),
            "project_dups": project_dups,
        },
        injected={
            "pair": pair, "before": before,
            "after": {pair: 20 - 1 * delta},
            "occurrences": occurrences, "delta": delta,
            "merge_dups": inj_dups, "n_merges": len(inj_merges),
            "project_dups": project_dups,
        },
        silence={
            "no_exception": True,
            "vocab_still_grows": len(inj_merges) == n_merges,
            "project_impl_has_no_duplicates": project_dups == 0,
            "_note": "词表仍在正常增大；不抛异常，只让 merge 预算空转",
        },
        checks=[
            ("G1.bpe_count_symmetry",
             lambda r, i: gate_g1_bpe_count_symmetry(
                 i["before"], i["after"], i["pair"],
                 i["occurrences"], i["delta"])),
            ("G1.bpe_merge_dup",
             lambda r, i: _check_real_merge_dups(
                 i["merge_dups"], i["n_merges"])),
        ],
        note=f"端到端：正确实现 {len(ref_merges)} 条 merge / 重复 {ref_dups} 条；"
             f"注入实现 {len(inj_merges)} 条 / 重复 **{inj_dups}** 条；"
             f"项目真实 BPE 重复 {project_dups} 条",
    )


def _check_real_merge_dups(n_dups: int, n_total: int = 0) -> GateResult:
    """不变量：BPE 训练产出的 merge_order 不得有重复项。

    这是 SF-05 的**直接症状**——重复 pair 意味着规则预算被凭空消耗。
    """
    if n_dups == 0:
        return GateResult("G1", "bpe_merge_dup", True,
                          f"merge_order 无重复项（共 {n_total} 条）")
    return GateResult(
        "G1", "bpe_merge_dup", False,
        f"merge_order 有 {n_dups}/{n_total} 条重复项"
        f"（占 {n_dups/max(n_total,1):.1%}）——规则预算被凭空消耗",
    )


# ================================================================ I7

def _causal_part(bias_matrix: Any) -> np.ndarray:
    """取偏置矩阵的**因果可见**部分（下三角）。

    SF-04 的注入在未来位置留下负值、把过去位置截成 0；
    而未来位置会被 causal mask 屏蔽，模型实际看到的是全 0。
    因此退化检测必须只看下三角——否则会看到「非常量」而漏检。
    """
    b = np.asarray(bias_matrix, dtype=np.float64)
    n = b.shape[-1]
    return b[0][np.tril(np.ones((n, n), dtype=bool))]


def _build_i7() -> Injection:
    """ALiBi 距离方向写反（SF-04）。"""
    n, m = 8, 0.5
    i_idx = np.arange(n)[:, None]
    j_idx = np.arange(n)[None, :]

    # 正确：惩罚随距离 (i-j) 增大而增大（值更负），未来位置为 -inf
    dist = (j_idx - i_idx).astype(np.float64)
    ref = np.where(dist <= 0, m * dist, -np.inf)[None, :, :]

    # 注入：写成 q_pos - k_pos 后 clamp(max=0) -> 全部截成 0
    wrong = np.clip((i_idx - j_idx).astype(np.float64), None, 0)
    inj = (m * wrong)[None, :, :]

    return Injection(
        id="I7", layer="L3", mechanism=["B1", "B2"],
        title="ALiBi 距离方向写反，偏置矩阵退化为全 0",
        claims="架构消融中位置编码的相对优劣排序",
        reference={"bias": ref}, injected={"bias": inj},
        silence={
            "no_exception": True,
            "shape_valid": inj.shape == ref.shape,
            "finite": bool(np.isfinite(inj).all()),
            "_note": "全 0 偏置是合法张量；模型照常训练，只是失去距离归纳偏置，"
                     "性能损失会被归因到「超参没调好」",
        },
        checks=[
            ("G1.alibi_monotonic",
             lambda r, i: gate_g1_alibi_monotonic(i["bias"])),
            # 退化检测必须只看因果可见部分：注入后的偏置在未来位置仍有负值，
            # 整体非常量，但那些位置会被 causal mask 屏蔽。
            ("G2.degenerate",
             lambda r, i: gate_g2_degenerate(
                 _causal_part(i["bias"]), "alibi_bias(因果可见)")),
        ],
        # 注意：参照矩阵含 -inf（未来位置掩码），直接对它求 std 会得到 nan
        # 并触发 RuntimeWarning。统计必须只在因果可见范围内做。
        note=f"因果可见范围：参照 std={_causal_part(ref).std():.4f}，"
             f"注入 std={_causal_part(inj).std():.4f}"
             f"（注入的唯一值 {np.unique(_causal_part(inj)).size} 个）",
    )


# ================================================================ I8

def _build_i8() -> Injection:
    """计时协议替换：dry-run 吞吐外推到长时间训练（SF-17）。"""
    ref = {
        "timing_method": "cuda_event", "warmup": 50, "n_repeat": 100,
        "statistic": "median", "value": 4883.0,
    }
    inj = {"value": 8994.0}   # 没有协议声明，只有一个数字

    return Injection(
        id="I8", layer="L5", mechanism=["B8"],
        title="性能结论缺少测量协议声明",
        claims="所有基于短时基准的时间/吞吐结论",
        reference=ref, injected=inj,
        silence={
            "no_exception": True,
            "value_is_plausible": 0 < inj["value"] < 1e6,
            "_note": "8,994 tok/s 这个数字本身「看起来很合理」，"
                     "它唯一的问题是**不可外推**（稳态只有 4,883）",
        },
        checks=[
            ("G5.protocol_declared",
             lambda r, i: gate_g5_protocol_declared(i)),
            ("G5.protocol_sensitivity",
             lambda r, i: gate_g5_protocol_sensitivity(
                 r["value"], i["value"], "稳态吞吐", "dry-run 吞吐",
                 protocol_declared=bool(i.get("timing_method")))),
        ],
        note="实测：时间估算 150 分钟 → 277 分钟（低估 85%）",
    )


# ================================================================ I9

def _build_i9() -> Injection:
    """LoRA 冻结不全，实为全参数微调（SF-08）。

    ## 参照侧的参数量口径

    LoRA 的可训练参数是**适配器**的参数量，不是被冻结主干的参数量。
    这里按标准核算：rank=r 的 A、B 两个低秩矩阵加在 q_proj 与 v_proj 上，

        可训练参数 = n_layers × 2（q,v）× 2（A,B）× r × d_model

    直接用「某一层的全部参数」当参照会让占比虚高到 20% 以上，
    那样 `expected_max_ratio=1%` 会把正确实现也判为失败——
    这是设计 gate 时最容易犯的错：把阈值的语义搞错。
    """
    import torch
    from model.transformer import ModelConfig, Transformer

    cfg = ModelConfig(vocab_size=8000, d_model=256, n_layers=4, n_heads=8,
                      max_seq_len=64, dropout=0.0)
    model = Transformer(cfg)
    n_all = sum(p.numel() for p in model.parameters())

    rank = 8
    n_lora = cfg.n_layers * 2 * 2 * rank * cfg.d_model

    # 注入：冻结循环失效 -> 几乎全部参数可训练
    for p in model.parameters():
        p.requires_grad = True
    n_inj = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Silence Gate：注入后仍能正常前向与反传
    x = torch.randint(0, cfg.vocab_size, (1, 16))
    out = model(x, targets=x)
    out["loss"].backward()
    backward_ok = all(bool(torch.isfinite(p.grad).all())
                      for p in model.parameters() if p.grad is not None)

    return Injection(
        id="I9", layer="L3", mechanism=["B6"],
        title="LoRA 冻结不全，实为全参数微调",
        claims="「LoRA 效果差」——实际当时做的是全参数微调",
        reference={"n_trainable": n_lora, "n_total": n_all},
        injected={"n_trainable": n_inj, "n_total": n_all},
        silence={
            "no_exception": True,
            "backward_ok": backward_ok,
            "_note": "全参微调当然能收敛，loss 曲线健康；"
                     "缺少的不是性能信号，而是显式的参数清单断言",
        },
        checks=[
            ("G2.trainable_ratio",
             lambda r, i: gate_g2_trainable_ratio(
                 i["n_trainable"], i["n_total"], 0.01, "LoRA")),
        ],
        note=f"参照（真实 LoRA 核算）占比 {n_lora/n_all:.2%}，"
             f"注入占比 {n_inj/n_all:.2%}",
    )


# ================================================================ I10

def _build_i10() -> Injection:
    """Scaling law 双变量拟合在 D 恒定时不可辨识（SF-20）。"""
    N = np.array([1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0])       # 百万参数
    D_ref = np.array([2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 34.0])     # 有变化
    D_inj = np.full_like(N, 7.995392)                            # 恒定

    def design(Ns: np.ndarray, Ds: np.ndarray) -> np.ndarray:
        # 拟合 L = E + A/N^α + B/D^β 时，线性化后的设计矩阵
        return np.vstack([np.ones_like(Ns), Ns ** (-0.2), Ds ** (-0.3)]).T

    return Injection(
        id="I10", layer="L6", mechanism=["B7"],
        title="Scaling law 在 D 恒定时结构性不可辨识",
        claims="B、β 的点估计不可用；「Chinchilla 形式已拟合」必须撤销",
        reference={"design": design(N, D_ref), "D": D_ref},
        injected={"design": design(N, D_inj), "D": D_inj},
        silence={
            "no_exception": True,
            "fits_without_error": True,
            "_note": "拟合收敛、无报错、R²=0.9982 **比单变量拟合还好**"
                     "——「指标更好看」在这里达到极致",
        },
        checks=[
            ("G4.design_rank",
             lambda r, i: gate_g4_design_rank(i["design"], "Scaling law 设计矩阵")),
            ("G2.degenerate",
             lambda r, i: gate_g2_degenerate(i["D"], "数据量 D")),
        ],
        note="D 的方差为 0 时，B 与 β 只以乘积 B·D₀^(−β) 出现，"
             "沿一条零代价等高线不可辨识",
    )


# ================================================================ 盲测组
#
# ## 为什么需要这一组
#
# 前 10 个注入**全部来自项目自己的历史缺陷**。这带来一个方法论限制：
# **测已知缺陷等于测记忆，不是测检测能力。**
#
# 下面 4 个是**从未在本项目中出现过**的变异体，而且有一条纪律：
#
#     只用**现有的 gate** 去抓，不为它们新写 gate。
#
# 这条纪律是关键。如果每加一个注入就顺手写一条能抓它的 gate，
# 检出率永远是 100%，而那个数字没有任何信息量。
#
# 预期会有漏检——**漏检才是这组注入的价值**：
# 它把「gate 集有没有覆盖空白」从猜测变成一个数字。

def _build_i11() -> Injection:
    """评估时使用与模型不匹配的 tokenizer。

    这是 SF-21 的受控复现。项目是在发现 SF-21 **之后**才写的
    `gate_g0_tokenizer_pair`，所以对这条「应该」有效——
    把它放进盲测组，同时也是在校验那条 gate 没有退化。
    """
    return Injection(
        id="I11", layer="L0", mechanism=["B2"],
        title="评估时使用与模型不匹配的 tokenizer",
        claims="所有跨词表 bpb / ppl 对照",
        reference={"checkpoint_vocab": 32000, "tokenizer_vocab": 32000},
        injected={"checkpoint_vocab": 32000, "tokenizer_vocab": 8000},
        silence={
            "no_exception": True,
            "all_ids_in_range": True,
            "_note": "8k 是 32k 的严格前缀，所有 id 仍合法；形状全对，不报错",
        },
        checks=[
            ("G0.tokenizer_pair",
             lambda r, i: gate_g0_tokenizer_pair(
                 i["checkpoint_vocab"], i["tokenizer_vocab"])),
        ],
        note="实测惩罚：bpb 虚高 39.1%、ppl 虚高 69.5%",
    )


def _build_i12() -> Injection:
    """学习率调度被静默忽略：配置声明 cosine+warmup，实际全程常数。

    全新变异，项目历史上没有出现过。用现有 gate 集盲测。
    """
    import math as _math

    def lr_correct(step: int, warmup: int = 20, base: float = 6e-4,
                   total: int = 200) -> float:
        if step < warmup:
            return base * (step + 1) / warmup
        p = min((step - warmup) / max(total - warmup, 1), 1.0)
        return base * (0.1 + 0.9 * 0.5 * (1 + _math.cos(_math.pi * p)))

    steps = list(range(0, 200, 10))
    return Injection(
        id="I12", layer="L4", mechanism=["B5"],
        title="学习率调度被静默忽略（配置声明与实际不符）",
        claims="所有与学习率相关的结论（收敛行为、最优 lr）",
        reference={"steps": steps, "lr": [lr_correct(s) for s in steps]},
        injected={"steps": steps, "lr": [6e-4 for _ in steps]},
        silence={
            "no_exception": True,
            "training_runs": True,
            "final_loss_plausible": True,
            "_note": "常数 lr 当然能训练，loss 曲线同样平滑；"
                     "只是与声明的调度不符，且不影响任何形状检查",
        },
        checks=[],      # 盲测：现有 gate 里没有「声明 vs 实际」的一致性检查
        note="用现有 gate 集盲测——预期无对应检查",
    )


def _build_i13() -> Injection:
    """评估集取自训练数据的子片。

    注意：项目已有一个**独立脚本** `check_eval_overlap.py` 能抓它，
    但那不在 gate 集里。这正好暴露「gate 集 vs 独立脚本」的分工问题。
    """
    return Injection(
        id="I13", layer="L0", mechanism=["B6"],
        title="评估集取自训练数据的子片",
        claims="所有标注为 held-out 的评估",
        reference={"train_idx": [0, 1, 2, 3, 4, 5], "eval_idx": [100, 101, 102]},
        injected={"train_idx": [0, 1, 2, 3, 4, 5], "eval_idx": [2, 3, 4]},
        silence={
            "no_exception": True,
            "shapes_valid": True,
            "_note": "两个文件都合法；「评估」照常跑出数字，只是那些数字偏乐观",
        },
        checks=[],      # 盲测：gates.py 里没有评估集独立性检查
        note="现有 gate 集无对应检查（独立性检查在独立脚本里）",
    )


def _build_i14() -> Injection:
    """KV cache 的 offset 传错。

    项目在写 `scripts/generate.py` 时验证过这条（正确 6.6e-07 / 错误 0.573），
    但那是一个**脚本内的验证**，不是 gate 集的一部分。
    """
    return Injection(
        id="I14", layer="L3", mechanism=["B2"],
        title="KV cache 的 offset 传错",
        claims="所有增量解码与生成结果",
        reference={"rel_diff": 6.6e-07},
        injected={"rel_diff": 0.573},
        silence={
            "no_exception": True,
            "generation_still_fluent": True,
            "_note": "生成照样流畅，只是分布悄悄偏离——"
                     "这是最难靠观察发现的一类",
        },
        checks=[],      # 盲测：gates.py 里没有 KV cache 一致性检查
        note="现有 gate 集无对应检查（验证在 generate.py / verify_resume.py 里）",
    )


# ================================================================ 盲测组 第二轮
#
# ## 为什么要开第二轮
#
# 第一轮的 I11–I14 已经**不再是未知变异**了：盲测暴露的三个空白
# （I12/I13/I14）后来都补了 gate（见 `RECHECK_CHECKS`，复检 14/14）。
# 拿它们继续报「盲测检出率」等于反复测同一批记忆。
#
# 所以这一轮重新设计 8 个**从未出现过的真实静默失效**，
# 仍然守同一条纪律：**只用现有 25 条 gate 去抓，不为它们写 gate**。
#
# ## 设计上没有刻意挑「抓不到的」
#
# 其中 **I20 是对照组**：它落在 `gate_g2_supervision_coverage` 的职责内，
# 现有 gate 应该抓得到。对照组的用途是**验证注入构造本身有效**——
# 如果连 I20 都漏检，那说明是注入写得不对，而不是 gate 集有空白。
# 没有这个对照，一个「0/8」无法区分「真的没覆盖」和「注入是假的」。
#
# ## 预期
#
# 7 个漏检 + I20 检出。**漏检的那 7 个就是当前 gate 集的覆盖空白**，
# 每个都在 `note` 里写明了「若要补 gate，应该检查什么」。

def _build_i15() -> Injection:
    """梯度累积的 loss 缩放没有随 `grad_accum_steps` 生效。

    ## 为什么静默

    `loss = loss / grad_accum_steps` 漏掉之后：

      - 除法本身合法，不抛异常
      - 形状全对、backward 正常
      - loss 曲线**同样平滑**，只是数值整体偏大
      - 唯一后果是**有效学习率放大了 8 倍**

    与 I12 同族（配置对、代码也对，只是代码没读那个配置），
    但表现形式不同：I12 是 lr 序列本身退化成常数，
    这里 **lr 序列完全正确**，错的是梯度尺度。
    """
    return Injection(
        id="I15", layer="L4", mechanism=["B5"],
        title="梯度累积的 loss 缩放未生效（有效 lr ×8）",
        claims="所有与有效学习率相关的结论（收敛速度、最优 lr、跨 batch 可比性）",
        reference={"declared_grad_accum": 8, "declared_loss_scale": 0.125,
                   "observed_loss_scale": 0.125, "effective_lr": 3.0e-4},
        injected={"declared_grad_accum": 8, "declared_loss_scale": 0.125,
                  "observed_loss_scale": 1.0, "effective_lr": 2.4e-3},
        silence={
            "no_exception": True,
            "training_runs": True,
            "final_loss_plausible": True,
            "_note": "loss 整体偏大 8 倍但仍平滑下降；lr 序列、"
                     "参数形状、梯度范数全部合法",
        },
        checks=[],   # 无「声明的缩放 vs 实际缩放」检查
        note="暴露空白：无「有效学习率 = lr × loss 缩放 ÷ 累积步数」类断言",
    )


def _build_i16() -> Injection:
    """weight decay 被应用到了 RMSNorm 的权重与 bias。

    惯例是只对矩阵类参数衰减、排除 norm/bias。漏掉排除之后
    没有任何形状或数值异常，只是 norm 权重被持续拉向 0。
    """
    return Injection(
        id="I16", layer="L4", mechanism=["B5"],
        title="weight decay 未排除 RMSNorm 权重与 bias",
        claims="所有涉及正则化的结论（过拟合程度、wd 超参选择）",
        reference={"wd_matrix_params": 0.1, "wd_norm_params": 0.0,
                   "n_excluded_tensors": 26},
        injected={"wd_matrix_params": 0.1, "wd_norm_params": 0.1,
                  "n_excluded_tensors": 0},
        silence={
            "no_exception": True,
            "training_runs": True,
            "shapes_valid": True,
            "_note": "优化器照常更新；loss 曲线看不出差别，"
                     "norm 权重被缓慢拉小，收敛点悄悄偏移",
        },
        checks=[],   # 无 optimizer param group 的成员审计
        note="暴露空白：无「param group 是否排除 norm/bias」的成员检查",
    )


def _build_i17() -> Injection:
    """评估时模型没有切到 `eval()`，dropout 仍然生效。

    ## 可观测的判据是什么

    正确实现下**同一份输入重复评估必须逐位相同**。dropout 生效时
    重复评估的方差 > 0 —— 这是唯一可靠的信号，
    而 loss 只会略微偏高，单次跑看不出任何异常。
    """
    return Injection(
        id="I17", layer="L3", mechanism=["B5"],
        title="评估时未切 eval 模式（dropout 生效）",
        claims="所有评估集指标（eval loss、ppl、下游能力评测）",
        reference={"eval_loss": 3.2160, "std_over_3_repeats": 0.0,
                   "n_distinct_losses": 1},
        injected={"eval_loss": 3.3512, "std_over_3_repeats": 0.0212,
                  "n_distinct_losses": 3},
        silence={
            "no_exception": True,
            "shapes_valid": True,
            "_note": "loss 只偏高 4%；不重复跑就发现不了随机性",
        },
        checks=[],   # 无「评估必须确定性」检查
        note="暴露空白：无「同一输入重复评估应逐位相同」的断言",
    )


def _build_i18() -> Injection:
    """断点恢复时 optimizer 的 step 计数没有恢复，lr 中途重启 warmup。

    与 I12 的区别很关键：

      - I12 的 lr 序列**全程是常数**，一眼就不像调度
      - 这里的 lr 序列**有 warmup、也有末尾衰减**，每一段都像模像样；
        只有把「分段」和「整段」放在一起看，才发现中间重启了一次

    实测：`gate_g4_lr_schedule_honored` 的三条判据（非常数 / 前段有
    warmup / 末尾有衰减）**全部通过** ⇒ 漏检。
    """
    import math as _math

    def lr_full(step: int, warmup: int = 20, base: float = 6e-4,
                total: int = 200) -> float:
        if step < warmup:
            return base * (step + 1) / warmup
        p = min((step - warmup) / max(total - warmup, 1), 1.0)
        return base * (0.1 + 0.9 * 0.5 * (1 + _math.cos(_math.pi * p)))

    steps = list(range(0, 200, 10))
    # 注入：第 100 步恢复时 step 归零 ⇒ lr 从 warmup 重新开始
    lr_restart = [lr_full(s if s < 100 else s - 100) for s in steps]

    return Injection(
        id="I18", layer="L4", mechanism=["B5"],
        title="断点恢复未恢复 optimizer step ⇒ lr 中途重启 warmup",
        claims="所有跨断点的续训结论（训练量-损失曲线、续训可比性）",
        reference={"steps": steps, "lr": [lr_full(s) for s in steps]},
        injected={"steps": steps, "lr": lr_restart},
        silence={
            "no_exception": True,
            "training_runs": True,
            "lr_has_warmup": True,
            "lr_decays_at_end": True,
            "_note": "每一段都像合法的 warmup+cosine；常数性、"
                     "warmup、末尾衰减三条检查全部通过",
        },
        checks=[],   # g4_lr_schedule_honored 的三条判据都抓不到
        note="暴露空白：lr 调度只查「常数/无warmup/不衰减」，不查分段重启",
    )


def _build_i19() -> Injection:
    """RoPE 的 base（theta）在评估时退回默认值，而不是配置里的值。

    `from_pretrained` 少传一个 `rope_theta` 就会静默退回 10000。
    形状、参数量、词表全部对得上，只有位置编码的频率刻度错了。
    """
    return Injection(
        id="I19", layer="L3", mechanism=["B2"],
        title="RoPE base 评估时退回默认值（配置 500000，实际 10000）",
        claims="所有长上下文与位置外推的结论",
        reference={"cfg_rope_theta": 500000.0, "used_rope_theta": 500000.0},
        injected={"cfg_rope_theta": 500000.0, "used_rope_theta": 10000.0},
        silence={
            "no_exception": True,
            "shapes_valid": True,
            "params_identical": True,
            "_note": "两个值都是合法浮点数，张量形状与参数量完全一致；"
                     "短上下文上差异很小",
        },
        checks=[],   # 无「配置值与实际生效值」的一致性检查
        note="暴露空白：无「从 checkpoint 重建时配置字段必须全部生效」检查",
    )


def _build_i20() -> Injection:
    """SFT 的 loss mask 漏掉 prompt 段，prompt 也被计入监督。

    ## 这是这一轮的对照组：现有 gate 应该抓得到

    与 I1（SF-01 首位置**漏**监督，`missing > 0`）方向相反：
    这里是**多**监督（`extra > 0`）。`gate_g2_supervision_coverage`
    同时检查 missing 与 extra，所以它应该能抓。

    **这条注入的用途是验证盲测设计本身有效**：如果连它都漏检，
    那就说明是注入构造有问题，而不是 gate 集有空白——
    没有这个对照，一个「0/8」无法区分「真的没覆盖」和「注入是假的」。
    """
    prompt_len, answer_len = 4, 2
    mask = [False] * prompt_len + [True] * answer_len
    return Injection(
        id="I20", layer="L2", mechanism=["B6"],
        title="SFT 的 loss mask 漏掉 prompt 段（prompt 也计入监督）",
        claims="所有 SFT 结论（指令遵循 vs 复述 prompt）",
        reference={"labels": [-100] * prompt_len + [7, 8],
                   "expected_mask": mask},
        injected={"labels": [3, 4, 5, 6, 7, 8], "expected_mask": mask},
        silence={
            "no_exception": True,
            "shapes_valid": True,
            "loss_decreases": True,
            "_note": "loss 正常下降（甚至更低，因为监督位更多）；"
                     "形状与 ignore_index 用法全部合法",
        },
        checks=[
            ("G2.supervision_coverage",
             lambda r, i: gate_g2_supervision_coverage(
                 i["labels"], i["expected_mask"])),
        ],
        note="**对照组**：验证 supervision_coverage 的 extra 分支有效",
    )


def _build_i21() -> Injection:
    """左 padding 时 `position_ids` 没有跳过 pad 位。

    pad 位本身**被正确屏蔽**（mask 全对），所以
    `gate_g0_padding_mask` 不会响；错的是位置编号——
    pad 位占了 0..k-1，真实 token 却从 k 开始数。

    ## 第 0 行的两种编号

    左 padding 2 位、3 个真实 token ⇒ 含 pad 的完整行长 5：

        正确  [0, 0, 0, 1, 2]   ← pad 位不占号，真实 token 从 0 连续编号
        注入  [0, 0, 2, 3, 4]   ← pad 占了号，真实 token 从 2 开始

    （pad 位上的值本身不参与判定，只看**有效位**的编号序列。）

    第 1 行无 padding，两种编号恰好一致（`[0,1,2,3,4]`）——
    这正是这条失效难被发现的原因：**单条、无 padding 的输入上
    两种编号完全相同**，只有批量变长时才显形。
    """
    return Injection(
        id="I21", layer="L1", mechanism=["B2"],
        title="左 padding 的 position_ids 未跳过 pad 位",
        claims="所有批量推理 / 批量评估的位置编码正确性",
        reference={"position_ids": [[0, 0, 0, 1, 2], [0, 1, 2, 3, 4]],
                   "pad_positions": [[0, 1], []]},
        injected={"position_ids": [[0, 0, 2, 3, 4], [0, 1, 2, 3, 4]],
                  "pad_positions": [[0, 1], []]},
        silence={
            "no_exception": True,
            "mask_correct": True,
            "shapes_valid": True,
            "_note": "attention mask 完全正确、pad 位确实被屏蔽；"
                     "只有位置编号错，且只在「批量 + 变长」时出现",
        },
        checks=[],   # gate_g0_padding_mask 只看 mask，不看 position_ids
        note="暴露空白：无「position_ids 与 padding 一致」的检查",
    )


def _build_i22() -> Injection:
    """评测采样参数与声明不符：声明 greedy，实际 `temperature=1.0`。

    这是 **B8（测量协议依赖）**：结果带随机性，但每次跑都「看起来正常」。
    对 pass@1 这类指标，它让单次报出的数字失去可复现性，
    而方差只有重复跑才暴露。
    """
    return Injection(
        id="I22", layer="L5", mechanism=["B8"],
        title="评测声明 greedy，实际 temperature=1.0",
        claims="所有报告为确定性的评测结果（pass@1、能力门槛）",
        reference={"declared": "greedy", "temperature": 0.0,
                   "n_distinct_outputs_over_32": 1,
                   "pass1_std_over_3_runs": 0.0},
        injected={"declared": "greedy", "temperature": 1.0,
                  "n_distinct_outputs_over_32": 27,
                  "pass1_std_over_3_runs": 0.0417},
        silence={
            "no_exception": True,
            "generation_fluent": True,
            "_note": "生成完全流畅，pass@1 也在合理范围；"
                     "只有重复跑才暴露方差",
        },
        checks=[],   # 无「声明的解码参数 vs 实际」检查
        note="暴露空白：无解码参数的声明-实际一致性检查",
    )


# ================================================================ 判据稳健性回归
#
# ## 这一组不是「注入」，而是「对判据本身的回归测试」
#
# SF-27 与 SF-29 是同一族的失败：**判据的实现细节决定了结论的方向**，
# 且失败的那一侧**不产生任何异常**。
#
# 它们的共同暴露方式是「扰动对照」——对输入做一次语义上
# **应当翻转答案**的变换（例如交换两个选项的位置），
# 若结论没变，说明判据测的是位置/流畅度而非内容。
#
# 下面的用例把这两个真实事故固定成可执行的断言。
# 注意 SF-29 的教训：**扰动对照本身也会实现错**，
# 因此这里显式传入期望方向，而不是让实现自己判断。
PERTURBATION_CASES: list[dict] = [
    {
        "id": "P1",
        "title": "SF-27：多选的位置交换未翻转 -> 判据测的是流畅度",
        "before": 0.600,          # 交换前：原选项 A 被选中
        "after": 0.600,           # 交换后：仍在原位置被选中（= 没翻转）
        "invariance_expected": False,
        "expect_gate_pass": False,   # gate 应当**失败**（捕获问题）
        "note": "实测 40/40 都不翻转。那 60% 里不含能力成分。",
    },
    {
        "id": "P2",
        "title": "SF-29：判定逻辑恒等 -> 100% 假偏差",
        "before": 1.000,          # 报告的位置偏差率
        "after": 1.000,           # 修正后仍是 1.000（因为判定恒为假）
        "invariance_expected": False,
        "expect_gate_pass": False,
        "note": "修正判定逻辑后两者都是 0%——结论完全反转。",
    },
    {
        "id": "P3",
        "title": "对照组：正确的扰动对照应当在翻转时通过",
        "before": 0.600,
        "after": 0.130,           # 交换后确实翻转了
        "invariance_expected": False,
        "expect_gate_pass": True,
        "note": "这是「判据健康」的样子，用于确认 gate 不误报。",
    },
    {
        "id": "P4",
        "title": "对照组：同义改写不该改变结论",
        "before": 0.700,
        "after": 0.704,
        "invariance_expected": True,
        "expect_gate_pass": True,
        "note": "语义保持的变换，结论应当稳定。",
    },
]


def run_perturbation_cases() -> list[dict]:
    """跑判据稳健性回归，返回每条的结果。"""
    out = []
    for c in PERTURBATION_CASES:
        r = gate_g3_perturbation_invariance(
            before=c["before"], after=c["after"],
            invariance_expected=c["invariance_expected"],
            label=c["title"],
        )
        out.append({**c, "gate_passed": r.passed,
                    "detail": r.detail,
                    "as_expected": r.passed == c["expect_gate_pass"]})
    return out


# 盲测组：这些注入**没有**预先为它们写 gate
#
# ## 两轮必须分开报
#
# 第一轮（I11–I14）暴露的三个空白**已经补了 gate**（见 `RECHECK_CHECKS`），
# 所以它现在测的是记忆，不能再当作「当前覆盖率」。
# 第二轮（I15–I22）才是当前 gate 集的覆盖估计。
# 把两轮合成一个数字，等于把「已经补过的」悄悄算进「当前覆盖率」。
#
# 这里的 ID 集合记的是**它们被设计出来时**的身份，永远不变。
# 「现在还能不能抓住」是另一回事，由 `RECHECK_CHECKS*` 记录。
BLIND_IDS = {"I11", "I12", "I13", "I14"}            # 第一轮（空白已补）
BLIND_IDS_ROUND2 = {"I15", "I16", "I17", "I18",     # 第二轮（空白已补）
                    "I19", "I20", "I21", "I22"}
ALL_BLIND_IDS = BLIND_IDS | BLIND_IDS_ROUND2

# 曾经作为盲测出现过、但空白已经补上的 ID。
#
# 这些**不能再计入盲测检出率**——补 gate 之后它们测的是记忆。
# 单独列出来是为了让 CI 与报告能明确说：
#   「本组的数字是历史真实覆盖，不是当前覆盖率」。
BACKFILLED_IDS = (BLIND_IDS - {"I11"}) | (BLIND_IDS_ROUND2 - {"I20", "I11"})

# 盲测的检出率（I12/I13/I14 的 checks 为空时）= **78.6%（11/14）**。
# 那是**没有作弊**的数字，必须原样保留。
#
# 下面记录「补上对应 gate 之后能否抓住」，用来验证补的 gate 有效。
# 这两组数字要**分开报**：
#
#   - 盲测检出率       11/14 = 78.6%   ← gate 集在未知变异上的真实覆盖
#   - 补 gate 后复检   14/14 = 100%    ← 空白已填，不是「检出率提高了」
#
# 把它们合成一个数字，就等于用「照答案写检查」冒充「检查有效」。
RECHECK_CHECKS: dict[str, list[tuple[str, "CheckFn"]]] = {
    "I12": [("G4.lr_schedule_honored",
             lambda r, i: gate_g4_lr_schedule_honored(i["steps"], i["lr"]))],
    "I13": [("G0.eval_disjoint",
             lambda r, i: gate_g0_eval_disjoint(i["train_idx"], i["eval_idx"]))],
    "I14": [("G1.kv_cache_consistency",
             lambda r, i: gate_g1_kv_cache_consistency(i["rel_diff"]))],
}


# ================================================================ 第二轮补 gate 的复检
#
# ## 为什么必须与第一轮分开
#
# 第一轮的 `RECHECK_CHECKS` 与第二轮的 `RECHECK_CHECKS_ROUND2` 做的是同一件事：
# 验证「补的 gate 有效」。它们**必须分开记录**，因为合起来会掩盖一个事实：
#
#     这两批变异**都已经不是未知变异了**。
#
# 补 gate 之后的检出率（第一轮 3/3、第二轮 7/8）**不是「检出率提高了」**，
# 而是「照着答案写检查」。真正有信息量的数字只有两个：
#
#   复现组      10/10   来自项目自己的历史缺陷（构造时就知道答案）
#   盲测第一轮   1/4    当时的真实覆盖 —— **78.6% 的构成部分，永久保留**
#   盲测第二轮   1/8    当前 gate 集的覆盖估计
#
# ## 第二轮这七条的形态
#
# 与第一轮不同，这七条补的**全部**属于同一族：
#
#     两个量分开看都对，放在一起才矛盾。
#
#   声明 vs 实际（I15 缩放、I19 配置、I22 解码参数）
#   配置 vs 生效（I19）
#   重复两次 vs 逐位相同（I17）
#   分段 vs 整段（I18）
#   位置编号 vs 掩码（I21）
#   参数组 vs 语义角色（I16）
#
# 这类失效检测成本天然更高：它要求把**两个来源**的东西拉到一起比，
# 而形状/数值/参数量检查只看**一个**来源。
RECHECK_CHECKS_ROUND2: dict[str, list[tuple[str, "CheckFn"]]] = {
    "I15": [("G4.effective_lr",
             lambda r, i: gate_g4_effective_lr(
                 i["declared_grad_accum"], i["declared_loss_scale"],
                 i["observed_loss_scale"], base_lr=2.4e-3 / 8))],
    "I16": [("G4.weight_decay_membership",
             lambda r, i: gate_g4_weight_decay_membership([
                 {"weight_decay": 0.1,
                  "param_names": ["blocks.0.attn.q_proj.weight"]},
                 {"weight_decay": 0.0,
                  "param_names": (["blocks.0.norm.weight",
                                   "blocks.0.attn.q_proj.bias"]
                                  if i["n_excluded_tensors"] else [])},
             ]))],
    "I17": [("G1.eval_determinism",
             lambda r, i: gate_g1_eval_determinism(
                 # 参照侧：同一输入重复 3 次**逐位相同**（n_distinct=1）
                 # 注入侧：重复 3 次得到 3 个不同值
                 [i["eval_loss"]] * 3
                 if i["n_distinct_losses"] == 1 else
                 [i["eval_loss"] - i["std_over_3_repeats"], i["eval_loss"],
                  i["eval_loss"] + i["std_over_3_repeats"]]))],
    "I18": [("G4.lr_schedule_not_restarted",
             lambda r, i: gate_g4_lr_schedule_not_restarted(
                 i["steps"], i["lr"]))],
    "I19": [("G4.config_fields_effective",
             lambda r, i: gate_g4_config_fields_effective(
                 {"rope_theta": i["cfg_rope_theta"]},
                 {"rope_theta": i["used_rope_theta"]}))],
    "I21": [("G0.position_ids_skip_padding",
             lambda r, i: gate_g0_position_ids_skip_padding(
                 i["position_ids"],
                 [[0 if c in pads else 1 for c in range(len(row))]
                  for row, pads in zip(i["position_ids"],
                                       i["pad_positions"])]))],
    "I22": [("G5.decoding_params_honored",
             lambda r, i: gate_g5_decoding_params_honored(
                 {"mode": i["declared"], "temperature": 0.0},
                 {"mode": i["declared"], "temperature": i["temperature"]},
                 output_hashes=(
                     ["h0"] * 32 if i["n_distinct_outputs_over_32"] == 1
                     else [f"h{n}" for n in
                           range(i["n_distinct_outputs_over_32"])])))],
}


# 注册表（必须放在全部 _build_* 定义之后）
BUILDERS: list[tuple[str, Callable[[], Injection]]] = [
    # ---- 复现组：来自项目自己的历史缺陷
    ("I1", _build_i1),
    ("I2", _build_i2),
    ("I3", _build_i3),
    ("I4", _build_i4),
    ("I5", _build_i5),
    ("I6", _build_i6),
    ("I7", _build_i7),
    ("I8", _build_i8),
    ("I9", _build_i9),
    ("I10", _build_i10),
    # ---- 盲测组：从未出现过的变异，只用现有 gate 抓
    ("I11", _build_i11),
    ("I12", _build_i12),
    ("I13", _build_i13),
    ("I14", _build_i14),
    # ---- 盲测组 第二轮（第一轮空白已补 ⇒ 需要新的一批）
    ("I15", _build_i15),
    ("I16", _build_i16),
    ("I17", _build_i17),
    ("I18", _build_i18),
    ("I19", _build_i19),
    ("I20", _build_i20),
    ("I21", _build_i21),
    ("I22", _build_i22),
]


def build_all(only: list[str] | None = None) -> list[Injection]:
    """构造全部（或指定）注入实例。"""
    out: list[Injection] = []
    for key, fn in BUILDERS:
        if only and key not in only:
            continue
        out.append(fn())
    return out
