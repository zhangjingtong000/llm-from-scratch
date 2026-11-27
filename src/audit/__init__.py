"""静默失效检测与注入实验的工具包。

本包服务于一个目标：把「我们的验证到底行不行」从信念变成数字。

  - `gates`      : 六层检测 gate 的实现（G0–G6），每条都是可执行的断言
  - `injections` : 把已知失效重新注入的算子，用于测量 gate 的检出率

背景与分类法：把已知的静默失效逐条登记，并为每类配一个可执行的检测 gate。
"""

from __future__ import annotations

from .gates import (  # noqa: F401
    GATE_DESCRIPTIONS,
    GateResult,
    gate_g0_eval_disjoint,
    gate_g0_padding_mask,
    gate_g0_target_shift,
    gate_g0_tokenizer_pair,
    gate_g1_alibi_monotonic,
    gate_g1_bpe_count_symmetry,
    gate_g1_kv_cache_consistency,
    gate_g1_param_formula,
    gate_g1_variant_distinct,
    gate_g2_degenerate,
    gate_g2_param_breakdown_recompute,
    gate_g2_supervision_coverage,
    gate_g2_trainable_ratio,
    gate_g3_confusion,
    gate_g3_oracle_spread,
    gate_g3_aggregate_consistency,
    gate_g3_perturbation_invariance,
    gate_g4_design_rank,
    gate_g4_equivalence,
    gate_g4_lr_schedule_honored,
    gate_g5_protocol_declared,
    gate_g5_protocol_sensitivity,
    gate_g5_control_stability,
    gate_g5_lambda_zero_is_not_off,
    gate_g5_metric_independence,
)

__all__ = [
    "GateResult",
    "GATE_DESCRIPTIONS",
    "gate_g0_target_shift",
    "gate_g0_padding_mask",
    "gate_g0_tokenizer_pair",
    "gate_g0_eval_disjoint",
    "gate_g1_bpe_count_symmetry",
    "gate_g1_alibi_monotonic",
    "gate_g1_param_formula",
    "gate_g1_variant_distinct",
    "gate_g1_kv_cache_consistency",
    "gate_g2_trainable_ratio",
    "gate_g2_param_breakdown_recompute",
    "gate_g2_degenerate",
    "gate_g2_supervision_coverage",
    "gate_g3_confusion",
    "gate_g3_oracle_spread",
    "gate_g3_aggregate_consistency",
    "gate_g3_perturbation_invariance",
    "gate_g4_design_rank",
    "gate_g4_equivalence",
    "gate_g4_lr_schedule_honored",
    "gate_g5_protocol_declared",
    "gate_g5_protocol_sensitivity",
    "gate_g5_metric_independence",
    "gate_g5_control_stability",
    "gate_g5_lambda_zero_is_not_off",
]
