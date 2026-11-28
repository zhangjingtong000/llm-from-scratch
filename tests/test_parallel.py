"""`src/train/parallel.py` 的显存账测试。

这些公式是「能不能在 8GB 卡上训练」这类判断的来源。
算错不会报错，只会让结论错——所以逐 stage 钉住分片比例。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from train.parallel import (  # noqa: E402
    MemoryBreakdown,
    zero_memory_mb,
    zero_table,
)

MB = 1024 ** 2
N = 100_000_000     # 1 亿参数，便于口算


def test_stage0_keeps_full_copy_on_every_card():
    b = zero_memory_mb(N, stage=0, world_size=8)
    assert b.params_mb == pytest.approx(N * 4 / MB)
    assert b.grads_mb == pytest.approx(N * 4 / MB)
    assert b.optimizer_mb == pytest.approx(N * 8 / MB)


def test_stage1_shards_only_optimizer():
    one = zero_memory_mb(N, stage=1, world_size=1)
    four = zero_memory_mb(N, stage=1, world_size=4)
    assert four.params_mb == pytest.approx(one.params_mb)
    assert four.grads_mb == pytest.approx(one.grads_mb)
    assert four.optimizer_mb == pytest.approx(one.optimizer_mb / 4)


def test_stage2_shards_grads_and_optimizer():
    one = zero_memory_mb(N, stage=2, world_size=1)
    four = zero_memory_mb(N, stage=2, world_size=4)
    assert four.params_mb == pytest.approx(one.params_mb)
    assert four.grads_mb == pytest.approx(one.grads_mb / 4)
    assert four.optimizer_mb == pytest.approx(one.optimizer_mb / 4)


def test_stage3_shards_everything():
    b = zero_memory_mb(N, stage=3, world_size=8)
    assert b.params_mb == pytest.approx(N * 4 / MB / 8)
    assert b.grads_mb == pytest.approx(N * 4 / MB / 8)
    assert b.optimizer_mb == pytest.approx(N * 8 / MB / 8)


def test_total_memory_decreases_with_stage():
    totals = [zero_memory_mb(N, stage=s, world_size=8).total_mb
              for s in (0, 1, 2, 3)]
    assert totals == sorted(totals, reverse=True)
    assert len(set(totals)) == 4


def test_mixed_precision_bytes_are_honored():
    b = zero_memory_mb(N, stage=0, param_bytes=2, grad_bytes=2, opt_bytes=12)
    assert b.params_mb == pytest.approx(N * 2 / MB)
    assert b.optimizer_mb == pytest.approx(N * 12 / MB)


def test_invalid_stage_and_world_size_raise():
    with pytest.raises(ValueError):
        zero_memory_mb(N, stage=4)
    with pytest.raises(ValueError):
        zero_memory_mb(N, stage=0, world_size=0)


def test_zero_table_covers_all_combinations():
    rows = zero_table(N, stages=(0, 3), world_sizes=(1, 8))
    assert len(rows) == 4
    assert {(r["stage"], r["world_size"]) for r in rows} == {
        (0, 1), (0, 8), (3, 1), (3, 8)
    }
    for r in rows:
        assert r["total_mb"] == pytest.approx(
            r["params_mb"] + r["grads_mb"] + r["optimizer_mb"])


def test_breakdown_total_is_sum():
    b = MemoryBreakdown(1.0, 2.0, 3.0)
    assert b.total_mb == pytest.approx(6.0)
