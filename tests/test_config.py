"""`src/config.py` 的单元测试。

这个模块此前没有直接测试，而它正是「配置写错但不报错」的入口：
拼错的键、类型没转换、语义冲突（词表/序列长度/token 预算）都会
静默通过，训练照跑，指标只是变差。这里逐条钉住它的拒绝行为。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import (  # noqa: E402
    apply_overrides,
    config_fingerprint,
    load_config,
    save_config,
    validate_pretrain_config,
)


# ---------------------------------------------------------------- 读写
def test_save_then_load_roundtrip(tmp_path):
    cfg = {"model": {"d_model": 128}, "lr": 0.001, "name": "中文名"}
    p = save_config(cfg, tmp_path / "cfg.json")
    assert p.exists()
    assert load_config(p) == cfg


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.json")


def test_load_rejects_non_object(tmp_path):
    p = tmp_path / "list.json"
    p.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(p)


# ---------------------------------------------------------------- 覆盖
def test_overrides_coerce_types():
    cfg = {"lr": 0.1, "max_steps": 10, "flag": False}
    out = apply_overrides(cfg, ["lr=1e-3", "max_steps=200", "flag=true"])
    assert isinstance(out["lr"], float) and out["lr"] == pytest.approx(1e-3)
    assert out["max_steps"] == 200
    assert out["flag"] is True
    # 不改原对象（深拷贝）
    assert cfg["lr"] == 0.1 and cfg["max_steps"] == 10


def test_overrides_nested_key():
    cfg = {"model": {"d_model": 64, "n_layers": 2}}
    out = apply_overrides(cfg, ["model.d_model=256"])
    assert out["model"]["d_model"] == 256
    assert out["model"]["n_layers"] == 2


def test_overrides_rejects_unknown_key():
    """拼错的键必须报错——静默新增字段等于配置没生效。"""
    with pytest.raises(KeyError):
        apply_overrides({"lr": 0.1}, ["lrr=0.2"])


def test_overrides_rejects_unknown_nested_key():
    with pytest.raises(KeyError):
        apply_overrides({"model": {"d_model": 64}}, ["model.dmodle=128"])


def test_overrides_rejects_malformed_item():
    with pytest.raises(ValueError):
        apply_overrides({"lr": 0.1}, ["lr"])


# ---------------------------------------------------------------- 指纹
def test_fingerprint_is_key_order_insensitive():
    a = {"x": 1, "y": 2}
    b = {"y": 2, "x": 1}
    assert config_fingerprint(a) == config_fingerprint(b)
    assert len(config_fingerprint(a)) == 16


def test_fingerprint_changes_with_value():
    assert config_fingerprint({"lr": 0.1}) != config_fingerprint({"lr": 0.2})


# ---------------------------------------------------------------- 语义校验
def test_validate_catches_vocab_mismatch():
    problems = validate_pretrain_config({
        "model": {"vocab_size": 32000, "max_seq_len": 512},
        "tokenizer_vocab_size": 32100,
        "seq_len": 512,
    })
    assert any("vocab_size" in p for p in problems)


def test_validate_catches_seq_len_overflow():
    problems = validate_pretrain_config({
        "model": {"vocab_size": 1000, "max_seq_len": 512},
        "tokenizer_vocab_size": 1000,
        "seq_len": 1024,
    })
    assert any("max_seq_len" in p for p in problems)


def test_validate_catches_token_budget_mismatch():
    problems = validate_pretrain_config({
        "model": {"vocab_size": 1000, "max_seq_len": 512},
        "tokenizer_vocab_size": 1000,
        "seq_len": 128,
        "micro_batch_size": 4,
        "grad_accum_steps": 2,
        "max_steps": 10,
        # 4*2*128*10 = 10,240
        "token_budget": 20_000,
    })
    assert any("token_budget" in p for p in problems)


def test_validate_accepts_consistent_config():
    problems = validate_pretrain_config({
        "model": {"vocab_size": 1000, "max_seq_len": 512},
        "tokenizer_vocab_size": 1000,
        "seq_len": 128,
        "micro_batch_size": 4,
        "grad_accum_steps": 2,
        "max_steps": 10,
        "token_budget": 10_240,
    })
    assert problems == []
