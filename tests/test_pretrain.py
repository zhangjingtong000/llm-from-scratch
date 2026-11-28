"""`src/train/pretrain.py` 中不依赖数据与 GPU 的部分。

此前这个 701 行的训练循环没有任何直接单测：学习率调度写错、
权重衰减作用到 norm/bias 上、批 token 数算错，都不会报错，
只会让训练结果悄悄变差。这里只测**纯函数**，不触发训练。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from train.pretrain import (  # noqa: E402
    TrainConfig,
    _config_arg_defaults,
    configure_optimizer,
    get_lr,
)


# ---------------------------------------------------------------- 批大小
def test_global_batch_tokens_is_product():
    cfg = TrainConfig(micro_batch_size=4, grad_accum_steps=16, seq_len=512)
    assert cfg.global_batch_tokens == 4 * 16 * 512


# ---------------------------------------------------------------- 学习率
def test_warmup_is_linear_and_reaches_base_lr():
    cfg = TrainConfig(lr=1e-3, warmup_steps=100, max_steps=1000)
    assert get_lr(0, cfg) == pytest.approx(1e-5)          # lr * 1/100
    assert get_lr(49, cfg) == pytest.approx(5e-4)
    assert get_lr(99, cfg) == pytest.approx(1e-3)
    lrs = [get_lr(s, cfg) for s in range(100)]
    assert lrs == sorted(lrs), "warmup 段必须单调不降"


def test_cosine_decays_to_min_ratio():
    cfg = TrainConfig(lr=1e-3, warmup_steps=0, max_steps=100,
                      min_lr_ratio=0.1, lr_schedule="cosine")
    assert get_lr(0, cfg) == pytest.approx(1e-3, rel=1e-6)
    assert get_lr(50, cfg) == pytest.approx(5.5e-4, rel=1e-6)
    assert get_lr(100, cfg) == pytest.approx(1e-4, rel=1e-6)


def test_constant_schedule_stays_flat():
    cfg = TrainConfig(lr=2e-4, warmup_steps=0, max_steps=100,
                      lr_schedule="constant")
    assert {get_lr(s, cfg) for s in (0, 50, 100)} == {2e-4}


def test_wsd_holds_then_decays():
    cfg = TrainConfig(lr=1e-3, warmup_steps=0, max_steps=100,
                      min_lr_ratio=0.1, lr_schedule="wsd")
    # 前 80% 保持
    assert get_lr(0, cfg) == pytest.approx(1e-3)
    assert get_lr(79, cfg) == pytest.approx(1e-3)
    # 后 20% 线性衰减到 lr * min_ratio
    assert get_lr(90, cfg) == pytest.approx(1e-3 * (1 - 0.5 * 0.9))
    assert get_lr(100, cfg) == pytest.approx(1e-4)


def test_lr_is_monotonic_after_warmup_for_cosine():
    cfg = TrainConfig(lr=1e-3, warmup_steps=10, max_steps=200)
    lrs = [get_lr(s, cfg) for s in range(10, 201)]
    assert lrs == sorted(lrs, reverse=True)


# ---------------------------------------------------------------- 优化器分组
class _Tiny(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)      # weight 2D, bias 1D
        self.norm = torch.nn.LayerNorm(4)        # weight 1D, bias 1D


def test_optimizer_splits_decay_and_no_decay():
    cfg = TrainConfig(lr=3e-4, weight_decay=0.1)
    opt = configure_optimizer(_Tiny(), cfg)
    assert len(opt.param_groups) == 2

    decay, nodecay = opt.param_groups
    assert decay["weight_decay"] == pytest.approx(0.1)
    assert nodecay["weight_decay"] == 0.0
    # 2D 进衰减组；所有 1D（norm scale、bias）进不衰减组
    decay_dims = {p.dim() for p in decay["params"]}
    nodecay_dims = {p.dim() for p in nodecay["params"]}
    assert decay_dims == {2}
    assert nodecay_dims == {1}
    assert len(nodecay["params"]) == 3       # linear.bias、norm.weight、norm.bias


def test_optimizer_uses_configured_betas():
    cfg = TrainConfig(beta1=0.8, beta2=0.9)
    opt = configure_optimizer(_Tiny(), cfg)
    assert all(g["betas"] == (0.8, 0.9) for g in opt.param_groups)


def test_frozen_params_are_excluded():
    model = _Tiny()
    model.norm.weight.requires_grad_(False)
    opt = configure_optimizer(model, TrainConfig())
    counted = sum(len(g["params"]) for g in opt.param_groups)
    assert counted == sum(1 for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------- 配置回填
def test_config_defaults_map_train_fields_to_argparse_dests():
    """`--config` 的训练超参必须真正成为 argparse 默认值。

    回归背景：`main()` 曾经只取 `cfg_file["model"]`，于是配置里的
    `data_dir` / `data_prefix` / `seq_len` / `max_steps` / `lr` 全部被丢弃，
    而命令行看起来「接受」了 `--config`。这种不生效不会报错，只会让实际
    训练参数与记录的配置不一致。
    """
    cfg = {
        "data_dir": "data/tokenized",
        "data_prefix": "cc-v1-32k",
        "seq_len": 512,
        "micro_batch_size": 4,
        "grad_accum_steps": 8,
        "max_steps": 4961,
        "lr": 3e-4,
        "model": {"vocab_size": 32000},
        "grad_checkpointing": True,
        "compile_model": False,
    }
    d = _config_arg_defaults(cfg)
    assert d["data_dir"] == "data/tokenized"
    assert d["data_prefix"] == "cc-v1-32k"
    assert d["seq_len"] == 512
    assert d["micro_batch"] == 4          # 字段名与参数名不同，必须显式映射
    assert d["grad_accum"] == 8
    assert d["max_steps"] == 4961
    assert d["lr"] == pytest.approx(3e-4)
    assert d["vocab_size"] == 32000       # 来自 model 子对象
    # 布尔项语义相反：grad_checkpointing=True ⇔ --no-checkpointing 默认 False
    assert d["no_checkpointing"] is False
    assert d["compile"] is False


def test_config_defaults_do_not_invent_unknown_fields():
    """配置里的未知键不会变成命令行参数（否则拼错也是静默生效）。"""
    d = _config_arg_defaults({"data_dir": "x", "typo_field": 1})
    assert set(d) == {"data_dir"}
