"""`src/train/checkpoint.py` 与 `save_checkpoint` 的往返测试。

checkpoint 的核心契约是「存下来的能原样加载回来」。
此前没有直接单测：字段改名、权重没存、配置丢失都不会报错，
只会在几小时后加载时才发现——而那时模型已经训完了。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model.transformer import ModelConfig, Transformer  # noqa: E402
from train.checkpoint import find_latest_checkpoint, load_pretrained  # noqa: E402
from train.pretrain import TrainConfig, save_checkpoint  # noqa: E402


def _model_cfg(vocab_size: int = 64) -> ModelConfig:
    return ModelConfig(
        vocab_size=vocab_size, d_model=32, n_layers=1, n_heads=4,
        max_seq_len=64, dropout=0.0,
    )


def _train_cfg(out_dir: Path, vocab_size: int = 64) -> TrainConfig:
    return TrainConfig(
        model=_model_cfg(vocab_size).__dict__,
        data_dir="",
        seq_len=32,
        micro_batch_size=2,
        grad_accum_steps=1,
        lr=1e-3,
        warmup_steps=0,
        max_steps=10,
        dtype="fp32",
        device="cpu",
        out_dir=str(out_dir),
        run_name="unit",
    )


# ---------------------------------------------------------------- 往返
def test_save_then_load_roundtrip_preserves_weights(tmp_path):
    torch.manual_seed(0)
    model = Transformer(_model_cfg())
    cfg = _train_cfg(tmp_path)
    path = save_checkpoint(model, torch.optim.AdamW(model.parameters(), lr=1e-3),
                           step=7, cfg=cfg, tag="step7", tokens_seen=12345)
    assert path.exists()

    loaded, tok, meta = load_pretrained(
        path, tokenizer_path=None, device="cpu", strict=True, verbose=False)
    assert tok is None
    assert meta["step"] == 7
    saved = torch.load(path, map_location="cpu", weights_only=False)
    assert saved["tokens_seen"] == 12345

    for (name, got), (_, want) in zip(loaded.state_dict().items(),
                                      model.state_dict().items()):
        assert torch.allclose(got, want), f"权重不一致: {name}"


def test_checkpoint_carries_model_config(tmp_path):
    model = Transformer(_model_cfg(vocab_size=96))
    path = save_checkpoint(model, torch.optim.AdamW(model.parameters(), lr=1e-3),
                           step=1, cfg=_train_cfg(tmp_path, vocab_size=96),
                           tag="cfg")
    loaded, _, meta = load_pretrained(path, device="cpu", verbose=False)
    assert meta["model_config"]["vocab_size"] == 96
    assert loaded.cfg.vocab_size == 96


def test_checkpoint_carries_rng_state(tmp_path):
    import numpy as np

    rng = np.random.default_rng(4321)
    model = Transformer(_model_cfg())
    path = save_checkpoint(model, torch.optim.AdamW(model.parameters(), lr=1e-3),
                           step=2, cfg=_train_cfg(tmp_path), tag="rng", rng=rng)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    assert ckpt["resumable"] is True
    assert "rng_state" in ckpt
    assert ckpt["rng_state"]["torch"] is not None
    assert "numpy" in ckpt["rng_state"]


# ---------------------------------------------------------------- 失败行为
def test_missing_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_pretrained(tmp_path / "nope.pt", device="cpu", verbose=False)


def test_missing_tokenizer_raises_not_silently_none(tmp_path):
    """传了 tokenizer_path 却不存在时必须抛错，不能静默返回 None。"""
    model = Transformer(_model_cfg())
    path = save_checkpoint(model, torch.optim.AdamW(model.parameters(), lr=1e-3),
                           step=1, cfg=_train_cfg(tmp_path), tag="tok")
    with pytest.raises(FileNotFoundError):
        load_pretrained(path, tokenizer_path=tmp_path / "nope.json",
                        device="cpu", verbose=False)


def test_bad_vocab_size_is_rejected(tmp_path):
    model = Transformer(_model_cfg(vocab_size=64))
    path = save_checkpoint(model, torch.optim.AdamW(model.parameters(), lr=1e-3),
                           step=1, cfg=_train_cfg(tmp_path, vocab_size=64),
                           tag="bad")
    # 伪造一个「配置说 128 词表、权重只有 64」的 checkpoint
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    ckpt["config"]["model"]["vocab_size"] = 128
    torch.save(ckpt, path)
    with pytest.raises(RuntimeError):
        load_pretrained(path, device="cpu", verbose=False)


# ---------------------------------------------------------------- 最新 checkpoint
def test_find_latest_checkpoint_picks_highest_step(tmp_path):
    model = Transformer(_model_cfg())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    cfg = _train_cfg(tmp_path)
    for step, tag in ((10, "step10"), (200, "step200")):
        save_checkpoint(model, opt, step=step, cfg=cfg, tag=tag)
    latest = find_latest_checkpoint(tmp_path, run_name="unit")
    assert latest is not None
    assert latest.name == "unit_step200.pt"


def test_find_latest_checkpoint_on_empty_dir(tmp_path):
    assert find_latest_checkpoint(tmp_path) is None
