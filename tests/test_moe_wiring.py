"""MoE 负载均衡在**训练入口**里确实被用上了。

## 为什么必须单独一个文件

`test_moe.py` 的 36 个用例全部直接构造 `MoEFFN` / `Transformer`，然后**手工**
调用 `update_bias()` / `aux_loss()`。于是「训练入口接不接线」对它们完全不可见——
它们全部照样通过。真实情况是：`src/train/pretrain.py` 曾经一次都没调用过这两个
方法（审计 gap_a 的 A1），结构测试却一路绿灯。

本文件走相反的路：只经由 `train()` 跑真实优化器步，再从**训练产物**里取证。

  1. `bias` 路线：从最终 checkpoint 读 `expert_bias`，断言它偏离了初值 0。
     判据是训练产物，所以「接线被注释掉」「被 `if False` 包住」「调一次就被
     后续覆盖」都逃不过。
  2. `aux_loss` 路线：把 `aux_loss()` 换成返回哨兵常数的探针，断言总损失里
     **恰好**多出这个常数。这能同时证明三件事：它被调用了、它的返回值进了
     总 loss、以及它没有被重复计入多次。

两条都不依赖「权重变了没有」，因此不受 CUDA `index_add` 非确定性影响。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402
import torch  # noqa: E402

from data.token_dataset import (  # noqa: E402
    make_structured_synthetic_data,
    write_token_shards,
)
from model.transformer import Transformer  # noqa: E402
from train.pretrain import TrainConfig, train  # noqa: E402

VOCAB = 64
SEQ_LEN = 32


def _prepare_data(root: Path) -> None:
    """写一份最小可训练的分片（结构化合成数据，只用于跑通链路）。"""
    ids = make_structured_synthetic_data(
        vocab_size=VOCAB, n_tokens=2048, seq_len=SEQ_LEN, seed=7
    )
    write_token_shards(ids, root, prefix="train", shard_size=len(ids))


def _cfg(root: Path, mode: str, out_dir: Path, **over) -> TrainConfig:
    base = dict(
        model=dict(
            vocab_size=VOCAB,
            d_model=32,
            n_layers=1,
            n_heads=2,
            max_seq_len=SEQ_LEN,
            dropout=0.0,
            ffn_type="moe",
            n_experts=4,
            top_k=1,
            n_shared_experts=0,
            moe_balance=mode,
        ),
        data_dir=str(root),
        data_prefix="train",
        seq_len=SEQ_LEN,
        micro_batch_size=2,
        grad_accum_steps=1,
        max_steps=1,
        dtype="fp32",          # 不用 AMP：本测试关心的是接线，不是精度
        grad_checkpointing=False,
        compile_model=False,
        eval_interval=0,
        eval_steps=2,
        save_interval=0,
        log_interval=1,
        out_dir=str(out_dir),
        run_name="moe_wiring",
        seed=0,
        device="cuda",
    )
    base.update(over)
    return TrainConfig(**base)


def _requires_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("train() 的优化器用 fused AdamW，需要 CUDA")


def _load_state(out_dir: Path) -> dict:
    ckpt = torch.load(
        out_dir / "moe_wiring.pt", map_location="cpu", weights_only=False
    )
    return ckpt["model_state"]


def test_one_train_step_updates_moe_bias(tmp_path: Path) -> None:
    """跑一个真实训练步后，`expert_bias` 必须已偏离初值 0。

    `expert_bias` 是 buffer、由 `update_bias()` 按负载误差做符号更新，
    与梯度无关。所以「训练一步后它仍全为 0」只可能有一个原因：
    `update_moe_biases()` 没被调用。这正是审计发现的静默失效——
    偏置不更新，路由塌缩时**不报错、loss 也不异常**。
    """
    _requires_cuda()
    _prepare_data(tmp_path)
    cfg = _cfg(tmp_path, "bias", tmp_path)
    train(cfg, verbose=False)

    bias = _load_state(tmp_path)["layers.0.ffn.expert_bias"]

    assert float(bias.abs().sum()) > 0.0, (
        "训练一步后 expert_bias 仍全为 0 —— update_moe_biases() 没有在训练"
        f"入口里被调用（拿到的值是 {bias.tolist()}）"
    )

    # 符号更新的步长必须正好是 γ：这说明偏置是被 update_bias 按规则改的，
    # 而不是被别的东西顺手动了（例如误把 bias 当参数交给优化器）。
    gamma = cfg.model.get("moe_bias_gamma", 1e-3)
    moved = bias[bias != 0]
    assert moved.numel() > 0
    assert torch.allclose(
        moved.abs(), torch.full_like(moved, gamma), atol=1e-9
    ), f"偏置更新量不等于 γ={gamma}: {moved.tolist()}"


def test_aux_loss_is_added_into_total_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`aux_loss()` 的返回值必须真的加进总 loss（因此进 backward）。

    用哨兵常数替换 `aux_loss()`：若接线正确，`train_loss_mean` 会比
    `moe_balance="none"` 的对照组**恰好**高出这个常数。差值比对
    「权重变没变」更强，也不受 `index_add` 非确定性影响：

      * 差值 ≈ 0        → 辅助损失没进总 loss（接线失效）
      * 差值 ≈ 2·哨兵   → 被重复计入（每个 micro-batch 加了两遍）
      * 差值 ≈ 哨兵     → 正好一次，正确
    """
    _requires_cuda()
    _prepare_data(tmp_path)
    sentinel = 1234.0
    calls: list[float] = []

    def fake_aux_loss(self) -> torch.Tensor:
        calls.append(sentinel)
        return torch.zeros((), device=self.embed_tokens.weight.device) + sentinel

    # 对照组：`none` 是刻意的阴性对照，本就不该调用 aux_loss
    res_none = train(_cfg(tmp_path, "none", tmp_path / "none"), verbose=False)

    with monkeypatch.context() as m:
        m.setattr(Transformer, "aux_loss", fake_aux_loss)
        res_aux = train(_cfg(tmp_path, "aux_loss", tmp_path / "aux"), verbose=False)

    assert calls, "训练全程没有调用 Transformer.aux_loss()"
    assert res_aux["moe"]["aux_loss_in_total_loss"] is True
    # 对照组必须是阴性：none 路线不计辅助损失
    assert res_none["moe"]["aux_loss_in_total_loss"] is False

    diff = res_aux["train_loss_mean"] - res_none["train_loss_mean"]
    assert abs(diff - sentinel) < 1.0, (
        f"总损失与对照组的差值 {diff:.4f} 不等于哨兵 {sentinel}："
        "辅助损失没有（或不止一次）进入 backward"
    )
