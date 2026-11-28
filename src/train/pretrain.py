"""预训练主循环。

## 8GB 显存下的训练策略

4060 Laptop 只有 8 GB 显存，训练 0.1B 模型需要精细的显存管理。

**静态占用估算**（0.1B 模型，bf16 权重）：
  权重        : 109.5M × 2 字节          = 219 MB
  梯度        : 109.5M × 2 字节          = 219 MB
  AdamW 状态  : 109.5M × 8 字节          = 876 MB
                （fp32 的一阶、二阶动量各 4 字节）
  静态小计                                ≈ 1.3 GB
  剩余给激活值与临时缓冲                   ≈ 6.3 GB

**关键手段**：

  1. **bf16 混合精度**（AMP）
     Ada 架构原生支持 bf16，无需 loss scaling，数值稳定

  2. **梯度累积**
     用小 micro-batch 累积到大 global batch，
     显存只与 micro-batch 相关

  3. **Activation Checkpointing**
     不保存中间激活，反向时重算，
     以约 30% 的额外计算换大幅显存节省

  4. **梯度裁剪**
     小 batch 训练更容易出现梯度尖峰，必须裁剪

## 可观测性

训练过程记录：
  - 损失曲线（每步）
  - 学习率曲线
  - 梯度范数（诊断训练稳定性）
  - 吞吐（tokens/s）
  - 显存峰值
  - 定期验证损失

这些指标用于后续的"优化器对照"与"profiling 找瓶颈"实验。
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

# 本文件位于 src/train/，因此 parents[2] 才是项目根目录下的 src/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from data.token_dataset import TokenDataset  # noqa: E402
from model.transformer import ModelConfig, Transformer  # noqa: E402


@dataclass
class TrainConfig:
    """训练配置。"""

    # ---- 模型
    model: dict = field(default_factory=dict)

    # ---- 数据
    data_dir: str = ""
    data_prefix: str = "train"
    seq_len: int = 512

    # ---- 批大小
    micro_batch_size: int = 4
    grad_accum_steps: int = 16
    # global_batch_tokens = micro_batch * accum * seq_len

    # ---- 优化
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 100
    lr_schedule: str = "cosine"     # cosine | wsd | constant

    # ---- 训练时长
    max_steps: int = 1000
    # 或按 token 数停止（优先）
    max_tokens: int | None = None

    # ---- 精度与显存
    dtype: str = "bf16"             # bf16 | fp16 | fp32
    grad_checkpointing: bool = True
    compile_model: bool = False

    # ---- 评估与日志
    eval_interval: int = 100
    eval_steps: int = 20
    log_interval: int = 10
    save_interval: int = 500

    # ---- 其他
    seed: int = 42
    device: str = "cuda"
    out_dir: str = ""
    run_name: str = "pretrain"
    # ---- 从 checkpoint 继续训练
    #
    # ## 为什么需要这个（一次真实的需求）
    #
    # 实测发现：训练的保存逻辑是 `if step % save_interval == 0`，
    # 而总步数 4961 不是 500 的整数倍，因此**最终模型不会被保存**。
    #
    # 修复了保存逻辑之后，还需要能**从最后一个 checkpoint 继续**，
    # 才能拿到真正训练完的模型。原版没有 resume 支持。
    #
    # `resume_from`: checkpoint 路径。加载模型权重后继续训练。
    #              注意：这里只恢复**模型权重**，不恢复优化器状态
    #              （保存的中间 checkpoint 未含优化器状态）。
    #              因此续训的优化器是重新初始化的，
    #              适用于"补齐最后几百步"这类场景。
    resume_from: str = ""

    @property
    def global_batch_tokens(self) -> int:
        return self.micro_batch_size * self.grad_accum_steps * self.seq_len


def get_lr(step: int, cfg: TrainConfig) -> float:
    """学习率调度。

    支持三种：
      - cosine: 线性 warmup + 余弦衰减到 min_lr
      - wsd:    warmup-stable-decay（稳定段后快速衰减）
      - constant: 常数（仅 warmup）
    """
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps

    progress = (step - cfg.warmup_steps) / max(cfg.max_steps - cfg.warmup_steps, 1)
    progress = min(progress, 1.0)

    if cfg.lr_schedule == "constant":
        return cfg.lr
    if cfg.lr_schedule == "wsd":
        # 前 80% 保持，后 20% 衰减
        if progress < 0.8:
            return cfg.lr
        decay = (progress - 0.8) / 0.2
        return cfg.lr * (1 - decay * (1 - cfg.min_lr_ratio))
    # cosine
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * coeff)


def configure_optimizer(
    model: nn.Module, cfg: TrainConfig
) -> torch.optim.Optimizer:
    """构造优化器，对不同类型的参数使用不同的权重衰减。

    标准做法：对 2 维以上参数（矩阵）应用权重衰减，
    对 1 维参数（norm 的 scale、bias）不应用。
    """
    decay_params = []
    nodecay_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    groups = [
        {"params": decay_params, "weight_decay": cfg.weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups, lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), fused=True
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataset: TokenDataset,
    cfg: TrainConfig,
    device: torch.device,
    rng,
) -> float:
    """在固定数量的 batch 上评估，返回平均损失。"""
    model.eval()
    losses = []
    for _ in range(cfg.eval_steps):
        x, y = dataset.get_batch(cfg.micro_batch_size, device, rng)
        out = model(x, targets=y)
        losses.append(out["loss"].item())
    model.train()
    return sum(losses) / len(losses)


def train(cfg: TrainConfig, verbose: bool = True) -> dict:
    """执行训练。"""
    device = torch.device(cfg.device)
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用")

    # ---- 随机种子
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.reset_peak_memory_stats()
    import numpy as np
    rng = np.random.default_rng(cfg.seed)

    # ---- 数据
    dataset = TokenDataset(cfg.data_dir, seq_len=cfg.seq_len, prefix=cfg.data_prefix)
    if verbose:
        print(f"[数据] {len(dataset):,} 个等长块（有放回随机采样） "
              f"({dataset.total_tokens/1e6:.1f}M tokens)")

    # ---- 模型
    mcfg = ModelConfig(**cfg.model)
    model = Transformer(mcfg).to(device)

    # ---- 从 checkpoint 继续训练
    #
    # ## 完整续训需要恢复四样东西
    #
    #   1. 模型权重
    #   2. 优化器状态（Adam 的一阶/二阶动量）
    #   3. RNG 状态（torch / cuda / numpy）
    #   4. 已见 token 数与起始 step
    #
    # 初版只恢复第 1 项——训练会“看起来在继续”，
    # 但优化器动量从零开始、数据采样序列分叉，实际轨迹已经改变。
    # 这类缺陷不报错，只会让「续训得到的模型」不可复现。
    #
    # 因此这里分两步：先加载模型权重（必须在优化器构造之前，
    # 因为优化器要绑定到最终的参数张量），
    # 待优化器构造后再恢复其余状态。
    _resume_state: dict = {}
    start_step = 0
    tokens_seen_init = 0
    if cfg.resume_from:
        resume_path = Path(cfg.resume_from)
        if not resume_path.exists():
            raise FileNotFoundError(f"resume checkpoint 不存在: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device,
                          weights_only=False)
        state = ckpt.get("model_state", {})
        # 过滤非持久化 buffer（RoPE 缓存等）
        model_state = model.state_dict()
        filtered = {k: v for k, v in state.items()
                    if k in model_state and model_state[k].shape == v.shape}
        missing = [k for k in model_state if k not in filtered]
        model.load_state_dict(filtered, strict=False)
        _resume_state = ckpt
        # checkpoint 的 step 记录的是「**已完成**的步号」，续训应从下一步开始。
        # 若直接把它当作起点，会重复执行同一位置的优化步骤——
        # 而 loss 曲线依然平滑，不报任何错。这又是一处不产生异常的偏差。
        done_step = int(ckpt.get("step", 0))
        start_step = done_step + 1
        tokens_seen_init = int(ckpt.get("tokens_seen", 0))
        if verbose:
            print(f"[续训] 已加载 {resume_path.name} "
                  f"(已完成 step {done_step}，从 {start_step} 继续)")
            print(f"       匹配 {len(filtered)}/{len(model_state)} 个张量"
                  + (f"，缺少 {len(missing)} 个" if missing else ""))

    if cfg.grad_checkpointing:
        # 用 torch.utils.checkpoint 包装每个 Transformer 层。
        #
        # ## 一个导致无限递归的实现陷阱
        #
        # 初版写法是替换 layer.forward：
        #
        #     def make_ckpt(layer):
        #         def fwd(*args, **kwargs):
        #             return checkpoint(layer, *args, **kwargs)   # <- 递归
        #         return fwd
        #     layer.forward = make_ckpt(layer)
        #
        # 问题：`checkpoint(layer, ...)` 内部会调用 `layer.forward`，
        # 而 `layer.forward` 此刻已被替换为 `fwd` 自身，
        # 于是形成无限递归 —— 实测报 `RecursionError: maximum recursion
        # depth exceeded`。
        #
        # 正确做法：包装**原始的 forward 实现**（保存在 `_orig_forward`），
        # 而不是包装整个 module。
        from torch.utils.checkpoint import checkpoint

        for layer in model.layers:
            orig_forward = layer.forward

            def make_ckpt(fn):
                def wrapped(*args, **kwargs):
                    # 用 lambda 把 fn 的调用包进去，
                    # checkpoint 只对张量输入做重算，不会重复触发本包装
                    return checkpoint(
                        lambda *a, **k: fn(*a, **k),
                        *args, use_reentrant=False, **kwargs,
                    )
                return wrapped

            layer._orig_forward = orig_forward
            layer.forward = make_ckpt(orig_forward)

        if verbose:
            print("[模型] 已启用 activation checkpointing")

    # ---- MoE 负载均衡接线（训练循环之外判定一次）
    #
    # ## 这一段修的是「结构齐全、训练路径没接」的静默失效
    #
    # `MoEFFN` 的两条均衡路线都实现完了：
    #   * `bias`     —— `expert_bias` 缓冲 + `update_bias()`（每优化器步末调一次）
    #   * `aux_loss` —— `last_aux_loss`（必须加进总 loss 才会进 backward）
    # `Transformer.aux_loss()` 与 `Transformer.update_moe_biases()` 也写好了，
    # 连 docstring 都写明「训练循环的用法：``loss = out["loss"] + model.aux_loss()``」。
    # 但**训练入口此前一次都没调过它们**。
    #
    # 后果不报错、loss 也不异常：
    #   * `bias` 路线：`expert_bias` 恒为初始的 0，负载失衡不会自我纠正，
    #     长训后路由塌缩到少数专家——MoE 退化成稠密模型却仍占 N 倍显存；
    #   * `aux_loss` 路线：辅助损失算出来了、但从不 backward，
    #     路由拿不到任何均衡梯度。
    # 这正是 `MoEFFN` 与 `ModelConfig` 的 MoE 段落里反复点名的
    # 「塌缩过程不报错」形态，也是审计 gap_a 的 A1 最高优先级项。
    #
    # 用 `_raw_model` 另外留一个引用：`torch.compile` 之后 `model` 是
    # `OptimizedModule`，虽然属性访问会委托，但均衡更新与辅助损失读取
    # 都是**图外操作**（改 buffer / 取已算好的张量），走原始模块更直接，
    # 也避免 Dynamo 把无用节点编进图里。
    _raw_model = model
    _moe_layers = _raw_model.moe_layers()
    _moe_modes = sorted({m.cfg.moe_balance for m in _moe_layers}) if _moe_layers else []
    _moe_aux = "aux_loss" in _moe_modes
    _moe_bias = "bias" in _moe_modes
    if _moe_layers and verbose:
        print(f"[MoE] {len(_moe_layers)} 个 MoE 层，均衡方式 {_moe_modes}；"
              + ("辅助损失计入总 loss；" if _moe_aux else "辅助损失未启用；")
              + ("每优化器步更新负载偏置" if _moe_bias else "负载偏置不更新"))
    # 注：`moe_balance="none"` 是刻意的阴性对照（验证失衡指标确实能发现问题），
    # 上面的分支会打印「辅助损失未启用；负载偏置不更新」——那是对的，不是漏接线。

    n_params = model.n_params()
    breakdown = model.param_breakdown()
    if verbose:
        print(f"[模型] 参数量 {n_params:,} ({n_params/1e6:.1f}M)")
        print(f"       embedding {breakdown['embedding_ratio']:.1%}, "
              f"attention {breakdown['attention']/breakdown['total']:.1%}, "
              f"ffn {breakdown['ffn_ratio']:.1%}")

    # ---- 精度
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    amp_dtype = dtype_map[cfg.dtype]
    use_amp = cfg.dtype != "fp32"
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.dtype == "fp16"))

    # ---- 优化器
    optimizer = configure_optimizer(model, cfg)

    # ---- 续训：恢复优化器状态与 RNG
    if _resume_state:
        opt_state = _resume_state.get("optimizer_state")
        if opt_state:
            try:
                optimizer.load_state_dict(opt_state)
                if verbose:
                    print(f"[续训] 已恢复优化器状态"
                          f"（{len(opt_state.get('state', {}))} 个参数状态）")
            except (ValueError, KeyError) as exc:
                if verbose:
                    print(f"[续训] ⚠ 优化器状态无法恢复（{exc}）——"
                          f"动量将从零开始，轨迹与原始训练不一致")
        elif verbose:
            print("[续训] ⚠ checkpoint 不含优化器状态——"
                  "动量将从零开始，轨迹与原始训练不一致")

        rng_missing = restore_rng_state(_resume_state.get("rng_state", {}), rng)
        if verbose:
            if rng_missing:
                print(f"[续训] ⚠ 缺少 RNG 状态 {rng_missing}——"
                      f"数据采样序列将与原始训练分叉")
            else:
                print("[续训] 已恢复 RNG（torch/cuda/numpy），采样序列一致")

    # ---- torch.compile（可选，首次编译较慢）
    if cfg.compile_model:
        if verbose:
            print("[模型] 编译中（torch.compile，首次较慢）...")
        model = torch.compile(model)

    # ---- 训练
    model.train()
    if verbose:
        print("\n[训练开始]")
        print(f"  micro_batch={cfg.micro_batch_size} × "
              f"accum={cfg.grad_accum_steps} × seq={cfg.seq_len} "
              f"= {cfg.global_batch_tokens:,} tokens/step")
        print(f"  总步数 {cfg.max_steps:,}, 预期总 token "
              f"{cfg.global_batch_tokens * cfg.max_steps / 1e6:.1f}M")
        print(f"  学习率 {cfg.lr}, 调度 {cfg.lr_schedule}")
        print(f"  精度 {cfg.dtype}, 梯度检查点 {cfg.grad_checkpointing}")
        print()

    history: dict[str, list] = {
        "step": [], "loss": [], "lr": [], "grad_norm": [],
        "tokens": [], "elapsed": [],
    }
    eval_history: list[dict] = []

    t0 = time.perf_counter()
    tokens_seen = tokens_seen_init
    best_eval = float("inf")
    running_loss = 0.0
    loss_count = 0
    _moe_metrics: dict[str, float] = {}

    if start_step and verbose:
        print(f"\n[续训] 从 step {start_step} 继续到 {cfg.max_steps}"
              f"（累计已见 {tokens_seen:,} token）")

    for step in range(start_step, cfg.max_steps):
        lr = get_lr(step, cfg)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for micro in range(cfg.grad_accum_steps):
            x, y = dataset.get_batch(cfg.micro_batch_size, device, rng)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(x, targets=y)
                loss = out["loss"]
                if _moe_aux:
                    # 辅助损失系数（`moe_aux_coef`）和 `E` 已经在 `MoEFFN._aux_loss`
                    # 里乘过，这里只管相加。必须在除以 `grad_accum_steps`
                    # **之前**加：梯度累积下总 loss 是各 micro 之和除以 N，
                    # 辅助损失也是同一批 token 产生的，理应同样缩放。
                    loss = loss + _raw_model.aux_loss()
                loss = loss / cfg.grad_accum_steps

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            step_loss += loss.item()
            tokens_seen += x.numel()

        # 梯度裁剪
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        # ---- MoE 负载偏置：每个**优化器步**末更新一次
        #
        # 放在 micro-batch 循环之外，而不是每次前向之后：
        # 梯度累积下前向会跑 `grad_accum_steps` 次，若每次都更新偏置，
        # 等效步长就变成 `N·γ`，与 `grad_accum` 这个和模型无关的设置纠缠
        # 在一起（理由见 `Transformer.update_moe_biases` 的 docstring）。
        # 顺带这一步会清零负载累计量，所以只有在这里调，
        # `_load_accum` 才不会跨步无限累加。
        if _moe_bias:
            _moe_metrics = _raw_model.update_moe_biases()

        running_loss += step_loss
        loss_count += 1

        # ---- 日志
        if step % cfg.log_interval == 0:
            elapsed = time.perf_counter() - t0
            # 分子必须用**本轮新增**的 token，而不是累计的 tokens_seen。
            #
            # 续训时 tokens_seen 从 checkpoint 里的累计值接着涨（可能已经是
            # 上亿），而 elapsed 只统计本轮 —— 两者相除会把吞吐算高几倍。
            # 实测：300M 那轮续训报了 16,190 tok/s，而每步约 2.7 s 对应的
            # 真实值是约 6,000。这个数字没人核对的话会直接被当成吞吐引用。
            tps = (tokens_seen - tokens_seen_init) / max(elapsed, 1e-6)
            mem_mb = (torch.cuda.max_memory_allocated() / 1024**2
                      if device.type == "cuda" else 0)
            history["step"].append(step)
            history["loss"].append(step_loss)
            history["lr"].append(lr)
            history["grad_norm"].append(float(grad_norm))
            history["tokens"].append(tokens_seen)
            history["elapsed"].append(elapsed)

            if verbose:
                print(f"  step {step:>6}/{cfg.max_steps}  "
                      f"loss {step_loss:>7.4f}  lr {lr:.2e}  "
                      f"gnorm {float(grad_norm):>6.3f}  "
                      f"{tps:>7.0f} tok/s  mem {mem_mb:>5.0f}MB  "
                      f"{elapsed:>6.1f}s")
                # 失衡指标必须和 loss 一起出现在日志里。
                # 只看 loss 无法发现路由塌缩（塌缩时 loss 照样降），
                # 这正是 `MoEFFN` docstring 说的「必须有可观测指标」。
                if _moe_bias and _moe_metrics:
                    print(f"    [MoE] max_vio {_moe_metrics['max_vio']:.3f}  "
                          f"cv {_moe_metrics['load_cv']:.3f}  "
                          f"entropy {_moe_metrics['entropy_norm']:.3f}")

        # ---- 评估
        if cfg.eval_interval and step > 0 and step % cfg.eval_interval == 0:
            eval_loss = evaluate(model, dataset, cfg, device, rng)
            eval_history.append({"step": step, "eval_loss": eval_loss})
            if verbose:
                print(f"  --- 评估 @ step {step}: loss={eval_loss:.4f} ---")
            if eval_loss < best_eval:
                best_eval = eval_loss

        # ---- 保存
        if cfg.save_interval and step > 0 and step % cfg.save_interval == 0:
            if cfg.out_dir:
                save_checkpoint(model, optimizer, step, cfg, f"step{step}",
                                rng=rng, tokens_seen=tokens_seen)

    elapsed = time.perf_counter() - t0

    # ---- 保存最终模型
    #
    # ## 一个缺陷：训练结束时可能不保存模型
    #
    # 上面的保存逻辑只在 `step % save_interval == 0` 时触发。
    # 若总步数不是 save_interval 的整数倍（例如 4961 与 500），
    # **最终模型不会被保存**——最后一个 checkpoint 停留在
    # step4500，而真正训练完的 step4961 丢失。
    #
    # 这会导致"训练完成"与"拿到最终模型"是两件事。
    #
    # 修复：训练循环结束后**无条件保存一次**最终模型，
    # 文件名不带 step 后缀（如 `0.1b-official.pt`），
    # 便于下游脚本按固定名字加载。
    final_model_path = ""
    if cfg.out_dir:
        final_path = Path(cfg.out_dir) / f"{cfg.run_name}.pt"
        final_path.parent.mkdir(parents=True, exist_ok=True)
        # 配置必须完整保存，否则 load_pretrained 无法重建模型结构。
        # `TrainConfig.model` 存的是 ModelConfig 的 dict。
        torch.save({
            "step": cfg.max_steps,
            "tokens_seen": tokens_seen,
            "model_state": model.state_dict(),
            # 最终模型面向下游加载，不保留优化器状态（体积减半）。
            # 因此它是**不可续训**的——要续训请用带 step 后缀的中间 checkpoint。
            "optimizer_state": {},
            "rng_state": capture_rng_state(rng),
            "resumable": False,
            "config": {
                "model": cfg.model,
                "stage": "pretrain_final",
                "seq_len": cfg.seq_len,
                "lr": cfg.lr,
            },
        }, final_path)
        final_model_path = str(final_path)
        if verbose:
            print(f"[保存最终模型] {final_path}")

    # ---- 最终评估
    final_eval = evaluate(model, dataset, cfg, device, rng)

    peak_mem = (torch.cuda.max_memory_allocated() / 1024**2
                if device.type == "cuda" else 0)
    reserved_mem = (torch.cuda.max_memory_reserved() / 1024**2
                    if device.type == "cuda" else 0)

    result = {
        "config": asdict(cfg),
        "n_params": n_params,
        "param_breakdown": breakdown,
        "final_model_path": final_model_path,
        "final_loss": final_eval,
        "train_loss_mean": running_loss / max(loss_count, 1),
        "tokens_seen": tokens_seen,
        "elapsed_sec": elapsed,
        # 吞吐的分母是本轮 token 数（见上面 Line ~432 的说明）。同时把
        # 「本轮跑了多少 token」单独记一份，否则下游拿到 tokens_per_sec
        # 和 tokens_seen 无法判断这个吞吐对应多大的一段。
        "tokens_this_run": tokens_seen - tokens_seen_init,
        "tokens_per_sec": (tokens_seen - tokens_seen_init) / max(elapsed, 1e-6),
        "peak_mem_mb": peak_mem,
        "peak_mem_reserved_mb": reserved_mem,
        "history": history,
        "eval_history": eval_history,
    }

    if _moe_layers:
        # MoE 的负载信息必须落进 result，否则「均衡是否在工作」只能靠人肉看日志。
        # 这里记三类：配置（怎么均衡的）、最后一步的失衡指标、各专家的累计占比。
        # 非 MoE 模型不产出这个键，避免给既有的 result 结构凭空加字段。
        result["moe"] = {
            "n_layers": len(_moe_layers),
            "balance_modes": _moe_modes,
            "aux_loss_in_total_loss": _moe_aux,
            "bias_updated_per_step": _moe_bias,
            "last_step_metrics": _moe_metrics,
            "expert_usage": _raw_model.expert_usage(),
        }

    if verbose:
        print("\n[训练完成]")
        print(f"  最终评估损失: {final_eval:.4f}")
        print(f"  已见 token:   {tokens_seen:,} ({tokens_seen/1e6:.1f}M)")
        print(f"  本轮 token:   {tokens_seen - tokens_seen_init:,}")
        print(f"  耗时:         {elapsed:.1f}s ({elapsed/60:.1f} 分钟)")
        print(f"  吞吐:         "
              f"{(tokens_seen - tokens_seen_init)/max(elapsed,1e-6):,.0f} "
              f"tokens/s（按本轮 token 计）")
        print(f"  峰值显存:     {peak_mem:.0f} MB (reserved {reserved_mem:.0f} MB)")

    return result


def capture_rng_state(rng) -> dict:
    """抓取全部随机源的状态。

    ## 为什么必须与权重一起保存

    续训若只恢复模型权重，**优化器动量、学习率位置、数据采样顺序**
    全部从零开始——训练会「看起来在继续」，实际轨迹已经分叉。
    这类偏差不抛异常，只会让「续训得到的结果」不可复现。

    本项目的数据集采用**随机块采样**（而非顺序遍历），
    因此不需要记录数据加载位置——只要 RNG 状态一致，
    采样序列就一致。这是「随机采样」相对「顺序遍历」的一个额外好处。
    """
    state: dict = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if rng is not None:
        state["numpy"] = rng.bit_generator.state
    return state


def _to_cpu(t):
    """把张量移到 CPU；对非张量（如 numpy 的 state dict）原样返回。

    checkpoint 是用 ``torch.load(..., map_location=device)`` 读进来的，
    目的是让**优化器状态**直接落在 GPU 上（AdamW 用 ``fused=True``，
    状态留在 CPU 会出问题）。但这一步会把 checkpoint 里的**所有**张量
    一起搬到 GPU，其中就包括本应是 CPU ByteTensor 的 RNG 状态。
    """
    return t.cpu() if hasattr(t, "cpu") else t


def restore_rng_state(state: dict, rng) -> list[str]:
    """恢复随机源状态。

    Returns:
        未能恢复的随机源名称列表（非空即意味着采样序列会分叉）。

    ## 为什么要显式 ``.cpu()``

    ``torch.set_rng_state`` 只接受 **CPU** 的 ByteTensor。而上面说的
    ``map_location=device`` 会把 RNG 状态也映射到 CUDA，于是恢复时抛

        TypeError: RNG state must be a torch.ByteTensor

    实测（2026-10-03）：0.1b-300m 从 step7500 续训时正是在这里崩溃——
    权重恢复成功（111/111 张量）、优化器状态也恢复成功（110 个参数
    状态），只有 RNG 这一步炸掉。

    这条路径此前从未被跑到过：之前每一轮训练都是从头开始，没有一次
    真的 resume 过。也就是说「可续训」这个承诺一直只是**看起来**成立。
    """
    missing: list[str] = []
    if "torch" in state:
        torch.set_rng_state(_to_cpu(state["torch"]))
    else:
        missing.append("torch")
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(
            [_to_cpu(s) for s in state["cuda"]])
    elif "cuda" not in state:
        missing.append("cuda")
    if "numpy" in state and rng is not None:
        rng.bit_generator.state = state["numpy"]
    elif "numpy" not in state:
        missing.append("numpy")
    return missing


def save_checkpoint(
    model: nn.Module, optimizer, step: int, cfg: TrainConfig, tag: str,
    rng=None, tokens_seen: int = 0,
) -> Path:
    """保存 checkpoint（含**完整的可恢复状态**）。

    保存内容：

      - ``model_state`` / ``optimizer_state``
      - ``step`` / ``tokens_seen``
      - **RNG 状态**（torch / cuda / numpy）
      - ``config``

    早期版本的 checkpoint 只有 model_state + optimizer_state，
    无法真正续训——优化器动量与采样顺序都会重置。
    新增的 ``rng_state`` 与 ``tokens_seen`` 字段对旧文件是向后兼容的
    （读不到就走「状态不完整」的分支并显式告警）。
    """
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{cfg.run_name}_{tag}.pt"

    # 处理 torch.compile 包装
    m = model._orig_mod if hasattr(model, "_orig_mod") else model
    torch.save({
        "step": step,
        "tokens_seen": tokens_seen,
        "model_state": m.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "rng_state": capture_rng_state(rng),
        "config": asdict(cfg),
        "resumable": True,
    }, path)
    return path


# ================================================================ 配置 -> 默认值
#
# 配置文件的顶层字段名与命令行参数名**并不一一对应**
# （``micro_batch_size`` ↔ ``--micro-batch``），所以这里显式列出映射，
# 而不是靠字符串变形去猜。靠猜的后果是拼错不报错、只是**静默不生效**——
# 这正是本文件曾经的样子：``--config`` 只被用来读 ``model``，
# ``data_dir`` / ``data_prefix`` / ``seq_len`` / ``max_steps`` / ``lr``
# 全部被丢掉，于是 `python -m src.cli train --config configs/xxx.json`
# 要么直接报「缺少 --data-dir」，要么补上后按 argparse 默认值训练。
_CONFIG_TO_ARG: dict[str, str] = {
    "data_dir": "data_dir",
    "data_prefix": "data_prefix",
    "seq_len": "seq_len",
    "micro_batch_size": "micro_batch",
    "grad_accum_steps": "grad_accum",
    "max_steps": "max_steps",
    "lr": "lr",
    "min_lr_ratio": "min_lr_ratio",
    "weight_decay": "weight_decay",
    "beta1": "beta1",
    "beta2": "beta2",
    "grad_clip": "grad_clip",
    "warmup_steps": "warmup_steps",
    "lr_schedule": "lr_schedule",
    "dtype": "dtype",
    "eval_interval": "eval_interval",
    "eval_steps": "eval_steps",
    "log_interval": "log_interval",
    "save_interval": "save_interval",
    "seed": "seed",
    "device": "device",
    "out_dir": "out_dir",
    "run_name": "run_name",
}


def _config_arg_defaults(cfg: dict) -> dict[str, object]:
    """把配置文件映射成 argparse 默认值（命令行显式参数仍然优先）。"""
    defaults: dict[str, object] = {}
    for key, dest in _CONFIG_TO_ARG.items():
        if cfg.get(key) is not None:
            defaults[dest] = cfg[key]

    model = cfg.get("model") or {}
    if model.get("vocab_size") is not None:
        defaults["vocab_size"] = model["vocab_size"]

    # 布尔项语义相反：配置里是 `grad_checkpointing`，命令行走的是
    # `--no-checkpointing`。直接按同名回填会把开关反过来。
    if cfg.get("grad_checkpointing") is not None:
        defaults["no_checkpointing"] = not bool(cfg["grad_checkpointing"])
    if cfg.get("compile_model") is not None:
        defaults["compile"] = bool(cfg["compile_model"])
    return defaults


def main() -> int:
    import argparse

    # ---- 第一遍解析：只找出 --config
    #
    # argparse 的 default 必须在构造解析器时确定，而配置文件要到解析出
    # 路径之后才能读。因此先只解析 `--config`，再把配置回填成默认值，
    # 最后正式解析一遍——命令行显式给出的参数会覆盖配置（显式优于隐式）。
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default="")
    known, _ = pre.parse_known_args()

    cfg_file: dict = {}
    defaults: dict[str, object] = {}
    if known.config:
        from config import load_config, validate_pretrain_config

        cfg_file = load_config(known.config)
        problems = validate_pretrain_config(cfg_file)
        if problems:
            print("[配置校验] 发现语义问题：")
            for p in problems:
                print(f"  - {p}")
            raise SystemExit("拒绝启动：请先修正上述配置")
        defaults = _config_arg_defaults(cfg_file)

    def df(key: str, fallback: object) -> object:
        """取配置文件里的值（缺失则用命令行默认值）。"""
        return defaults.get(key, fallback)

    ap = argparse.ArgumentParser(description="预训练")
    ap.add_argument("--data-dir", default=df("data_dir", ""),
                    required="data_dir" not in defaults,
                    help="tokenized .bin 目录（--config 里给了 data_dir 时可省略）")
    ap.add_argument("--data-prefix", default=df("data_prefix", "train"))
    ap.add_argument("--seq-len", type=int, default=df("seq_len", 512))
    ap.add_argument("--micro-batch", type=int, default=df("micro_batch", 4))
    ap.add_argument("--grad-accum", type=int, default=df("grad_accum", 16))
    ap.add_argument("--max-steps", type=int, default=df("max_steps", 1000))
    ap.add_argument("--lr", type=float, default=df("lr", 3e-4))
    ap.add_argument("--min-lr-ratio", type=float, default=df("min_lr_ratio", 0.1))
    ap.add_argument("--weight-decay", type=float, default=df("weight_decay", 0.1))
    ap.add_argument("--beta1", type=float, default=df("beta1", 0.9))
    ap.add_argument("--beta2", type=float, default=df("beta2", 0.95))
    ap.add_argument("--grad-clip", type=float, default=df("grad_clip", 1.0))
    ap.add_argument("--warmup-steps", type=int, default=df("warmup_steps", 100))
    ap.add_argument("--lr-schedule", default=df("lr_schedule", "cosine"),
                    choices=["cosine", "wsd", "constant"])
    ap.add_argument("--eval-interval", type=int, default=df("eval_interval", 100))
    ap.add_argument("--eval-steps", type=int, default=df("eval_steps", 20))
    ap.add_argument("--log-interval", type=int, default=df("log_interval", 10))
    ap.add_argument("--save-interval", type=int, default=df("save_interval", 500))
    ap.add_argument("--vocab-size", type=int, default=df("vocab_size", 32000))
    ap.add_argument("--preset", default="0.1b", choices=["tiny", "small", "0.1b"])
    ap.add_argument("--dtype", default=df("dtype", "bf16"),
                    choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--device", default=df("device", "cuda"),
                    choices=["cuda", "cpu"])
    ap.add_argument("--no-checkpointing", action="store_true",
                    default=df("no_checkpointing", False))
    ap.add_argument("--compile", action="store_true", default=df("compile", False))
    ap.add_argument("--out-dir", default=df("out_dir", "experiments/checkpoints"))
    ap.add_argument("--run-name", default=df("run_name", "pretrain"))
    ap.add_argument("--seed", type=int, default=df("seed", 42))
    ap.add_argument("--resume-from", default="",
                    help="从 checkpoint 继续训练（只恢复模型权重）")
    ap.add_argument("--dry-run", action="store_true",
                    help="只跑 20 步，用于验证配置与显存")
    ap.add_argument("--config", default="",
                    help="JSON 配置文件（命令行显式传入的参数优先于它）")
    args = ap.parse_args()

    if cfg_file:
        # 显式打印「配置生效了几项」：否则「配置没生效」与「配置生效了」
        # 在输出上无法区分，而这一点正是本次修的问题。
        print(f"[配置] {args.config}：{len(defaults)} 项作为默认值生效，"
              f"命令行显式参数优先")

    from model.transformer import CONFIG_PRESETS, ModelConfig

    if cfg_file.get("model"):
        # 配置文件里给了完整模型定义 -> 直接采用，不套预设
        mcfg = ModelConfig(**cfg_file["model"])
    else:
        mcfg = CONFIG_PRESETS[args.preset](vocab_size=args.vocab_size)
    mcfg.max_seq_len = max(args.seq_len, mcfg.max_seq_len)

    cfg = TrainConfig(
        model=mcfg.__dict__.copy(),
        data_dir=args.data_dir,
        data_prefix=args.data_prefix,
        seq_len=args.seq_len,
        micro_batch_size=args.micro_batch,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        min_lr_ratio=args.min_lr_ratio,
        weight_decay=args.weight_decay,
        beta1=args.beta1,
        beta2=args.beta2,
        grad_clip=args.grad_clip,
        warmup_steps=args.warmup_steps,
        lr_schedule=args.lr_schedule,
        max_steps=20 if args.dry_run else args.max_steps,
        dtype=args.dtype,
        grad_checkpointing=not args.no_checkpointing,
        compile_model=args.compile,
        eval_interval=args.eval_interval,
        eval_steps=args.eval_steps,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        device=args.device,
        out_dir=args.out_dir,
        resume_from=args.resume_from,
        run_name=args.run_name,
        seed=args.seed,
    )

    result = train(cfg)

    # 保存结果
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / f"{args.run_name}_result.json"
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n结果: {result_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
