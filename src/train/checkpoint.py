"""从 checkpoint 加载预训练模型的工具。

## 背景

M7（后训练）与 M8（Agent）的实验最初基于**随机初始化**的模型，
导致：
  - RLVR 采样 90 次，正样本 0（无法启动拒绝采样）
  - Agent 45 个任务，成功率 0.0%

要得到有意义的实验结果，必须加载**预训练后的 checkpoint**。

## 设计

提供一个统一的加载入口，支持：
  1. 从 `pretrain.py` 保存的 checkpoint 加载
  2. 校验配置与权重的一致性
  3. 报告加载结果（参数量、缺失/多余的键）

用法::

    from train.checkpoint import load_pretrained

    model, tok, meta = load_pretrained(
        "experiments/checkpoints/0.1b-official.pt",
        tokenizer_path="experiments/tokenizers/vocab-32k.json",
        device="cuda",
    )
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from model.transformer import ModelConfig, Transformer  # noqa: E402


def load_pretrained(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path | None = None,
    device: str = "cuda",
    strict: bool = True,
    verbose: bool = True,
) -> tuple[Transformer, object | None, dict]:
    """加载预训练模型。

    Args:
        checkpoint_path: checkpoint 文件路径
        tokenizer_path: tokenizer 路径（可选，若提供则一并加载）
        device: 目标设备
        strict: 是否严格匹配 state_dict
        verbose: 是否打印加载信息

    Returns:
        (model, tokenizer 或 None, 元信息字典)。
        tokenizer 只有在**没有传** `tokenizer_path` 时才是 None；
        传了却加载不到会抛错，不会静默返回 None。

    Raises:
        FileNotFoundError: checkpoint 或 tokenizer 路径不存在。
            刻意对两者一视同仁——原实现对 tokenizer **静默跳过**，
            导致调用方拿到 None 后在很远处才崩，且报错看不出真实原因。
        ValueError: checkpoint 里缺模型配置或权重。
        RuntimeError: state_dict 不匹配，或词表与模型配置不一致。
    """
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint 不存在: {ckpt_path}")

    if verbose:
        size_mb = ckpt_path.stat().st_size / 1024**2
        print(f"[加载] {ckpt_path.name} ({size_mb:.1f} MB)")

    # weights_only=False 因为 checkpoint 里含配置字典
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # ---- 恢复模型配置
    train_cfg = ckpt.get("config", {})
    model_cfg_dict = train_cfg.get("model", {})

    if not model_cfg_dict:
        raise ValueError("checkpoint 中缺少模型配置")

    # 兼容：train 时保存的是 ModelConfig.__dict__，含内部标记字段
    clean = {
        k: v for k, v in model_cfg_dict.items()
        if not k.startswith("_") and k in ModelConfig.__dataclass_fields__
    }
    model_cfg = ModelConfig(**clean)

    if verbose:
        print(f"       配置: d_model={model_cfg.d_model}, "
              f"n_layers={model_cfg.n_layers}, n_heads={model_cfg.n_heads}, "
              f"vocab={model_cfg.vocab_size}")

    # ---- 构造模型并加载权重
    model = Transformer(model_cfg)
    state = ckpt.get("model_state", ckpt.get("model", None))
    if state is None:
        raise ValueError("checkpoint 中缺少模型权重（model_state）")

    # 处理 torch.compile 的前缀
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}

    missing, unexpected = model.load_state_dict(state, strict=False)

    if strict and (missing or unexpected):
        # 只在实际影响前向的键上严格
        real_missing = [k for k in missing if "inv_freq" not in k
                        and "cos_cached" not in k and "sin_cached" not in k]
        if real_missing or unexpected:
            raise RuntimeError(
                f"state_dict 不匹配: 缺失 {real_missing[:5]}, "
                f"多余 {list(unexpected)[:5]}"
            )

    model = model.to(device)
    model.eval()

    n_params = model.n_params()
    if verbose:
        print(f"       参数量: {n_params:,} ({n_params/1e6:.1f}M)")
        if missing:
            print(f"       缺失键: {len(missing)} 个"
                  f"（多为 RoPE 缓存，可忽略）")

    # ---- 加载 tokenizer
    #
    # ## 为什么路径不存在时必须抛错，而不是留 `tok=None`
    #
    # 原实现是 `if tp.exists(): tok = BPETokenizer.load(tp)`——
    # **路径不存在时静默跳过**，`tok` 保持 None 一路传给调用方。
    #
    # 后果实测（2026-10-04）：`generate.py` 传错文件名后，
    # 模型正常加载、打印出配置与参数量、看起来一切就绪，
    # 然后崩在离现场很远处：
    #
    #     AttributeError: 'NoneType' object has no attribute 'special_to_id'
    #
    # 这条报错**完全看不出是「文件不存在」**——它指向的是
    # 一个使用未初始化变量的错误，会把排查引向错误方向。
    #
    # 这与本项目反复记录的那类静默失效同形：
    # **失败被降级成 None，真实原因在传播中丢失。**
    # 调用方拿到的不是"加载失败"，而是一个看起来合法、
    # 用起来才炸的对象。
    #
    # 所以调用方一旦显式传了 `tokenizer_path`，就说明它**需要**
    # tokenizer：此时加载不了必须当场报错，并给出可操作的信息
    # （路径 + 该目录下实际有什么）。
    tok = None
    if tokenizer_path is not None:
        from tokenizer.bpe import BPETokenizer
        tp = Path(tokenizer_path)
        if not tp.exists():
            near = ""
            if tp.parent.exists():
                siblings = sorted(p.name for p in tp.parent.glob("*.json"))
                if siblings:
                    near = f"；该目录下有：{siblings[:8]}"
                else:
                    near = f"；该目录 {tp.parent} 下没有任何 .json"
            else:
                near = f"；目录 {tp.parent} 本身不存在"
            raise FileNotFoundError(
                f"tokenizer 不存在: {tp}{near}"
            )
        tok = BPETokenizer.load(tp)
        if verbose:
            print(f"       Tokenizer: 词表 {tok.vocab_size:,}")

        # 校验词表一致性
        if tok.vocab_size != model_cfg.vocab_size:
            raise RuntimeError(
                f"Tokenizer 词表 ({tok.vocab_size}) 与模型配置 "
                f"({model_cfg.vocab_size}) 不一致"
            )

    # ---- 元信息
    meta = {
        "checkpoint": str(ckpt_path),
        "step": ckpt.get("step", -1),
        "n_params": n_params,
        "model_config": clean,
        "train_config": {
            k: v for k, v in train_cfg.items() if k != "model"
        },
    }

    if verbose:
        print(f"       训练步数: {meta['step']}")

    return model, tok, meta


def find_latest_checkpoint(ckpt_dir: str | Path,
                          run_name: str | None = None) -> Path | None:
    """在目录中查找最新的 checkpoint。

    优先返回 `{run_name}.pt`（最终模型），
    否则返回 `{run_name}_step*.pt` 中步数最大的。
    """
    d = Path(ckpt_dir)
    if not d.exists():
        return None

    if run_name:
        final = d / f"{run_name}.pt"
        if final.exists():
            return final
        stepped = sorted(d.glob(f"{run_name}_step*.pt"))
        if stepped:
            return stepped[-1]

    # 没有指定名字：扫描所有 .pt
    all_pt = sorted(d.glob("*.pt"),
                    key=lambda p: p.stat().st_mtime, reverse=True)
    return all_pt[0] if all_pt else None


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="加载并检查预训练 checkpoint")
    ap.add_argument("checkpoint", help="checkpoint 路径，或目录（自动找最新）")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    p = Path(args.checkpoint)
    if p.is_dir():
        p = find_latest_checkpoint(p)
        if p is None:
            print("未找到 checkpoint")
            raise SystemExit(1)

    model, tok, meta = load_pretrained(p, args.tokenizer, device=args.device)

    print()
    print("=" * 70)
    print("Checkpoint 信息")
    print("=" * 70)
    print(f"  步数: {meta['step']}")
    print(f"  参数量: {meta['n_params']:,}")
    print("  模型配置:")
    for k, v in meta["model_config"].items():
        print(f"    {k}: {v}")
    print("  参数分布:")
    bd = model.param_breakdown()
    for k in ("embedding", "attention", "ffn", "norms", "total"):
        print(f"    {k}: {bd[k]:,}")

    # 快速前向验证
    print()
    print("前向传播验证:")
    dev = torch.device(args.device)
    x = torch.randint(0, meta["model_config"]["vocab_size"], (1, 32), device=dev)
    with torch.no_grad():
        out = model(x)
    print(f"  输入 (1, 32) -> 输出 logits {tuple(out['logits'].shape)}")
    print(f"  logits 均值 {out['logits'].mean().item():.4f}, "
          f"标准差 {out['logits'].std().item():.4f}")
