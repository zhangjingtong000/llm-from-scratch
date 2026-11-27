"""最小评测脚本：在给定分片上计算 eval loss 与 perplexity。

这是 README「已知限制」第二条（不含评测脚本）的补齐。契约很简单：

    python tools/eval.py --checkpoint runs/demo/tiny.pt --data-dir data/demo \
        --prefix val --seq-len 256 --batch-size 8 --batches 20

    输出（stdout 摘要 + --out 指定的 json）：

        {"loss": 5.1234, "ppl": 168.0, "tokens": 40960}

打分口径与 ``src/train/pretrain.py`` 的评估一致：``TokenDataset`` 已经给出
右移一位的目标 ``y``，loss 取 ``model(x, targets=y)["loss"]``（逐 token 交叉熵），
再按 token 数加权平均；``ppl = exp(loss)``。

token 数是**实际参与 loss 的 token 数**（batches × batch_size × seq_len），
因此不同 batch/seq 配置下的 loss 可以直接横向比较。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.token_dataset import TokenDataset  # noqa: E402
from train.checkpoint import load_pretrained  # noqa: E402

DTYPES = {
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}


def pick_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda 但当前环境 CUDA 不可用")
    return device


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataset: TokenDataset,
    device: torch.device,
    batch_size: int,
    n_batches: int,
    dtype: torch.dtype,
    seed: int,
) -> dict:
    """在 n_batches 个 batch 上累加逐 token 交叉熵，返回 loss/ppl/tokens。"""
    model.eval()
    rng = np.random.default_rng(seed)

    use_amp = device.type == "cuda" and dtype != torch.float32
    total_loss = 0.0
    total_tokens = 0

    if n_batches > len(dataset):
        print(f"[警告] 请求 {n_batches} 个 batch，但数据集只有 {len(dataset):,} "
              f"个不重叠块——将重复采样（loss 仍是有效估计）")

    for i in range(n_batches):
        x, y = dataset.get_batch(batch_size, device, rng)
        with torch.autocast("cuda", dtype=dtype, enabled=use_amp):
            out = model(x, targets=y)
        loss = out["loss"]
        n_tok = int(x.numel())
        total_loss += float(loss.detach().float().item()) * n_tok
        total_tokens += n_tok

        if (i + 1) % max(1, n_batches // 10) == 0 or i == 0:
            running = total_loss / max(total_tokens, 1)
            print(f"  batch {i + 1:>5}/{n_batches}  "
                  f"loss(运行均值) {running:.4f}  tokens {total_tokens:,}")

    loss = total_loss / max(total_tokens, 1)
    # exp 在 loss > 700 时会溢出；此处按 inf 处理而不是抛错。
    ppl = math.exp(loss) if loss < 700 else float("inf")
    return {"loss": loss, "ppl": ppl, "tokens": total_tokens}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="checkpoint 评测：loss / perplexity")
    ap.add_argument("--checkpoint", required=True,
                    help="pretrain.py 保存的 .pt（最终模型或中间 checkpoint）")
    ap.add_argument("--data-dir", required=True, help="token 分片目录")
    ap.add_argument("--prefix", default="val",
                    help="分片前缀（默认 val；没有 val 时传 train）")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--batches", type=int, default=20,
                    help="评估多少个 batch（默认 20）")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--dtype", default="fp32", choices=sorted(DTYPES),
                    help="fp32 最准；bf16/fp16 更快（仅 CUDA 生效）")
    ap.add_argument("--tokenizer", default="",
                    help="可选 tokenizer JSON（给出则校验词表一致性）")
    ap.add_argument("--out", default="",
                    help="结果 json 输出路径（默认打印到 stdout）")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise SystemExit(f"checkpoint 不存在: {ckpt_path}")

    dataset = TokenDataset(args.data_dir, seq_len=args.seq_len, prefix=args.prefix)
    print(f"[数据] {dataset.total_tokens:,} token, "
          f"{len(dataset):,} 个 seq_len={args.seq_len} 的不重叠块")

    model, _tok, meta = load_pretrained(
        ckpt_path,
        tokenizer_path=(args.tokenizer or None),
        device=str(device),
        strict=False,
        verbose=True,
    )

    result = evaluate(
        model=model,
        dataset=dataset,
        device=device,
        batch_size=args.batch_size,
        n_batches=args.batches,
        dtype=DTYPES[args.dtype],
        seed=args.seed,
    )

    payload = {
        "loss": round(float(result["loss"]), 6),
        "ppl": round(float(result["ppl"]), 6),
        "tokens": int(result["tokens"]),
    }
    text = json.dumps(payload, ensure_ascii=False)
    print(f"\n[评测结果] step={meta.get('step')}  "
          f"seq_len={args.seq_len}  batches={args.batches}  "
          f"batch={args.batch_size}")
    print(f"  loss  = {payload['loss']:.4f}")
    print(f"  ppl   = {payload['ppl']:.2f}")
    print(f"  tokens= {payload['tokens']:,}")
    print(text)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
        print(f"[写入] {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
