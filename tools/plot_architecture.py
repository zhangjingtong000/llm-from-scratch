"""生成 README 用的架构图（PNG）。

用法::

    python tools/plot_architecture.py                 # 默认 docs/architecture.png
    python tools/plot_architecture.py --out docs/arch.png

为什么用代码画而不是贴一张手绘图：图必须**可重新生成**。
改架构时改这个脚本，图跟着变；否则 README 里的图三个月后就开始骗人。

matplotlib 是可选依赖（`pip install matplotlib`）。
中文字体按顺序尝试 Microsoft YaHei / SimHei / Noto Sans CJK / PingFang；
都没有时图中中文会显示为方块，但布局仍然正确。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CJK_FONTS = [
    "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Noto Sans SC",
    "Source Han Sans SC", "PingFang SC", "WenQuanYi Micro Hei",
]


def _box(ax, x, y, w, h, title, lines, face, edge):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=1.3, facecolor=face, edgecolor=edge, zorder=2,
    ))
    ax.text(x + 0.012, y + h - 0.030, title, fontsize=10.5,
            fontweight="bold", color="#1a1a1a", va="top", ha="left", zorder=3)
    if lines:
        ax.text(x + 0.012, y + h - 0.072, "\n".join(lines), fontsize=8.2,
                color="#333333", va="top", ha="left", linespacing=1.55, zorder=3)


def _arrow(ax, x0, y0, x1, y1, text="", style="-|>", color="#5a5a5a"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle=style, color=color,
                                linewidth=1.4, shrinkA=2, shrinkB=2),
                zorder=1)
    if text:
        ax.text((x0 + x1) / 2 + 0.006, (y0 + y1) / 2, text,
                fontsize=7.4, color="#666666", va="center", ha="left",
                rotation=90 if abs(y1 - y0) > abs(x1 - x0) else 0)


def draw(out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    picked = [f for f in CJK_FONTS if f in available]
    plt.rcParams["font.sans-serif"] = picked + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(11.2, 6.6), dpi=170)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    blue = ("#e8f0fe", "#3b6fd4")
    green = ("#e7f6ee", "#1f8a5b")
    orange = ("#fdf1e3", "#b8721a")
    purple = ("#f1ecfb", "#6d4bbd")
    gray = ("#f2f3f5", "#6b7280")

    # ---- 第一行：数据
    _box(ax, 0.02, 0.755, 0.96, 0.205, "数据层  src/data/ + tools/build_corpus.py",
         ["fetch → clean → dedup(minhash) → quality → contamination 串成一条命令",
          "产物：uint16 分片 train_00000.bin / val_00000.bin + tokenizer.json",
          "分片由 TokenDataset 用 np.memmap 读，右移一位得到 y（targets）"],
         *blue)

    # ---- 第二行：模型
    _box(ax, 0.02, 0.455, 0.62, 0.235, "模型层  src/model/transformer.py · src/tokenizer/bpe.py",
         ["Transformer：RMSNorm/LayerNorm、RoPE/ALiBi、SwiGLU/GELU",
          "注意力：MHA / GQA / MQA / MLA；FFN：dense / MoE（负载均衡偏置）",
          "Attention 双路径：seq_len ≥ 阈值走 Triton，否则走手写 PyTorch",
          "MTP 预测头（深度可配）；BPE 574 行纯 Python，无 tokenizers 依赖"],
         *green)

    # ---- 第二行右：内核
    _box(ax, 0.68, 0.455, 0.30, 0.235, "Triton 内核  src/kernels/attention.py",
         ["5 个 @triton.jit：naive / tiled / FA2",
          "前向 + 两个反向 kernel",
          "反向按论文 Algorithm 4 重算 P",
          "显存 O(T) 而非 O(T²)"],
         *purple)

    # ---- 第三行：训练
    _box(ax, 0.02, 0.175, 0.62, 0.225, "训练层  src/train/ + src/posttrain/",
         ["pretrain.py：AdamW、warmup+cosine、梯度裁剪、bf16/fp16",
          "checkpoint.py：保存 / 恢复 / load_pretrained",
          "parallel.py：数据并行与梯度累积",
          "后训练：sft → dpo → rlvr → grpo（全部走同一套 checkpoint）"],
         *orange)

    # ---- 第三行右：服务
    _box(ax, 0.68, 0.175, 0.30, 0.225, "推理与服务",
         ["serve.py：纯标准库 http.server",
          "inference/spec_decode.py：MTP 当自草稿",
          "tools/eval.py：loss / perplexity",
          "llm serve / llm train / llm audit"],
         *gray)

    # ---- 底部：审计
    _box(ax, 0.02, 0.015, 0.96, 0.135,
         "审计层  src/audit/   —— 贯穿上面全部链路：「验证有效吗」的量化（llm audit）",
         ["gates.py：25 条 gate，断言针对规格而非数值（分 G0–G5 六层）",
          "injections.py：22 个注入 + Silence Gate；报检出率、假警报率、唯一捕获数"],
         "#fdecec", "#b23b3b")

    # ---- 箭头
    _arrow(ax, 0.50, 0.755, 0.50, 0.695)
    _arrow(ax, 0.33, 0.455, 0.33, 0.405)
    _arrow(ax, 0.64, 0.560, 0.678, 0.560, style="<|-|>")
    _arrow(ax, 0.83, 0.455, 0.83, 0.405)

    ax.text(0.485, 0.725, "tokenizer + 分片", fontsize=7.4,
            color="#666666", ha="right")
    ax.text(0.5, 0.425, "模型 → 训练", fontsize=7.4,
            color="#666666", ha="center")

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[写入] {out}")
    if not picked:
        print("[警告] 未找到中文字体，图中中文可能显示为方块", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="生成 README 架构图")
    ap.add_argument("--out", default="docs/architecture.png")
    args = ap.parse_args(argv)

    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("需要 matplotlib：pip install matplotlib", file=sys.stderr)
        return 2

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    draw(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
