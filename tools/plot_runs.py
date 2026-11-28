"""画训练曲线：从 `runs/` 下的 result json 生成一张 loss / eval-loss 图。

用法::

    python tools/plot_runs.py                          # 自动找 runs/*/*_result.json
    python tools/plot_runs.py --glob "runs/*/*_result.json" --out docs/loss_curve.png
    python tools/plot_runs.py --run runs/curve/tiny_min_result.json --title "300 步"

为什么单独成脚本：README 里那张 loss 曲线必须**能由仓库内的代码重新生成**，
否则它就是一张来路不明的截图。这个脚本只读 pretrain.py 自己写的
`*_result.json`（`history` / `eval_history` 字段），不引入第三方数据。

matplotlib 是可选依赖（`pip install matplotlib`）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_run(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    hist = d.get("history") or {}
    if "step" not in hist or "loss" not in hist:
        raise ValueError(f"{path}: 没有 history.step / history.loss")
    return {
        "name": path.parent.name,
        "path": path,
        "steps": hist["step"],
        "loss": hist["loss"],
        "eval": [(e["step"], e["eval_loss"])
                 for e in (d.get("eval_history") or [])],
        "final_loss": d.get("final_loss"),
        "n_params": d.get("n_params"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="从 runs/ 的 result json 画 loss 曲线")
    ap.add_argument("--glob", default="runs/*/*_result.json",
                    help="找 result json 的 glob（默认 runs/*/*_result.json）")
    ap.add_argument("--run", action="append", default=[],
                    help="显式指定一个 result json（可重复）")
    ap.add_argument("--out", default="docs/loss_curve.png")
    ap.add_argument("--title", default="", help="图标题后缀")
    ap.add_argument("--log", action="store_true", help="y 轴用对数刻度")
    args = ap.parse_args(argv)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("需要 matplotlib：pip install matplotlib", file=sys.stderr)
        return 2

    # 中文字体：不设就会退到 DejaVu Sans，标题与图例里的中文变成方块。
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    cjk = [n for n in ("Microsoft YaHei", "SimHei", "Noto Sans SC",
                       "Noto Sans CJK SC", "PingFang SC",
                       "WenQuanYi Micro Hei") if n in available]
    plt.rcParams["font.sans-serif"] = cjk + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    if not cjk:
        print("[警告] 未找到中文字体，图中中文可能显示为方块", file=sys.stderr)

    paths: list[Path] = [Path(p) for p in args.run]
    if not paths:
        paths = sorted(ROOT.glob(args.glob))
    if not paths:
        print(f"没有找到 result json（glob={args.glob}）\n"
              f"先跑一次训练，例如：bash tools/train_min.sh", file=sys.stderr)
        return 2

    runs = []
    for p in paths:
        p = p if p.is_absolute() else ROOT / p
        try:
            runs.append(load_run(p))
        except (ValueError, json.JSONDecodeError) as exc:
            print(f"[跳过] {exc}", file=sys.stderr)
    if not runs:
        print("没有可用的 result json", file=sys.stderr)
        return 2

    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=160)

    colors = ["#2f6feb", "#d14334", "#1a9e6a", "#8b5cd6", "#c98a1b"]
    for i, r in enumerate(runs):
        c = colors[i % len(colors)]
        label = f"{r['name']}（{r['n_params']:,} 参数）" if r["n_params"] else r["name"]
        ax.plot(r["steps"], r["loss"], marker="o", markersize=3.2,
                linewidth=1.6, color=c, label=f"{label} train")
        if r["eval"]:
            es, el = zip(*r["eval"])
            ax.plot(es, el, marker="s", markersize=4.2, linewidth=1.6,
                    linestyle="--", color=c, alpha=0.75,
                    label=f"{label} eval")

    ax.set_xlabel("step")
    ax.set_ylabel("cross-entropy loss")
    if args.log:
        ax.set_yscale("log")
    title = "预训练 loss 曲线"
    if args.title:
        title = f"{title} · {args.title}"
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)

    print(f"[写入] {out}")
    for r in runs:
        last = r["loss"][-1]
        print(f"  {r['name']:<12} {len(r['steps'])} 个记录点  "
              f"loss {r['loss'][0]:.4f} -> {last:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
