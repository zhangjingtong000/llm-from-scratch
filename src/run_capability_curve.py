"""用连续指标定位能力门槛：正确答案的 log-prob 排名，而非命中/不命中。

## 为什么必须换判据

`threshold-26m` 的实验暴露了二元判据的致命弱点：

| 样本 | 命中 | 率 |
| --- | ---: | ---: |
| 8 字母 | 1/8 | **12.5%** |
| 26 字母 | 1/26 | **3.8%** |

**同一个模型，同一个探针，两个样本量给出相差 3.3 倍的结论。**
二项检验的 p = 0.0209，**不能拒绝偶然**；
95% CI 是 [0.7%, 18.9%]——宽到无法支撑任何判断。

**根因**：命中/不命中把连续的信息压成了一个二元事件。

## 连续指标是什么

对每个探针用例，不只看「是否命中」，而是看
**正确答案 token 在模型输出分布里的排名（rank）**：

    rank = 1 + #{j : p(j) > p(answer)}

这个量：

  - **每个用例都贡献信息**（即使答错，排名 5 与排名 5000 差别巨大）
  - **不需要"命中"就能反映能力**（0% 命中率下，排名可以从 9000 降到 50）
  - **可以取均值与标准误**，置信区间窄得多

项目已有先例：0.1B 在 `1 + 0 =` 上
**命中率为 0 但正确答案 rank = 1**（P=0.525）——
**二元判据说它不会，连续指标说它完全知道。**

## 测什么

对每个规模（`--sizes`），在**同一批探针**上算：

  - `mean_rank`：正确答案的平均排名
  - `median_rank`、`mean_logprob`
  - `top1_rate`（二元判据，作为对照）
  - 每个指标都报 **95% 置信区间**

探针用例由**确定性规则生成**（而不是手写 8 个），
因此样本量可以任意扩大。

## 判据（跑之前写死）

  - **log-rank 随规模单调下降** → 能力随容量增长（连续趋势）
  - **在某个规模上 mean_rank 从「接近词表大小」掉到「前 100」**
    → 门槛的可操作定义
  - 二元 top-1 率**只作对照**，不用它做结论

用法::

    python scripts/run_capability_curve.py --sizes 7m,13m,26m
    python scripts/run_capability_curve.py --checkpoints ...   # 复用已有 ckpt
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR.parent / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from experiment import ExperimentStore  # noqa: E402
from paths import EXPERIMENTS_DIR, ROOT  # noqa: E402
from tokenizer.bpe import BPETokenizer  # noqa: E402
from train.checkpoint import load_pretrained  # noqa: E402

CKPT_DIR = EXPERIMENTS_DIR / "checkpoints"
TOK = EXPERIMENTS_DIR / "tokenizers" / "vocab-32k.json"


def _net_direction(vals: list, tol: float = 0.02) -> str:
    """序列的净方向。**点数不足 3 时不声称「单调」。**

    ## 为什么要单独一个函数

    只有 2 个点时，`all(v[i] >= v[i+1] - tol)` 对**任意**两数恒为真。
    把这种恒真陈述打印成「单调下降 ✓」，会让读者以为做过单调性检验，
    而它没有排除任何可能——这是本项目反复记录的那类问题的变体：
    **判据被用在它无法失败的地方。**

    因此 2 个点时只报方向，并显式标注单调性无法检验。
    """
    v = [x for x in vals if x is not None]
    if len(v) < 2:
        return f"点数不足（n={len(v)}）"
    if len(v) >= 3:
        return ("单调下降" if all(v[i] >= v[i + 1] - tol
                                for i in range(len(v) - 1)) else "非单调")
    tail = "（仅 2 点，单调性无法检验）"
    if v[-1] < v[0] - tol:
        return "下降" + tail
    if v[-1] > v[0] + tol:
        return "上升" + tail
    return "持平" + tail


def paired_test(earlier: list, later: list) -> dict:
    """相邻两个检查点的**配对**比较。

    ## 为什么必须配对

    多个检查点用的是**同一批 832 条探针**，所以「模型 A 与模型 B 的差」
    是逐探针配对的。配对差的标准误通常远小于两组独立比较的标准误——
    原先脚本对每个检查点独立算 CI，把配对结构丢掉了，
    于是「213M 之后回升」这类小幅变化无法与噪声区分。
    实测：混合值的独立 SE 约 0.058，而配对 SE 常小一个量级。

    ## 方向约定

    `delta = mean(later − earlier)`。**指标是 log10(rank)，
    所以 delta < 0 才是改善。**
    CI 上界 < 0 ⇒ 显著改善；CI 含 0 ⇒ 与噪声不可分；下界 > 0 ⇒ 显著变差。
    """
    a = np.asarray(later, dtype=float)
    b = np.asarray(earlier, dtype=float)
    if a.shape != b.shape:
        return {"n": 0, "error": f"长度不一致 later={a.shape} earlier={b.shape}"}
    d = a - b
    n = len(d)
    if n < 2:
        return {"n": n, "error": "样本不足"}
    se = float(d.std(ddof=1) / math.sqrt(n))
    lo, hi = float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)
    p = float("nan")
    try:
        from scipy.stats import wilcoxon
        if np.any(d != 0):
            p = float(wilcoxon(d).pvalue)
    except ImportError:
        pass
    if hi < 0:
        verdict = "显著改善"
    elif lo > 0:
        verdict = "显著变差"
    else:
        verdict = "与噪声不可分"
    return {"n": n, "delta": float(d.mean()), "ci": [lo, hi], "se": se,
            "p_value": p, "improved": int((d < 0).sum()),
            "worsened": int((d > 0).sum()), "verdict": verdict}


def make_realtext_probes(tok, n: int = 120,
                        seq_len: int = 128) -> list[dict]:
    """第四类探针：**真实语料的 next-token 预测**。

    ## 为什么必须加这一类

    本脚本原先只有三类**合成**探针（repeat / addzero / addzero_1tok，
    共 51 个用例）。外推检验发现：
    **基于这三类任务的结论不能外推到真实语料**——

    | 指标 | 主导变量 |
    | --- | --- |
    | 合成任务 log10(rank) | **tokens/param** |
    | **真实语料 log10(rank)** | **参数量** |

    （详见 `reports/外推检验_合成探针vs真实语料.md`）

    **根源是探针集本身就是一种实验条件。**
    只用合成任务，测的是「模式学习」；用真实语料，测的是「语言建模」。
    两者不是同一件事。

    ## 实现

    从 `eval-holdout.jsonl` 取真实文本片段，答案是**语料里真实出现的
    下一个 token**。不需要构造，答案分布自然，样本量远大于合成探针。
    """
    from paths import ROOT as _ROOT
    holdout = _ROOT / "data" / "cleaned" / "eval-holdout.jsonl"
    if not holdout.exists():
        return []
    probes: list[dict] = []
    with holdout.open(encoding="utf-8") as f:
        for line in f:
            if len(probes) >= n:
                break
            try:
                text = json.loads(line).get("text", "")
            except (ValueError, AttributeError):
                continue
            if len(text) < 400:
                continue
            mid = len(text) // 3
            ids = tok.encode(text[mid:mid + 400])[:seq_len]
            if len(ids) < 32:
                continue
            # 每个上下文贡献多个「下一个 token」预测点
            for i in range(len(ids) - 1):
                probes.append({
                    "kind": "realtext",
                    "prompt_ids": ids[:i + 1],
                    "answer_ids": [ids[i + 1]],
                })
    return probes


def make_probes(tok) -> list[dict]:
    """用确定性规则生成探针用例（可任意扩大样本量）。

    三类：

      1. `Repeat: c c` —— 复制（26 个字母）
      2. `What is a + 0?` —— 加零（9 个数字）
      3. `What is the first letter of c?` —— 间接（8 个字母）

    每条都带**正确答案的 token id**（用于算 rank）。
    """
    probes: list[dict] = []

    # ## 样本量问题（07:40 扩充）
    #
    # 原版只有 51 条（repeat 26 / addzero 19 / addzero_1tok 9）。
    # 连锁检查发现：**分项结论受小样本噪声支配**——
    # `addzero_1tok` 在 12.7M 上降到 1.043（全部实验最好的单点），
    # 而 26.5M 又升回 1.614。**9 条样本的跳变更可能是噪声。**
    #
    # 因此扩充到数百条：多字符复制 + 更广的加零范围 + 多种表述。
    # **扩样本是零训练成本的**（只做推理），但直接降低置信区间宽度。

    # 1. 复制：单字符 / 双字符 / 词
    for ch in "abcdefghijklmnopqrstuvwxyz":
        ctx = tok.encode(f"Repeat: {ch}")
        full = tok.encode(f"Repeat: {ch}{ch}")
        ans = full[len(ctx):]
        if ans:
            probes.append({"kind": "repeat", "prompt": f"Repeat: {ch}",
                           "answer_ids": ans})
    # 双字符复制（更多样本）
    for a in "abcdefgh":
        for b in "abcdefgh":
            ctx = tok.encode(f"Repeat: {a}{b}")
            full = tok.encode(f"Repeat: {a}{b}{a}{b}")
            ans = full[len(ctx):]
            if ans:
                probes.append({"kind": "repeat",
                               "prompt": f"Repeat: {a}{b}",
                               "answer_ids": ans})

    # 2. 加零：扩到 1–99
    for a in range(1, 100):
        ctx = tok.encode(f"What is {a} + 0?")
        full = tok.encode(f"What is {a} + 0? {a}")
        ans = full[len(ctx):]
        if ans:
            probes.append({"kind": "addzero", "prompt": f"What is {a} + 0?",
                           "answer_ids": ans})

    # 3. 单步加零：扩到 1–99
    for a in range(1, 100):
        ctx = tok.encode(f"What is {a} + 0?")
        ans = tok.encode(f" {a}")
        if ans:
            probes.append({"kind": "addzero_1tok",
                           "prompt": f"What is {a} + 0?",
                           "answer_ids": ans})

    # 4. 多种表述（检验判据对表述的稳健性）
    for a in range(1, 20):
        for tmpl in (f"{a} plus zero equals", f"Compute {a} + 0:"):
            ctx = tok.encode(tmpl)
            full = tok.encode(f"{tmpl} {a}")
            ans = full[len(ctx):]
            if ans:
                probes.append({"kind": "addzero",
                               "prompt": tmpl, "answer_ids": ans})

    # ## 样本量扩充（08:35）：repeat 与 addzero_1tok 原先不足
    #
    # 实测证据：`repeat` 只有 87 条，**分半后每半 43–44 条**，
    # 部分步骤的 t 降到 1.3–2.9（不显著）；
    # 而 `realtext` 用 286 条稳定通过。
    #
    # **87 条不足以让 0.1–0.3 量级的差异稳定显著。**
    # 因此扩充这两类——**零训练成本**（只做推理）。

    # repeat：三字符复制 + 数字复制
    for a in "abcdefgh":
        for b in "abcdefgh":
            for c in "abc":
                s = f"{a}{b}{c}"
                ctx = tok.encode(f"Repeat: {s}")
                full = tok.encode(f"Repeat: {s}{s}")
                ans = full[len(ctx):]
                if ans:
                    probes.append({"kind": "repeat",
                                   "prompt": f"Repeat: {s}",
                                   "answer_ids": ans})
    for d in range(1, 30):
        ctx = tok.encode(f"Repeat: {d}")
        full = tok.encode(f"Repeat: {d}{d}")
        ans = full[len(ctx):]
        if ans:
            probes.append({"kind": "repeat", "prompt": f"Repeat: {d}",
                           "answer_ids": ans})

    # addzero_1tok：加更多表述与数字
    for a in range(1, 100):
        for tmpl in (f"{a} + 0 =", f"Zero plus {a} equals"):
            ctx = tok.encode(tmpl)
            ans = tok.encode(f" {a}")
            if ans:
                probes.append({"kind": "addzero_1tok",
                               "prompt": tmpl, "answer_ids": ans})

    return probes


@torch.no_grad()
def score_probes(model, tok, probes: list[dict], device) -> list[dict]:
    """对每个探针算：正确答案的 rank、logprob、是否 top-1。"""
    out = []
    for p in probes:
        # 真实语料探针自带 prompt_ids；合成探针用 prompt 文本编码
        ids = p.get("prompt_ids") or tok.encode(p.get("prompt", ""))
        if not ids:
            continue
        x = torch.tensor([ids], dtype=torch.long, device=device)
        logits = model(x)["logits"][0, -1, :].float()
        probs = F.softmax(logits, dim=-1)
        logp = F.log_softmax(logits, dim=-1)

        # 用**第一个答案 token** 的指标（多 token 答案则逐步，这里取首 token）
        a = p["answer_ids"][0]
        pa = float(probs[a])
        rank = int((probs > probs[a]).sum()) + 1
        out.append({
            "kind": p["kind"],
            "prompt": p.get("prompt", f"<realtext {len(ids)} tokens>"),
            "answer_id": int(a), "p_answer": pa,
            "logprob": float(logp[a]), "rank": rank,
            "top1": int(int(logits.argmax()) == a),
            "log10_rank": math.log10(max(rank, 1)),
        })
    return out


def summarize(rows: list[dict], kind: str | None = None) -> dict:
    """汇总一组探针结果，含 95% 置信区间。"""
    sel = [r for r in rows if kind is None or r["kind"] == kind]
    if not sel:
        return {}
    ranks = np.array([r["rank"] for r in sel], dtype=float)
    logr = np.array([r["log10_rank"] for r in sel], dtype=float)
    lps = np.array([r["logprob"] for r in sel], dtype=float)
    top1 = np.array([r["top1"] for r in sel], dtype=float)
    n = len(sel)
    se_logr = logr.std(ddof=1) / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "mean_rank": float(ranks.mean()),
        "median_rank": float(np.median(ranks)),
        "min_rank": float(ranks.min()),
        "mean_log10_rank": float(logr.mean()),
        "mean_log10_rank_ci": [float(logr.mean() - 1.96 * se_logr),
                               float(logr.mean() + 1.96 * se_logr)],
        "mean_logprob": float(lps.mean()),
        "top1_rate": float(top1.mean()),
        "n_top1": int(top1.sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="用连续指标测能力曲线")
    ap.add_argument("--checkpoints", default="",
                    help="逗号分隔的 checkpoint 名（不含 .pt）。"
                         "留空则用 --sizes 训练新模型")
    ap.add_argument("--sizes", default="7m,13m,26m")
    ap.add_argument("--n-tokens", type=int, default=40_000_000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="experiments/capability_curve.json")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--n-realtext-contexts", type=int, default=60,
                    help="真实语料探针的上下文段数（每段约 128 个预测点）。"
                         "**这一类必须保留**——外推检验证明合成探针的结论"
                         "不能外推到真实语料")
    args = ap.parse_args()

    device = torch.device(args.device)
    tok = BPETokenizer.load(TOK)
    probes = make_probes(tok)
    # 第四类：真实语料（外推检验发现前 3 类不够）
    real = make_realtext_probes(tok, n=args.n_realtext_contexts)
    probes = probes + real
    print("=" * 96)
    print("能力曲线：连续指标（log-prob 排名）")
    print("=" * 96)
    print(f"探针用例: {len(probes)} 条")
    by_kind: dict[str, int] = {}
    for p in probes:
        by_kind[p["kind"]] = by_kind.get(p["kind"], 0) + 1
    print(f"  分布: {by_kind}")
    print()
    print("**为什么不只用 top-1 率**：")
    print("  实测同一个模型在 8 字母样本上 top-1 = 12.5%、26 字母上 = 3.8%，")
    print("  相差 3.3 倍，且二项检验 p=0.0209 不能拒绝偶然。")
    print("  连续指标（rank）让每个用例都贡献信息，置信区间窄得多。")
    print()

    # ---- 收集要评估的 checkpoint
    ckpts: list[tuple[str, Path, int]] = []
    if args.checkpoints:
        for name in [x.strip() for x in args.checkpoints.split(",") if x.strip()]:
            p = CKPT_DIR / f"{name}.pt"
            if p.exists():
                ckpts.append((name, p, 0))
            else:
                print(f"  [缺失] {name}.pt")
    else:
        # 复用今晚已产出的大模型 checkpoint
        reuse = [("threshold-26m", "26.5M"),
                 ("chinchilla-4.6m-17tp", "4.66M"),
                 ("0.1b-official-final", "109.5M")]
        for name, label in reuse:
            p = CKPT_DIR / f"{name}.pt"
            if p.exists():
                ckpts.append((f"{name} ({label})", p, 0))
            else:
                print(f"  [缺失] {name}.pt")

    if not ckpts:
        raise SystemExit("没有可用的 checkpoint")

    results: list[dict] = []
    # 逐探针的 log10(rank)，按 label 保存 —— 配对检验要用。
    # 同一批 probes 对所有检查点产生同样的行序（`ids` 是否为空只取决于
    # probe 自身），所以按位置就能对齐。
    per_probe: dict[str, list] = {}
    for label, path, _ in ckpts:
        print(f"[{label}]")
        model, _, meta = load_pretrained(str(path), str(TOK),
                                         device=args.device, verbose=False)
        rows = score_probes(model, tok, probes, device)
        del model
        torch.cuda.empty_cache()
        per_probe[label] = {
            "overall": [r["log10_rank"] for r in rows],
            **{k: [r["log10_rank"] for r in rows if r["kind"] == k]
               for k in by_kind},
        }

        entry = {"label": label, "n_params": meta["n_params"],
                 "overall": summarize(rows)}
        for kind in by_kind:
            entry[kind] = summarize(rows, kind)
        results.append(entry)

        o = entry["overall"]
        ci = o["mean_log10_rank_ci"]
        print(f"  参数量 {meta['n_params']:,}")
        print(f"  **mean log10(rank) = {o['mean_log10_rank']:.3f}**"
              f"  95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")
        print(f"  median rank = {o['median_rank']:.0f}  "
              f"(词表 32000, 随机基线 log10≈4.5)")
        print(f"  top-1 率 = {o['top1_rate']:.2%}（{o['n_top1']}/{o['n']}）"
              f"  ← 二元判据，仅作对照")
        for kind in by_kind:
            k = entry[kind]
            print(f"    {kind:<14} n={k['n']:<3} "
                  f"log10rank={k['mean_log10_rank']:.3f}  "
                  f"median_rank={k['median_rank']:.0f}  "
                  f"top1={k['top1_rate']:.0%}")
        print()
        (ROOT / args.out).write_text(json.dumps(
            {"results": results, "partial": True},
            ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 曲线
    #
    # ## 横轴到底是什么：参数量，还是训练量？
    #
    # 实测：本次两个检查点的 `n_params` **完全相同**（109,529,856），
    # 区别是训练 token 数（81.3M vs 300M）。
    # 此时 `sort(key=n_params)` 是稳定排序 ⇒ 顺序就等于命令行顺序。
    #
    # 所以标题不能写「容量」——那会让读者把训练量的效应读成容量效应。
    results.sort(key=lambda r: r["n_params"])
    same_params = len({r["n_params"] for r in results}) == 1
    print("=" * 96)
    print("模型 vs 连续指标"
          + ("（这些检查点参数量相同，横轴是训练量而非容量）"
             if same_params and len(results) > 1 else ""))
    print("=" * 96)
    print(f"{'模型':<28}{'参数量':>13}{'log10(rank)':>13}{'median rank':>13}"
          f"{'top-1':>8}")
    print("-" * 96)
    for r in results:
        o = r["overall"]
        print(f"{r['label'][:27]:<28}{r['n_params']:>13,}"
              f"{o['mean_log10_rank']:>13.3f}{o['median_rank']:>13.0f}"
              f"{o['top1_rate']:>8.0%}")
    print("-" * 96)
    print("随机基线：log10(32000/2) ≈ 4.20（均匀分布下的期望排名）")

    # ---- 分类别趋势（必须做，因为混合值会掩盖子类差异）
    #
    # 实测四类的表现差异很大：在同一个模型上，
    #   repeat 1.485 / addzero 1.815 / addzero_1tok 1.614 / realtext 1.541
    # 而**外推检验已证明合成类与真实语料的趋势方向相反**。
    # 因此只报混合值会掩盖这个事实——**必须分类别看**。
    print()
    print("=" * 96)
    print("分类别趋势（混合值会掩盖子类差异）")
    print("=" * 96)
    kinds = sorted({k for r in results for k in r
                    if k not in ("label", "n_params", "overall")})
    if kinds:
        print(f"{'类别':<16}" + "".join(
            f"{r['label'][:14]:>17}" for r in results))
        print("-" * 96)
        for kind in kinds:
            row = f"{kind:<16}"
            for r in results:
                v = (r.get(kind) or {}).get("mean_log10_rank")
                row += f"{v:>17.3f}" if v is not None else f"{'—':>17}"
            print(row)
        print("-" * 96)

        # 各类别的方向是否一致
        print()
        for kind in kinds:
            seq = [(r.get(kind) or {}).get("mean_log10_rank")
                   for r in results]
            if any(v is None for v in seq) or len(seq) < 2:
                continue
            desc = " → ".join(f"{v:.3f}" for v in seq)
            print(f"  {kind:<16} {desc}   [{_net_direction(seq)}]")
        print()
        synth = [k for k in kinds if k != "realtext"]
        if "realtext" in kinds and synth:
            # ## 这里要比的是**方向**，不是「单调」
            #
            # 原实现用 `mono()`（在 2 点上恒真）判定，于是无论数据怎样
            # 都会打印「真实语料单调下降 ✓ / 合成类全部单调 ✓」——
            # 一个恒真陈述被当成了证据。现在只比较净变化的方向。
            def _trend_of(kind: str) -> float:
                v = [(r.get(kind) or {}).get("mean_log10_rank")
                     for r in results]
                v = [x for x in v if x is not None]
                return (v[-1] - v[0]) if len(v) >= 2 else 0.0

            t_real = _trend_of("realtext")
            t_synth = {k: _trend_of(k) for k in synth}
            same = all((t_real > 0) == (v > 0) for v in t_synth.values())
            print(f"  真实语料净变化   : {t_real:+.3f}")
            print("  合成类净变化     : " + "  ".join(
                f"{k}={v:+.3f}" for k, v in t_synth.items()))
            print(f"  两类探针方向一致 : {'✓' if same else '✗'}")
            if not same:
                print("  ⚠ **两类探针的趋势方向不同**——")
                print("     这正是外推检验发现的问题，不要用混合值下结论。")

    # ---- 聚合一致性（第 22 条 gate）
    #
    # 实测：混合值单调而四类各自非单调；且扩样本后混合值方向翻转。
    # 因此**必须检查分项趋势与聚合趋势是否同向**。
    #
    # ## 这里曾传错参数（2026-10-01 修）
    #
    # 原实现传的是**水平值**：拿每个分项的值与 `overall` 比大小。
    # 但 `overall` 是分项的加权平均，**必然落在 min 与 max 之间**
    # ⇒ 只要分项有差异就必然同时存在「低于」和「高于」的分项
    # ⇒ 这条 gate 恒判失败（实测差异 0.002 也失败）。
    # 本次运行它就打印了「✗ 聚合掩盖了分歧」，而真实情况是
    # 四类趋势方向**完全一致**（全部下降）。
    # 现在传**趋势**（首尾净变化），与 gate 的意图对齐。
    if len(results) >= 2:
        try:
            from audit.gates import gate_g3_aggregate_consistency

            def _trend(vals) -> float:
                v = [x for x in vals if x is not None]
                return (v[-1] - v[0]) if len(v) >= 2 else 0.0

            o_trend = _trend([r["overall"]["mean_log10_rank"]
                              for r in results])
            comp = {k: _trend([(r.get(k) or {}).get("mean_log10_rank")
                               for r in results]) for k in kinds}
            gate_r = gate_g3_aggregate_consistency(
                overall_trend=o_trend, component_trends=comp,
                label=f"探针聚合（{results[0]['label'][:14]} → "
                      f"{results[-1]['label'][:14]}）")
            print()
            print("=" * 96)
            print("聚合一致性检查（gate_g3_aggregate_consistency）")
            print("=" * 96)
            print(f"  聚合趋势 {o_trend:+.4f}")
            for k, v in comp.items():
                print(f"    {k:<16} {v:+.4f}")
            print(f"  {'✓ 通过' if gate_r.passed else '✗ 失败'}  "
                  f"{gate_r.detail[:120]}")
        except ImportError:
            pass

    # ---- 配对检验（相邻检查点，同一批探针）
    #
    # ## 为什么这是必须的
    #
    # 多个点用的是**同一批 832 条探针** ⇒ 相邻两点是**配对**比较。
    # 独立 CI 会丢掉配对结构，于是「213M 之后回升」这类小幅变化
    # 只能拿去和独立 SE 比，什么都测不出来。
    # 配对 SE 通常小一个量级，所以能真正回答「回升是否显著」。
    paired_out: dict = {}
    labels = [r["label"] for r in results]
    same_len = bool(per_probe) and all(
        len({len(per_probe[lb][nm]) for lb in labels}) == 1
        for nm in ["overall"] + list(by_kind))
    if len(labels) >= 3 and same_len:
        print()
        print("=" * 96)
        print("配对检验（相邻检查点，同一批探针）")
        print("=" * 96)
        print(f"  每对 {len(per_probe[labels[0]]['overall']):,} 条探针；"
              f"指标是 log10(rank)，所以**负的 Δ 才是改善**。")
        print()
        for name in ["overall"] + list(by_kind):
            print(f"  [{name}]")
            verdicts = []
            for i in range(len(labels) - 1):
                e, l = labels[i], labels[i + 1]
                t = paired_test(per_probe[e][name], per_probe[l][name])
                paired_out.setdefault(f"{e}→{l}", {})[name] = t
                if "error" in t:
                    print(f"    {e[:14]:<16}→ {l[:16]}: {t['error']}")
                    continue
                verdicts.append(t["verdict"])
                print(f"    {e[:14]:<16}→ {l[:14]:<16}"
                      f"Δ={t['delta']:+.3f}  "
                      f"CI [{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}]  "
                      f"p={t['p_value']:.1e}  {t['verdict']}")
            if verdicts:
                if all(v == "显著改善" for v in verdicts):
                    overall_v = "**每一对都显著改善 ⇒ 显著单调**"
                elif any(v == "显著变差" for v in verdicts):
                    overall_v = "**存在显著变差（回升）**"
                else:
                    overall_v = "存在与噪声不可分的段（平台）"
                paired_out.setdefault("_verdict", {})[name] = overall_v
                print(f"    ⇒ {overall_v}")
            print()

    # ---- 判定
    #
    # ## 判定为什么**不能**用混合值
    #
    # 实测：同一批模型上，
    #   `overall`（四类混合）显示 **单调下降**
    #   而**四类各自**全部是 **非单调**
    #
    # 根源是四类样本量差异极大（realtext 100+ 条 vs addzero_1tok 9 条），
    # 混合值被样本量最大的那类主导。
    #
    # **因此判定以「各类别方向是否一致」为准。**
    # 这与本项目反复记录的教训同源：**聚合会掩盖分歧**。
    print()
    print("=" * 96)
    print("判定（以各类别一致性为准，不用混合值）")
    print("=" * 96)
    seq = [r["overall"]["mean_log10_rank"] for r in results]
    # ## 用 label 而不是参数量标注各点
    #
    # 实测：两个检查点的参数量完全相同，按参数量标注会打印成
    # 「109.5M:2.19 → 109.5M:1.87」——读者无法分辨哪个是哪个。
    print("混合值 log10(rank): " + " → ".join(
        f"{r['label'][:16]}:{v:.2f}" for r, v in zip(results, seq)))
    n_pts = len(seq)
    mono = all(seq[i] >= seq[i + 1] - 0.01 for i in range(n_pts - 1))
    if n_pts >= 3:
        print(f"  混合值单调: {'✓' if mono else '✗'}")
    else:
        print(f"  混合值方向: {_net_direction(seq)}")
    print()

    # 按类别的方向
    kinds = sorted({k for r in results for k in r
                    if k not in ("label", "n_params", "overall")})
    # ## 2 个点时「单调」恒真，不能当证据
    #
    # 原实现用 `all(v[i] >= v[i+1] - 0.02)` 判定并打印「单调下降」。
    # 只有 2 个点时它对任意两数恒为真 ⇒ 会打印
    # 「✓ 全部 4 类一致单调」，而这句话没有排除任何可能。
    # 现在用 `_net_direction` 的措辞，2 点时会自带
    # 「（仅 2 点，单调性无法检验）」。
    kind_dir: dict[str, tuple[bool, str]] = {}
    for kind in kinds:
        vals = [(r.get(kind) or {}).get("mean_log10_rank") for r in results]
        if any(v is None for v in vals) or len(vals) < 2:
            continue
        desc = _net_direction(vals)
        kind_dir[kind] = (desc.startswith(("单调下降", "下降")), desc)
    if kind_dir:
        n_ok_kind = sum(ok for ok, _ in kind_dir.values())
        for kind, (_, desc) in kind_dir.items():
            n = (results[0].get(kind) or {}).get("n", "?")
            print(f"  {kind:<16} n={n:<5} {desc}")
        print()
        if n_ok_kind == len(kind_dir):
            if n_pts >= 3:
                print(f"  ✓ 全部 {len(kind_dir)} 类一致单调")
            else:
                print(f"  ✓ 全部 {len(kind_dir)} 类**方向一致（向下）**"
                      f"——只有 {n_pts} 个点，「单调」无法检验："
                      f"任意两点都单调，这不是证据")
        else:
            print(f"  ✗ **只有 {n_ok_kind}/{len(kind_dir)} 类单调下降**"
                  f"（其余非单调）——结论不可用混合值陈述")
        if n_pts >= 3 and mono and n_ok_kind < len(kind_dir):
            print("  ⚠ **混合值单调但分类别非单调**：")
            print("     这是聚合造成的假象（样本量最大的类别主导了混合值）。")

    # 配对检验是更灵敏的判据（用上了同批探针的配对结构），有它就以它为准。
    # 上面的 `_net_direction` 用硬编码容差判单调，看不出「回升是否显著」——
    # 实测里 0.034 的回升被它判成非单调，而配对检验给出 p=8.5e-03。
    if paired_out.get("_verdict"):
        print()
        print("  逐对判定（配对检验，比独立 CI 灵敏得多）：")
        for name, v in paired_out["_verdict"].items():
            tag = "混合值" if name == "overall" else name
            print(f"    {tag:<16} {v}")

    # 门槛：log10(rank) 从 >4 掉到 <2
    #
    # `thresh[0]` 是**排序后**第一个跨过门槛的点。当各点参数量相同时
    # （本次即是），排序是稳定排序 ⇒ 顺序等于命令行顺序。
    # 因此不把它写成「在某个容量上跨过门槛」——那会把训练量的效应
    # 读成容量门槛。
    thresh = [r for r in results if r["overall"]["mean_log10_rank"] < 2.0]
    if thresh:
        first = thresh[0]
        print(f"\n✓ **{first['label']}（{first['n_params']:,} 参数）上 "
              f"log10(rank) < 2（即平均排名进入前 100）**")
        print("  → 这是门槛的可操作定义：模型开始把正确答案排进前 100。")
        if same_params and len(results) > 1:
            print("  ⚠ 各评测点参数量相同 ⇒ 跨过门槛的是**训练量**，"
                  "不是容量。")
        verdict = "threshold_below_100"
    else:
        print("\n所有规模的 log10(rank) 都 ≥ 2")
        print(f"  最低是 {results[-1]['label']} 的 "
              f"{results[-1]['overall']['mean_log10_rank']:.2f}")
        verdict = "no_threshold"

    out = ROOT / args.out
    out.write_text(json.dumps({
        "n_probes": len(probes), "by_kind": by_kind,
        "results": results, "verdict": verdict,
        "paired": paired_out,
        "partial": False,
        "note": "主指标是 log10(rank)（连续，置信区间窄）；"
                "top-1 率仅作对照——实测它在 8 vs 26 样本上相差 3.3 倍。"
                "`paired` 是相邻检查点的配对检验：同一批探针，"
                "delta<0 表示改善",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果: {out}")

    if not args.no_record:
        store = ExperimentStore()
        exp = store.start(
            module="architecture",
            name="capability-curve-continuous",
            hypothesis=(
                "用连续指标（正确答案的 log-prob 排名）而非二元命中率，"
                "能在更小样本下定位能力门槛"
            ),
            config={"n_probes": len(probes), "by_kind": by_kind,
                    "checkpoints": [r["label"] for r in results]},
            tags=["capability", "continuous-metric", "threshold"],
        )
        for r in results:
            k = r["label"].split()[0].replace(".", "_")
            exp.record(**{f"log10rank_{k}": r["overall"]["mean_log10_rank"],
                          f"medianrank_{k}": r["overall"]["median_rank"],
                          f"top1_{k}": r["overall"]["top1_rate"]})
        exp.artifact("result", str(out))
        exp.note("主指标用连续量而非二元判据——threshold-26m 的实验表明"
                 "top-1 率在 8 vs 26 样本上相差 3.3 倍且 CI 宽达 [0.7%, 18.9%]")
        exp.conclude(f"判定 {verdict}；" + "；".join(
            f"{r['label'][:16]} log10rank={r['overall']['mean_log10_rank']:.2f}"
            for r in results))
        exp.finish()
        store.save(exp)
        print(f"实验记录: {exp.exp_id}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
