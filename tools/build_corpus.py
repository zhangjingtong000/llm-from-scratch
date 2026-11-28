# -*- coding: utf-8 -*-
"""数据管线编排：把 `src/data/` 下各环节串成一条命令。

之前这些环节各自都有实现和单测（`tests/test_clean.py`、`test_dedup.py` 等），
但**没有一条命令把它们按顺序串起来**——想跑完整流程得自己写胶水代码。
这个脚本就是那层胶水：读原始语料 → 清洗 → 去重 → 质量过滤 →（可选）污染检测
→ 写出干净语料和分阶段统计，最后可以直接交给 `tools/prepare_corpus.py` 转分片。

用法：
    # 最简：清洗 + 去重 + 质量过滤
    python tools/build_corpus.py --input data/raw.jsonl --out-dir data/clean

    # 换去重算法、跳过质量过滤
    python tools/build_corpus.py --input raw.jsonl --out-dir clean \\
        --dedup simhash --skip-quality

    # 顺带检测与评测集的 n-gram 污染
    python tools/build_corpus.py --input raw.jsonl --out-dir clean \\
        --contamination-eval evals/test.jsonl

输入格式：
- JSONL，每行至少含 `text` 字段（其余字段原样保留）
- 或纯文本 `.txt`，每行一条文档
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

# 允许从仓库根或任意位置运行
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from data.clean import build_pipeline, collect_line_frequencies  # noqa: E402
from data.dedup import build_dedup_method, run_dedup  # noqa: E402
from data.quality import build_quality_pipeline  # noqa: E402
from data.contamination import NgramContaminationDetector  # noqa: E402


def load_docs(path: str) -> list[dict]:
    """读 JSONL（每条含 text）或纯文本（每行一条）。统一成 [{text: ...}]。"""
    docs: list[dict] = []
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jsonl", ".json"):
        with open(path, encoding="utf-8-sig") as f:   # 容忍 Windows 编辑器写入的 BOM
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    raise SystemExit(f"{path}:{line_no} 不是合法 JSON：{e}")
                if isinstance(obj, str):
                    obj = {"text": obj}
                if "text" not in obj:
                    raise SystemExit(f"{path}:{line_no} 缺少 text 字段")
                docs.append(obj)
    else:
        with open(path, encoding="utf-8-sig") as f:   # 同上，纯文本也容忍 BOM
            for line in f:
                line = line.rstrip("\n")
                if line.strip():
                    docs.append({"text": line})
    return docs


def stage_clean(docs: list[dict], *, normalize: str, template: str,
                min_len: int, max_len: int) -> tuple[list[dict], dict]:
    """清洗：逐条过 CleanPipeline。模板行统计在全量语料上先做一遍。

    注意 `CleanPipeline.process` 返回 `(chunks, reason, ctx)`——第一项是**字符串列表**，
    因为某些策略（如按标题 split）会把一篇文档拆成多段。所以这里要把 chunks 展开，
    一条输入可能变成多条输出。
    """
    t0 = time.time()

    # 模板行识别需要全语料的行频统计，否则「多篇文档共有的样板行」识别不出来
    freq = collect_line_frequencies(docs, text_field="text", min_line_len=8)

    pipe = build_pipeline(normalize=normalize, template=template,
                          min_len=min_len, max_len=max_len)
    for s in getattr(pipe, "strategies", []):
        if hasattr(s, "fit"):
            try:
                s.fit(freq, threshold=2)
            except TypeError:
                s.fit(freq)

    out, dropped, split_count = [], {}, 0
    for d in docs:
        chunks, reason, _ctx = pipe.process(d["text"])
        if not chunks:
            dropped[reason or "unknown"] = dropped.get(reason or "unknown", 0) + 1
            continue
        if len(chunks) > 1:
            split_count += 1
        for c in chunks:
            nd = dict(d)
            nd["text"] = c
            out.append(nd)
    return out, {
        "input": len(docs),
        "output": len(out),
        "split_docs": split_count,
        "dropped": dropped,
        "retention": round(len(out) / max(1, len(docs)), 4),
        "seconds": round(time.time() - t0, 2),
    }


def stage_dedup(docs: list[dict], method: str) -> tuple[list[dict], dict]:
    t0 = time.time()
    m = build_dedup_method(method)
    kept, res = run_dedup(docs, m, text_field="text")
    return kept, {
        "method": method,
        "input": len(docs),
        "output": len(kept),
        "retention": round(len(kept) / max(1, len(docs)), 4),
        "seconds": round(time.time() - t0, 2),
    }


def stage_quality(docs: list[dict], mode: str) -> tuple[list[dict], dict]:
    t0 = time.time()
    pipe = build_quality_pipeline(mode=mode)
    out, dropped = [], {}
    for d in docs:
        ok, reason, _ = pipe.check(d["text"])
        if not ok:
            dropped[reason or "unknown"] = dropped.get(reason or "unknown", 0) + 1
            continue
        out.append(d)
    return out, {
        "mode": mode,
        "input": len(docs),
        "output": len(out),
        "dropped": dropped,
        "retention": round(len(out) / max(1, len(docs)), 4),
        "seconds": round(time.time() - t0, 2),
    }


def stage_contamination(docs: list[dict], eval_path: str, n: int = 13) -> dict:
    """检测训练语料与评测集的 n-gram 重叠（只报告，不删——删不删是人的决定）。"""
    t0 = time.time()
    eval_docs = load_docs(eval_path)
    det = NgramContaminationDetector(n=n)
    try:
        det.fit([d["text"] for d in eval_docs])
        hits = []
        for d in docs:
            r = det.detect(d["text"])
            if r:
                hits.append(r)
        return {
            "n": n,
            "eval_docs": len(eval_docs),
            "train_docs": len(docs),
            "hit_docs": len(hits),
            "hit_rate": round(len(hits) / max(1, len(docs)), 4),
            "seconds": round(time.time() - t0, 2),
        }
    except Exception as e:      # 鸭子类型对不上时不要炸整条管线
        return {"error": f"{type(e).__name__}: {e}", "n": n}


def cjk_ratio(texts: list[str]) -> float:
    """估算语料里中日韩字符的占比，用来提示「启发式过滤按英文规则设计」。"""
    if not texts:
        return 0.0
    sample = "\n".join(texts[:200])
    if not sample:
        return 0.0
    cjk = sum(1 for ch in sample if "\u4e00" <= ch <= "\u9fff")
    visible = sum(1 for ch in sample if not ch.isspace())
    return cjk / max(1, visible)


def main():
    ap = argparse.ArgumentParser(description="语料管线：清洗 → 去重 → 质量过滤 → 统计")
    ap.add_argument("--input", required=True, help="原始语料（.jsonl 或 .txt）")
    ap.add_argument("--out-dir", required=True, help="输出目录")
    ap.add_argument("--normalize", default="NFKC", help="Unicode 规范化形式")
    ap.add_argument("--template", default="auto", help="模板行处理：auto/none")
    ap.add_argument("--min-len", type=int, default=100, help="文档最短字符数")
    ap.add_argument("--max-len", type=int, default=200_000, help="文档最长字符数")
    ap.add_argument("--dedup", default="minhash",
                    choices=["exact", "paragraph", "minhash", "simhash", "suffix"],
                    help="去重算法")
    ap.add_argument("--quality", default="heuristic",
                    choices=["heuristic", "nsfw", "both", "none"], help="质量过滤模式")
    ap.add_argument("--skip-dedup", action="store_true")
    ap.add_argument("--skip-quality", action="store_true")
    ap.add_argument("--contamination-eval", default=None,
                    help="评测集路径；给了就做 n-gram 污染检测")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    docs = load_docs(args.input)
    if not docs:
        raise SystemExit(f"{args.input} 里没有可用文档")
    print(f"读入 {len(docs)} 条文档")

    # 启发式质量过滤（Gopher 规则）按空格分词，中文整段会被算成一个「词」，
    # mean_word_len 超上限，整批文档会被判负。这里先提示，避免用户拿到空结果才发现。
    ratio = cjk_ratio([d["text"] for d in docs])
    if ratio > 0.5 and not args.skip_quality and args.quality in ("heuristic", "both"):
        print(f"\n⚠ 语料里中日韩字符占 {ratio:.0%}，而 --quality heuristic 是英文规则"
              f"（Gopher：平均词长 3-10）。中文语料会被整批判为不合格。")
        print(f"  中文语料请加 `--skip-quality`，或用 `--quality nsfw`（只查 NSFW）。\n")

    report = {"input": args.input, "input_docs": len(docs), "stages": {}}

    docs, report["stages"]["clean"] = stage_clean(
        docs, normalize=args.normalize, template=args.template,
        min_len=args.min_len, max_len=args.max_len)
    print(f"清洗后 {len(docs)} 条（保留 {report['stages']['clean']['retention']:.1%}）")

    if not args.skip_dedup:
        docs, report["stages"]["dedup"] = stage_dedup(docs, args.dedup)
        print(f"去重后 {len(docs)} 条（保留 {report['stages']['dedup']['retention']:.1%}）")

    if not args.skip_quality:
        docs, report["stages"]["quality"] = stage_quality(docs, args.quality)
        print(f"质量过滤后 {len(docs)} 条（保留 {report['stages']['quality']['retention']:.1%}）")

    if args.contamination_eval:
        c = stage_contamination(docs, args.contamination_eval)
        report["stages"]["contamination"] = c
        if "error" in c:
            print(f"污染检测失败（不影响产物）：{c['error']}")
        else:
            print(f"污染检测：{c['hit_docs']}/{c['train_docs']} 条与评测集有 "
                  f"{c['n']}-gram 重叠（{c['hit_rate']:.1%}）")

    out_jsonl = os.path.join(args.out_dir, "corpus.jsonl")
    with open(out_jsonl, "w", encoding="utf-8", newline="\n") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    report["output_docs"] = len(docs)
    report["output_chars"] = sum(len(d["text"]) for d in docs)
    report["output"] = out_jsonl
    stats_path = os.path.join(args.out_dir, "pipeline-stats.json")
    with open(stats_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)

    print(f"\n写出 {out_jsonl}（{len(docs)} 条 / {report['output_chars']:,} 字符）")
    print(f"统计 {stats_path}")
    print(f"\n下一步：python tools/prepare_corpus.py --input {out_jsonl} "
          f"--out-dir {args.out_dir}/shards")


if __name__ == "__main__":
    main()
