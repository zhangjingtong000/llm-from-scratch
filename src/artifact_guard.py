"""实验产物的写入保护：防止"用更少的数据覆盖更多的数据"。

## 为什么要有这个模块

实测踩过一次真实事故（见 `架构升级_QKNorm与推测解码.md` §4.6）：

    run_mtp_selfdraft.py --seeds 0,1   → experiments/mtp_selfdraft.json（2 seed）
    run_mtp_selfdraft.py --seeds 0     → 同一个路径被覆盖成 1 seed

报告引用的 2-seed 均值是真的（来自当时的实测输出），但产物不再支持它，
事后核对必然对不上。而现有的报告一致性检查只查**报告之间**，抓不到这个。

## 项目里有多处同样的模式

至少 5 个实验脚本采用"每完成一个变体/一个 seed 就写一次 JSON
（带 partial=true）"的模式：

    scripts/run_moe_experiment.py
    scripts/run_attention_ablation.py
    scripts/run_qk_norm_experiment.py
    scripts/run_realtext_probe.py
    scripts/run_capability_curve.py
    scripts/run_capacity_threshold.py
    scripts/run_mtp_selfdraft.py

中间态写入本身是**对的**（防丢数据），但它同时是覆盖事故的入口。
所以把判断逻辑抽到这里，各脚本调用同一个函数，避免每个脚本
各写一套（那迟早会分叉）。

## 判定规则

写之前看已有文件里的"条目数"（``rows`` / ``results`` / ``trajectory``
这类列表字段的长度）：

  - 已有文件条目数 **>** 本次要写的条目数，**且**本次还没攒够
    请求的条目数 → **拒绝写入**（这是"中途写了个更少的"）
  - 其余情况一律允许

第二条豁免很重要：脚本刚启动时第一个变体完成，本来就会写一个
1 行的 partial 文件；若此时已有 7 行的完整结果，那正是要被拦下的情况。
反之，如果本次请求的就是 1 个变体，攒够 1 个就允许覆盖 ——
那是用户显式要求的行为。
"""

from __future__ import annotations

import json
from pathlib import Path

# 这些字段都表示"实验做了几件事"，取第一个存在的
COUNT_FIELDS = ("rows", "results", "points", "records", "trajectory")


def count_items(payload: object) -> int | None:
    """从结果 JSON 里数出"做了几件事"。数不出来返回 None。"""
    if not isinstance(payload, dict):
        return None
    for f in COUNT_FIELDS:
        v = payload.get(f)
        if isinstance(v, list):
            return len(v)
    return None


def safe_write_json(
    path: str | Path,
    payload: dict,
    requested: int | None = None,
    label: str = "",
) -> bool:
    """写 JSON，并阻止用更少的条目覆盖更多的条目。

    Args:
        path: 输出路径
        payload: 要写的内容
        requested: 本次**请求**的条目总数（如 ``len(seeds)``）。
            None 表示"不知道"，此时只在已有条目严格更多时拦。
        label: 出错提示里用的名字（默认取文件名）

    Returns:
        True 表示写了，False 表示被拒绝。
    """
    p = Path(path)
    tag = label or p.name

    if p.exists():
        try:
            old = json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception:
            old = None
        n_old = count_items(old)
        n_new = count_items(payload)
        if n_old is not None and n_new is not None and n_new < n_old:
            # 只有"本次还没攒够请求数"才算中途写入；攒够了说明是
            # 用户显式要求的更小规模，放行。
            if requested is None or n_new < requested:
                print(
                    f"  ⚠ 拒绝写入 {tag}：已有 {n_old} 条结果，"
                    f"本次只有 {n_new} 条"
                    + (f"（请求 {requested} 条）" if requested else "")
                    + "。这会覆盖成更少的数据 —— "
                    "换 --out 路径，或补齐条目数。",
                    flush=True,
                )
                return False

    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                 encoding="utf-8")
    return True
