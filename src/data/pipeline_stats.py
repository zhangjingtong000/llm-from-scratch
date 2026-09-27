"""数据管线的统计与追踪基础设施。

这个模块是"过程可观测"的核心：数据管线的每一步都要记录
输入量、输出量、丢弃量、丢弃原因与耗时，最终生成漏斗报告。

设计动机：直接用现成数据集会丢失过程证据。而优秀项目的评审
既看"做出了什么"，也看"做了什么"——漏斗报告就是后者的量化载体。
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterator


@dataclass
class StageStats:
    """单个处理阶段的统计。"""

    name: str
    n_docs_in: int = 0
    n_docs_out: int = 0
    chars_in: int = 0
    chars_out: int = 0
    # 丢弃原因 -> 计数
    drop_reasons: dict[str, int] = field(default_factory=dict)
    # 任意附加指标（如去重率、平均长度）
    metrics: dict[str, float] = field(default_factory=dict)
    elapsed_sec: float = 0.0

    @property
    def n_docs_dropped(self) -> int:
        return self.n_docs_in - self.n_docs_out

    @property
    def retention_rate(self) -> float:
        """文档保留率。"""
        return self.n_docs_out / self.n_docs_in if self.n_docs_in else 0.0

    @property
    def char_retention_rate(self) -> float:
        """字符保留率。"""
        return self.chars_out / self.chars_in if self.chars_in else 0.0

    def drop(self, reason: str, n: int = 1) -> None:
        """记录一次丢弃事件。"""
        self.drop_reasons[reason] = self.drop_reasons.get(reason, 0) + n

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["n_docs_dropped"] = self.n_docs_dropped
        d["retention_rate"] = round(self.retention_rate, 6)
        d["char_retention_rate"] = round(self.char_retention_rate, 6)
        return d


class PipelineTracker:
    """追踪整条数据管线的所有阶段，生成漏斗报告。

    用法::

        tracker = PipelineTracker()
        with tracker.stage("clean") as st:
            for doc in docs:
                st.n_docs_in += 1
                st.chars_in += len(doc)
                if not ok(doc):
                    st.drop("too_short")
                    continue
                st.n_docs_out += 1
                st.chars_out += len(cleaned)
        tracker.save("experiments/pipeline_report.json")
        print(tracker.funnel_text())
    """

    def __init__(self, name: str = "pretrain-data-pipeline") -> None:
        self.name = name
        self.stages: list[StageStats] = []
        self.started_at = time.time()
        self._current: StageStats | None = None

    @contextmanager
    def stage(self, name: str) -> Iterator[StageStats]:
        """上下文管理器：自动计时。"""
        st = StageStats(name=name)
        self._current = st
        t0 = time.perf_counter()
        try:
            yield st
        finally:
            st.elapsed_sec = time.perf_counter() - t0
            self.stages.append(st)
            self._current = None

    # ------------------------------------------------------------ 报告
    def funnel_text(self) -> str:
        """生成人类可读的漏斗报告。"""
        lines = []
        lines.append("=" * 78)
        lines.append(f"数据管线漏斗报告: {self.name}")
        lines.append("=" * 78)

        header = f"{'阶段':<16} {'文档入':>12} {'文档出':>12} {'保留率':>9} {'字符出':>14} {'耗时':>9}"
        lines.append(header)
        lines.append("-" * 78)

        for st in self.stages:
            lines.append(
                f"{st.name:<16} {st.n_docs_in:>12,} {st.n_docs_out:>12,} "
                f"{st.retention_rate:>8.2%} {st.chars_out:>14,} "
                f"{st.elapsed_sec:>8.1f}s"
            )

        lines.append("-" * 78)

        # 端到端保留率
        if self.stages:
            first, last = self.stages[0], self.stages[-1]
            e2e_doc = last.n_docs_out / first.n_docs_in if first.n_docs_in else 0
            e2e_char = last.chars_out / first.chars_in if first.chars_in else 0
            lines.append(
                f"{'端到端':<16} {first.n_docs_in:>12,} {last.n_docs_out:>12,} "
                f"{e2e_doc:>8.2%} {last.chars_out:>14,}"
            )
            lines.append(
                f"总字符保留率: {e2e_char:.2%}  |  "
                f"总耗时: {sum(s.elapsed_sec for s in self.stages):.1f}s"
            )

        # 丢弃原因明细
        all_reasons = {}
        for st in self.stages:
            for reason, cnt in st.drop_reasons.items():
                key = f"{st.name}/{reason}"
                all_reasons[key] = cnt
        if all_reasons:
            lines.append("-" * 78)
            lines.append("丢弃原因明细:")
            for key, cnt in sorted(all_reasons.items(), key=lambda x: -x[1]):
                lines.append(f"  {key:<40} {cnt:>12,}")

        lines.append("=" * 78)
        return "\n".join(lines)

    def save(self, path: str | Path) -> None:
        """保存为 JSON。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "name": self.name,
            "started_at": self.started_at,
            "total_elapsed_sec": sum(s.elapsed_sec for s in self.stages),
            "stages": [s.to_dict() for s in self.stages],
        }
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "PipelineTracker":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        t = cls(data["name"])
        for sd in data["stages"]:
            st = StageStats(name=sd["name"])
            for k, v in sd.items():
                if k in ("retention_rate", "char_retention_rate", "n_docs_dropped"):
                    continue
                setattr(st, k, v)
            t.stages.append(st)
        return t


def format_bytes(n: int) -> str:
    """人类可读的字节数。"""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024  # type: ignore[assignment]
    return f"{n:.1f} PB"
