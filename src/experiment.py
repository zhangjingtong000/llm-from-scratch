"""实验管理框架。

这个模块的存在理由：本项目采用"决策点显式化"的设计范式——
凡是有多种可行方案的地方，都实现多个变体并做对照实验。

对照实验一旦变多，就会出现三个问题：
  1. 实验配置散落各处，无法追溯"这个数字是怎么来的"
  2. 负结果（失败的尝试）容易丢失，而它们恰恰是过程价值的载体
  3. 报告里的对照表格需要手工整理，易错且难更新

因此需要一个统一的实验登记与结果汇总设施。

核心概念：
  - Experiment: 一次实验的完整记录（假设、配置、结果、结论、成本）
  - ExperimentStore: 实验的持久化存储与查询
  - 内置"负结果"字段：显式记录失败与推翻的假设

用法::

    store = ExperimentStore()
    exp = store.start(
        module="clean",
        name="nfkc-vs-nfc",
        hypothesis="NFKC 规范化能减少词表碎片",
        config={"unicode_form": "NFKC"},
    )
    exp.record(metric="vocab_fragments", value=1234)
    exp.record(metric="compression_ratio", value=4.21)
    exp.conclude("NFKC 使碎片数下降 12%，假设成立")
    exp.finish()

    # 事后查询与汇总
    print(store.compare(module="clean", metric="compression_ratio"))
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

# 实验库的存放位置：默认是**仓库根**下的 experiments/。
# 同样由本文件位置推导（src/experiment.py 的上两级），不写死盘符；
# 环境变量 `LLM_EXPERIMENTS` 可覆盖。
DEFAULT_STORE_ROOT = Path(
    os.environ.get("LLM_EXPERIMENTS")
    or (Path(__file__).resolve().parents[1] / "experiments")
)


def _git_commit() -> str:
    """取当前 git commit，用于可复现性追踪。

    ## 一个真实的 bug（本轮修复）

    原实现把 `cwd` 设成了 `DEFAULT_STORE_ROOT`（实验库根目录），
    而不是仓库根。实测结果是 **60 条记录的 `git_commit` 全是 `'no-git'`**。

    **后果比「少一个字段」严重**：项目自评「研究方法」这一维度为强，
    理由是「受控对照 + 消融 + 噪声量化 + 阴性对照」。但只要**代码版本
    不确定，这些全部无法复现**——而 `audit_record_completeness.py`
    刚判出「93 条训练类记录 0 条完整可重跑」，没有 commit hash 时
    即使 config 补全也复现不了。

    这是登记册里的经典形态：**字段存在、格式合法、值恒为常量**，
    因此没有任何异常，只是它**从未真正工作过**。
    """
    root = Path(__file__).resolve().parents[1]   # src/ -> 项目根
    for cwd in (str(root), str(Path.cwd()), str(DEFAULT_STORE_ROOT)):
        try:
            out = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                capture_output=True, text=True, timeout=5, cwd=cwd,
            )
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout.strip()
        except Exception:  # noqa: BLE001
            continue
    return "no-git"


def _env_snapshot() -> dict[str, Any]:
    """记录运行环境的快照，用于复现与审计。"""
    snap: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    try:
        import torch
        snap["torch"] = torch.__version__
        if torch.cuda.is_available():
            snap["gpu"] = torch.cuda.get_device_name(0)
            snap["gpu_mem_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
            )
    except ImportError:
        pass
    return snap


@dataclass
class Experiment:
    """一次实验的完整记录。

    字段设计对应"过程可展示"的要求：
      - hypothesis   : 实验前写下假设，避免事后编故事
      - config       : 完整配置，保证可复现
      - metrics      : 量化结果
      - artifacts    : 产物路径（图表、日志、模型）
      - negative_results / revivals : 负结果与推翻的假设
      - decisions    : 决策日志（为什么这么选）
      - cost         : 成本账（时间、显存、算力）
      - conclusion   : 结论
    """

    module: str
    name: str
    hypothesis: str = ""
    config: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    decisions: list[dict[str, str]] = field(default_factory=list)
    negative_results: list[str] = field(default_factory=list)
    revivals: list[str] = field(default_factory=list)
    conclusion: str = ""
    tags: list[str] = field(default_factory=list)

    # 自动字段
    exp_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    finished_at: str = ""
    status: str = "running"
    seed: int | None = None
    env: dict[str, Any] = field(default_factory=dict)
    git_commit: str = ""
    cost: dict[str, float] = field(default_factory=dict)

    _t0: float = field(default_factory=time.perf_counter, repr=False)

    # ------------------------------------------------------------ 记录
    def record(self, **metrics: float) -> "Experiment":
        """记录一个或多个指标。"""
        for k, v in metrics.items():
            self.metrics[k] = float(v)
        return self

    def artifact(self, key: str, path: str | Path) -> "Experiment":
        """登记一个产物文件。"""
        self.artifacts[key] = str(path)
        return self

    def note(self, text: str) -> "Experiment":
        """记一条自由文本笔记。"""
        self.notes.append(text)
        return self

    def decide(self, question: str, choice: str, reason: str) -> "Experiment":
        """记录一次决策：问题是什么、选了什么、为什么。

        这是"决策日志"的载体。事后写报告时，这些是方法章节的素材。
        """
        self.decisions.append({
            "question": question,
            "choice": choice,
            "reason": reason,
        })
        return self

    def negative(self, text: str) -> "Experiment":
        """记录一个负结果——尝试了但没成功、或结果不如预期。

        负结果不是失败，是发现。绝大多数项目只写成功路径，
        如实记录负结果反而更能体现工作的真实性。
        """
        self.negative_results.append(text)
        return self

    def revive(self, text: str) -> "Experiment":
        """记录一个被推翻的假设。"""
        self.revivals.append(text)
        return self

    def conclude(self, text: str) -> "Experiment":
        """写下结论。"""
        self.conclusion = text
        return self

    def finish(self, status: str = "done") -> "Experiment":
        """标记实验结束并结算成本。"""
        self.status = status
        self.finished_at = datetime.now().isoformat(timespec="seconds")
        elapsed = time.perf_counter() - self._t0
        self.cost.setdefault("wall_clock_sec", round(elapsed, 2))
        return self

    # ------------------------------------------------------------ 序列化
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("_t0", None)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Experiment":
        d = dict(d)
        d.pop("_t0", None)
        known = {f for f in cls.__dataclass_fields__ if f != "_t0"}
        return cls(**{k: v for k, v in d.items() if k in known})


class ExperimentStore:
    """实验的持久化存储与查询。"""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root else DEFAULT_STORE_ROOT
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"

    # ------------------------------------------------------------ 写入
    def start(
        self,
        module: str,
        name: str,
        hypothesis: str = "",
        config: dict[str, Any] | None = None,
        seed: int | None = None,
        tags: Iterable[str] = (),
    ) -> Experiment:
        """登记一个新实验。"""
        exp = Experiment(
            module=module,
            name=name,
            hypothesis=hypothesis,
            config=config or {},
            seed=seed,
            tags=list(tags),
            env=_env_snapshot(),
            git_commit=_git_commit(),
        )
        exp.note(f"实验开始于 {exp.created_at}")
        return exp

    def save(self, exp: Experiment) -> Path:
        """保存实验记录，并更新索引。

        保存前做一次**完整性校验**（只警告，不阻断）。

        ## 为什么要在源头校验

        一次事后审计发现：**93 条训练类记录里，完整可重跑的是 0 条**。
        原因是各脚本记录 config 的习惯不一致——
        有的只记模型字段，有的只记数据路径，训练超参则完全没进记录，
        只存在于脚本的 argparse 默认值里。

        后果是：**脚本默认值一旦改动，历史实验就无法复现，而且记录里
        不会留下任何痕迹**。这是本项目反复记录的那类静默失效——
        配置不入库 → 默认值漂移 → 追溯失效，全程无异常。

        在源头加一条警告，比事后审计 253 条记录便宜得多。
        """
        self._warn_incomplete(exp)
        module_dir = self.root / exp.module
        module_dir.mkdir(parents=True, exist_ok=True)
        path = module_dir / f"{exp.name}__{exp.exp_id}.json"
        path.write_text(
            json.dumps(exp.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._update_index(exp, path)
        return path

    # 训练类模块：这些模块的实验应当记录完整的可重跑信息
    TRAINING_MODULES = {
        "pretrain", "scaling", "architecture", "arch-ablation",
        "posttrain", "posttrain-sft", "posttrain-dpo", "posttrain-rlvr",
        "agent",
    }
    # 可重跑所需的最小字段集（config 或 metrics 任一命中即可）
    REQUIRED_ANY = {
        "模型": ["vocab_size", "d_model"],
        "seq_len": ["seq_len"],
        "batch": ["micro_batch_size", "micro_batch", "batch_size"],
        "lr": ["lr"],
        "步数/预算": ["max_steps", "n_steps", "steps", "n_tokens", "max_tokens"],
        "数据来源": ["data_dir", "data_prefix", "tokenizer", "input"],
    }

    def _warn_incomplete(self, exp: Experiment) -> None:
        """对训练类实验检查可重跑字段，缺失则打印警告。"""
        if exp.module not in self.TRAINING_MODULES:
            return
        merged = {**exp.config, **exp.metrics}
        missing = [label for label, keys in self.REQUIRED_ANY.items()
                   if not any(k in merged for k in keys)]
        if exp.seed is None and "seed" not in exp.config:
            missing.append("seed")
        if missing:
            print(f"[记录不完整] {exp.module}/{exp.name} 缺少："
                  f"{'、'.join(missing)}")
            print("             重跑需要这些字段；它们可能只存在于脚本的"
                  " argparse 默认值里，改动后无法追溯。")

    def _update_index(self, exp: Experiment, path: Path) -> None:
        index: list[dict[str, Any]] = []
        if self.index_path.exists():
            try:
                index = json.loads(self.index_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                index = []
        index = [e for e in index if e.get("exp_id") != exp.exp_id]
        index.append({
            "exp_id": exp.exp_id,
            "module": exp.module,
            "name": exp.name,
            "status": exp.status,
            "created_at": exp.created_at,
            "finished_at": exp.finished_at,
            "hypothesis": exp.hypothesis,
            "conclusion": exp.conclusion,
            "n_metrics": len(exp.metrics),
            # tags 必须进索引：`list(tag=...)` 只读索引，不读文件。
            # 早期版本漏了这一项，于是 `--tag` 过滤**永远返回空**——
            # 不是报错，是「查不到」。这正是本仓库反复讲的那类静默失效。
            "tags": list(exp.tags),
            "path": str(path),
        })
        self.index_path.write_text(
            json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # ------------------------------------------------------------ 查询
    def list(
        self, module: str | None = None, tag: str | None = None
    ) -> list[dict[str, Any]]:
        """列出实验。"""
        if not self.index_path.exists():
            return []
        index = json.loads(self.index_path.read_text(encoding="utf-8"))
        if module:
            index = [e for e in index if e["module"] == module]
        if tag:
            # 旧索引条目可能没有 tags 字段（见 `_update_index` 的说明）：
            # 此时回退读实验文件，避免「过滤永远为空」。
            matched: list[dict[str, Any]] = []
            for e in index:
                tags = e.get("tags")
                if tags is None:
                    try:
                        tags = json.loads(
                            Path(e["path"]).read_text(encoding="utf-8")
                        ).get("tags", [])
                    except (KeyError, OSError, json.JSONDecodeError):
                        tags = []
                if tag in tags:
                    matched.append(e)
            index = matched
        return index

    def load(self, exp_id: str) -> Experiment | None:
        """按 id 载入完整实验记录。

        ## 一个索引与文件不同步的问题

        若实验文件被手动删除（如清理重复记录），但索引未更新，
        `Path(entry["path"]).read_text()` 会抛 FileNotFoundError。

        修复：捕获文件缺失的情况，返回 None，
        并**自动从索引中移除该失效条目**，避免索引持续失效。
        """
        for entry in self.list():
            if entry["exp_id"] != exp_id:
                continue
            path = Path(entry["path"])
            if not path.exists():
                self._remove_from_index(exp_id)
                return None
            try:
                d = json.loads(path.read_text(encoding="utf-8"))
                return Experiment.from_dict(d)
            except (json.JSONDecodeError, OSError):
                self._remove_from_index(exp_id)
                return None
        return None

    def _remove_from_index(self, exp_id: str) -> None:
        """从索引中移除一个失效条目。"""
        if not self.index_path.exists():
            return
        try:
            index = json.loads(self.index_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return
        new_index = [e for e in index if e.get("exp_id") != exp_id]
        if len(new_index) != len(index):
            self.index_path.write_text(
                json.dumps(new_index, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def rebuild_index(self) -> int:
        """扫描整个实验目录，重建索引。

        用途：在手动删除实验文件后修复索引。

        Returns:
            重建后的实验条目数。
        """
        index: list[dict[str, Any]] = []
        for module_dir in sorted(self.root.iterdir()):
            if not module_dir.is_dir():
                continue
            for f in sorted(module_dir.glob("*.json")):
                try:
                    d = json.loads(f.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError):
                    continue
                if "exp_id" not in d:
                    continue
                index.append({
                    "exp_id": d["exp_id"],
                    "module": d.get("module", module_dir.name),
                    "name": d.get("name", f.stem),
                    "status": d.get("status", "unknown"),
                    "created_at": d.get("created_at", ""),
                    "finished_at": d.get("finished_at", ""),
                    "hypothesis": d.get("hypothesis", ""),
                    "conclusion": d.get("conclusion", ""),
                    "n_metrics": len(d.get("metrics", {})),
                    "path": str(f),
                })
        self.index_path.write_text(
            json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return len(index)

    def load_module(self, module: str) -> list[Experiment]:
        """载入某模块的所有实验（跳过失效条目）。"""
        out = []
        for entry in self.list(module=module):
            exp = self.load(entry["exp_id"])
            if exp is not None:
                out.append(exp)
        return out

    # ------------------------------------------------------------ 汇总
    def compare(
        self, module: str, metric: str, sort_desc: bool = True
    ) -> str:
        """生成对照表格：同一模块下多个实验在某指标上的对比。

        这是报告里对照表的自动生成器。
        """
        exps = [e for e in self.load_module(module) if metric in e.metrics]
        if not exps:
            return f"（模块 {module} 下没有实验记录了指标 {metric}）"

        exps.sort(key=lambda e: e.metrics[metric], reverse=sort_desc)

        lines = []
        lines.append(f"模块 {module} — 指标 {metric} 对照")
        lines.append("-" * 88)
        lines.append(f"{'实验名':<28} {metric:>14} {'状态':<10} 结论")
        lines.append("-" * 88)
        for e in exps:
            concl = (e.conclusion[:32] + "…") if len(e.conclusion) > 33 else e.conclusion
            lines.append(
                f"{e.name:<28} {e.metrics[metric]:>14.6g} {e.status:<10} {concl}"
            )
        lines.append("-" * 88)

        # 最优项与最差项的差距，用于判断实验是否有区分度
        best, worst = exps[0].metrics[metric], exps[-1].metrics[metric]
        if worst != 0:
            lines.append(
                f"最大相对差异: {abs(best - worst) / abs(worst):.2%}  "
                f"({exps[0].name} vs {exps[-1].name})"
            )
        return "\n".join(lines)

    def negative_report(self, module: str | None = None) -> str:
        """汇总所有负结果与被推翻的假设。

        这份报告本身就是报告"局限性"小节与"经验教训"小节的素材。
        """
        exps = self.load_module(module) if module else [
            e for m in {x["module"] for x in self.list()}
            for e in self.load_module(m)
        ]
        lines = ["负结果与被推翻的假设", "=" * 70]
        n = 0
        for e in exps:
            if e.negative_results or e.revivals:
                lines.append(f"\n[{e.module}/{e.name}]")
                for t in e.negative_results:
                    lines.append(f"  ✗ 负结果: {t}")
                    n += 1
                for t in e.revivals:
                    lines.append(f"  ↺ 推翻假设: {t}")
                    n += 1
        if n == 0:
            lines.append("\n（暂无记录）")
        else:
            lines.append(f"\n共 {n} 条记录")
        return "\n".join(lines)

    def decision_log(self, module: str | None = None) -> str:
        """汇总所有决策日志，供报告方法章节使用。"""
        exps = self.load_module(module) if module else [
            e for m in {x["module"] for x in self.list()}
            for e in self.load_module(m)
        ]
        lines = ["决策日志", "=" * 70]
        n = 0
        for e in exps:
            if e.decisions:
                lines.append(f"\n[{e.module}/{e.name}]")
                for d in e.decisions:
                    lines.append(f"  Q: {d['question']}")
                    lines.append(f"  A: {d['choice']}")
                    lines.append(f"    理由: {d['reason']}")
                    n += 1
        if n == 0:
            lines.append("\n（暂无记录）")
        return "\n".join(lines)

    def cost_summary(self, module: str | None = None) -> str:
        """成本账汇总——工程量本身是评审证据。

        ## 一个数据来源不一致的问题

        初版只读 `experiment.cost` 字段，但多数实验脚本把耗时
        记在 `metrics["elapsed_sec"]` 里（因为那是主要的指标载体），
        导致成本账全部显示 0.0。

        修复：优先用 `cost`，回退到 `metrics["elapsed_sec"]`，
        并标注数据来源。
        """
        exps = self.load_module(module) if module else [
            e for m in {x["module"] for x in self.list()}
            for e in self.load_module(m)
        ]

        self._n_missing_time = 0

        def elapsed(e: Experiment) -> float:
            """从实验记录中提取耗时。

            ## 一个字段名不统一的问题

            各实验脚本用了不同的键名记录耗时：
              - `architecture`    -> `train_sec`
              - `arch-ablation`   -> `elapsed_sec`
              - `scaling`         -> `elapsed_sec`
              - `clean`/`dedup`   -> **未记录**（只记了统计量）

            初版只认 `cost` 与 `elapsed_sec`，导致成本账大量显示 0。

            修复：按优先级尝试多个候选键；
            若都缺失，回退到 `cost.wall_clock_sec`；
            仍缺失则返回 0（并在汇总中标注"未记录"的数量）。
            """
            candidates = (
                "elapsed_sec", "train_sec", "wall_clock_sec", "total_sec",
            )
            for k in candidates:
                if k in e.metrics:
                    return float(e.metrics[k])
            if "wall_clock_sec" in e.cost:
                return float(e.cost["wall_clock_sec"])
            self._n_missing_time += 1
            return 0.0

        def gpu_hours(e: Experiment) -> float:
            if "gpu_hours" in e.cost:
                return float(e.cost["gpu_hours"])
            return float(e.metrics.get("gpu_hours", 0.0))

        total = sum(elapsed(e) for e in exps)
        total_gpu = sum(gpu_hours(e) for e in exps)

        lines = ["成本账", "=" * 70]
        lines.append(f"实验总数      : {len(exps)}")
        lines.append(f"总墙钟时间    : {total/3600:.2f} 小时 "
                     f"({total/60:.1f} 分钟)")
        lines.append(f"总 GPU 时间   : {total_gpu:.2f} GPU 小时")
        lines.append("")
        lines.append("按模块汇总:")
        lines.append(f"{'模块':<24} {'实验数':>7} {'总耗时(分钟)':>13} {'平均(秒)':>11}")
        lines.append("-" * 60)

        by_mod: dict[str, list[Experiment]] = {}
        for e in exps:
            by_mod.setdefault(e.module, []).append(e)

        for mod, items in sorted(by_mod.items(),
                                 key=lambda kv: -sum(elapsed(e) for e in kv[1])):
            t = sum(elapsed(e) for e in items)
            avg = t / len(items) if items else 0
            lines.append(f"{mod:<24} {len(items):>7} {t/60:>13.1f} {avg:>11.1f}")

        lines.append("-" * 60)
        lines.append("")
        if getattr(self, "_n_missing_time", 0):
            lines.append(
                f"注: {self._n_missing_time} 个实验未记录耗时"
                f"（其耗时按 0 计，实际总时间被低估）"
            )
            lines.append("")
        lines.append("耗时最长的 15 个实验:")
        lines.append(f"{'模块/实验':<44} {'耗时(分钟)':>12}")
        lines.append("-" * 60)
        for e in sorted(exps, key=lambda x: -elapsed(x))[:15]:
            label = f"{e.module}/{e.name}"
            lines.append(f"{label:<44} {elapsed(e)/60:>12.2f}")

        return "\n".join(lines)


def main() -> int:
    """命令行查看实验库概况。"""
    import argparse

    ap = argparse.ArgumentParser(description="实验库查看工具")
    ap.add_argument("--module", default=None, help="限定模块")
    ap.add_argument("--metric", default=None, help="生成对照表的指标名")
    ap.add_argument("--report", default="summary",
                    choices=["summary", "negative", "decisions", "cost"],
                    help="生成的报告类型")
    args = ap.parse_args()

    store = ExperimentStore()

    if args.report == "negative":
        print(store.negative_report(args.module))
    elif args.report == "decisions":
        print(store.decision_log(args.module))
    elif args.report == "cost":
        print(store.cost_summary(args.module))
    else:
        if args.metric and args.module:
            print(store.compare(args.module, args.metric))
        else:
            entries = store.list(module=args.module)
            print(f"实验总数: {len(entries)}")
            print("-" * 88)
            for e in entries:
                print(f"  [{e['module']:<10}] {e['name']:<30} {e['status']:<8} "
                      f"{e['created_at']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
