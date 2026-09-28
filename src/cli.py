"""项目统一命令行入口。

## 为什么需要它

在它之前，项目的操作入口散落在三层：

  - `scripts/` 下 **147 个** 一次性脚本，每个自带 argparse，参数风格不统一
  - `src/` 下 6 个模块带 `if __name__ == "__main__"`，各写各的
  - `experiments/` 下的记录只能靠 `src/experiment.py` 用 `--report` 查

结果是**没有一个地方能回答「这个项目能做什么」**。
新人（或三个月后的自己）只能靠翻目录。

## 设计原则

**一、只做分发，不重写逻辑。**
每个子命令都调用已存在的模块函数或脚本，不复制实现。
这样入口与实现永远一致；改实现不必改两处。

**二、子命令按「用户想做什么」命名，而不是按代码结构。**
是 `train` / `generate` / `evaluate` / `audit`，
不是 `pretrain` / `sampling` / `metrics` / `gates`。

**三、没有实现的能力不列出来。**
宁可清单短，也不要一个点了就报错的命令。

用法::

    python -m src.cli                 # 列出全部子命令
    python -m src.cli info            # 项目体检：环境 / 数据 / 模型 / 记录
    python -m src.cli train --help    # 某个子命令的帮助
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent
_ROOT = _SRC.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from paths import (  # noqa: E402
    CLEANED_DIR, EXPERIMENTS_DIR, RAW_DIR, ROOT, TOKENIZED_DIR,
)

# ================================================================ 子命令注册表
#
# 每项：(名称, 一句话说明, 要调用的 argv)。
# argv 里的 "{args}" 会被剩余参数替换，其余走模块自带 argparse。

COMMANDS: dict[str, tuple[str, list[str]]] = {
    # ---- 项目体检
    "info": ("项目体检：环境 / 数据 / 模型 / 实验记录", []),
    "assets": ("规模计数（报告数字的唯一权威来源）", []),

    # ---- 数据
    "fetch": ("下载原始语料", ["src/data/fetch.py"]),
    "clean": ("清洗 + 质量过滤 + 去重（端到端管线）", []),
    "tokenize": ("把清洗后的文本编码为二进制分片", []),

    # ---- 模型
    "train": ("预训练（支持 --config 与完整 resume）", []),
    "generate": ("文本生成（统一推理入口，含 KV cache 校验）", []),
    "evaluate": ("在评测集上算 bpb / perplexity", []),

    # ---- 后训练
    "sft": ("监督微调", []),
    "dpo": ("直接偏好优化", []),
    "rlvr": ("可验证奖励的拒绝采样微调", []),
    "grpo": ("组相对策略优化", []),

    # ---- 验证与审计
    "gates": ("跑静默失效注入实验（量化检出率）", []),
    "audit": ("跑本地 CI 八层", []),
    "acceptance": ("跑验收自查", []),
    "verify": ("跑关键不变量验证（resume / HF 对齐 / 数值 / 评估集）", []),
    "server-check": ("推理服务的自动化验收（启动→探活→并发→校验→关停）", []),
    "passk": ("pass@k 评测：区分「不会」与「采样不到」", []),

    # ---- 互操作
    "export": ("导出为 HuggingFace 格式（safetensors + config.json）", []),
    "serve": ("启动最小推理服务（HTTP，带健康检查与延迟统计）", []),

    # ---- 实验库
    "records": ("查看实验库（summary / negative / decisions / cost）", []),
    "index": ("重建实验记录索引与可追溯性报告", []),
    "completeness": ("审计实验记录的超参完整性（能否重跑）", []),
    "results": ("浏览与对比 experiments/ 下的原始结果文件", []),
}


def _run_script(rel: str, rest: list[str]) -> int:
    """以子进程方式调用一个脚本（保留它自己的 argparse）。"""
    path = _ROOT / rel
    if not path.exists():
        print(f"找不到脚本: {rel}", file=sys.stderr)
        return 2
    return subprocess.call([sys.executable, str(path), *rest])


def _module_main(mod: str, rest: list[str]) -> int:
    """以子进程方式调用 src 下某个模块的 __main__。"""
    return subprocess.call([sys.executable, "-m", mod, *rest],
                           cwd=str(_ROOT))


# ================================================================ info

def cmd_info(rest: list[str]) -> int:
    """项目体检：一次性回答「这个项目现在是什么状态」。

    它刻意**不做分析**，只做清点——分析交给各自的报告。
    这样它可以被频繁调用而不产生副作用。
    """
    ap = argparse.ArgumentParser(prog="cli info", description="项目体检")
    ap.add_argument("--json", action="store_true", help="以 JSON 输出")
    args = ap.parse_args(rest)

    import torch
    from experiment import ExperimentStore

    # ---- 环境
    env = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": (torch.cuda.get_device_name(0)
                   if torch.cuda.is_available() else "cpu"),
        "root": str(ROOT),
    }

    # ---- 数据
    def _size_mb(d: Path, pattern: str = "*") -> float:
        if not d.exists():
            return 0.0
        return sum(p.stat().st_size for p in d.glob(pattern) if p.is_file()) / 1e6

    data = {
        "raw_mb": round(_size_mb(RAW_DIR), 1),
        "cleaned_mb": round(_size_mb(CLEANED_DIR), 1),
        "tokenized_mb": round(_size_mb(TOKENIZED_DIR), 1),
        "cleaned_files": sorted(p.name for p in CLEANED_DIR.glob("*")
                                if p.is_file()) if CLEANED_DIR.exists() else [],
    }

    # ---- 模型
    ckpt_dir = EXPERIMENTS_DIR / "checkpoints"
    ckpts = sorted(ckpt_dir.glob("*.pt")) if ckpt_dir.exists() else []
    models = {
        "n_checkpoints": len(ckpts),
        "total_mb": round(sum(p.stat().st_size for p in ckpts) / 1e6, 1),
        "named": {},
    }
    for name in ("0.1b-official-final", "vb32k", "scale-s30m"):
        p = ckpt_dir / f"{name}.pt"
        if p.exists():
            models["named"][name] = round(p.stat().st_size / 1e6, 1)

    # ---- 实验记录
    try:
        store = ExperimentStore()
        entries = store.list()
    except Exception as exc:  # noqa: BLE001
        entries = []
        print(f"[警告] 实验库读取失败: {exc}", file=sys.stderr)
    records = {"n_records": len(entries)}

    # ---- 配置
    configs = sorted(p.stem for p in (ROOT / "configs").glob("*.json"))

    payload = {
        "env": env,
        "data": data,
        "models": models,
        "records": records,
        "configs": configs,
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print("=" * 78)
    print("项目体检")
    print("=" * 78)
    print("\n[环境]")
    print(f"  Python     {env['python']}")
    print(f"  PyTorch    {env['torch']}")
    print(f"  设备       {env['device']}"
          f"{'' if env['cuda_available'] else '（CUDA 不可用）'}")
    print(f"  项目根     {env['root']}")

    print("\n[数据]")
    print(f"  raw        {data['raw_mb']:>9,.1f} MB")
    print(f"  cleaned    {data['cleaned_mb']:>9,.1f} MB  "
          f"({len(data['cleaned_files'])} 个文件)")
    print(f"  tokenized  {data['tokenized_mb']:>9,.1f} MB")
    for f in data["cleaned_files"]:
        print(f"               - {f}")

    print("\n[模型]")
    print(f"  checkpoint {models['n_checkpoints']} 个，"
          f"合计 {models['total_mb']:,.1f} MB")
    for k, v in models["named"].items():
        print(f"               - {k}  {v} MB")

    print("\n[实验记录]")
    print(f"  记录数     {records['n_records']}")

    print("\n[配置]")
    print(f"  configs/   {len(configs)} 个")
    for c in configs:
        print(f"               - {c}.json")

    print("\n" + "=" * 78)
    print("下一步：`python -m src.cli --help` 查看全部子命令")
    print("=" * 78)
    return 0


def cmd_assets(rest: list[str]) -> int:
    return _run_script("scripts/count_project_assets.py", rest)


def cmd_clean(rest: list[str]) -> int:
    return _run_script("scripts/run_pipeline.py", rest)


def cmd_tokenize(rest: list[str]) -> int:
    return _run_script("scripts/run_tokenize.py", rest)


def cmd_train(rest: list[str]) -> int:
    return _module_main("src.train.pretrain", rest)


def cmd_generate(rest: list[str]) -> int:
    return _run_script("scripts/generate.py", rest)


def cmd_evaluate(rest: list[str]) -> int:
    return _run_script("scripts/measure_bpb.py", rest)


def cmd_sft(rest: list[str]) -> int:
    return _module_main("src.posttrain.sft", rest)


def cmd_dpo(rest: list[str]) -> int:
    return _module_main("src.posttrain.dpo", rest)


def cmd_rlvr(rest: list[str]) -> int:
    return _module_main("src.posttrain.rlvr", rest)


def cmd_grpo(rest: list[str]) -> int:
    return _module_main("src.posttrain.grpo", rest)


def cmd_gates(rest: list[str]) -> int:
    return _run_script("scripts/run_injection_experiment.py", rest)


def cmd_audit(rest: list[str]) -> int:
    return _run_script("scripts/ci_local.py", rest)


def cmd_acceptance(rest: list[str]) -> int:
    return _run_script("scripts/acceptance_check.py", rest)


def cmd_verify(rest: list[str]) -> int:
    """跑一组关键不变量验证。

    这些验证各自独立、都带阴性对照，且都在几十秒内完成：
      - resume 完整性（完整续训 vs 连续训练）
      - HF Llama 数值对齐
      - 评估集独立性
    """
    ap = argparse.ArgumentParser(prog="cli verify", description="不变量验证")
    ap.add_argument("which", nargs="?", default="all",
                    choices=["all", "resume", "alignment", "holdout",
                             "prefix", "granularity"])
    args = ap.parse_args(rest)

    table = {
        "resume": "scripts/verify_resume.py",
        "alignment": "scripts/verify_hf_alignment.py",
        "holdout": "scripts/check_eval_overlap.py",
        "prefix": "scripts/check_tokenizer_prefix.py",
        "granularity": "scripts/measure_granularity_bpb.py",
    }
    which = list(table) if args.which == "all" else [args.which]

    rc_all = 0
    for k in which:
        print(f"\n{'=' * 78}\n[{k}] {table[k]}\n{'=' * 78}")
        rc = _run_script(table[k], [])
        rc_all = rc_all or rc
    return rc_all


def cmd_records(rest: list[str]) -> int:
    return _run_script("src/experiment.py", rest)


def cmd_server_check(rest: list[str]) -> int:
    return _run_script("scripts/verify_server.py", rest)


def cmd_passk(rest: list[str]) -> int:
    return _run_script("scripts/run_pass_at_k.py", rest)


def cmd_export(rest: list[str]) -> int:
    return _run_script("scripts/export_hf.py", rest)


def cmd_serve(rest: list[str]) -> int:
    return _module_main("src.serve", rest)


def cmd_results(rest: list[str]) -> int:
    return _run_script("scripts/explore_results.py", rest)


def cmd_completeness(rest: list[str]) -> int:
    return _run_script("scripts/audit_record_completeness.py", rest)


def cmd_index(rest: list[str]) -> int:
    rc = _run_script("scripts/build_experiment_index.py", rest)
    rc |= _run_script("scripts/build_decision_log.py", [])
    return rc


HANDLERS = {
    "info": cmd_info,
    "assets": cmd_assets,
    "clean": cmd_clean,
    "tokenize": cmd_tokenize,
    "train": cmd_train,
    "generate": cmd_generate,
    "evaluate": cmd_evaluate,
    "sft": cmd_sft,
    "dpo": cmd_dpo,
    "rlvr": cmd_rlvr,
    "grpo": cmd_grpo,
    "gates": cmd_gates,
    "audit": cmd_audit,
    "acceptance": cmd_acceptance,
    "verify": cmd_verify,
    "records": cmd_records,
    "index": cmd_index,
    "completeness": cmd_completeness,
    "results": cmd_results,
    "passk": cmd_passk,
    "server-check": cmd_server_check,
    "export": cmd_export,
    "serve": cmd_serve,
}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="项目统一命令行入口",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  python -m src.cli info\n"
            "  python -m src.cli train --config configs/pretrain_0.1b.json\n"
            "  python -m src.cli generate --checkpoint ... --prompt '...'\n"
            "  python -m src.cli audit\n"
        ),
    )
    ap.add_argument("command", nargs="?", help="子命令；省略则列出全部")
    ap.add_argument("rest", nargs=argparse.REMAINDER,
                    help="透传给子命令的参数")
    return ap


def print_catalog() -> None:
    print("=" * 78)
    print("项目命令行入口")
    print("=" * 78)
    groups: list[tuple[str, list[str]]] = [
        ("项目体检", ["info", "assets"]),
        ("数据", ["fetch", "clean", "tokenize"]),
        ("模型", ["train", "generate", "evaluate"]),
        ("后训练", ["sft", "dpo", "rlvr", "grpo"]),
        ("验证与审计", ["gates", "audit", "acceptance", "verify",
                      "passk", "server-check"]),
        ("互操作", ["export", "serve"]),
        ("实验库", ["records", "index", "completeness", "results"]),
    ]
    for title, keys in groups:
        print(f"\n[{title}]")
        for k in keys:
            if k not in COMMANDS:
                continue
            desc = COMMANDS[k][0]
            print(f"  {k:<12} {desc}")
    print("\n" + "-" * 78)
    print("用法： python -m src.cli <子命令> [参数...]")
    print("帮助： python -m src.cli <子命令> --help")
    print("=" * 78)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help", "help"):
        print_catalog()
        return 0

    cmd, rest = argv[0], argv[1:]
    if cmd not in HANDLERS:
        print(f"未知子命令: {cmd}\n", file=sys.stderr)
        print_catalog()
        return 2

    try:
        return HANDLERS[cmd](rest)
    except KeyboardInterrupt:
        print("\n[中断]", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
