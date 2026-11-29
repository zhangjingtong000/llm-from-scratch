"""项目统一命令行入口。

## 为什么需要它

在它之前，项目的操作入口散落在两层：

  - `src/` 下多个模块带 `if __name__ == "__main__"`，各写各的 argparse
  - 实验记录只能靠 `src/experiment.py` 用 `--report` 查

结果是**没有一个地方能回答「这个项目能做什么」**。
新人（或三个月后的自己）只能靠翻目录。

## 设计原则

**一、只做分发，不重写逻辑。**
每个子命令都调用已存在的模块 `main()`，不复制实现。
这样入口与实现永远一致；改实现不必改两处。

**二、子命令按「用户想做什么」命名，而不是按代码结构。**
是 `train` / `serve` / `audit`，不是 `pretrain` / `http_server` / `gates`。

**三、没有实现的能力不列出来。**
宁可清单短，也不要一个点了就报错的命令。
`COMMANDS` 里的每一条目标都在 `src/` 下，`llm <子命令> --help` 都能返回。

用法::

    llm                               # 列出全部子命令
    llm info                          # 项目体检：环境 / 数据 / 模型 / 记录
    llm train --help                  # 某个子命令的帮助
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
#
# 这里每一项的目标都已随仓库发布（src/ 下的模块或脚本），
# 且 `python -m src.cli <子命令> --help` 都能正常返回。

COMMANDS: dict[str, tuple[str, list[str]]] = {
    # ---- 项目体检
    "info": ("项目体检：环境 / 数据 / 模型 / 实验记录", []),

    # ---- 数据
    "fetch": ("下载原始语料", ["src/data/fetch.py"]),

    # ---- 模型
    "train": ("预训练（支持 --config 与完整 resume）", []),
    "serve": ("启动最小推理服务（HTTP，带健康检查与延迟统计）", []),

    # ---- 后训练
    "sft": ("监督微调", []),
    "dpo": ("直接偏好优化", []),
    "rlvr": ("可验证奖励的拒绝采样微调", []),
    "grpo": ("组相对策略优化", []),

    # ---- 实验与研究能力
    "audit": ("静默失效注入实验：gate 检出率 / 假警报率 / 唯一捕获数", []),
    "agent": ("可验证环境 + Agent harness（工具调用 / 轨迹 / self-judge）", []),
    "scaling": ("Scaling Law 拟合、外推验证与最优算力分配", []),

    # ---- 实验库
    "records": ("查看实验库（summary / negative / decisions / cost）", []),
}


def _run_script(rel: str, rest: list[str]) -> int:
    """以子进程方式调用一个脚本（保留它自己的 argparse）。"""
    path = _ROOT / rel
    if not path.exists():
        # 正常安装下走不到这里：注册表里每一项都随仓库发布。
        # 这里**不静默跳过**——入口缺失必须表现为非零退出码，
        # 否则「命令跑完了但什么都没做」就是一次静默失效。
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
        # 列出**实际存在**的 checkpoint，而不是写死几个名字。
        # 硬编码开发期文件名有两个问题：换一次实验就过时；而且那些名字属于
        # 内部命名语境，对应的产物并不随仓库发布，写死等于指向不存在的东西。
        "named": {
            p.stem: round(p.stat().st_size / 1e6, 1)
            for p in sorted(ckpts, key=lambda p: p.stat().st_size,
                            reverse=True)[:8]
        },
    }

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


# ================================================================ 分发

def cmd_fetch(rest: list[str]) -> int:
    return _run_script("src/data/fetch.py", rest)


def cmd_train(rest: list[str]) -> int:
    return _module_main("src.train.pretrain", rest)


def cmd_sft(rest: list[str]) -> int:
    return _module_main("src.posttrain.sft", rest)


def cmd_dpo(rest: list[str]) -> int:
    return _module_main("src.posttrain.dpo", rest)


def cmd_rlvr(rest: list[str]) -> int:
    return _module_main("src.posttrain.rlvr", rest)


def cmd_grpo(rest: list[str]) -> int:
    return _module_main("src.posttrain.grpo", rest)


def cmd_serve(rest: list[str]) -> int:
    return _module_main("src.serve", rest)


def cmd_records(rest: list[str]) -> int:
    return _run_script("src/experiment.py", rest)


def cmd_audit(rest: list[str]) -> int:
    return _run_script("src/run_injection_experiment.py", rest)


def cmd_agent(rest: list[str]) -> int:
    return _run_script("src/agent/env.py", rest)


def cmd_scaling(rest: list[str]) -> int:
    return _run_script("src/train/scaling.py", rest)


HANDLERS = {
    "info": cmd_info,
    "fetch": cmd_fetch,
    "train": cmd_train,
    "serve": cmd_serve,
    "sft": cmd_sft,
    "dpo": cmd_dpo,
    "rlvr": cmd_rlvr,
    "grpo": cmd_grpo,
    "audit": cmd_audit,
    "agent": cmd_agent,
    "scaling": cmd_scaling,
    "records": cmd_records,
}


# 示例与 README「快速开始」保持同一口径：`<...>` 是需要替换的占位符，
# 其余命令在发布前都实跑过（`llm info` / `audit` / `agent` / `scaling` /
# `records` 与「prepare_corpus → train」两步冒烟）。`llm train` 以前写死
# `--vocab-size 512`，而演示语料的 tokenizer 实际词表是 1,011
# （`--vocab-size 2048` 只是 BPE 目标上限，短语料达不到），于是第一步
# embedding 就 IndexError。现在训练侧读 tokenizer.json 的实际值，
# 与 `tools/train_min.sh` 一致。data/ 不入库，`--data-dir` 前要先跑
# `tools/prepare_corpus.py` 造出 data/demo。
EXAMPLES: list[str] = [
    "llm info                                  # 项目体检",
    "llm audit                                 # 静默失效注入：检出率 / 假警报率",
    "llm agent --tasks 2                       # dry-run：打印可验证任务套件",
    "llm scaling --demo                        # 校准拟合器（合成数据）",
    "llm records --report summary              # 实验库汇总",
    "python tools/prepare_corpus.py --input <你的语料.txt> --out-dir data/demo \\",
    "    --prefix train --tokenizer data/demo/tokenizer.json --vocab-size 2048",
    "# 模型词表必须等于 tokenizer.json 的实际值（tiny 实测量的词表是 1,011）：",
    "llm train --data-dir data/demo --preset tiny \\",
    "    --vocab-size <tokenizer 实际词表> --seq-len 64 --max-steps 2 --device cpu",
    "",
    "用 --config 时，配置里的训练超参作为默认值生效，",
    "命令行显式给出的同名参数仍然优先：",
    "llm train --config configs/pretrain_0.1b.json --data-dir <tokenized 目录>",
    "（configs/ 里的 data_dir 指向开发期语料，未随仓库发布；",
    "  完整三步见 README「快速开始」）",
]


def print_catalog() -> None:
    print("=" * 78)
    print("项目命令行入口")
    print("=" * 78)
    groups: list[tuple[str, list[str]]] = [
        ("项目体检", ["info"]),
        ("数据", ["fetch"]),
        ("模型", ["train", "serve"]),
        ("后训练", ["sft", "dpo", "rlvr", "grpo"]),
        ("实验与研究", ["audit", "agent", "scaling"]),
        ("实验库", ["records"]),
    ]
    for title, keys in groups:
        print(f"\n[{title}]")
        for k in keys:
            if k not in COMMANDS:
                continue
            desc = COMMANDS[k][0]
            print(f"  {k:<12} {desc}")
    print("\n" + "-" * 78)
    print("用法： llm <子命令> [参数...]")
    print("帮助： llm <子命令> --help")
    print("说明： 只列出确实随仓库发布、能直接跑的子命令。")
    print("\n[示例]")
    for line in EXAMPLES:
        print(f"  {line}" if line else "")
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
