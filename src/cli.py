"""项目统一命令行入口。

## 为什么需要它

在它之前，项目的操作入口散落在三层：

  - `scripts/` 下的一次性实验脚本，每个自带 argparse，参数风格不统一
  - `src/` 下 6 个模块带 `if __name__ == "__main__"`，各写各的
  - 实验记录只能靠 `src/experiment.py` 用 `--report` 查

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

之前这里列过 49 个子命令，其中 40 个转调 `scripts/` 下的一次性实验脚本。
`scripts/` 不在公开仓库里，于是它们全部会在运行时打印
「找不到脚本: scripts/xxx.py」——清单本身在撒谎。公开版因此只保留
**确实能跑** 的 9 条；依赖 `scripts/` 的实验能力在内部仓库里仍可用，
但不在这里列出（原因见 README「测试」一节）。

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

    # ---- 实验库
    "records": ("查看实验库（summary / negative / decisions / cost）", []),
}


def _run_script(rel: str, rest: list[str]) -> int:
    """以子进程方式调用一个脚本（保留它自己的 argparse）。"""
    path = _ROOT / rel
    if not path.exists():
        # 保留后门：内部仓库有 scripts/ 时这里仍会执行；公开版不会列出
        # 依赖它的命令，所以正常路径上走不到这一行。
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


HANDLERS = {
    "info": cmd_info,
    "fetch": cmd_fetch,
    "train": cmd_train,
    "serve": cmd_serve,
    "sft": cmd_sft,
    "dpo": cmd_dpo,
    "rlvr": cmd_rlvr,
    "grpo": cmd_grpo,
    "records": cmd_records,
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
            "  python -m src.cli serve --checkpoint runs/demo/tiny_min.pt\n"
            "  python -m src.cli records --report summary\n"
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
        ("项目体检", ["info"]),
        ("数据", ["fetch"]),
        ("模型", ["train", "serve"]),
        ("后训练", ["sft", "dpo", "rlvr", "grpo"]),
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
    print("用法： python -m src.cli <子命令> [参数...]")
    print("帮助： python -m src.cli <子命令> --help")
    print("说明： 只列出确实随仓库发布、能直接跑的子命令。")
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
