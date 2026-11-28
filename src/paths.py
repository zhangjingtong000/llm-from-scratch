"""项目级路径与常量定义。

所有模块统一从这里取路径，避免散落的硬编码。
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------- 根目录
#
# 默认值从**本文件位置**推导（src/paths.py 的上两级），不再写死盘符。
# 这样 clone 到任何目录、或在别的 cwd 下 `python -m src.cli info`，
# 打印出来的项目根都是真实的仓库根。
# 环境变量 `LLM_ROOT` 仍可覆盖，用于数据放在仓库外的场景。
ROOT = Path(
    os.environ.get("LLM_ROOT") or Path(__file__).resolve().parents[1]
).resolve()

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CLEANED_DIR = DATA_DIR / "cleaned"
TOKENIZED_DIR = DATA_DIR / "tokenized"

SRC_DIR = ROOT / "src"
SCRIPTS_DIR = ROOT / "scripts"
CONFIGS_DIR = ROOT / "configs"
EXPERIMENTS_DIR = ROOT / "experiments"
REPORTS_DIR = ROOT / "reports"
TESTS_DIR = ROOT / "tests"

# ---------------------------------------------------------------- 缓存
# HuggingFace / datasets 的缓存放在工作盘，避免占满 C 盘
HF_CACHE_DIR = ROOT / ".cache" / "huggingface"
HF_DATASETS_CACHE = ROOT / ".cache" / "datasets"

# ---------------------------------------------------------------- 特殊 token
# 从零实现 tokenizer 时使用的保留 token。
# 顺序即 id，改动会破坏已训练的 checkpoint 兼容性。
SPECIAL_TOKENS = [
    "<|pad|>",      # 0
    "<|bos|>",      # 1
    "<|eos|>",      # 2
    "<|unk|>",      # 3
    "<|user|>",     # 4  SFT 对话角色
    "<|assistant|>",# 5
    "<|system|>",   # 6
]

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3

# token 以 uint16 存储，词表上限被此类型限制
MAX_VOCAB_SIZE = 65535


def ensure_dirs() -> None:
    """确保所有工作目录存在。"""
    for d in (
        RAW_DIR, CLEANED_DIR, TOKENIZED_DIR,
        EXPERIMENTS_DIR, REPORTS_DIR,
        HF_CACHE_DIR, HF_DATASETS_CACHE,
    ):
        d.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    ensure_dirs()
    print(f"ROOT = {ROOT}")
    for name in ("RAW_DIR", "CLEANED_DIR", "TOKENIZED_DIR", "EXPERIMENTS_DIR"):
        p = globals()[name]
        print(f"{name:16s} {p}  exists={p.exists()}")
