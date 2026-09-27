"""实验配置的加载、合并与指纹。

## 为什么引入配置文件

项目的实验参数此前**全部**通过 argparse 传递。这带来两个具体问题：

1. **配置只存在于命令历史里。** 要复现一次实验，必须找到当时的命令行。
   项目里一直有一个 `configs/` 空目录，验收标准也写着
   「`configs/` 下的实验配置」——但它从来没被填过。

2. **无法在启动前做语义校验。** argparse 会拒绝拼错的参数名，
   但抓不住**语义错误**：例如 `vocab_size` 与 `tokenizer` 不匹配
   （这正是静默失效 SF-21）、`max_seq_len` 小于 `seq_len`、
   `micro_batch × accum × seq` 与目标 token 预算不符。

## 最小实现

不引入新依赖（PyYAML 不在依赖清单里），用 JSON：

    from config import load_config, apply_overrides, config_fingerprint

    cfg = load_config("configs/pretrain_0.1b.json")
    cfg = apply_overrides(cfg, ["lr=1e-3", "max_steps=200"])
    fp = config_fingerprint(cfg)          # 记进实验记录，用于溯源

## 配置指纹

`config_fingerprint` 对**规范化后**的配置算哈希。用途是回答
「这两次实验用的是不是同一组配置」——比逐字段比对可靠，
也比"看命令行"可审计。指纹相同的配置在任何机器上都应产出可比的实验。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from paths import CONFIGS_DIR, ROOT


def load_config(path: str | Path) -> dict[str, Any]:
    """读取 JSON 配置文件。相对路径按项目根目录解析。"""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
        if not p.exists():
            p = CONFIGS_DIR / Path(path).name
    if not p.exists():
        raise FileNotFoundError(f"配置文件不存在: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"配置文件顶层必须是对象: {p}")
    return data


def save_config(cfg: dict[str, Any], path: str | Path) -> Path:
    """把配置写回 JSON（用于固化某次实验的实际参数）。"""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2, sort_keys=True),
                 encoding="utf-8")
    return p


def _coerce(text: str) -> Any:
    """把命令行字符串转成合适的 Python 类型。

    先尝试 JSON 解析（能覆盖 int / float / bool / null / 列表 / 对象），
    失败则当作字符串。
    """
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return text


def apply_overrides(cfg: dict[str, Any],
                    overrides: list[str]) -> dict[str, Any]:
    """应用形如 ``key=value`` 的命令行覆盖。

    支持点号路径写入嵌套字段：``model.d_model=256``。
    不存在的顶层键会被**拒绝**——静默地新增一个拼错的键，
    等价于「配置没生效」，而这正是本项目反复记录的失效形态。
    """
    out = json.loads(json.dumps(cfg))   # 深拷贝，避免调用方被意外修改
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"覆盖项格式应为 key=value，收到: {item!r}")
        key, _, raw = item.partition("=")
        key = key.strip()
        parts = key.split(".")
        node = out
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                raise KeyError(
                    f"覆盖项 {item!r} 指向不存在的嵌套键 "
                    f"{'.'.join(parts[:-1])!r}"
                )
            node = node[part]
        leaf = parts[-1]
        if leaf not in node:
            raise KeyError(
                f"覆盖项 {item!r} 的键 {key!r} 不在配置中——"
                f"拒绝静默新增字段（那等同于配置没生效）"
            )
        node[leaf] = _coerce(raw)
    return out


def config_fingerprint(cfg: dict[str, Any]) -> str:
    """对规范化后的配置算短哈希，用于溯源与去重。"""
    canonical = json.dumps(cfg, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"))
    return hashlib.blake2b(canonical.encode("utf-8"), digest_size=8).hexdigest()


def validate_pretrain_config(cfg: dict[str, Any]) -> list[str]:
    """在启动训练**之前**检查配置的语义一致性。

    返回问题列表（空表示通过）。这些都是「不检查就会静默出错」的项：

      - 词表大小与分词器不匹配（SF-21：bpb 虚高 39% 且不报错）
      - `seq_len` 超过 `max_seq_len`（位置编码外推，指标变差但无异常）
      - token 预算与批配置不符（每个词表实际训练的 token 数不同，
        破坏「等算力」这一受控条件）
    """
    problems: list[str] = []

    model = cfg.get("model", {}) or {}
    vocab = model.get("vocab_size")
    tok_vocab = cfg.get("tokenizer_vocab_size")
    if vocab is not None and tok_vocab is not None and int(vocab) != int(tok_vocab):
        problems.append(
            f"model.vocab_size={vocab} 与 tokenizer_vocab_size={tok_vocab} "
            f"不一致——所有 id 仍然合法，但指标会系统性变差且不报错"
        )

    seq_len = cfg.get("seq_len")
    max_seq = model.get("max_seq_len")
    if seq_len is not None and max_seq is not None and int(seq_len) > int(max_seq):
        problems.append(
            f"seq_len={seq_len} 超过 model.max_seq_len={max_seq}——"
            f"位置编码处于外推区间"
        )

    mb = cfg.get("micro_batch_size")
    ga = cfg.get("grad_accum_steps")
    steps = cfg.get("max_steps")
    budget = cfg.get("token_budget")
    if all(v is not None for v in (mb, ga, seq_len, steps, budget)):
        actual = int(mb) * int(ga) * int(seq_len) * int(steps)
        if actual != int(budget):
            problems.append(
                f"批配置产出的总 token {actual:,} ≠ 声明的 token_budget "
                f"{int(budget):,}——实际训练量会与预期不符"
            )

    return problems
