"""语言建模的评测指标：困惑度 / bits-per-byte。

## 为什么必须引入 bits-per-byte（bpb）

项目的词表大小（`vocab_size=32000`）由一次四档扫描选定，当时的判据是：

  1. **压缩率**（字符/token）：8k=2.870, 16k=3.188, 32k=3.480, 50k=3.638
  2. **embedding 参数量占比**：32k=22.4%, 50k=31.1%

这个判据有一个**从未被验证的隐含假设**：
压缩率高 = 同样文本用更少 token = "更高效"。

但压缩率只是**输入端**的度量，它没有回答真正的问题：

> 同样的原始文本，模型在不同词表下**预测得有多准**？

要回答这个问题，不能用 nats/token（平均交叉熵损失），
因为它**无法跨 tokenizer 比较**：

    词表 8k ：1 token ≈ 2.87 字符 -> 每 token 承载信息少，预测容易，loss 低
    词表 50k：1 token ≈ 3.64 字符 -> 每 token 承载信息多，预测困难，loss 高

大词表的 loss 天然更高、小词表天然更低，**两者数值没有可比性**。
用一个不可比的指标去选词表，无论得出什么结论都不可信。

## bpb 的定义

把「整段原始文本的负对数似然」换算到**字节**这一与分词无关的共同单位：

                  Σ_i -ln p(token_i | token_<i)
    bpb = -------------------------------------------
                 (原始文本的 UTF-8 字节数) × ln 2

含义是「平均每字节需要多少比特才能编码」。四个关键性质：

  1. **跨 tokenizer 可比**：分母是原始字节数，与如何分词无关
  2. **有绝对界**：bpb=0 为完美预测；bpb=8 等价于 256 个字节均匀分布
  3. **是文献标准口径**：GPT-2、The Pile、Chinchilla 系列均以此为报告单位
  4. **可与压缩率换算**：`bpb = (nats/token) / (ln2 × bytes/token)`

性质 4 揭示了词表权衡的真实形态——两边同时变化，方向相反：

    大词表 -> bytes/token 更大（分母大，有利）
           -> 但 nats/token 也更大（分子大，不利）
    小词表 -> bytes/token 更小（不利），nats/token 也更小（有利）

**只有两者的比值（bpb）才是可比较的量，而这个比值只能实验测定。**

## 一个必须区分的口径细节：字节 ≠ 字符

项目此前的"压缩率"用的是 `len(text)`，即 **Python 字符数**。
但 UTF-8 下一个"字符"占 1 字节（ASCII）还是 3 字节（CJK）并不固定，
因此字符口径本身在混合语料上就有偏。

bpb 的分母必须用 `len(text.encode("utf-8"))`，
这是唯一无歧义的文本长度单位。

> 这一点值得单独记入「度量陷阱」清单：
> 用字符数代替字节数不会报错，只会让所有跨语料/跨 tokenizer 的比较悄悄失真。
"""

from __future__ import annotations

import math

# ln(2)：nats（自然对数）与 bits 之间的换算因子
LN2 = math.log(2.0)

# byte-level BPE 的词表上限（uint16 存储），由 paths.MAX_VOCAB_SIZE 约束
_N_BYTE_VALUES = 256


def perplexity(loss_nats: float) -> float:
    """困惑度：交叉熵的指数。

    ppl = exp(H)，H 的单位是 nats/token。

    注意 ppl **只在同一 tokenizer 内部可比**——这是本模块存在的原因。
    """
    return math.exp(loss_nats)


def bits_per_byte_from_sum(total_nats: float, n_bytes: int) -> float:
    """由「负对数似然总和」与「原始字节数」算 bpb（推荐入口）。

    Args:
        total_nats: Σ_i -ln p(token_i | token_<i)，**求和**而非平均
        n_bytes: 对应原始文本的 UTF-8 字节数

    Returns:
        bits/byte。n_bytes=0 时返回 inf 而不是抛异常——
        分母为 0 是"不可计算"，不是"0"。
    """
    if n_bytes <= 0:
        return float("inf")
    return total_nats / (n_bytes * LN2)


def bits_per_byte(mean_loss_nats: float, n_bytes: int, n_tokens: int) -> float:
    """由「平均每 token 损失」「字节数」「token 数」算 bpb。

    与 `bits_per_byte_from_sum` 等价，只是入参形态不同：

        total_nats = mean_loss_nats × n_tokens
    """
    return bits_per_byte_from_sum(mean_loss_nats * n_tokens, n_bytes)


def bytes_per_token(n_bytes: int, n_tokens: int) -> float:
    """每个 token 平均承载多少 UTF-8 字节。

    这是 bpb 与 nats/token 之间的换算桥梁，
    也是"词表越大每 token 承载越多"这一权衡的直接量化。
    """
    if n_tokens <= 0:
        return float("nan")
    return n_bytes / n_tokens


def chars_per_token(n_chars: int, n_tokens: int) -> float:
    """每 token 平均字符数——**项目早期使用的"压缩率"**。

    保留此函数是为了与历史报告口径对齐，
    新结论应使用 `bytes_per_token`。

    对纯 ASCII 文本，两值相等；对中文，字符数约为字节数的 1/3。
    这正是混合语料上字符口径会失真的原因。
    """
    if n_tokens <= 0:
        return float("nan")
    return n_chars / n_tokens


def tokenizer_upper_bound_bpb(vocab_size: int) -> float:
    """bpb 的"完全不会预测"参照值：均匀分布下的每字节比特数。

    模型若把概率均匀铺满整个词表，则每个 token 的 NLL 为 ln(V)，
    于是

        bpb_uniform = nats/token / (ln2 × bytes/token)
                    = ln(V) / (ln2 × bytes/token)

    这个值依赖 bytes/token，因此**不是**固定常数；
    它的用途是给出"当前 tokenizer 下，完全不会预测有多糟"的锚点，
    让 bpb 的绝对值有参照。
    """
    if vocab_size <= 1:
        return float("nan")
    return math.log(vocab_size) / LN2


def random_baseline_bits_per_token(vocab_size: int) -> float:
    """均匀分布下每 token 的期望比特数 = log2(V)。

    这是 token 级熵的上界，与语料无关。
    """
    return math.log2(vocab_size)


def summarize(
    total_nats: float,
    n_tokens: int,
    n_bytes: int,
    n_chars: int,
    vocab_size: int,
) -> dict[str, float]:
    """把一次评估的原始计数汇总成一组标准指标。

    Args:
        total_nats: 负对数似然总和（nats）
        n_tokens: 被评分的预测位置数
        n_bytes: 原始文本 UTF-8 字节数
        n_chars: 原始文本字符数
        vocab_size: 词表大小

    Returns:
        指标字典。含 `bpb`、`ppl`、`nats_per_token`，以及口径对比量
        `bytes_per_token` / `chars_per_token`。
    """
    mean_nats = total_nats / n_tokens if n_tokens else float("nan")
    bpb = bits_per_byte_from_sum(total_nats, n_bytes)
    return {
        "bpb": bpb,
        # token 级指标：只在同一 tokenizer 内部可比
        "ppl": perplexity(mean_nats) if n_tokens else float("nan"),
        "nats_per_token": mean_nats,
        "loss": mean_nats,
        # 口径桥梁
        "bytes_per_token": bytes_per_token(n_bytes, n_tokens),
        "chars_per_token": chars_per_token(n_chars, n_tokens),
        "bits_per_token": mean_nats / LN2 if n_tokens else float("nan"),
        # 原始计数（保留以便复核与再聚合）
        "total_nats": total_nats,
        "n_tokens": float(n_tokens),
        "n_bytes": float(n_bytes),
        "n_chars": float(n_chars),
        "vocab_size": float(vocab_size),
        # 纯 token 级的熵上界，用于判断 ppl 是否接近"完全不会"
        "uniform_bits_per_token": random_baseline_bits_per_token(vocab_size),
    }


def format_report_line(label: str, m: dict[str, float]) -> str:
    """把 `summarize` 的输出格式化成一行对照表条目。"""
    return (
        f"{label:<22} {m['bpb']:>8.4f} {m['ppl']:>10.3f} "
        f"{m['nats_per_token']:>12.4f} {m['bytes_per_token']:>13.4f} "
        f"{m['chars_per_token']:>13.4f}"
    )


REPORT_HEADER = (
    f"{'配置':<22} {'bpb':>8} {'ppl':>10} "
    f"{'nats/token':>12} {'bytes/token':>13} {'chars/token':>13}"
)
