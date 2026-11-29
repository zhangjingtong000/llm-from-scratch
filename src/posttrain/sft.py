"""监督微调（SFT）。

## 目标

在同一基座上做 SFT，为后续的 DPO / RLVR 对照实验提供起点。

## 数据格式

采用对话格式，用特殊 token 标记角色：

```
<|system|>You are a helpful assistant.<|user|>问题<|assistant|>回答<|eos|>
```

**关键：只对 assistant 部分计算损失**。
这是 SFT 的标准做法——若对 user 部分也算损失，
模型会学到"预测用户提问"，偏离目标。

实现方式：把非 assistant 部分的 label 设为 -100（ignore_index）。

## 对照实验设计

SFT 环节的决策点：

  1. **训练范围**：全参数 vs LoRA
     - 全参数：效果好但显存需求高
     - LoRA：显存友好，但可能欠拟合

  2. **数据量**：不同规模的效果曲线
  3. **学习率**：SFT 通常用比预训练更小的学习率
  4. **训练轮数**：过拟合风险

本模块实现前两项的对照。

## 关于数据的说明

本项目没有现成的指令数据集，因此提供两种数据来源：

  1. **合成指令数据**：从预训练语料构造（如"续写"、"总结"任务）
  2. **公开数据集**：如 Alpaca 格式数据

考虑到本项目的模型规模（0.1B），公开指令数据集的效果会很有限，
因此主要用**合成数据验证流程**，并在报告中如实说明这一限制。
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from model.transformer import Transformer  # noqa: E402
from tokenizer.bpe import BPETokenizer  # noqa: E402


# ================================================================ 数据
@dataclass
class SFTExample:
    """一条 SFT 样本。"""

    system: str = ""
    user: str = ""
    assistant: str = ""

    def to_dict(self) -> dict:
        return {"system": self.system, "user": self.user,
                "assistant": self.assistant}


def format_conversation(tok: BPETokenizer, ex: SFTExample) -> tuple[list[int], list[int]]:
    """把对话格式化为 token 序列与标签。

    Returns:
        (input_ids, labels)
        labels 中非 assistant 部分为 -100（不计算损失）

    ## 掩码逻辑（关键）

    对话被编码为：
        <|system|> S <|user|> U <|assistant|> A <|eos|>
                  ^^^^^^^^^^^^^^^^^^^^^^^^  ^^^^^^^^^^^
                  这部分 label 设为 -100      这部分计算损失

    只对 A 与 <|eos|> 计算损失，让模型学会"生成回答并结束"。
    """
    special = tok.special_to_id
    ids: list[int] = []
    labels: list[int] = []

    # ---- system（不算损失）
    if ex.system:
        seg = [special["<|system|>"]] + tok.encode(ex.system)
        ids.extend(seg)
        labels.extend([-100] * len(seg))

    # ---- user（不算损失）
    if ex.user:
        seg = [special["<|user|>"]] + tok.encode(ex.user)
        ids.extend(seg)
        labels.extend([-100] * len(seg))

    # ---- assistant（计算损失）
    if ex.assistant:
        seg = [special["<|assistant|>"]] + tok.encode(ex.assistant)
        # <|assistant|> 本身不计算损失（它是输入的一部分）
        ids.extend(seg)
        labels.extend([-100] + tok.encode(ex.assistant))

        # EOS 计算损失（让模型学会结束）
        ids.append(special["<|eos|>"])
        labels.append(special["<|eos|>"])

    return ids, labels


class SFTDataset:
    """SFT 数据集，产出定长序列。

    ## 关键约定：目标必须右移一位

    `Transformer.forward` 的损失是 ``cross_entropy(logits[i], targets[i])``，
    而 ``logits[j]`` 表示「给定 x[0..j]，预测下一个 token」。
    因此 **``targets[j]`` 必须等于 ``x[j+1]``**，也就是调用方负责右移。

    `TokenDataset.get_batch` 遵守了这个约定（``ys[i] = buf[1:seq_len+1]``），
    所以预训练是正确的。本类**曾经漏掉这一步**，后果是：

      - 位置 j 的损失目标变成 ``x[j]`` 本身，而因果 mask 下
        ``logits[j]`` 能看到输入 ``x[j]`` —— 于是「复制当前输入 token」
        成为平凡最优解，训练损失迅速降到 0；
      - 真正该被训练的第一个生成位置（``<|assistant|>`` 处的 label 是 -100）
        **从未被训练**；
      - 推理时输出退化为**同一个 token 的无限重复**
        （实测 ``sft-decladd.pt`` 输出 ``'333333333333'``，
        未右移损失 0.000001、复制率 100%，见
        docs/design-notes.md §7）。

    教训：这类「静默正确但语义错误」的目标对齐问题不会让任何断言失败，
    只会让损失曲线看起来完美。它必须靠**显式的形状/语义测试**来防住
    （见 ``tests/test_target_shift.py``）。
    """

    def __init__(
        self,
        examples: list[SFTExample],
        tok: BPETokenizer,
        max_len: int = 512,
        pad_id: int = 0,
    ) -> None:
        self.max_len = max_len
        self.pad_id = pad_id
        self.samples: list[tuple[list[int], list[int]]] = []

        n_truncated = 0
        for ex in examples:
            ids, labels = format_conversation(tok, ex)
            if len(ids) > max_len:
                # 截断：保留末尾（assistant 回答优先保留）
                ids = ids[-max_len:]
                labels = labels[-max_len:]
                n_truncated += 1
            if not any(l != -100 for l in labels):
                # 没有任何可学习的 token，跳过
                continue
            self.samples.append((ids, labels))

        self.n_truncated = n_truncated

    def __len__(self) -> int:
        return len(self.samples)

    def get_batch(
        self,
        batch_size: int,
        device: torch.device,
        rng: np.random.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """取一个 batch（padding 到 batch 内最长）。"""
        idx = rng.integers(0, len(self.samples), size=batch_size)
        batch = [self.samples[i] for i in idx]

        max_len = max(len(ids) for ids, _ in batch)
        # 对齐到 8 的倍数（有助于 kernel 效率）
        max_len = ((max_len + 7) // 8) * 8

        x = np.full((batch_size, max_len), self.pad_id, dtype=np.int64)
        y = np.full((batch_size, max_len), -100, dtype=np.int64)

        for i, (ids, labels) in enumerate(batch):
            n = len(ids)
            x[i, :n] = ids
            # ---- 目标右移一位：targets[j] 必须是 x[j+1]
            # 于是 logits[j]（= 给定 x[0..j] 预测下一个）对齐 labels[j+1]。
            # 注意 labels 与 ids 在 assistant 区域取值相同，
            # 所以「不移位」不会报错，只会让模型学会复制输入。
            y[i, :n - 1] = labels[1:n]
            # y[i, n-1] 保持 -100：最后一位没有「下一个 token」可预测

        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def make_synthetic_sft_data(
    n: int = 2000,
    seed: int = 42,
    diverse: bool = True,
    corpus_path: str | Path | None = None,
) -> list[SFTExample]:
    """构造合成 SFT 数据。

    ## 为什么用合成数据

    本项目的模型规模（0.1B）在真实指令数据集上效果会很有限。
    用合成数据的目的是**验证 SFT 流程与对照实验框架**，
    而非追求最终效果。

    ## 一次重要的修正：数据多样性

    初版合成数据只用了固定的 5 条"知识"模板，导致：

      - 2000 条样本中**只有 20 个唯一问题、5 个唯一答案**
      - 验证损失降到 **0.000597**（纯记忆）
      - 但生成退化为 **无限重复 `the the the...`**

    这是"验证损失与生成质量完全脱节"的典型案例：
    数据同质时交叉熵可以接近 0，但模型学到的只是
    "复现 5 个固定串"，而非"回答问题"。

    ## 修正后的设计

    `diverse=True` 时：
      1. **从预训练语料抽取真实句子**作为回答（若提供 corpus_path）
      2. **组合式问题生成**：多种问法 × 多种话题
      3. **格式变体**：同一内容多种表述

    这样才有多样性，SFT 才能学到"遵循指令"而非"背诵答案"。
    """
    rng = np.random.RandomState(seed)

    if diverse:
        return _make_diverse_sft_data(n, rng, corpus_path)

    # ---- 旧版（保留用于对照实验）
    topics = [
        ("machine learning", "Machine learning is a field of study that "
         "gives computers the ability to learn without being explicitly programmed."),
        ("neural networks", "Neural networks are computing systems inspired by "
         "the biological neural networks that constitute animal brains."),
        ("gradient descent", "Gradient descent is an optimization algorithm "
         "used to minimize a function by iteratively moving toward steepest descent."),
        ("transformers", "Transformers are a neural network architecture based "
         "on self-attention mechanisms, introduced in 'Attention Is All You Need'."),
        ("tokenization", "Tokenization is the process of breaking text into "
         "smaller units called tokens, which are the basic units for language models."),
    ]

    task_templates = [
        ("Explain the concept of {topic}.", "{answer}"),
        ("What is {topic}?", "{answer}"),
        ("Summarize the following: {topic} is an important concept.", "{answer}"),
        ("Write a short paragraph about {topic}.", "{answer}"),
    ]

    examples: list[SFTExample] = []
    for i in range(n):
        topic, answer = topics[i % len(topics)]
        q_tmpl, a_tmpl = task_templates[i % len(task_templates)]
        examples.append(SFTExample(
            system="You are a helpful assistant.",
            user=q_tmpl.format(topic=topic),
            assistant=a_tmpl.format(answer=answer),
        ))

    perm = rng.permutation(len(examples))
    return [examples[i] for i in perm]


def make_transform_sft_data(
    n: int = 2000,
    seed: int = 42,
    task_types: list[str] | None = None,
) -> list[SFTExample]:
    """构造"变换型" SFT 数据（推荐使用）。

    ## 为什么需要这个函数（一次重要的设计修正）

    初版 SFT 数据的构造方式是"内容同时出现在 prompt 和 answer 中"，
    且 answer 几乎是 prompt 内容的复制。实测后果：

      1. 模型学到"复读"而非"理解"
      2. 在 SFT 数据分布外的输入上**坍缩为常数输出**
         （无论输入什么都输出 `Heterocycling Heterocycling...`）
      3. RLVR 的采样正样本率 **0/90 = 0.0%**
      4. **数字占比 0%**——算术任务的答案必然是数字，
         这说明模型根本没进入"回答问题"模式

    **核心教训**：**"做了 SFT"不等于"获得了任务能力"。**
    SFT 数据必须包含**实质变换**（输入 → 变换 → 输出），
    而非输入的复制。

    ## 本函数的任务设计

    任务类型与 RLVR 的可验证任务**同构**（这是关键）：

    | 类型 | Prompt | Answer | 变换 |
    | --- | --- | --- | --- |
    | copy | `Repeat: alpha echo` | `alpha echo` | 去前缀 |
    | sort | `Sort: 5 4 18 3` | `3 4 5 18` | 重排序 |
    | arithmetic | `What is 3 + 4?` | `7` | 计算 |
    | extract | `First word of: red green blue` | `red` | 选择 |
    | count | `How many items: a b c d` | `4` | 计数 |
    | reverse | `Reverse: one two three` | `three two one` | 倒序 |

    **与 RLVR 任务对齐的好处**：SFT 学到的格式与能力可直接支撑 RLVR，
    避免"任务不对齐"导致 SFT 帮不上 RLVR。
    """
    rng = np.random.RandomState(seed)

    if task_types is None:
        task_types = ["copy", "sort", "arithmetic", "extract", "count",
                      "reverse"]

    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot",
             "golf", "hotel", "india", "juliet", "kilo", "lima", "mike",
             "november", "oscar", "papa", "quebec", "romeo", "sierra",
             "tango", "uniform", "victor", "whiskey", "xray", "yankee",
             "zulu", "red", "green", "blue", "cat", "dog", "bird", "tree"]

    examples: list[SFTExample] = []
    per_type = max(1, n // len(task_types))

    for tt in task_types:
        for _ in range(per_type):
            if tt == "copy":
                seq = [words[rng.randint(len(words))]
                       for _ in range(rng.randint(2, 5))]
                s = " ".join(seq)
                prompt, answer = f"Repeat: {s}", s

            elif tt == "sort":
                nums = [rng.randint(1, 30) for _ in range(rng.randint(3, 6))]
                prompt = f"Sort: {' '.join(map(str, nums))}"
                answer = " ".join(map(str, sorted(nums)))

            elif tt == "arithmetic":
                op = rng.choice(["+", "-", "*"])
                if op == "+":
                    a, b = rng.randint(1, 50), rng.randint(1, 50)
                    ans = a + b
                elif op == "-":
                    a, b = rng.randint(1, 50), rng.randint(1, 50)
                    ans = a - b
                else:
                    a, b = rng.randint(2, 12), rng.randint(2, 12)
                    ans = a * b
                prompt, answer = f"What is {a} {op} {b}?", str(ans)

            elif tt == "extract":
                seq = [words[rng.randint(len(words))]
                       for _ in range(rng.randint(3, 6))]
                idx = rng.randint(len(seq))
                which = ["First", "Last"][rng.randint(2)]
                prompt = f"{which} word of: {' '.join(seq)}"
                answer = seq[0] if which == "First" else seq[-1]

            elif tt == "count":
                seq = [words[rng.randint(len(words))]
                       for _ in range(rng.randint(3, 8))]
                prompt = f"How many items: {' '.join(seq)}"
                answer = str(len(seq))

            elif tt == "reverse":
                seq = [words[rng.randint(len(words))]
                       for _ in range(rng.randint(3, 5))]
                prompt = f"Reverse: {' '.join(seq)}"
                answer = " ".join(reversed(seq))

            else:
                continue

            examples.append(SFTExample(
                system="You are a helpful assistant.",
                user=prompt,
                assistant=answer,
            ))

    perm = rng.permutation(len(examples))
    return [examples[i] for i in perm]


def _spaced(n: int) -> str:
    """把整数逐位用空格分隔，使「位」在 token 级可见。

    ## 为什么需要这个（一个表示层的根本限制）

    BPE 词表把多位数编码为**单个 token**。实测：

        tok.encode('27')       -> [1737]                    （1 个 token）
        tok.encode('35')       -> [2057]
        tok.encode('27 + 8 =') -> ['27', ' +', ' 8', ' =']

    因此 `27 + 8` 对模型只是「token 1737 加 token 63」，
    而「7+8=15，写 5 进 1」这一步在 token 级**完全不可见** ——
    模型只能学 token→token 的查表映射，无法做位对齐。

    这解释了此前观测到的多个反常现象：
      - 「难度维度是数值范围而非进位结构」—— 进位在 token 级不存在；
      - 「a≥20 时只处理个位」（`27 + 8` → `'15'`）—— 只在匹配高频数字 token；
      - 「把 L2 混进来会打掉 L0」—— **数字 token 竞争同一个 softmax**。

    改为逐位空格分隔后：

        tok.encode('2 7 + 8 =') -> ['2', ' 7', ' +', ' 8', ' =']

    位结构重新可见，模型才有可能学到「进位」这一操作。

    相关文献：`Positional Description Matters for Transformers Arithmetic`
    （arXiv 2311.14737，124M）用补零 + 逆序输出把加法从 10 位外推到 12 位，
    并明确指出「仅在训练集里多放小数字**不足以**泛化到大数字」。
    """
    return " ".join(str(int(n)))


def make_decl_add_sft_data(
    n: int = 8000,
    seed: int = 42,
    max_operand: int = 9,
    digit_sep: bool = False,
    max_operand_b: int | None = None,
) -> list[SFTExample]:
    """构造"声明式加法 → 答案 + EOS"的 SFT 数据。

    ## 为什么需要这个（一个关键发现的直接应用）

    实测发现模型 RLVR 失败的真实原因**不是不知道答案**，而是
    **从不停止**：

      - 声明式 prompt ``1 + 0 =`` 下，答案 token ``'1'`` 的概率达
        **0.5252（排名第 1）** —— 能力存在
      - 但 EOS 的概率只有 **0.00001（排名 8758）** —— 从不停止
      - 因此 ``strict_exact``（整个输出等于答案）= **0%**
      - 因此奖励全为 0 → GRPO 组内方差为 0 → **梯度恒为零**

    **根因是模式不匹配**：预训练数据中 EOS 每 1228 token 才出现一次
    （文档分隔），而任务期望"1~2 个 token 后就 EOS"。
    模型从未见过"短回答 + EOS"的组合。

    ## 本数据集的作用

    建立"短回答 + EOS"的模式：

      prompt:  ``{a} + {b} =``
      answer:  ``{a+b}``  → 然后是 <|eos|>（由 format_conversation 添加）

    这样模型学会"算出答案后立即停止"，从而把 ``strict_exact``
    从 0% 拉到一个**非零**区间 —— 这是启动 GRPO 的**必要条件**
    （GRPO 的 advantage = (r - 组内均值) / 组内标准差，
    若正确率恒为 0 或恒为 1，则方差为 0，梯度恒为零）。

    ## 与"变换型"数据的区别

    此前的 ``transform`` 模式用于验证 SFT 流程，任务格式是
    ``Repeat: X`` / ``Sort: ...``，与 RLVR 要做的声明式加法**不匹配**，
    所以学到的能力用不上。本函数直接对齐目标格式。
    """
    rng = np.random.RandomState(seed)
    examples: list[SFTExample] = []

    # 枚举所有 (a, b) 组合
    #
    # `max_operand_b` 允许 b 的范围**小于** a —— 评测集一直是
    # `a∈X, b∈0..9` 的形式，用对称范围会产生大量与评测无关的组合
    # （例如 a,b 都到 99 就是 10000 个，而评测只覆盖 1000 个）。
    b_max = max_operand if max_operand_b is None else max_operand_b
    pairs = [(a, b) for a in range(0, max_operand + 1)
             for b in range(0, b_max + 1)]
    n_unique = len(pairs)

    # 空格变体：让模型对格式的小变化鲁棒，而非死记一种写法
    spacing = ["{a} + {b} =", "{a}+{b}=", "{a} + {b} = ", "{a} +{b}="]

    for i in range(n):
        a, b = pairs[i % n_unique]
        tmpl = spacing[(i // n_unique) % len(spacing)]
        if digit_sep:
            # 逐位空格分隔：让「位」在 token 级可见（见 _spaced 的说明）
            prompt = tmpl.format(a=_spaced(a), b=_spaced(b))
            answer = _spaced(a + b)
        else:
            prompt = tmpl.format(a=a, b=b)
            answer = str(a + b)
        examples.append(SFTExample(
            system="",
            user=prompt,
            assistant=answer,
        ))

    perm = rng.permutation(len(examples))
    return [examples[i] for i in perm]


def make_agent_sft_data(
    n_tasks: int = 400,
    seed: int = 42,
    n_ops_list: list[int] | None = None,
) -> list[SFTExample]:
    """构造 Agent 动作格式的 SFT 数据。

    ## 为什么需要（诊断的直接结论）

    开发期的格式诊断脚本（未随仓库发布，见 docs/design-notes.md §7）表明：**所有模型在
    zero-shot / one-shot / two-shot 下跑完整 episode 的成功率都是 0/5**。
    平均步数几乎跑满（6.4~8.0 / 8），说明模型从未提交过合法答案。

    诊断过程中出现了三层假阳性（关键词命中 100% → env 可执行 70%
    → 语法合法 80%），但**任务级指标始终是 0%** ——
    模型根本没有「Agent 动作」这个概念。

    这与本项目「教停止」的情形完全同构：
    基座**有能力**（会算 `(2+3)+1=6`），
    但**没有格式**（不知道要输出 `CALC 2 + 3`）。

    ## 数据从哪来

    `src/agent/env.py` 的任务 spec 里**本来就带有正确动作的提示**：

        "hints": {
            "step1": f"CALC {a} {op1} {b}",
            "step2": f"CALC <step1_result> {op2} {c}",
        }

    所以本函数用**真实环境**把每个任务跑通一遍，
    逐步记录 `(观察, 正确动作)` 对 —— 这样训练数据与
    harness 实际看到的输入**逐字一致**，不存在分布错配。

    每个任务产出的样本数 = 轨迹长度 + 1（每个 `CALC` 一条 + 末步 `ANSWER`）。

    ## n_ops_list：把轨迹长度纳入覆盖

    实测（开发期的难度扫描脚本，未随仓库发布，见 docs/design-notes.md §7）：只用 2 步数据训出的策略，
    在 3 步任务上成功率从 100% 掉到 **13.3%**、4 步降到 **0%** ——
    因为模型学到的是「`CALC`、`CALC`、`ANSWER`」这个**固定长度模板**，
    而不是「一直算到算完」。

    传入 `n_ops_list=[2,3,4,5]` 会把多个长度混在一起训练，
    与「扩展窗口」在数字范围上的做法同构。
    `None` 表示只用 2 步（保持既有行为不变）。
    """
    from agent.env import (  # noqa: E402
        VerifiableEnv,
        make_chain_arithmetic,
        make_multistep_arithmetic,
    )

    if n_ops_list is None:
        tasks = make_multistep_arithmetic(n_tasks, seed=seed)
    else:
        per = max(1, n_tasks // len(n_ops_list))
        tasks = []
        for j, k in enumerate(n_ops_list):
            tasks.extend(make_chain_arithmetic(per, seed=seed + 1000 * j,
                                               n_ops=k))

    examples: list[SFTExample] = []

    for t in tasks:
        env = VerifiableEnv(t, max_steps=12)
        obs = env.reset()
        h = t.get("hints", {})
        # 按 step1..stepN 的**数值顺序**导出（字符串排序会把 step10
        # 排在 step2 前面，所以显式按编号排序）
        keys = sorted(h.keys(), key=lambda s: int(s.replace("step", "")))
        chain_ok = True
        for key in keys:
            # 官方的 step2 写作 `CALC <step1_result> + 5`，
            # 而 make_chain_arithmetic 直接写真实值 —— 两种情况都要支持
            action = str(h[key]).replace(
                "<step1_result>", str(env.state.get("last_result")))
            nxt, r, done, _ = env.step(action)
            if r < 0 or done:
                chain_ok = False
                break
            examples.append(SFTExample(system="", user=obs,
                                       assistant=action))
            obs = nxt
        if not chain_ok:
            continue

        final = env.state.get("last_result")
        if final is None or str(final) != str(t["answer"]):
            continue
        examples.append(SFTExample(system="", user=obs,
                                   assistant=f"ANSWER {final}"))

    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(examples))
    return [examples[i] for i in perm]


def _make_diverse_sft_data(
    n: int,
    rng: np.random.RandomState,
    corpus_path: str | Path | None,
) -> list[SFTExample]:
    """构造多样化的 SFT 数据。

    三个多样性来源：
      1. **语料句子**：从预训练语料抽取真实句子（最自然、最多样）
      2. **任务模板组合**：8 种问法 × 多种操作
      3. **格式变体**：同一任务的不同表述方式
    """
    # ---- 来源 1：从语料抽取句子
    corpus_sentences: list[str] = []
    if corpus_path is not None:
        p = Path(corpus_path)
        if p.exists():
            import json as _json
            with p.open("r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i >= 3000:
                        break
                    try:
                        text = _json.loads(line).get("text", "")
                    except _json.JSONDecodeError:
                        continue
                    # 抽取长度合适的句子
                    for sent in text.split(". "):
                        s = sent.strip()
                        if 40 <= len(s) <= 200 and s.count(" ") >= 6:
                            corpus_sentences.append(s)
                    if len(corpus_sentences) >= 5000:
                        break

    if not corpus_sentences:
        # 回退：用一批内置的多样句子
        corpus_sentences = [
            "The library was founded in 1897 and now holds over two million volumes.",
            "Researchers found that the reaction proceeds faster at lower temperatures.",
            "The committee approved the proposal after a lengthy discussion.",
            "She published her findings in a peer-reviewed journal last spring.",
            "The bridge was rebuilt using reinforced concrete and steel cables.",
            "Local farmers reported unusually high yields this season.",
            "The algorithm reduces the search space by pruning unpromising branches.",
            "A sudden drop in pressure indicated a leak in the cooling system.",
            "The museum's collection spans three centuries of regional history.",
            "Analysts expect the trend to continue through the next quarter.",
        ]

    # ---- 任务模板（扩大多样性）
    task_templates = [
        ("Explain the following in your own words: {content}", "{answer}"),
        ("Summarize: {content}", "In short: {answer}"),
        ("What does this mean? {content}", "{answer}"),
        ("Paraphrase this: {content}", "{answer}"),
        ("Is the following statement accurate? {content}", "Yes. {answer}"),
        ("Provide context for: {content}", "Context: {answer}"),
        ("Rewrite more formally: {content}", "{answer}"),
        ("List the key point of: {content}", "Key point: {answer}"),
    ]

    prefixes = ["", "Certainly. ", "Here is a summary. ", "Sure — ",
                "To answer briefly: ", "In response, ", ""]

    examples: list[SFTExample] = []
    for i in range(n):
        content = corpus_sentences[rng.randint(len(corpus_sentences))]
        q_tmpl, a_tmpl = task_templates[rng.randint(len(task_templates))]
        prefix = prefixes[rng.randint(len(prefixes))]

        # 回答有时用原句，有时用改写（增加答案多样性）
        if rng.rand() < 0.5:
            answer = content
        else:
            # 简单变换：截取或重组
            words = content.split()
            if len(words) > 8:
                answer = " ".join(words[: len(words) // 2 + 2]) + "."
            else:
                answer = content

        examples.append(SFTExample(
            system="You are a helpful assistant.",
            user=q_tmpl.format(content=content),
            assistant=prefix + a_tmpl.format(answer=answer),
        ))

    perm = rng.permutation(len(examples))
    return [examples[i] for i in perm]


# ================================================================ 训练
@dataclass
class SFTConfig:
    """SFT 训练配置。"""

    model: dict = field(default_factory=dict)
    data_path: str = ""
    tokenizer_path: str = ""
    # 预训练 checkpoint 路径。若提供则加载权重，
    # 否则使用随机初始化（仅用于验证流程，不能用于判断效果）
    pretrained_checkpoint: str = ""
    max_len: int = 256
    micro_batch: int = 8
    grad_accum: int = 2
    lr: float = 1e-4          # SFT 通常用比预训练更小的学习率
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    max_steps: int = 300
    dtype: str = "bf16"
    # LoRA 配置
    use_lora: bool = False
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_targets: list[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    seed: int = 42
    eval_ratio: float = 0.1
    # 输出目录：训练后保存 checkpoint（供 DPO 作为 π_ref 或 Agent 使用）
    out_dir: str = ""
    run_name: str = "sft"
    # 合成数据的多样性开关。True 时从语料抽取真实句子，
    # 避免"只有 5 个唯一答案"导致的记忆与退化。
    diverse_data: bool = True
    # **数据模式**（比 diverse_data 更根本的选择）：
    #   "decl_add"  —— 声明式加法（教"答完即停"，对齐 RLVR 目标格式）
    #   "transform" —— 变换型数据：输入→变换→输出
    #   "diverse"   —— 语料改写型：从语料构造，多样性高但学的是复读
    #   "legacy"    —— 早期同质数据（仅用于对照）
    data_mode: str = "transform"
    # 用于构造 SFT 数据的语料路径（diverse 模式使用）
    corpus_path: str = ""
    # decl_add 模式：合成样本数与操作数最大值
    n_synthetic: int = 8000
    max_operand: int = 9
    # 逐位空格分隔（表示层对照实验）。
    #
    # False：`27 + 8 =` → `'35'`（每个数是单个 token，位结构不可见）
    # True ：`2 7 + 8 =` → `'3 5'`（逐位 token，模型才能学"进位"）
    #
    # 见 `_spaced()` 的说明与 arXiv 2311.14737。
    digit_sep: bool = False
    # agent 模式：生成多少个 Agent 任务（每个任务 3 条样本）
    n_agent_tasks: int = 400
    # agent 模式：要覆盖的轨迹长度，逗号分隔，如 "2,3,4,5"。
    # 留空 = 只用 2 步（保持既有行为）。
    # 实测只用 2 步训出的策略在 3 步任务上成功率仅 13.3%，
    # 所以要让 Agent 具备可变长度能力，必须把长度纳入覆盖。
    agent_n_ops: str = ""
    # b 的最大值（None 表示与 max_operand 相同）。
    # 评测集一直是 `a∈X, b∈0..9`，因此用非对称范围可以避免
    # 把采样的 token 预算浪费在与评测无关的组合上。
    max_operand_b: int | None = None


class LoRALinear(nn.Module):
    """LoRA 适配层。

    原理：在冻结的原权重旁并联一个低秩更新：
        W' = W + (alpha/r) * B @ A
    其中 A 是 (r, in_features) 的高斯初始化矩阵，
    B 是 (out_features, r) 的零初始化矩阵（保证初始时无影响）。

    优点：可训练参数极少（相比全参数），显存友好。

    ## 两个实现坑（已修复）

    **坑 1：设备不匹配**

    初版用 `nn.Parameter(torch.zeros(...))` 创建 LoRA 参数，
    它们默认在 CPU 上。注入到已在 GPU 的模型后，
    前向传播时报 `Expected all tensors to be on the same device`。

    **修复**：LoRA 参数创建时带上 `device=base.weight.device`
    与 `dtype=base.weight.dtype`。

    **坑 2：可训练参数比例异常高（95.55%）**

    初版只冻结了 `self.base.parameters()` —— 但注入发生在
    `model.to(device)` **之后**，而 `transformers` 中
    `layer.attn.q_proj` 被替换为 `LoRALinear` 后，
    原权重虽被冻结，但**模型的其他部分（embedding、lm_head、
    FFN、其他投影）仍然是 requires_grad=True**。

    因此"可训练参数"包含了大量非目标参数。

    **修复**：`apply_lora` 应该先**冻结整个模型**，
    再只解冻 LoRA 参数。这才是 LoRA 的正确用法。
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # 冻结原权重
        for p in self.base.parameters():
            p.requires_grad = False

        in_features = base.in_features
        out_features = base.out_features

        # 关键：LoRA 参数必须与原权重在同一设备与精度上
        device = base.weight.device
        dtype = base.weight.dtype

        self.lora_A = nn.Parameter(
            torch.zeros(rank, in_features, device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(out_features, rank, device=device, dtype=dtype)
        )
        # A 用 Kaiming 初始化，B 用零初始化（初始时更新为 0）
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        # 用 F.linear 而非 @ 运算符，自动处理 dtype 提升
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out


def apply_lora(model: Transformer, cfg: SFTConfig) -> int:
    """给模型注入 LoRA 层，返回可训练参数量。

    ## 完整流程（顺序很重要）

    1. **先冻结整个模型**的所有参数
    2. 再把目标线性层替换为 LoRALinear
    3. LoRALinear 内部自然只有 lora_A / lora_B 是 requires_grad=True
    4. 统计可训练参数量

    初版只做了第 2 步，导致 embedding / lm_head / FFN 等
    仍然可训练，"可训练参数"占比高达 95.55%（应为 <1%）。
    """
    # ---- 步骤 1：冻结整个模型
    for p in model.parameters():
        p.requires_grad = False

    # ---- 步骤 2：注入 LoRA 层
    n_replaced = 0
    for layer in model.layers:
        attn = layer.attn
        for name in cfg.lora_targets:
            if hasattr(attn, name):
                orig = getattr(attn, name)
                if isinstance(orig, nn.Linear):
                    setattr(attn, name,
                            LoRALinear(orig, cfg.lora_rank, cfg.lora_alpha))
                    n_replaced += 1

    # ---- 步骤 3：确认只有 LoRA 参数可训练
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable


def train_sft(
    cfg: SFTConfig,
    verbose: bool = True,
    return_model: bool = False,
):
    """执行 SFT 训练。

    Args:
        cfg: 训练配置
        verbose: 是否打印进度
        return_model: 若为 True，返回 (result, model, tok)；
                      否则只返回 result。

    ## 关于返回值的说明（一次踩坑）

    初版只返回 `result` 字典，不返回模型。这在"跑完就结束"的用法下没问题，
    但当需要**用训练结果做后续实验**时会踩坑：

      - DPO 需要 SFT 模型作为 π_ref
      - Agent 需要 SFT 模型提供格式遵循

    调用者若在外层持有 `model` 变量，会发现**它完全没变**——
    因为训练的是函数内的局部模型。

    症状极具误导性：日志显示损失从 6.997 降到 0.0014，
    但用外层模型生成的结果与训练前相同，权重差异全为 0。

    因此现在支持 `return_model=True` 返回模型对象，
    同时始终支持通过 `cfg.out_dir` 保存 checkpoint。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(cfg.seed)

    # ---- Tokenizer
    tok = BPETokenizer.load(cfg.tokenizer_path)

    # ---- 数据
    #
    # ## 三种数据模式的演进（记录了两次失败）
    #
    # **legacy**：只有 20 个唯一问题、5 个唯一答案。
    #   结果：验证损失 0.0006（纯记忆），生成退化为 `the the the`。
    #
    # **diverse**：从语料抽取真实句子，唯一答案 1984 个（99.2%）。
    #   结果：验证损失 2.369（健康），但**模型坍缩为常数输出**——
    #   因为它学的是"复读 prompt 里的内容"，而非"理解与变换"。
    #   RLVR 正样本率仍为 0/90。
    #
    # **transform**（当前默认）：构造"输入→变换→输出"的任务，
    #   且任务类型与 RLVR 的可验证任务**同构**
    #   （copy/sort/arithmetic/extract/count/reverse）。
    #   这是针对上述两次失败的设计修正。
    if cfg.data_mode == "decl_add":
        # 声明式加法：教"算出答案后立即停止"。
        # 这是针对"EOS 概率 0.00001、strict_exact=0%"这一发现的直接修正。
        examples = make_decl_add_sft_data(
            cfg.n_synthetic, seed=cfg.seed,
            max_operand=cfg.max_operand,
            digit_sep=cfg.digit_sep,
            max_operand_b=cfg.max_operand_b,
        )
        if verbose:
            b_desc = (cfg.max_operand if cfg.max_operand_b is None
                      else cfg.max_operand_b)
            print(f"[数据] 模式 = decl_add（声明式加法，"
                  f"a 0..{cfg.max_operand}，b 0..{b_desc}，教『答完即停』）")
            if cfg.digit_sep:
                print("       **逐位模式**：`2 7 + 8 =` → `'3 5'`"
                      "（让「位」在 token 级可见）")
    elif cfg.data_mode == "agent":
        # Agent 动作格式：教模型输出 `CALC <expr>` / `ANSWER <value>`。
        #
        # 诊断（开发期的格式诊断脚本，未随仓库发布，见 docs/design-notes.md §7）表明
        # zero-shot / one-shot / two-shot 的**任务成功率全为 0/5**，
        # 平均步数跑满 6.4~8.0/8 —— 模型从未提交过合法答案。
        # 所以这不是提示问题，而是格式能力完全缺失，
        # 必须用 SFT 教格式（与「教停止」完全同构）。
        n_ops_list = ([int(x) for x in cfg.agent_n_ops.split(",")
                       if x.strip()] if cfg.agent_n_ops else None)
        examples = make_agent_sft_data(n_tasks=cfg.n_agent_tasks,
                                       seed=cfg.seed,
                                       n_ops_list=n_ops_list)
        if verbose:
            lens = ("仅 2 步" if n_ops_list is None
                    else f"长度 {n_ops_list}")
            print(f"[数据] 模式 = agent（Agent 动作格式，"
                  f"{cfg.n_agent_tasks} 个任务，{lens} → "
                  f"{len(examples)} 条样本）")
    elif cfg.data_mode == "transform":
        examples = make_transform_sft_data(2000, seed=cfg.seed)
        if verbose:
            print("[数据] 模式 = transform（输入→变换→输出，与 RLVR 任务同构）")
    elif cfg.data_mode == "diverse":
        examples = make_synthetic_sft_data(
            2000, seed=cfg.seed, diverse=True,
            corpus_path=cfg.corpus_path or None,
        )
    else:
        examples = make_synthetic_sft_data(
            2000, seed=cfg.seed, diverse=False,
        )

    n_eval = int(len(examples) * cfg.eval_ratio)
    train_ex = examples[n_eval:]
    eval_ex = examples[:n_eval]

    train_ds = SFTDataset(train_ex, tok, max_len=cfg.max_len)
    eval_ds = SFTDataset(eval_ex, tok, max_len=cfg.max_len)

    if verbose:
        print(f"       训练 {len(train_ds)} 条, 验证 {len(eval_ds)} 条")
        # 报告多样性——这是数据质量的关键指标
        uq = len(set(e.user for e in examples))
        ua = len(set(e.assistant for e in examples))
        print(f"       唯一问题 {uq}, 唯一答案 {ua}")
        if uq < len(examples) * 0.3:
            print(f"       ⚠ 数据多样性低（唯一问题占比 "
                  f"{uq/len(examples):.1%}），可能导致记忆而非学习")
        # 报告"实质变换"程度——这是比多样性更根本的指标
        n_copied = sum(1 for e in examples
                       if e.assistant.strip() in e.user
                       or e.user.strip() in e.assistant)
        print(f"       回答与问题重叠的样本: {n_copied}/{len(examples)} "
              f"({n_copied/len(examples):.1%})")
        if n_copied > len(examples) * 0.5:
            print("       ⚠ 过半样本的回答≈问题内容的复制，"
                  "模型可能学成『复读机』而非『求解器』")
        if train_ds.n_truncated:
            print(f"       其中 {train_ds.n_truncated} 条被截断")

    # ---- 模型
    from model.transformer import ModelConfig
    mcfg = ModelConfig(**cfg.model)

    if cfg.pretrained_checkpoint:
        # 加载预训练权重（这是得到有意义结果的前提）
        from train.checkpoint import load_pretrained
        model, _, meta = load_pretrained(
            cfg.pretrained_checkpoint, device=str(device), verbose=verbose,
        )
        if verbose:
            print(f"[模型] 已加载预训练权重 (step {meta['step']})")
    else:
        model = Transformer(mcfg).to(device)
        if verbose:
            print("[模型] ⚠ 使用随机初始化（仅验证流程，不能判断效果）")

    total_params = model.n_params()

    if cfg.use_lora:
        trainable = apply_lora(model, cfg)
        if verbose:
            print(f"[LoRA] 注入完成: 可训练参数 {trainable:,} "
                  f"({trainable/total_params:.2%} of {total_params:,})")
    else:
        trainable = total_params
        if verbose:
            print(f"[全参数] 可训练参数 {trainable:,}")

    # ---- 优化器（只优化 requires_grad 的参数）
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr,
                            betas=(0.9, 0.95), weight_decay=cfg.weight_decay, fused=True)

    steps_per_epoch = max(len(train_ds) // (cfg.micro_batch * cfg.grad_accum), 1)
    total_steps = cfg.max_steps
    warmup = max(1, int(total_steps * cfg.warmup_ratio))

    def lr_at(step: int) -> float:
        if step < warmup:
            return cfg.lr * (step + 1) / warmup
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    model.train()
    losses: list[float] = []
    t0 = time.perf_counter()

    for step in range(total_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        n_valid = 0

        for _ in range(cfg.grad_accum):
            x, y = train_ds.get_batch(cfg.micro_batch, device, rng)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=(device.type == "cuda")):
                out = model(x, targets=y)
                loss = out["loss"] / cfg.grad_accum
            loss.backward()
            step_loss += loss.item()
            n_valid += int((y != -100).sum())

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(step_loss)

        if verbose and (step + 1) % max(total_steps // 10, 1) == 0:
            print(f"  step {step+1:>4}/{total_steps}  loss {step_loss:.4f}  "
                  f"lr {lr_at(step):.2e}")

    elapsed = time.perf_counter() - t0

    # ---- 评估
    model.eval()
    eval_losses = []
    eval_rng = np.random.default_rng(999)
    with torch.no_grad():
        for _ in range(20):
            x, y = eval_ds.get_batch(cfg.micro_batch, device, eval_rng)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=(device.type == "cuda")):
                out = model(x, targets=y)
            eval_losses.append(out["loss"].item())

    peak_mem = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0

    result = {
        "use_lora": cfg.use_lora,
        "total_params": total_params,
        "trainable_params": trainable,
        "trainable_ratio": trainable / total_params,
        "final_eval_loss": float(np.mean(eval_losses)),
        "train_loss_first10": float(np.mean(losses[:10])),
        "train_loss_last10": float(np.mean(losses[-10:])),
        "loss_curve": losses,
        "elapsed_sec": elapsed,
        "peak_mem_mb": peak_mem,
        "n_train": len(train_ds),
        "n_eval": len(eval_ds),
        "config": {
            "lr": cfg.lr, "max_steps": cfg.max_steps,
            "micro_batch": cfg.micro_batch, "grad_accum": cfg.grad_accum,
            "max_len": cfg.max_len, "lora_rank": cfg.lora_rank if cfg.use_lora else None,
        },
    }

    # ---- 保存训练后的模型
    #
    # ## 一个 API 设计缺陷
    #
    # 初版 `train_sft` 只在函数内部创建并训练模型，**不返回它**，
    # 也不保存。调用者若想用训练结果做后续实验
    # （DPO 需要 SFT 模型作为 π_ref；Agent 需要 SFT 模型提供格式遵循），
    # 会发现外层的 model 变量**完全没变**——因为训练的是函数内的局部模型。
    #
    # 症状极具误导性：
    #   - 日志显示损失从 6.997 降到 0.0014（看起来训练成功）
    #   - 但用外层模型生成的结果与训练前逐字相同
    #   - 检查权重差异发现 **0/111 个张量发生变化**
    #
    # 这个 bug 不报错，只是让"训练成功"变成一个假象。
    #
    # 修复：(a) 支持 `return_model=True` 返回模型对象；
    #       (b) 提供 `out_dir` 时自动保存 checkpoint。
    model_path = ""
    if cfg.out_dir:
        out_path = Path(cfg.out_dir) / f"{cfg.run_name}.pt"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "step": cfg.max_steps,
            "model_state": model.state_dict(),
            "optimizer_state": {},
            "config": {"model": cfg.model, "stage": "sft"},
        }, out_path)
        model_path = str(out_path)
        if verbose:
            print(f"[保存] {out_path}")

    result["model_path"] = model_path

    if verbose:
        print("\n[SFT 完成]")
        print(f"  最终验证损失: {result['final_eval_loss']:.4f}")
        print(f"  训练损失: {result['train_loss_first10']:.4f} -> "
              f"{result['train_loss_last10']:.4f}")
        print(f"  耗时: {elapsed:.1f}s")
        print(f"  峰值显存: {peak_mem:.0f} MB")

    if return_model:
        return result, model, tok
    return result


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="SFT 训练")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--pretrained", default="",
                    help="预训练 checkpoint 路径（强烈建议提供）")
    ap.add_argument("--vocab-size", type=int, default=32000)
    ap.add_argument("--preset", default="0.1b", choices=["tiny", "small", "0.1b"])
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--lora", action="store_true", help="使用 LoRA 而非全参数")
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    ap.add_argument("--out-dir", default="experiments/checkpoints",
                    help="保存 SFT checkpoint 的目录")
    ap.add_argument("--run-name", default="sft", help="checkpoint 文件名")
    ap.add_argument("--corpus", default="data/cleaned/cc-v1.jsonl",
                    help="用于 diverse 模式的语料")
    ap.add_argument("--data-mode", default="transform",
                    choices=["decl_add", "agent", "transform", "diverse",
                             "legacy"],
                    help="SFT 数据模式。decl_add 为声明式加法"
                         "（教『答完即停』，对齐 RLVR），"
                         "transform 为变换型，diverse 为语料改写型，"
                         "legacy 为早期同质数据")
    ap.add_argument("--n-synthetic", type=int, default=8000,
                    help="decl_add 模式的样本数")
    ap.add_argument("--max-operand", type=int, default=9,
                    help="decl_add 模式的操作数最大值")
    ap.add_argument("--n-agent-tasks", type=int, default=400,
                    help="agent 模式的任务数（每个任务 3 条样本）")
    ap.add_argument("--agent-n-ops", default="",
                    help="agent 模式：逗号分隔的轨迹长度（如 2,3,4,5）；"
                         "留空 = 只用 2 步")
    ap.add_argument("--digit-sep", action="store_true",
                    help="逐位空格分隔（表示层对照实验）："
                         "`2 7 + 8 =` → `'3 5'`")
    ap.add_argument("--max-operand-b", type=int, default=None,
                    help="b 的最大值（默认与 --max-operand 相同）")
    ap.add_argument("--legacy-data", action="store_true",
                    help="[已弃用] 等价于 --data-mode legacy")
    args = ap.parse_args()

    from model.transformer import CONFIG_PRESETS
    mcfg = CONFIG_PRESETS[args.preset](vocab_size=args.vocab_size)
    mcfg.max_seq_len = max(args.max_len, mcfg.max_seq_len)

    cfg = SFTConfig(
        model=mcfg.__dict__.copy(),
        tokenizer_path=args.tokenizer,
        pretrained_checkpoint=args.pretrained,
        max_len=args.max_len,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        lr=args.lr,
        max_steps=args.max_steps,
        use_lora=args.lora,
        lora_rank=args.lora_rank,
        seed=args.seed,
        out_dir=args.out_dir,
        run_name=args.run_name,
        data_mode="legacy" if args.legacy_data else args.data_mode,
        diverse_data=args.data_mode != "legacy",
        n_synthetic=args.n_synthetic,
        max_operand=args.max_operand,
        digit_sep=args.digit_sep,
        n_agent_tasks=args.n_agent_tasks,
        agent_n_ops=args.agent_n_ops,
        max_operand_b=args.max_operand_b,
        corpus_path=args.corpus,
    )

    result = train_sft(cfg)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        # 去掉太长的 loss_curve
        save = {k: v for k, v in result.items() if k != "loss_curve"}
        save["loss_curve_head"] = result["loss_curve"][:50]
        out.write_text(json.dumps(save, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"\n结果: {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
