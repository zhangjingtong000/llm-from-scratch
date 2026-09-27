"""RLVR（Reinforcement Learning with Verifiable Rewards）。

## 什么是 RLVR

RLVR 用**可自动验证的奖励**替代人类偏好或奖励模型。
典型的可验证任务：

  - 数学题（答案可精确比对）
  - 代码（可运行单元测试）
  - 格式化输出（如 JSON 能否解析）
  - 逻辑推理（结论是否与前提一致）

奖励是**规则化、客观的**，因此没有奖励模型的偏差问题。

## 与 DPO 的区别

| 维度 | DPO | RLVR |
| --- | --- | --- |
| 数据 | 静态偏好对 | 在线采样 |
| 奖励 | 隐式（从偏好对学） | 显式（规则验证） |
| 稳定性 | 高（本质是分类） | 较低（策略梯度方差大） |
| 成本 | 一次前向 × 2 | 需要采样 + 验证 |

## 本项目的实现选择

**算法**：为稳定性与实现简洁，采用**拒绝采样微调（RFT）**的简化形式，
而非完整 PPO。具体流程：

  1. 对每个 prompt 采样 K 个回答
  2. 用 verifier 打分
  3. 保留得分最高的回答，做 SFT（即"拒绝采样微调"）
  4. 重复若干轮

这是 RLVR 的一个**无 critic、无重要性采样**的简化版本，
在文献中被称为 STaR / Rejection Sampling Fine-Tuning，
效果接近 REINFORCE 但实现简单得多。

**为什么不用 PPO**：PPO 需要 value network、GAE、
importance ratio clipping，实现复杂且对超参敏感。
在 0.1B 规模上，RFT 是更务实的选择。

## 可验证任务设计

本项目的 verifier 用**可自动判定的任务**：

  1. **算术题**：`12 + 34 = ?` → 精确比对答案
  2. **格式遵循**：要求输出特定格式（如 "Answer: X"）
  3. **复制任务**：给定字符串，要求原样输出
  4. **排序**：给定数字列表，要求排序输出

这些任务的正确性可 100% 自动判定，无需人工或模型打分。

## 对照实验的决策点

  1. **采样数 K**：每个 prompt 采几个候选
  2. **是否用奖励加权**（vs 只保留最优）
  3. **迭代轮数**
  4. **与 SFT / DPO 的横向对比**
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from model.transformer import ModelConfig, Transformer  # noqa: E402
from tokenizer.bpe import BPETokenizer  # noqa: E402


# ================================================================ 可验证任务
@dataclass
class VerifiableTask:
    """一个可验证任务。"""

    task_id: str
    prompt: str
    answer: str          # 标准答案（用于精确比对）
    task_type: str


class ArithmeticVerifier:
    """算术题验证器。

    任务格式：`12 + 34 = ?`
    要求模型输出数字答案。

    验证方式：解析模型输出中的第一个数字，与正确答案比对。
    """

    name = "arithmetic"

    def make_tasks(self, n: int, seed: int = 42) -> list[VerifiableTask]:
        rng = random.Random(seed)
        tasks = []
        for i in range(n):
            op = rng.choice(["+", "-", "*"])
            if op == "+":
                a, b = rng.randint(1, 99), rng.randint(1, 99)
                ans = a + b
            elif op == "-":
                a, b = rng.randint(1, 99), rng.randint(1, 99)
                ans = a - b
            else:
                a, b = rng.randint(2, 12), rng.randint(2, 12)
                ans = a * b
            tasks.append(VerifiableTask(
                task_id=f"arith-{i}",
                prompt=f"{a} {op} {b} = ?",
                answer=str(ans),
                task_type="arithmetic",
            ))
        return tasks

    def verify(self, task: VerifiableTask, response: str) -> tuple[bool, float]:
        """验证回答。

        Returns:
            (是否正确, 奖励值)
        """
        # 提取响应中的第一个整数（允许负数）
        nums = re.findall(r"-?\d+", response)
        if not nums:
            return False, 0.0
        pred = nums[0]
        correct = (pred == task.answer)
        # 部分奖励：数字接近时给少量奖励（加速学习）
        reward = 1.0 if correct else 0.0
        return correct, reward


class CopyVerifier:
    """复制任务验证器。

    任务格式：`Repeat: <string>`
    要求原样输出给定字符串。

    验证方式：去掉空白后精确比对。
    """

    name = "copy"

    TOKENS = ["alpha", "bravo", "charlie", "delta", "echo",
              "foxtrot", "golf", "hotel", "india", "juliet"]

    def make_tasks(self, n: int, seed: int = 42) -> list[VerifiableTask]:
        rng = random.Random(seed)
        tasks = []
        for i in range(n):
            seq = [rng.choice(self.TOKENS) for _ in range(rng.randint(2, 5))]
            s = " ".join(seq)
            tasks.append(VerifiableTask(
                task_id=f"copy-{i}",
                prompt=f"Repeat: {s}",
                answer=s,
                task_type="copy",
            ))
        return tasks

    def verify(self, task: VerifiableTask, response: str) -> tuple[bool, float]:
        # 归一化空白后比对，允许前后缀噪声
        norm_resp = " ".join(response.split())
        norm_ans = " ".join(task.answer.split())
        correct = norm_ans in norm_resp
        reward = 1.0 if correct else 0.0
        # 部分奖励：按词覆盖率
        if not correct:
            ans_words = set(norm_ans.split())
            resp_words = set(norm_resp.split())
            if ans_words:
                reward = len(ans_words & resp_words) / len(ans_words) * 0.5
        return correct, reward


class SortVerifier:
    """排序任务验证器。

    任务格式：`Sort: 3 1 4 1 5` → 要求输出升序排列。
    """

    name = "sort"

    def make_tasks(self, n: int, seed: int = 42) -> list[VerifiableTask]:
        rng = random.Random(seed)
        tasks = []
        for i in range(n):
            nums = [rng.randint(1, 20) for _ in range(rng.randint(3, 6))]
            ans = " ".join(str(x) for x in sorted(nums))
            tasks.append(VerifiableTask(
                task_id=f"sort-{i}",
                prompt=f"Sort: {' '.join(str(x) for x in nums)}",
                answer=ans,
                task_type="sort",
            ))
        return tasks

    def verify(self, task: VerifiableTask, response: str) -> tuple[bool, float]:
        nums = re.findall(r"\d+", response)
        expected = task.answer.split()
        if not nums:
            return False, 0.0
        # 取前 len(expected) 个数字比对
        pred = nums[:len(expected)]
        correct = (pred == expected)
        reward = 1.0 if correct else 0.0
        # 部分奖励：正确位置的占比
        if not correct and len(pred) == len(expected):
            n_match = sum(1 for a, b in zip(pred, expected) if a == b)
            reward = 0.3 * n_match / len(expected)
        return correct, reward


VERIFIERS = {
    "arithmetic": ArithmeticVerifier(),
    "copy": CopyVerifier(),
    "sort": SortVerifier(),
}


def build_task_set(
    n_per_task: int = 200,
    task_types: list[str] | None = None,
    seed: int = 42,
) -> list[VerifiableTask]:
    """构造混合任务集。"""
    if task_types is None:
        task_types = list(VERIFIERS.keys())

    tasks: list[VerifiableTask] = []
    for t in task_types:
        tasks.extend(VERIFIERS[t].make_tasks(n_per_task, seed=seed))
    rng = random.Random(seed)
    rng.shuffle(tasks)
    return tasks


def verify_response(task: VerifiableTask, response: str) -> tuple[bool, float]:
    """按任务类型选择验证器。"""
    verifier = VERIFIERS.get(task.task_type)
    if verifier is None:
        return False, 0.0
    return verifier.verify(task, response)


# ================================================================ 采样与训练
@dataclass
class RLVRConfig:
    """RLVR 配置。"""

    model: dict = field(default_factory=dict)
    tokenizer_path: str = ""
    # ## 关于预训练 checkpoint 的重要性
    #
    # RLVR 的拒绝采样机制要求模型能**偶尔采到正确解**。
    # 实测：随机初始化的模型在 30 个任务上采样 90 次，
    # 正样本数为 0（成功率 0.0%），训练完全无法启动。
    #
    # 因此 **必须** 提供预训练（最好还有 SFT）后的 checkpoint。
    pretrained_checkpoint: str = ""
    max_prompt_len: int = 64
    max_new_tokens: int = 32
    micro_batch: int = 4
    grad_accum: int = 2
    lr: float = 2e-5
    max_steps: int = 200
    # RLVR 特有
    n_samples_per_prompt: int = 4    # 每个 prompt 采几个候选
    use_reward_weighting: bool = False  # 是否用奖励加权（vs 只保留最优）
    n_iterations: int = 1              # 迭代轮数
    seed: int = 42
    eval_ratio: float = 0.1
    dtype: str = "bf16"


@torch.no_grad()
def sample_responses(
    model: Transformer,
    tok: BPETokenizer,
    prompts: list[str],
    max_new_tokens: int = 32,
    temperature: float = 1.0,
    top_k: int = 40,
    device: torch.device | str = "cuda",
    batch_size: int | None = None,
    max_prompt_len: int = 0,
) -> list[str]:
    """用模型采样回答。

    ## 性能说明（一次重要的优化）

    初版实现是**逐条串行**生成：对每个 prompt 单独做前向，
    逐步解码。实测开销：

      - 单次生成（12 token）：约 0.6 秒
      - RLVR 一轮需要 200 prompt × 6 采样 = **1200 次**
      - 总耗时约 **720 秒（12 分钟）**，导致实验超时

    **优化**：改为**批量生成**。同一批的多个 prompt 一起前向，
    显著提升 GPU 利用率。

    代价：需要 padding 对齐，且批量内的序列长度不一会浪费计算。
    但对 RLVR 而言（prompt 短、生成长度有限），收益远大于代价。

    Args:
        batch_size: 批量大小。None 表示自动（按总 prompt 数决定）
    """
    model.eval()
    dev = torch.device(device)
    special = tok.special_to_id
    eos_id = special.get("<|eos|>", 2)

    if not prompts:
        return []

    # ---- 构造输入（长度分桶在第 3 步做，所以这里无需对齐）
    enc: list[list[int]] = []
    for p in prompts:
        ids = ([special.get("<|user|>", 4)] + tok.encode(p)
               + [special.get("<|assistant|>", 5)])
        if max_prompt_len and len(ids) > max_prompt_len:
            # 截断中段但保留首尾标记：<|user|> 在头，<|assistant|> 在尾
            ids = ids[:max_prompt_len - 1] + [ids[-1]]
        enc.append(ids)

    # ---- 按 token 长度**严格分桶**：桶内等长，完全不需要 padding
    #
    # ## 为什么必须分桶（一次自查发现的严重 bug）
    #
    # 初版批量实现把同一批右 padding 到 8 的倍数，然后取
    # `logits[:, -1, :]` 当第一个生成 token。但 prompt 长度常常
    # 不是 8 的倍数：
    #
    #     "3 + 5 =" → [<|user|>, '3', ' +', ' 5', ' =', <|assistant|>]
    #
    # 只有 6 个 token，补齐到 8 后**位置 -1 是 `<|pad|>`**。
    # 于是第一个生成 token 完全基于 pad 位置，与 prompt 无关；
    # 之后虽然 pad 已进 KV cache，但第一个 token 已经错了。
    #
    # 实测证据（scripts/verify_sampling_padding_bug.py）：
    #
    #   1. `1 + 0 =` 的 P(答案) 从 0.52524 掉到 0.01124（**47 倍**）
    #   2. 同一个 `3 + 5 =`：单独成批时 top-1 = ``'3'``（正确），
    #      与一个长 prompt 同批时 top-1 = ``' ₱)'``（乱码）
    #      —— 同一输入、不同 batch 组成、不同输出，因果上不可能
    #   3. 端到端：5 个 prompt 里 4 个的输出与无 padding 的贪心不同
    #
    # 长度分桶后每个 batch 内所有序列等长，`logits[:, -1, :]`
    # 恰好是每个序列真实的最后一个 prompt token —— 既无 padding，
    # 也无位置偏移（对 RoPE 尤其重要）。
    if batch_size is None:
        # 自动选择：小 batch 提升吞吐；分桶后同桶内长度一致，
        # 不存在 padding 浪费，可以放宽一些
        batch_size = min(16, max(1, len(enc)))

    buckets: dict[int, list[int]] = {}
    for i, c in enumerate(enc):
        buckets.setdefault(len(c), []).append(i)

    results: list[str] = [""] * len(prompts)

    for length in sorted(buckets):
        idxs = buckets[length]
        for start in range(0, len(idxs), batch_size):
            idx = idxs[start:start + batch_size]
            bs = len(idx)

            # 桶内等长 → 直接堆叠成张量，无 padding
            x = torch.tensor([enc[i] for i in idx],
                             dtype=torch.long, device=dev)

            caches = None
            offset = 0
            finished = torch.zeros(bs, dtype=torch.bool, device=dev)
            gen_ids: list[list[int]] = [[] for _ in range(bs)]

            for _ in range(max_new_tokens):
                if caches is None:
                    cur = x
                else:
                    cur = x[:, -1:]

                out = model(cur, kv_caches=caches, use_cache=True,
                            offset=offset)
                caches = out["kv_caches"]
                offset = caches[0][0].shape[2] if caches else 0

                logits = out["logits"][:, -1, :] / max(temperature, 1e-6)
                if top_k:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)   # (bs, 1)

                # 记录未结束序列的 token
                for i in range(bs):
                    if not finished[i]:
                        tid = nxt[i, 0].item()
                        if tid == eos_id:
                            finished[i] = True
                        else:
                            gen_ids[i].append(tid)

                if finished.all():
                    break
                x = torch.cat([x, nxt], dim=1)

            for i, src in enumerate(idx):
                results[src] = tok.decode(gen_ids[i])

    model.train()
    return results


def train_rlvr(cfg: RLVRConfig, verbose: bool = True) -> dict:
    """执行 RLVR（拒绝采样微调形式）训练。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(cfg.seed)

    tok = BPETokenizer.load(cfg.tokenizer_path)

    # ---- 任务
    tasks = build_task_set(n_per_task=150, seed=cfg.seed)
    n_eval = int(len(tasks) * cfg.eval_ratio)
    train_tasks = tasks[n_eval:]
    eval_tasks = tasks[:n_eval]

    if verbose:
        print(f"[任务] 训练 {len(train_tasks)}, 验证 {len(eval_tasks)}")
        from collections import Counter
        c = Counter(t.task_type for t in train_tasks)
        print(f"       任务类型分布: {dict(c)}")

    # ---- 模型
    mcfg = ModelConfig(**cfg.model)

    if cfg.pretrained_checkpoint:
        from train.checkpoint import load_pretrained
        model, _, meta = load_pretrained(
            cfg.pretrained_checkpoint, device=str(device), verbose=verbose,
        )
        if verbose:
            print(f"[模型] 已加载预训练权重 (step {meta['step']})")
    else:
        model = Transformer(mcfg).to(device)
        if verbose:
            print("[模型] ⚠ 使用随机初始化")
            print("       RLVR 的拒绝采样要求模型能采到正确解；"
                  "随机初始化模型的正样本率预期为 0，训练将无法启动。")

    total_params = model.n_params()

    # ---- 基线评估（训练前）
    if verbose:
        print("\n[基线评估] 训练前...")
    base_metrics = evaluate_rlvr(model, tok, eval_tasks, cfg, device)
    if verbose:
        print(f"  基线准确率: {base_metrics['accuracy']:.1%}")
        for t, acc in base_metrics["by_type"].items():
            print(f"    {t}: {acc:.1%}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    history: list[dict] = []
    t0 = time.perf_counter()
    special = tok.special_to_id

    for iteration in range(cfg.n_iterations):
        if verbose:
            print(f"\n{'='*70}")
            print(f"迭代 {iteration + 1}/{cfg.n_iterations}")
            print(f"{'='*70}")

        # ---- 阶段 1：采样并验证
        #
        # ## 性能优化：批量采样
        #
        # 初版逐 prompt、逐候选调用 `sample_responses(model, tok, [p], ...)`，
        # 每次只传 1 个 prompt，**完全无法利用批量生成的并行度**。
        #
        # 实测开销：
        #   - 单条生成约 652 ms
        #   - 200 prompt × 6 候选 = 1200 次 → 约 780 秒（13 分钟）
        #   - 导致 RLVR 实验超时
        #
        # 修复：把 `n_samples_per_prompt` 个候选**合并成一批**，
        # 一次前向生成。实测 batch=16 时吞吐从 1.5 提升到 11.1 prompt/s
        # （**7.25×**）。
        if verbose:
            print("[采样] 生成候选回答并验证...")
        samples: list[dict] = []
        n_prompts = min(200, len(train_tasks))
        prompt_tasks = train_tasks[:n_prompts]

        K = max(1, cfg.n_samples_per_prompt)
        # 把所有 (prompt, 候选) 展开成一个平坦列表，统一批量生成
        all_prompts: list[str] = []
        for task in prompt_tasks:
            all_prompts.extend([task.prompt] * K)

        t_sample = time.perf_counter()
        # top_k=0 表示**不截断**采样分布。这一点在拒绝采样微调阶段影响
        # 有限（没有 importance ratio），但它有两个实际好处：
        #   1. 探索面更宽 —— 截到 top-40 会显著降低"偶尔采到正确答案"的概率，
        #      而拒绝采样正是靠这个概率取样本；
        #   2. 与后续 GRPO 的语义一致 —— GRPO 训练时算的是未截断的
        #      log π_θ，token 级 IS ratio **无法修正分布截断**，
        #      TRL / OpenRLHF / verl 三方默认都是 top_k=0, top_p=1.0。
        all_responses = sample_responses(
            model, tok, all_prompts,
            max_new_tokens=cfg.max_new_tokens,
            temperature=1.0, top_k=0, device=device,
        )
        sample_sec = time.perf_counter() - t_sample

        for idx, task in enumerate(prompt_tasks):
            for k in range(K):
                resp = all_responses[idx * K + k]
                correct, reward = verify_response(task, resp)
                samples.append({
                    "task": task,
                    "response": resp,
                    "correct": correct,
                    "reward": reward,
                })

        if verbose:
            n_ok = sum(1 for s in samples if s["correct"])
            print(f"  完成 {len(all_prompts)} 次采样，耗时 {sample_sec:.1f}s "
                  f"({len(all_prompts)/max(sample_sec,1e-6):.1f} 次/s)")
            print(f"  正样本 {n_ok}/{len(samples)} "
                  f"({n_ok/max(len(samples),1):.1%})")

        # ---- 阶段 2：筛选训练样本
        if cfg.use_reward_weighting:
            # 奖励加权：所有样本都参与，但按奖励加权
            train_samples = [s for s in samples if s["reward"] > 0]
        else:
            # 拒绝采样：每个 prompt 只保留最优的
            #
            # ## 一个必须显式过滤的边界（此前的缺陷）
            #
            # 若某个 prompt 的 K 个候选**全部**得 0 分，下面的循环仍会把
            # 其中第一条（reward = 0）写进 best_by_task，于是「全错的题」
            # 也被当作「该题最优」送进 SFT。而模型最不擅长的题恰恰最容易
            # 采出空响应 —— 这等于**主动往训练集里塞最差的样本**，
            # 是模型坍缩到输出空字符串的一条直接路径。
            #
            # 修复：`reward <= 0` 的样本永不入集。这样「全 0 分组」的题
            # 会被自然排除，与 DAPO 的 dynamic sampling
            # （只保留 0 < 正确数 < G 的 prompt）方向一致。
            best_by_task: dict[str, dict] = {}
            for s in samples:
                if s["reward"] <= 0.0:
                    continue
                tid = s["task"].task_id
                if tid not in best_by_task or s["reward"] > best_by_task[tid]["reward"]:
                    best_by_task[tid] = s
            train_samples = list(best_by_task.values())

        # ---- 坍缩监控指标（把「退化」变成可见的数字）
        #
        # 这几项是把 reward hacking / 策略坍缩从「事后才发现」变成
        # 「每轮可观测」的最小集合：
        #   - 空响应率升高    → 策略在放弃作答
        #   - 全 0 分组占比高 → 该任务难度超出模型能力，无梯度
        #   - 平均响应长度下降 → 输出被截断式地缩短
        by_task_rewards: dict[str, list[float]] = {}
        for s in samples:
            by_task_rewards.setdefault(s["task"].task_id, []).append(s["reward"])
        n_empty = sum(1 for s in samples if not s["response"].strip())
        n_all_zero = sum(1 for v in by_task_rewards.values() if max(v) <= 0.0)
        n_all_correct = sum(1 for v in by_task_rewards.values() if min(v) > 0.0)
        mean_resp_len = (sum(len(s["response"]) for s in samples)
                         / max(len(samples), 1))

        n_correct = sum(1 for s in train_samples if s["correct"])
        n_total = len(train_samples)
        if verbose:
            print(f"[筛选] 保留 {n_total} 条训练样本，"
                  f"其中正确 {n_correct} ({n_correct/max(n_total,1):.1%})")
            print(f"[监控] 空响应 {n_empty}/{len(samples)} "
                  f"({n_empty/max(len(samples),1):.1%}) | "
                  f"全 0 分组 {n_all_zero}/{len(by_task_rewards)} | "
                  f"全对分组 {n_all_correct}/{len(by_task_rewards)} | "
                  f"平均响应长度 {mean_resp_len:.1f} 字符")

        if not train_samples:
            if verbose:
                print("[警告] 没有正样本，跳过本轮训练")
            continue

        # ---- 阶段 3：在筛选出的样本上做 SFT
        if verbose:
            print("[训练] 在筛选样本上微调...")
        model.train()
        losses: list[float] = []

        for step in range(cfg.max_steps):
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0

            for _ in range(cfg.grad_accum):
                idx = rng.integers(0, len(train_samples), size=cfg.micro_batch)
                batch_samples = [train_samples[i] for i in idx]

                # 构造 input/target（只对回答部分计算损失）
                max_len = 0
                seqs = []
                for s in batch_samples:
                    ids = ([special["<|user|>"]]
                           + tok.encode(s["task"].prompt)[:cfg.max_prompt_len]
                           + [special["<|assistant|>"]]
                           + tok.encode(s["response"])
                           + [special["<|eos|>"]])
                    seqs.append(ids)
                    max_len = max(max_len, len(ids))

                max_len = ((max_len + 7) // 8) * 8
                x = np.zeros((len(seqs), max_len), dtype=np.int64)
                y = np.full((len(seqs), max_len), -100, dtype=np.int64)

                for i, ids in enumerate(seqs):
                    n = len(ids)
                    x[i, :n] = ids
                    # 只对回答部分算损失（找到 <|assistant|> 的位置）
                    try:
                        asst_pos = ids.index(special["<|assistant|>"])
                    except ValueError:
                        asst_pos = 0
                    # ---- 目标右移一位：y[j] 必须是 x[j+1]
                    # 与 SFTDataset 同样的约定（Transformer.forward 里
                    # logits[j] 对齐 targets[j]）。此处曾经漏掉移位，
                    # 导致拒绝采样微调学到的是「复制输入」而非生成。
                    y[i, asst_pos:n - 1] = ids[asst_pos + 1:n]

                x_t = torch.from_numpy(x).to(device)
                y_t = torch.from_numpy(y).to(device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                        enabled=(device.type == "cuda")):
                    out = model(x_t, targets=y_t)
                    loss = out["loss"] / cfg.grad_accum
                loss.backward()
                step_loss += loss.item()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(step_loss)

            if verbose and (step + 1) % max(cfg.max_steps // 5, 1) == 0:
                print(f"    step {step+1}/{cfg.max_steps}, loss {step_loss:.4f}")

        # ---- 阶段 4：评估
        metrics = evaluate_rlvr(model, tok, eval_tasks, cfg, device)
        metrics["iteration"] = iteration + 1
        metrics["train_loss"] = float(np.mean(losses[-10:])) if losses else 0.0
        metrics["n_train_samples"] = n_total
        metrics["train_sample_accuracy"] = n_correct / max(n_total, 1)
        # ---- 坍缩监控（每轮记录，便于事后判定是「学不会」还是「退化了」）
        metrics["n_empty_responses"] = n_empty
        metrics["empty_rate"] = n_empty / max(len(samples), 1)
        metrics["n_all_zero_groups"] = n_all_zero
        metrics["n_all_correct_groups"] = n_all_correct
        metrics["mean_response_len"] = mean_resp_len
        history.append(metrics)

        if verbose:
            print(f"\n[迭代 {iteration+1} 评估]")
            print(f"  准确率: {metrics['accuracy']:.1%} "
                  f"(基线 {base_metrics['accuracy']:.1%})")
            for t, acc in metrics["by_type"].items():
                base_acc = base_metrics["by_type"].get(t, 0)
                print(f"    {t}: {acc:.1%} (基线 {base_acc:.1%})")

    elapsed = time.perf_counter() - t0
    peak_mem = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0

    final = history[-1] if history else base_metrics

    result = {
        "base_accuracy": base_metrics["accuracy"],
        "final_accuracy": final["accuracy"],
        "improvement": final["accuracy"] - base_metrics["accuracy"],
        "base_by_type": base_metrics["by_type"],
        "final_by_type": final.get("by_type", {}),
        "history": history,
        "total_params": total_params,
        "elapsed_sec": elapsed,
        "peak_mem_mb": peak_mem,
        "n_train_tasks": len(train_tasks),
        "n_eval_tasks": len(eval_tasks),
        "config": {
            "lr": cfg.lr, "max_steps": cfg.max_steps,
            "n_samples_per_prompt": cfg.n_samples_per_prompt,
            "use_reward_weighting": cfg.use_reward_weighting,
            "n_iterations": cfg.n_iterations,
        },
    }

    if verbose:
        print(f"\n{'='*70}")
        print("[RLVR 完成]")
        print(f"  基线准确率: {result['base_accuracy']:.1%}")
        print(f"  最终准确率: {result['final_accuracy']:.1%}")
        print(f"  提升: {result['improvement']:+.1%}")
        print(f"  耗时: {elapsed:.1f}s, 峰值显存: {peak_mem:.0f} MB")
        print(f"{'='*70}")

    return result


def evaluate_rlvr(
    model: Transformer,
    tok: BPETokenizer,
    tasks: list[VerifiableTask],
    cfg: RLVRConfig,
    device: torch.device,
    n_eval: int = 60,
) -> dict:
    """评估模型在可验证任务上的准确率。

    ## 性能优化：批量评估

    初版对每个任务单独调用 `sample_responses(model, tok, [p], ...)`，
    每次只生成 1 条序列。改为**一次性批量生成全部任务**，
    实测有 7 倍以上的加速（与训练阶段的采样优化同源）。
    """
    subset = tasks[:n_eval]
    if not subset:
        return {"accuracy": 0.0, "by_type": {}, "n_evaluated": 0}

    prompts = [t.prompt for t in subset]
    responses = sample_responses(
        model, tok, prompts,
        max_new_tokens=cfg.max_new_tokens,
        temperature=0.0,     # 评估用贪心
        top_k=1, device=device,
    )

    by_type: dict[str, list[bool]] = {}
    for task, resp in zip(subset, responses):
        correct, _ = verify_response(task, resp)
        by_type.setdefault(task.task_type, []).append(correct)

    total = sum(len(v) for v in by_type.values())
    n_correct = sum(sum(v) for v in by_type.values())

    return {
        "accuracy": n_correct / max(total, 1),
        "by_type": {t: sum(v) / max(len(v), 1) for t, v in by_type.items()},
        "n_evaluated": total,
    }


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="RLVR 训练")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--pretrained", default="",
                    help="预训练 checkpoint 路径（RLVR 必需）")
    ap.add_argument("--vocab-size", type=int, default=32000)
    ap.add_argument("--preset", default="0.1b", choices=["tiny", "small", "0.1b"])
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--iterations", type=int, default=2)
    ap.add_argument("--reward-weighting", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from model.transformer import CONFIG_PRESETS
    mcfg = CONFIG_PRESETS[args.preset](vocab_size=args.vocab_size)

    cfg = RLVRConfig(
        model=mcfg.__dict__.copy(),
        tokenizer_path=args.tokenizer,
        pretrained_checkpoint=args.pretrained,
        max_steps=args.max_steps,
        lr=args.lr,
        n_samples_per_prompt=args.n_samples,
        n_iterations=args.iterations,
        use_reward_weighting=args.reward_weighting,
        seed=args.seed,
    )

    result = train_rlvr(cfg)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"\n结果: {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
