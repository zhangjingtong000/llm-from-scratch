"""GRPO（Group Relative Policy Optimization）的最小正确实现。

## 为什么是这个算法

项目的 RLVR 此前走的是**拒绝采样微调**（只对采到的正确回答做 SFT）。
它有两条根本缺陷：

  1. **只强化正样本、错误答案完全丢弃** —— 没有负梯度，
     无法学会"不要输出错的"；
  2. **需要先采到正样本** —— 一旦 pass@1 = 0 就完全无样本可用。

GRPO 用**组内相对奖励**取代绝对奖励，不需要 value network：

    A_i = (R_i - mean(R_group)) / (std(R_group) + eps)

只要同一 prompt 的 G 次采样**存在差异**，就有非零梯度。

## 数学必然性：为什么"方差为 0"是致命的

组内奖励全同时 `R_i - mean = 0`，于是 `A_i = 0`，
策略梯度 `-A_i * ∇log π` 恒为零。这不是数值问题、不是超参问题：

  - **LILO**（NeurIPS 2025, arXiv 2502.12272）证明了期望策略改进
    被问题可学习性约束，「全对」与「全错」在策略梯度意义上是
    同一类无效样本；
  - **DAPO**（arXiv 2503.14476）式(11) 因此提出 dynamic sampling：
    过采样并丢弃 accuracy = 0 与 accuracy = 1 的 prompt。

本项目实测（`experiments/difficulty_ladder.json` +
`experiments/temperature_variance.json`）：

  - 只调难度：最佳档位（a∈0..19, b∈0..9）的可用题只有 **6%**；
  - **加入采样温度**：同一档在 T=1.5 上跳到 **46%**。
    原因是 SFT 把策略熵压得极低（8 次采样平均只有 2.28 种不同输出），
    必须升温才能恢复组内多样性。

因此本实现的默认配置就是 `difficulty=L1, temperature=1.5`。

## 与三个参考实现的一致性

逐项核对过 TRL / OpenRLHF / verl 的源码（见
`reference/子代理_GRPO参考实现.md`）：

  - advantage 组内标准化 —— 三者一致
  - **clipped 策略损失取 max 而不是 min**（dual-clip PPO 形式）
  - **KL 用 k3 估计器**（`exp(Δ) - Δ - 1`），默认系数 0（TRL 的 `beta` 默认也是 0）
  - **采样不截断**（`top_k=0, top_p=1.0`）—— 否则 token 级 IS ratio
    无法修正分布截断
  - **算 log π_θ 时温度为采样温度**（OpenRLHF 的做法是显式
    `logits.div_(T)`；**TRL 没做这件事**，复刻时要留心）

## 用法

    python -m src.posttrain.grpo --tokenizer ... --pretrained ... \\
        --max-steps 200 --out experiments/grpo_L1.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from posttrain.rlvr import VerifiableTask  # noqa: E402
from posttrain.strict_verifier import verify_true  # noqa: E402
from tokenizer.bpe import BPETokenizer  # noqa: E402
from train.checkpoint import load_pretrained  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


# ================================================================ 配置
@dataclass
class GRPOConfig:
    """GRPO 训练配置。

    默认值取自本项目实测得到的可用区间，不是照抄论文。
    """

    tokenizer_path: str = ""
    pretrained_checkpoint: str = ""

    # ---- 难度（实测：L1 在 T=1.5 下有 46% 的题可用）
    #
    # a_min 与 a_max 共同定义操作数范围。课程实验需要「只训练某个区间」，
    # 因此必须能设下界 —— 否则若把 a∈0..19（已会）与 a∈20..49（不会）
    # 混在同一个池里，已会的题会因为 reward 高而持续占据可用组，
    # 把梯度预算全部吃掉，新范围永远学不到。
    a_range: tuple[int, int] = (0, 19)
    b_range: tuple[int, int] = (0, 9)
    # ---- 多区间混合（若设置，优先级高于 a_range）
    #
    # 格式：``"0-19:0.6,20-49:0.4"``
    #
    # ## 为什么权重必须显式指定，不能交给区间长度
    #
    # GRPO 的梯度只来自「组内有方差」的题，而**已掌握能力的可用组天然稀薄**
    # —— 实测 L0（greedy 100%）在 T=1.5 下可用组只有 **16%**，
    # 因为 84% 的组是全对（零方差）。
    #
    # 于是均匀混合时：a∈0..49 里 L0 只占 20%，每步 32 个 prompt 中
    # L0 期望 6.4 个 × 16% ≈ **1.0 个可用组**，而 a∈20..49 贡献约 6.5 个。
    # 差 6.5 倍 —— 旧范围的锚定信号被自然权重稀释掉了。
    # 要让 L0 每步贡献约 3 个可用组，它需要占 prompt 的约 **59%**。
    mix: str = ""

    # ---- 采样
    group_size: int = 8          # 每个 prompt 采样几条（G）
    n_prompts: int = 32          # 每步用几个 prompt（batch 的组数）
    max_new_tokens: int = 8
    temperature: float = 1.5     # **关键超参**：实测 1.5 是最佳点
    top_k: int = 0               # 0 = 不截断（与 TRL/OpenRLHF/verl 一致）

    # ---- 优化
    lr: float = 1e-6
    max_steps: int = 200
    micro_batch: int = 16        # 一次前向算多少个 (prompt, completion) 对
    clip_ratio: float = 0.2
    kl_coef: float = 0.0         # k3 KL 系数；0 表示不加载参考模型
    max_len: int = 64
    grad_clip: float = 1.0

    # ---- 数据卫生
    filter_zero_variance: bool = True   # 丢掉组内奖励全同的 prompt
    seed: int = 42
    dtype: str = "bf16"

    # ---- 保存
    out_dir: str = ""            # 提供时自动保存 checkpoint
    run_name: str = "grpo"


# ================================================================ 任务
def make_arith_tasks(a_range: tuple[int, int], b_range: tuple[int, int],
                     n: int, seed: int = 42) -> list[VerifiableTask]:
    """生成 `{a} + {b} =` 形式的声明式加法任务。

    格式与 SFT 阶段完全一致 —— 这一点很重要，因为实测
    `What is X + Y?` 的答案概率只有 `X + Y =` 的 1/104。
    """
    rng = random.Random(seed)
    seen: set[tuple[int, int]] = set()
    tasks: list[VerifiableTask] = []
    guard = 0
    total = ((a_range[1] - a_range[0] + 1) * (b_range[1] - b_range[0] + 1))
    want = min(n, total)
    while len(tasks) < want and guard < want * 400:
        guard += 1
        a = rng.randint(*a_range)
        b = rng.randint(*b_range)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        tasks.append(VerifiableTask(
            task_id=f"decl-{a}-{b}",
            prompt=f"{a} + {b} =",
            answer=str(a + b),
            task_type="decl_add",
        ))
    return tasks


def parse_mix(spec: str) -> list[tuple[int, int, float]]:
    """解析多区间混合规格。

    格式：``"0-19:0.6,20-49:0.4"`` → ``[(0, 19, 0.6), (20, 49, 0.4)]``

    权重是**每步抽取 prompt 数的比例**，与区间包含多少个整数无关 ——
    这是刻意的：GRPO 中「已掌握」区间需要被超额表示才能提供足够梯度
    （见 `GRPOConfig.mix` 的说明）。
    """
    out: list[tuple[int, int, float]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        rng_part, _, w_part = part.partition(":")
        lo_s, _, hi_s = rng_part.partition("-")
        lo, hi = int(lo_s), int(hi_s)
        w = float(w_part) if w_part else 1.0
        if lo > hi:
            lo, hi = hi, lo
        out.append((lo, hi, w))
    if not out:
        raise ValueError(f"无法解析 mix 规格: {spec!r}")
    return out


class _AnswerView:
    """`verify_true` 需要的最小任务接口。"""

    __slots__ = ("answer",)

    def __init__(self, answer: str) -> None:
        self.answer = answer


# ================================================================ 核心数学
def group_advantages(rewards: torch.Tensor, group_size: int,
                     eps: float = 1e-4) -> torch.Tensor:
    """组内标准化优势。

    ## 形状约定

    ``rewards`` 是 (n_groups * group_size,) 的扁平张量，
    按组连续排列：``[g0r0, g0r1, ..., g0rG, g1r0, ...]``。

    ## std = 0 时怎么办

    ``A = (R - mean) / (std + eps)``。组内奖励全同时 ``R - mean = 0``，
    分子为零，所以 ``A`` 自然全为 0 —— **不需要额外的 if 分支**。
    eps 只是防止除零，不改变这个结论。

    这一点是本实现最重要的语义：全对组与全错组都**不产生梯度**。
    """
    r = rewards.view(-1, group_size)
    mean = r.mean(dim=1, keepdim=True)
    # unbiased=False：与 TRL 的 torch.std 默认行为对齐；
    # 用无偏估计会让 G=2 的组方差偏大，属实现细节差异
    std = r.std(dim=1, keepdim=True, unbiased=False)
    adv = (r - mean) / (std + eps)
    return adv.view(-1)


def grpo_policy_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip_ratio: float = 0.2,
    ref_log_probs: torch.Tensor | None = None,
    kl_coef: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    """逐 token 的 clipped 策略损失（dual-clip PPO 形式）。

    ## 为什么是 max 而不是 min

        pg1 = -A * ratio
        pg2 = -A * clamp(ratio, 1-c, 1+c)
        loss = max(pg1, pg2)

    这是 PPO 原论文的写法。`max` 使目标成为策略改进的**下界**，
    从而对"ratio 朝不利方向偏移"施加上限惩罚。
    （部分实现写 `min`，那是另一种变体，会**鼓励**偏移。）

    ## KL 估计器

    默认用 **k3**：``KL ≈ exp(Δ) - Δ - 1``，其中 ``Δ = log π_ref - log π_θ``。
    k3 无偏且方差低（Schulman 的 low-var KL）。

    Returns:
        (loss, 诊断字典)
    """
    ratio = torch.exp(log_probs - old_log_probs)

    pg1 = -advantages.unsqueeze(-1) * ratio
    pg2 = -advantages.unsqueeze(-1) * torch.clamp(
        ratio, 1.0 - clip_ratio, 1.0 + clip_ratio)
    per_token = torch.max(pg1, pg2)

    diag = {
        "ratio_mean": float((ratio * mask).sum() / mask.sum().clamp(min=1)),
        "clip_frac": float(((ratio - 1.0).abs() > clip_ratio).float()
                           .mul(mask).sum() / mask.sum().clamp(min=1)),
    }

    if kl_coef > 0.0 and ref_log_probs is not None:
        log_r = ref_log_probs - log_probs
        kl = torch.exp(log_r) - log_r - 1.0
        per_token = per_token + kl_coef * kl
        diag["kl"] = float((kl * mask).sum() / mask.sum().clamp(min=1))

    # 只在 completion token 上平均（与 TRL 的 token-mean 归一化一致）
    loss = (per_token * mask).sum() / mask.sum().clamp(min=1)
    return loss, diag


# ================================================================ 前向
def compute_completion_log_probs(
    model,
    tok: BPETokenizer,
    prompts: list[str],
    completions: list[str],
    device: torch.device,
    temperature: float = 1.0,
    max_len: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """算每个 completion（含 EOS）的逐 token log π_θ。

    ## 为什么这里可以安全地右 padding

    生成时右 padding 是致命的（`logits[:, -1]` 会取到 pad 位置，
    见 `scripts/verify_sampling_padding_bug.py`）。但**算 log-prob 不同**：
    因果 mask 保证 `logits[j]` 只依赖 `x[0..j]`，
    所以右侧的 pad 不会污染任何真实位置的输出。

    ## 温度

    ``logits / temperature`` —— 必须与采样温度一致，
    否则 ``ratio = exp(logp_new - logp_old)`` 在初始步就不等于 1。

    Returns:
        (log_probs, mask)，形状均为 (B, L-1)
    """
    special = tok.special_to_id
    pad_id = special["<|pad|>"]

    seqs: list[list[int]] = []
    n_prompt: list[int] = []
    for p, c in zip(prompts, completions):
        head = ([special["<|user|>"]] + tok.encode(p)
                + [special["<|assistant|>"]])
        body = tok.encode(c) + [special["<|eos|>"]]
        seqs.append((head + body)[:max_len])
        n_prompt.append(len(head))

    length = max(len(s) for s in seqs)
    b = len(seqs)
    x = torch.full((b, length), pad_id, dtype=torch.long, device=device)
    labels = torch.full((b, length), -100, dtype=torch.long, device=device)

    for i, (ids, np_) in enumerate(zip(seqs, n_prompt)):
        n = len(ids)
        x[i, :n] = torch.tensor(ids, dtype=torch.long, device=device)
        if np_ < n:
            labels[i, np_:n] = torch.tensor(ids[np_:], dtype=torch.long,
                                            device=device)

    # 右移一位：logits[j] 对齐 labels[j+1]
    targets = labels[:, 1:]
    mask = (targets != -100).float()

    logits = model(x[:, :-1])["logits"].float() / max(temperature, 1e-6)
    logp = F.log_softmax(logits, dim=-1)
    safe_targets = targets.clamp(min=0)
    gathered = logp.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    return gathered * mask, mask


# ================================================================ 训练
def train_grpo(cfg: GRPOConfig, verbose: bool = True,
               return_model: bool = False):
    """执行 GRPO 训练。

    Args:
        return_model: 若为 True，返回 ``(result, model)``。

    Returns:
        结果字典；``return_model=True`` 时返回 ``(result, model)``。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(cfg.seed)

    tok = BPETokenizer.load(cfg.tokenizer_path)

    # ---- 任务池
    #
    # 两种模式：
    #   - 单区间（`a_range`）：池 = 该区间的全部组合，每步均匀随机抽
    #   - 多区间混合（`mix`）：每个区间**各自成池**，每步按权重抽取。
    #     这样比例是精确的 —— 不受区间长度、也不受「唯一组合数上限」
    #     影响（若按数量配额分配，a∈0..19 只有 200 个组合，
    #     想要 60% 也拿不到，实际比例会被上限压回去）。
    mix_ranges: list[tuple[int, int, float]] | None = None
    mix_pools: list[list[VerifiableTask]] | None = None
    mix_counts: list[int] = []

    if cfg.mix:
        mix_ranges = parse_mix(cfg.mix)
        total_w = sum(w for _, _, w in mix_ranges)
        mix_pools = []
        for i, (lo, hi, w) in enumerate(mix_ranges):
            n_all = ((hi - lo + 1)
                     * (cfg.b_range[1] - cfg.b_range[0] + 1))
            mix_pools.append(make_arith_tasks(
                (lo, hi), cfg.b_range, n=n_all, seed=cfg.seed + i))
            mix_counts.append(max(1, int(round(cfg.n_prompts * w / total_w))))
        # 修正取整误差，保证每步抽取总数恰为 n_prompts
        diff = cfg.n_prompts - sum(mix_counts)
        if diff:
            mix_counts[0] += diff
        pool = [t for p in mix_pools for t in p]
        if verbose:
            print("[任务] 混合模式（权重 = 每步抽取 prompt 数的比例）：")
            for (lo, hi, w), p, k in zip(mix_ranges, mix_pools, mix_counts):
                print(f"       a∈{lo}..{hi}  权重 {w:.2f}  "
                      f"池 {len(p):>4}  每步抽 {k:>2}")
    else:
        pool = make_arith_tasks(cfg.a_range, cfg.b_range,
                                n=cfg.n_prompts * 20, seed=cfg.seed)
        if verbose:
            print(f"[任务] 池大小 {len(pool)}，格式 `{{a}} + {{b}} =`，"
                  f"a∈{cfg.a_range} b∈{cfg.b_range}")

    # ---- 模型
    model, mcfg, meta = load_pretrained(cfg.pretrained_checkpoint,
                                        cfg.tokenizer_path,
                                        device=str(device), verbose=False)
    if verbose:
        print(f"[模型] {Path(cfg.pretrained_checkpoint).name} "
              f"(step {meta['step']}, {model.n_params()/1e6:.2f}M 参数)")

    # ---- 参考模型（只在需要 KL 时加载）
    ref_model = None
    if cfg.kl_coef > 0.0:
        ref_model, _, _ = load_pretrained(cfg.pretrained_checkpoint,
                                          cfg.tokenizer_path,
                                          device=str(device), verbose=False)
        ref_model.eval()
        for p_ in ref_model.parameters():
            p_.requires_grad_(False)
        if verbose:
            print(f"[参考模型] 已加载（KL 系数 {cfg.kl_coef}，k3 估计器）")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    # 采样用独立入口，避免与训练前向相互干扰
    from posttrain.rlvr import sample_responses  # noqa: E402

    history: list[dict] = []
    t0 = time.perf_counter()
    global_step = 0

    for step in range(cfg.max_steps):
        model.eval()

        # ============================================ 1) 采样
        if mix_pools is not None:
            batch_tasks = []
            for p, k in zip(mix_pools, mix_counts):
                for _ in range(k):
                    batch_tasks.append(p[int(rng.integers(0, len(p)))])
        else:
            batch_tasks = [pool[rng.integers(0, len(pool))]
                           for _ in range(cfg.n_prompts)]
        flat_prompts = [t.prompt for t in batch_tasks
                        for _ in range(cfg.group_size)]

        t_s = time.perf_counter()
        flat_resps = sample_responses(
            model, tok, flat_prompts,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_k=cfg.top_k,
            device=str(device),
            batch_size=cfg.group_size * 4,
        )
        sample_sec = time.perf_counter() - t_s

        # ============================================ 2) 奖励
        rewards = np.zeros(len(flat_resps), dtype=np.float32)
        n_empty = 0
        for i, (t, resp) in enumerate(zip(
                [t for t in batch_tasks for _ in range(cfg.group_size)],
                flat_resps)):
            ok, _ = verify_true(_AnswerView(t.answer), resp,
                                level="exact_only")
            rewards[i] = 1.0 if ok else 0.0
            if not resp.strip():
                n_empty += 1

        rewards_t = torch.from_numpy(rewards).to(device)
        groups = rewards_t.view(cfg.n_prompts, cfg.group_size)
        per_group_sum = groups.sum(dim=1)

        # ---- dynamic sampling：丢掉无方差的组
        if cfg.filter_zero_variance:
            keep = ((per_group_sum > 0)
                    & (per_group_sum < cfg.group_size)).nonzero(
                        as_tuple=False).flatten().tolist()
        else:
            keep = list(range(cfg.n_prompts))

        n_all_zero = int((per_group_sum == 0).sum().item())
        n_all_one = int((per_group_sum == cfg.group_size).sum().item())

        if not keep:
            if verbose:
                print(f"  step {step+1:>4}/{cfg.max_steps}  "
                      f"[跳过] 本批 {cfg.n_prompts} 组全部无方差"
                      f"（全错 {n_all_zero}，全对 {n_all_one}）")
            history.append({
                "step": step + 1, "skipped": True,
                "n_all_zero": n_all_zero, "n_all_one": n_all_one,
            })
            continue

        # 取保留组的 (prompt, completion, reward)
        keep_prompts, keep_resps, keep_rewards = [], [], []
        for g in keep:
            base = g * cfg.group_size
            for k in range(cfg.group_size):
                keep_prompts.append(batch_tasks[g].prompt)
                keep_resps.append(flat_resps[base + k])
                keep_rewards.append(rewards[base + k])

        adv = group_advantages(
            torch.tensor(keep_rewards, dtype=torch.float32, device=device),
            cfg.group_size)
        n_pairs = len(keep_prompts)

        # ============================================ 3) old / ref log-prob
        with torch.no_grad():
            old_logp = torch.zeros(n_pairs, cfg.max_len - 1, device=device)
            mask = torch.zeros(n_pairs, cfg.max_len - 1, device=device)
            for s in range(0, n_pairs, cfg.micro_batch):
                e = min(s + cfg.micro_batch, n_pairs)
                lp, mk = compute_completion_log_probs(
                    model, tok, keep_prompts[s:e], keep_resps[s:e],
                    device, cfg.temperature, cfg.max_len)
                old_logp[s:e, :lp.shape[1]] = lp
                mask[s:e, :mk.shape[1]] = mk

            ref_logp = None
            if ref_model is not None:
                ref_logp = torch.zeros_like(old_logp)
                for s in range(0, n_pairs, cfg.micro_batch):
                    e = min(s + cfg.micro_batch, n_pairs)
                    lp, _ = compute_completion_log_probs(
                        ref_model, tok, keep_prompts[s:e], keep_resps[s:e],
                        device, cfg.temperature, cfg.max_len)
                    ref_logp[s:e, :lp.shape[1]] = lp

        # ============================================ 4) 更新
        model.train()
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        diag: dict = {}
        n_chunks = 0
        for s in range(0, n_pairs, cfg.micro_batch):
            e = min(s + cfg.micro_batch, n_pairs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=(device.type == "cuda")):
                new_logp, mk = compute_completion_log_probs(
                    model, tok, keep_prompts[s:e], keep_resps[s:e],
                    device, cfg.temperature, cfg.max_len)
                loss, d = grpo_policy_loss(
                    new_logp, old_logp[s:e, :new_logp.shape[1]],
                    adv[s:e], mk, cfg.clip_ratio,
                    ref_log_probs=(None if ref_logp is None
                                   else ref_logp[s:e, :new_logp.shape[1]]),
                    kl_coef=cfg.kl_coef)
                (loss / max(1, math.ceil(n_pairs / cfg.micro_batch))
                 ).backward()
            total_loss += float(loss.item())
            diag = d
            n_chunks += 1

        grad_norm = float(torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg.grad_clip))
        opt.step()
        global_step += 1

        # ============================================ 5) 记录
        rec = {
            "step": step + 1, "skipped": False,
            "loss": total_loss / max(n_chunks, 1),
            "grad_norm": grad_norm,
            "mean_reward": float(rewards.mean()),
            "n_groups_total": cfg.n_prompts,
            "n_groups_kept": len(keep),
            "n_groups_all_zero": n_all_zero,
            "n_groups_all_one": n_all_one,
            "frac_usable_groups": len(keep) / cfg.n_prompts,
            "n_empty_responses": n_empty,
            "mean_response_len": float(np.mean([len(r) for r in flat_resps])),
            "sample_sec": sample_sec,
            **diag,
        }
        history.append(rec)

        if verbose and (step + 1) % max(cfg.max_steps // 10, 1) == 0:
            print(f"  step {step+1:>4}/{cfg.max_steps}  "
                  f"loss {rec['loss']:+.5f}  "
                  f"reward {rec['mean_reward']:.3f}  "
                  f"可用组 {len(keep):>2}/{cfg.n_prompts}  "
                  f"ratio {rec.get('ratio_mean', float('nan')):.4f}  "
                  f"gnorm {grad_norm:.3f}")

    elapsed = time.perf_counter() - t0
    peak_mem = (torch.cuda.max_memory_allocated() / 1024**2
                if device.type == "cuda" else 0.0)

    used = [h for h in history if not h.get("skipped")]
    result = {
        "config": {
            "lr": cfg.lr, "max_steps": cfg.max_steps,
            "group_size": cfg.group_size, "n_prompts": cfg.n_prompts,
            "temperature": cfg.temperature, "top_k": cfg.top_k,
            "clip_ratio": cfg.clip_ratio, "kl_coef": cfg.kl_coef,
            "a_range": list(cfg.a_range), "b_range": list(cfg.b_range),
            "filter_zero_variance": cfg.filter_zero_variance,
            "seed": cfg.seed,
        },
        "checkpoint": Path(cfg.pretrained_checkpoint).name,
        "base_step": meta["step"],
        "elapsed_sec": elapsed,
        "peak_mem_mb": peak_mem,
        "global_steps": global_step,
        "n_steps_recorded": len(history),
        "n_steps_skipped": len(history) - len(used),
        "mean_loss": float(np.mean([h["loss"] for h in used]))
        if used else None,
        "mean_usable_group_frac": float(np.mean(
            [h["frac_usable_groups"] for h in used])) if used else None,
        "mean_reward_first10": float(np.mean(
            [h["mean_reward"] for h in used[:10]])) if used else None,
        "mean_reward_last10": float(np.mean(
            [h["mean_reward"] for h in used[-10:]])) if used else None,
        "history": history,
    }

    # ---- 保存 checkpoint（与 pretrain / sft 相同的键约定）
    model_path = ""
    if cfg.out_dir:
        out_path = Path(cfg.out_dir) / f"{cfg.run_name}.pt"
        if not out_path.is_absolute():
            out_path = ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import dataclasses
            mcfg_dict = dataclasses.asdict(mcfg)
        except Exception:  # noqa: BLE001
            mcfg_dict = {}
        torch.save({
            "step": global_step,
            "model_state": model.state_dict(),
            "optimizer_state": {},
            "config": {"model": mcfg_dict, "stage": "grpo"},
        }, out_path)
        model_path = str(out_path)
        if verbose:
            print(f"[保存] {out_path}")

    result["model_path"] = model_path

    if verbose:
        print("\n[GRPO 完成]")
        print(f"  耗时        : {elapsed:.1f}s")
        print(f"  峰值显存    : {peak_mem:.0f} MB")
        print(f"  有效步数    : {global_step}"
              f"（跳过 {result['n_steps_skipped']} 步）")
        print(f"  平均损失    : {result['mean_loss']}")
        print(f"  平均可用组  : "
              f"{(result['mean_usable_group_frac'] or 0)*100:.1f}%")
        print(f"  奖励 first10→last10: {result['mean_reward_first10']} → "
              f"{result['mean_reward_last10']}")

    if return_model:
        return result, model
    return result


# ================================================================ CLI
def main() -> int:
    ap = argparse.ArgumentParser(description="GRPO 训练")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--pretrained", required=True)
    ap.add_argument("--a-min", type=int, default=0)
    ap.add_argument("--a-max", type=int, default=19)
    ap.add_argument("--b-max", type=int, default=9)
    ap.add_argument("--mix", default="",
                    help='多区间加权混合，例如 "0-19:0.6,20-49:0.4"；'
                         "设置后忽略 --a-min/--a-max/--a-max 的区间含义。"
                         "权重是每步抽取 prompt 数的比例 —— "
                         "旧范围需要超额表示才能在 GRPO 里提供足够梯度")
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--n-prompts", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=1.5)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--clip-ratio", type=float, default=0.2)
    ap.add_argument("--kl-coef", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="experiments/checkpoints")
    ap.add_argument("--run-name", default="grpo-L1")
    ap.add_argument("--out", default="experiments/grpo_L1.json")
    args = ap.parse_args()

    cfg = GRPOConfig(
        tokenizer_path=args.tokenizer,
        pretrained_checkpoint=args.pretrained,
        a_range=(args.a_min, args.a_max), b_range=(0, args.b_max),
        mix=args.mix,
        group_size=args.group_size, n_prompts=args.n_prompts,
        temperature=args.temperature, top_k=args.top_k,
        lr=args.lr, max_steps=args.max_steps, micro_batch=args.micro_batch,
        clip_ratio=args.clip_ratio, kl_coef=args.kl_coef,
        max_new_tokens=args.max_new_tokens, seed=args.seed,
        out_dir=args.out_dir, run_name=args.run_name,
    )

    print("=" * 96)
    print("GRPO 训练")
    print("=" * 96)
    diff_desc = (f"mix={cfg.mix}" if cfg.mix
                 else f"a∈{cfg.a_range} b∈{cfg.b_range}")
    print(f"  难度 {diff_desc}  "
          f"G={cfg.group_size}  组数={cfg.n_prompts}  T={cfg.temperature}")
    print(f"  lr={cfg.lr}  steps={cfg.max_steps}  clip={cfg.clip_ratio}  "
          f"kl={cfg.kl_coef}")
    print()

    result, _model = train_grpo(cfg, return_model=True)

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    # history 可能很长，只保留首尾
    save = dict(result)
    hist = save.pop("history")
    save["history_head"] = hist[:50]
    save["history_tail"] = hist[-50:]
    save["history_len"] = len(hist)
    out.write_text(json.dumps(save, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n结果: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
