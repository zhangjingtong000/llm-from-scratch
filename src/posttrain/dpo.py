"""DPO（Direct Preference Optimization）。

## 原理

DPO 的核心洞察：**可以跳过奖励模型，直接用偏好数据优化策略**。

标准的 RLHF 流程是：
  1. 训练奖励模型 R(x, y)
  2. 用 PPO 最大化 E[R] - β·KL(π || π_ref)

DPO 证明第二步有闭式解，可以转化为一个简单的分类损失：

    L_DPO = -log σ( β·log(π(y_w|x)/π_ref(y_w|x))
                   - β·log(π(y_l|x)/π_ref(y_l|x)) )

其中：
  y_w : 偏好的回答（winner）
  y_l : 不偏好的回答（loser）
  π_ref : 参考模型（通常是 SFT 后的模型，冻结）
  β : 控制偏离参考模型的程度

## 为什么 DPO 适合本项目

  - **无需训练奖励模型**：省一次完整训练
  - **无需在线采样**：比 PPO 稳定得多，适合小规模实验
  - **实现简单**：核心就是一个二分类损失

## 对照实验的决策点

  1. **β 的取值**：0.1 / 0.5 / 1.0 / 5.0
     β 小 → 更贴近参考模型；β 大 → 更激进地偏离
  2. **参考模型的选择**：SFT 模型 vs 原始预训练模型
  3. **数据量**：偏好对数量的影响

## 数据构造

本项目没有现成偏好数据，需要构造。方案：

  1. **合成偏好对**：对同一 prompt 生成两个回答，
     用启发式规则判定优劣（如长度、是否包含关键信息）
  2. **构造"好vs坏"**：好回答取真实文本，坏回答取随机打乱的版本

方案 2 的好处是**真值明确**（我们知道哪个更好），
适合验证 DPO 实现是否正确。

**报告中需说明**：合成偏好数据的分布与真实人类偏好有差距，
DPO 的效果不能外推到真实对齐场景。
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
import torch.nn.functional as F  # noqa: E402

from model.transformer import ModelConfig, Transformer  # noqa: E402
from tokenizer.bpe import BPETokenizer  # noqa: E402


# ================================================================ 数据
@dataclass
class PreferencePair:
    """一条偏好数据。"""

    prompt: str
    chosen: str      # 偏好的回答
    rejected: str    # 不偏好的回答

    def to_dict(self) -> dict:
        return {"prompt": self.prompt, "chosen": self.chosen,
                "rejected": self.rejected}


def make_arith_preferences(
    n: int = 200,
    seed: int = 42,
    a_range: tuple[int, int] = (0, 19),
    b_range: tuple[int, int] = (0, 9),
    mode: str = "near",
) -> list[PreferencePair]:
    """构造算术任务的偏好对（用于 SFT / DPO / RLVR 三件套对照）。

    ## 为什么不能用默认的合成偏好数据

    `make_synthetic_preferences` 构造的是「连贯 vs 混乱」的文本偏好，
    与算术能力无关。要让 DPO 与 SFT / GRPO 在**同一任务**上可比，
    偏好对必须落在 `{a} + {b} =` 这个格式上（与 SFT / GRPO 一致）。

    ## rejected 的设计是关键

    - `mode="near"`：rejected 取**邻近的错误数值**（±1、±2、±10）。
      这迫使 DPO 做**数值上的精细区分**，而不是"只要输出数字就行"。
    - `mode="random"`：rejected 取范围内的任意其他数值。
      对照组，用来检验「邻近错误」是否真的比随机错误更有效。

    这是一个刻意的对照设计：若 DPO 只学会了"输出数字"这一粗粒度区分，
    near 与 random 的效果应当相同；若 near 更好，说明它确实在数值维度
    上学到了东西。

    ## 局限（必须说明）

    `chosen` 是**字符串形式的正确答案**，不是模型自己采样的正例。
    因此本实验测的是「DPO 能否用偏好信号注入算术能力」，
    而不是标准 DPO 的「对齐模型已有的输出分布」。
    """
    rng = np.random.RandomState(seed)
    total = ((a_range[1] - a_range[0] + 1)
             * (b_range[1] - b_range[0] + 1))
    n = min(n, total)

    seen: set[tuple[int, int]] = set()
    pairs: list[PreferencePair] = []
    guard = 0
    while len(pairs) < n and guard < n * 400:
        guard += 1
        a = int(rng.randint(a_range[0], a_range[1] + 1))
        b = int(rng.randint(b_range[0], b_range[1] + 1))
        if (a, b) in seen:
            continue
        seen.add((a, b))
        ans = a + b

        if mode == "near":
            cands = [ans + 1, ans - 1, ans + 2, ans - 2, ans + 10, ans - 10]
        else:
            cands = [ans + d for d in range(-25, 26)]
        cands = [c for c in cands if c != ans and c >= 0]
        if not cands:
            continue
        pairs.append(PreferencePair(
            prompt=f"{a} + {b} =",
            chosen=str(ans),
            rejected=str(cands[int(rng.randint(0, len(cands)))]),
        ))
    return pairs


def make_synthetic_preferences(n: int = 1000, seed: int = 42) -> list[PreferencePair]:
    """构造合成偏好数据。

    ## 构造方式（真值明确）

    对每个 prompt：
      - chosen   : 一个连贯、有信息量的回答
      - rejected : 该回答的**扰动版本**（打乱句子顺序 / 重复 / 截断）

    扰动版本在语义上明显更差，因此"哪个更好"有明确真值。
    这让 DPO 的实现正确性可以被验证：
    **若 DPO 实现正确，训练后模型对 chosen 的偏好应该上升。**

    ## 局限

    这种构造方式产生的偏好差异过于明显（"连贯 vs 混乱"），
    与真实人类偏好的微妙差异（如"简洁 vs 冗长"、"礼貌 vs 直接"）
    不同。因此本实验验证的是**流程正确性**，而非对齐效果。
    """
    rng = np.random.RandomState(seed)

    facts = [
        ("What is machine learning?",
         "Machine learning is a branch of artificial intelligence that "
         "enables systems to learn from data and improve from experience "
         "without being explicitly programmed."),
        ("Explain neural networks.",
         "Neural networks are computing systems loosely inspired by biological "
         "neurons. They consist of layers of interconnected nodes that "
         "transform input data through weighted connections and activation functions."),
        ("What is gradient descent?",
         "Gradient descent is an iterative optimization algorithm. It computes "
         "the gradient of the loss function and updates parameters in the "
         "opposite direction, gradually reducing the error."),
        ("How does tokenization work?",
         "Tokenization splits text into smaller units called tokens. Common "
         "approaches include byte-pair encoding, which iteratively merges "
         "frequent character pairs to build a vocabulary."),
        ("Why is attention important?",
         "Attention allows models to weigh the relevance of different input "
         "positions when producing each output. It enables capturing long-range "
         "dependencies that sequential models struggle with."),
    ]

    pairs: list[PreferencePair] = []
    for i in range(n):
        prompt, good = facts[i % len(facts)]

        # 构造"坏"回答
        mode = i % 3
        if mode == 0:
            # 打乱句子顺序
            sents = [s.strip() for s in good.split(". ") if s.strip()]
            rng.shuffle(sents)
            bad = " ".join(sents)
        elif mode == 1:
            # 重复片段
            bad = (good[: len(good) // 2] + " ") * 3
        else:
            # 截断且加入无关内容
            bad = good[: len(good) // 3] + " " + "unrelated words here " * 5

        pairs.append(PreferencePair(prompt=prompt, chosen=good, rejected=bad))

    perm = rng.permutation(len(pairs))
    return [pairs[i] for i in perm]


class PreferenceDataset:
    """DPO 数据集。

    对每条偏好数据，构造两组 token 序列：
      (prompt+chosen, prompt+rejected)
    并计算各自的**回答部分**的 token 范围，用于 log-prob 计算。
    """

    def __init__(
        self,
        pairs: list[PreferencePair],
        tok: BPETokenizer,
        max_len: int = 384,
        max_prompt_len: int = 128,
    ) -> None:
        self.max_len = max_len
        self.samples: list[dict] = []

        special = tok.special_to_id
        n_skipped = 0

        for pair in pairs:
            # prompt 部分：<|user|>prompt<|assistant|>
            prompt_ids = ([special["<|user|>"]]
                          + tok.encode(pair.prompt)[:max_prompt_len]
                          + [special["<|assistant|>"]])

            chosen_ids = tok.encode(pair.chosen) + [special["<|eos|>"]]
            rejected_ids = tok.encode(pair.rejected) + [special["<|eos|>"]]

            # 各自拼接
            chosen_full = prompt_ids + chosen_ids
            rejected_full = prompt_ids + rejected_ids

            if len(chosen_full) > max_len or len(rejected_full) > max_len:
                # 分别截断回答部分
                avail_c = max_len - len(prompt_ids)
                avail_r = max_len - len(prompt_ids)
                if avail_c < 4 or avail_r < 4:
                    n_skipped += 1
                    continue
                chosen_ids = chosen_ids[:avail_c]
                rejected_ids = rejected_ids[:avail_r]
                chosen_full = prompt_ids + chosen_ids
                rejected_full = prompt_ids + rejected_ids

            self.samples.append({
                "prompt_len": len(prompt_ids),
                "chosen_ids": chosen_full,
                "chosen_resp_len": len(chosen_ids),
                "rejected_ids": rejected_full,
                "rejected_resp_len": len(rejected_ids),
            })

        self.n_skipped = n_skipped

    def __len__(self) -> int:
        return len(self.samples)

    def get_batch(
        self,
        batch_size: int,
        device: torch.device,
        rng: np.random.Generator,
        pad_id: int = 0,
    ) -> dict[str, torch.Tensor]:
        """取一个 batch。

        返回 chosen 与 rejected 的输入及其**回答部分的掩码**。
        """
        idx = rng.integers(0, len(self.samples), size=batch_size)
        batch = [self.samples[i] for i in idx]

        def pad_sequences(seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
            max_len = max(len(s) for s in seqs)
            max_len = ((max_len + 7) // 8) * 8
            arr = np.full((len(seqs), max_len), pad_id, dtype=np.int64)
            mask = np.zeros((len(seqs), max_len), dtype=np.float32)
            for i, s in enumerate(seqs):
                arr[i, :len(s)] = s
            return torch.from_numpy(arr), torch.from_numpy(mask)

        chosen_x, _ = pad_sequences([b["chosen_ids"] for b in batch])
        rejected_x, _ = pad_sequences([b["rejected_ids"] for b in batch])

        # 回答部分的 mask（1 表示该位置属于回答，参与 log-prob 计算）
        c_mask = np.zeros_like(chosen_x.numpy(), dtype=np.float32)
        r_mask = np.zeros_like(rejected_x.numpy(), dtype=np.float32)
        for i, b in enumerate(batch):
            c_start = b["prompt_len"]
            c_mask[i, c_start:c_start + b["chosen_resp_len"]] = 1.0
            r_start = b["prompt_len"]
            r_mask[i, r_start:r_start + b["rejected_resp_len"]] = 1.0

        return {
            "chosen_x": chosen_x.to(device),
            "chosen_mask": torch.from_numpy(c_mask).to(device),
            "rejected_x": rejected_x.to(device),
            "rejected_mask": torch.from_numpy(r_mask).to(device),
        }


# ================================================================ DPO
def compute_response_logprob(
    model: Transformer,
    input_ids: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """计算回答部分的**平均对数概率**。

    ## 关键实现细节

    1. **错位对齐**：语言模型预测的是"下一个 token"，
       因此 logits[:, i] 对应的是 input_ids[:, i+1]。
       计算 log-prob 时要用 logits[:, :-1] 对 input_ids[:, 1:]。

    2. **用平均而非求和**：DPO 原论文用求和，但平均在
       不同长度的回答间更可比。本实现用平均，并在报告中说明。

    3. **mask 对齐**：response_mask 也要相应错位。

    Returns:
        (batch,) 每条样本回答部分的平均 log-prob
    """
    out = model(input_ids)
    logits = out["logits"]                      # (B, L, V)

    # 错位：预测位置 i 的目标是 i+1
    shift_logits = logits[:, :-1, :]            # (B, L-1, V)
    shift_targets = input_ids[:, 1:]            # (B, L-1)
    shift_mask = response_mask[:, 1:]           # (B, L-1) 与目标对齐

    # log_softmax 后取出目标 token 的 log-prob
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_logp = log_probs.gather(
        dim=-1, index=shift_targets.unsqueeze(-1)
    ).squeeze(-1)                                # (B, L-1)

    # 按 mask 加权平均
    masked = token_logp * shift_mask
    n_tokens = shift_mask.sum(dim=-1).clamp(min=1.0)
    return masked.sum(dim=-1) / n_tokens


@dataclass
class DPOConfig:
    """DPO 训练配置。"""

    model: dict = field(default_factory=dict)
    ref_model: dict | None = None
    tokenizer_path: str = ""
    # 预训练 checkpoint。DPO 强烈依赖一个有能力的基座：
    # 参考模型 π_ref 的 log-prob 需要有区分度，否则隐式奖励无意义。
    pretrained_checkpoint: str = ""
    # 是否用 SFT 后的模型作为参考（否则用同一 checkpoint）
    sft_checkpoint: str = ""
    max_len: int = 384
    micro_batch: int = 4
    grad_accum: int = 4
    lr: float = 5e-5
    beta: float = 0.1          # DPO 的 β 参数
    max_steps: int = 200
    dtype: str = "bf16"
    seed: int = 42
    eval_ratio: float = 0.15
    use_sft_reference: bool = False
    # ---- 数据模式（三件套对照用）
    # "synthetic"    : 「连贯 vs 混乱」的文本偏好（原默认，验证流程）
    # "arith_near"   : 算术任务，rejected = 邻近错误数值（±1/±2/±10）
    # "arith_random" : 算术任务，rejected = 任意错误数值（对照组）
    data_mode: str = "synthetic"
    a_range: tuple[int, int] = (0, 19)
    b_range: tuple[int, int] = (0, 9)
    n_arith: int = 200
    # ---- 保存
    out_dir: str = ""
    run_name: str = "dpo"


def train_dpo(cfg: DPOConfig, verbose: bool = True) -> dict:
    """执行 DPO 训练。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(cfg.seed)

    tok = BPETokenizer.load(cfg.tokenizer_path)

    # ---- 数据
    #
    # `arith_*` 模式用于 SFT / DPO / RLVR 三件套对照：偏好对落在
    # `{a} + {b} =` 格式上，与 SFT / GRPO 的任务完全一致，
    # 这样三者的结果才可比。
    if cfg.data_mode in ("arith_near", "arith_random"):
        mode = "near" if cfg.data_mode == "arith_near" else "random"
        pairs = make_arith_preferences(
            cfg.n_arith, seed=cfg.seed,
            a_range=cfg.a_range, b_range=cfg.b_range, mode=mode)
        if verbose:
            print(f"[数据] 模式 = {cfg.data_mode}（算术偏好对，"
                  f"a∈{cfg.a_range} b∈{cfg.b_range}，rejected={mode}）")
    else:
        pairs = make_synthetic_preferences(1200, seed=cfg.seed)
        if verbose:
            print("[数据] 模式 = synthetic（连贯 vs 混乱，验证流程）")
    n_eval = int(len(pairs) * cfg.eval_ratio)
    train_pairs = pairs[n_eval:]
    eval_pairs = pairs[:n_eval]

    train_ds = PreferenceDataset(train_pairs, tok, max_len=cfg.max_len)
    eval_ds = PreferenceDataset(eval_pairs, tok, max_len=cfg.max_len)

    if verbose:
        print(f"[数据] 训练 {len(train_ds)} 对, 验证 {len(eval_ds)} 对")
        if train_ds.n_skipped:
            print(f"       跳过 {train_ds.n_skipped} 对（prompt 过长）")

    # ---- 策略模型
    mcfg = ModelConfig(**cfg.model)

    if cfg.pretrained_checkpoint:
        from train.checkpoint import load_pretrained
        policy, _, meta = load_pretrained(
            cfg.pretrained_checkpoint, device=str(device), verbose=verbose,
        )
        if verbose:
            print(f"[模型] 已加载预训练权重 (step {meta['step']})")
    else:
        policy = Transformer(mcfg).to(device)
        if verbose:
            print("[模型] ⚠ 使用随机初始化（仅验证流程，不能判断效果）")

    total_params = policy.n_params()

    # ---- 参考模型（冻结）
    # 若提供了 sft_checkpoint 则用它作参考（标准 DPO 做法：
    # π_ref 应该是 SFT 后的模型），否则用策略模型的初始副本。
    ref_source = cfg.sft_checkpoint or cfg.pretrained_checkpoint
    if ref_source:
        from train.checkpoint import load_pretrained
        ref_model, _, _ = load_pretrained(
            ref_source, device=str(device), verbose=False,
        )
    else:
        ref_cfg = ModelConfig(**cfg.ref_model) if cfg.ref_model else ModelConfig(**cfg.model)
        ref_model = Transformer(ref_cfg).to(device)
        ref_model.load_state_dict(policy.state_dict())

    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    if verbose:
        print(f"[模型] 策略 {total_params:,} 参数，参考模型已冻结")

    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr,
                            betas=(0.9, 0.95), weight_decay=0.01, fused=True)

    total_steps = cfg.max_steps
    warmup = max(1, int(total_steps * 0.05))

    def lr_at(step: int) -> float:
        if step < warmup:
            return cfg.lr * (step + 1) / warmup
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    policy.train()
    losses: list[float] = []
    implicit_rewards: list[float] = []   # 用于监控
    accuracies: list[float] = []         # chosen 的 logprob 高于 rejected 的比例
    t0 = time.perf_counter()

    for step in range(total_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_acc = 0.0

        for _ in range(cfg.grad_accum):
            batch = train_ds.get_batch(cfg.micro_batch, device, rng)

            # 策略模型的 log-prob
            with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=(device.type == "cuda")):
                pi_chosen = compute_response_logprob(
                    policy, batch["chosen_x"], batch["chosen_mask"]
                )
                pi_rejected = compute_response_logprob(
                    policy, batch["rejected_x"], batch["rejected_mask"]
                )

            # 参考模型的 log-prob（无需梯度）
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                        enabled=(device.type == "cuda")):
                    ref_chosen = compute_response_logprob(
                        ref_model, batch["chosen_x"], batch["chosen_mask"]
                    )
                    ref_rejected = compute_response_logprob(
                        ref_model, batch["rejected_x"], batch["rejected_mask"]
                    )

            # DPO 损失
            # logits = β * [ (log π_w - log π_ref_w) - (log π_l - log π_ref_l) ]
            chosen_reward = cfg.beta * (pi_chosen - ref_chosen)
            rejected_reward = cfg.beta * (pi_rejected - ref_rejected)
            logits_diff = chosen_reward - rejected_reward

            loss = -F.logsigmoid(logits_diff).mean() / cfg.grad_accum
            loss.backward()

            step_loss += loss.item()
            with torch.no_grad():
                step_acc += (logits_diff > 0).float().mean().item()
                implicit_rewards.append(chosen_reward.mean().item())

        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        losses.append(step_loss)
        accuracies.append(step_acc / cfg.grad_accum)

        if verbose and (step + 1) % max(total_steps // 10, 1) == 0:
            print(f"  step {step+1:>4}/{total_steps}  loss {step_loss:.4f}  "
                  f"偏好准确率 {accuracies[-1]:.1%}  "
                  f"隐式奖励 {implicit_rewards[-1]:+.4f}")

    elapsed = time.perf_counter() - t0

    # ---- 评估
    policy.eval()
    eval_rng = np.random.default_rng(999)
    eval_accs: list[float] = []
    eval_margins: list[float] = []

    with torch.no_grad():
        for _ in range(20):
            batch = eval_ds.get_batch(cfg.micro_batch, device, eval_rng)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=(device.type == "cuda")):
                pi_c = compute_response_logprob(policy, batch["chosen_x"],
                                                batch["chosen_mask"])
                pi_r = compute_response_logprob(policy, batch["rejected_x"],
                                                batch["rejected_mask"])
                ref_c = compute_response_logprob(ref_model, batch["chosen_x"],
                                                 batch["chosen_mask"])
                ref_r = compute_response_logprob(ref_model, batch["rejected_x"],
                                                 batch["rejected_mask"])
            margin = cfg.beta * ((pi_c - ref_c) - (pi_r - ref_r))
            eval_accs.append((margin > 0).float().mean().item())
            eval_margins.append(margin.mean().item())

    peak_mem = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0

    result = {
        "beta": cfg.beta,
        "total_params": total_params,
        "final_eval_accuracy": float(np.mean(eval_accs)),
        "final_eval_margin": float(np.mean(eval_margins)),
        "train_loss_first10": float(np.mean(losses[:10])),
        "train_loss_last10": float(np.mean(losses[-10:])),
        "final_train_accuracy": float(np.mean(accuracies[-10:])),
        "loss_curve": losses[-100:],       # 只保留尾部
        "accuracy_curve": accuracies[-100:],
        "elapsed_sec": elapsed,
        "peak_mem_mb": peak_mem,
        "n_train": len(train_ds),
        "n_eval": len(eval_ds),
        "config": {
            "lr": cfg.lr, "beta": cfg.beta, "max_steps": cfg.max_steps,
            "micro_batch": cfg.micro_batch, "grad_accum": cfg.grad_accum,
            "max_len": cfg.max_len,
        },
    }

    # ---- 保存 checkpoint
    #
    # ## 为什么要加这一段
    #
    # 此前的 DPO 实验**没有保存模型**，于是跑了三次 DPO
    # （`posttrain_dpo.json`、`posttrain_dpo_realbase.json`、
    # `posttrain_dpo_step4000.json`）却无法回答一个基本问题：
    # **DPO 之后的模型生成能力变了吗？**
    # 报告的「偏好准确率 90%」只说明模型会给 chosen 更高的 log-prob，
    # 不能说明它在 prompt 上真的输出正确答案。
    #
    # 与 SFT 曾经的问题完全同构（训练成功但模型对象被丢弃），
    # 所以这里显式保存。
    model_path = ""
    if cfg.out_dir:
        out_path = Path(cfg.out_dir) / f"{cfg.run_name}.pt"
        if not out_path.is_absolute():
            out_path = Path(__file__).resolve().parents[2] / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "step": cfg.max_steps,
            "model_state": policy.state_dict(),
            "optimizer_state": {},
            "config": {"model": cfg.model, "stage": "dpo",
                       "beta": cfg.beta, "data_mode": cfg.data_mode},
        }, out_path)
        model_path = str(out_path)
        if verbose:
            print(f"[保存] {out_path}")

    result["model_path"] = model_path
    result["data_mode"] = cfg.data_mode

    if verbose:
        print(f"\n[DPO 完成]")
        print(f"  β = {cfg.beta}")
        print(f"  验证偏好准确率: {result['final_eval_accuracy']:.1%}")
        print(f"  验证隐式奖励边际: {result['final_eval_margin']:+.4f}")
        print(f"  训练损失: {result['train_loss_first10']:.4f} -> "
              f"{result['train_loss_last10']:.4f}")
        print(f"  耗时: {elapsed:.1f}s, 峰值显存: {peak_mem:.0f} MB")

    return result


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="DPO 训练")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--pretrained", default="",
                    help="预训练 checkpoint 路径")
    ap.add_argument("--sft-reference", default="",
                    help="作为 π_ref 的 SFT checkpoint（可选）")
    ap.add_argument("--vocab-size", type=int, default=32000)
    ap.add_argument("--preset", default="0.1b", choices=["tiny", "small", "0.1b"])
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-mode", default="synthetic",
                    choices=["synthetic", "arith_near", "arith_random"],
                    help="synthetic = 原文本偏好；arith_* = 算术偏好对"
                         "（用于三件套对照）")
    ap.add_argument("--a-max", type=int, default=19)
    ap.add_argument("--b-max", type=int, default=9)
    ap.add_argument("--n-arith", type=int, default=200)
    ap.add_argument("--out-dir", default="",
                    help="提供时保存 checkpoint（此前缺失，导致 DPO "
                         "结果无法做生成能力评估）")
    ap.add_argument("--run-name", default="dpo")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from model.transformer import CONFIG_PRESETS
    mcfg = CONFIG_PRESETS[args.preset](vocab_size=args.vocab_size)
    mcfg.max_seq_len = max(args.max_len, mcfg.max_seq_len)

    cfg = DPOConfig(
        model=mcfg.__dict__.copy(),
        tokenizer_path=args.tokenizer,
        pretrained_checkpoint=args.pretrained,
        sft_checkpoint=args.sft_reference,
        max_len=args.max_len,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        lr=args.lr,
        beta=args.beta,
        max_steps=args.max_steps,
        seed=args.seed,
        data_mode=args.data_mode,
        a_range=(0, args.a_max),
        b_range=(0, args.b_max),
        n_arith=args.n_arith,
        out_dir=args.out_dir,
        run_name=args.run_name,
    )

    result = train_dpo(cfg)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"\n结果: {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
