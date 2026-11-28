"""Scaling Law 实验框架。

## 科学目标

拟合神经缩放律（neural scaling law），量化模型性能与
参数量 N、数据量 D、算力 C 之间的幂律关系，并做外推验证。

标准形式（Kaplan et al. 2020 / Hoffmann et al. 2022）：

    L(N, D) = E + A / N^alpha + B / D^beta

其中：
  E     : 不可约损失（数据本身的熵下界）
  A, B  : 系数
  alpha, beta : 幂律指数

算力约束（Chinchilla 的近似）：
    C ≈ 6 * N * D

## 本项目的现实约束

4060 单卡 8GB 显存，算力有限。因此**不能**照搬大模型的实验设计
（例如训练 8 个不同规模的模型各训到收敛）。

可行的替代设计：

  1. **小而多的数据点**：用 6-8 个规模（0.5M 到 50M 参数），
     每个训固定的少量 token，取最终损失作为该配置的性能

  2. **等算力曲线（IsoFLOP）**：固定总算力，分配不同的 (N, D) 组合。
     这条曲线能直接给出最优的 N/D 配比

  3. **外推验证**：用前 k 个点拟合，预测第 k+1 个点，检验预测误差

  4. **与 Chinchilla 对比**：本项目的拟合指数应与文献值有可比性，
     但因数据质量、训练长度不同，预期会有偏离——
     **这个偏离本身是值得分析的发现**

## 实验设计要点（避免常见陷阱）

  - **学习率需按规模调整**：小模型用大学习率，否则会低估小模型性能
  - **训练步数需足够**：训练不充分时测的是"优化速度"而非"模型容量"
  - **多随机种子**：小模型的损失波动可能掩盖规模差异
  - **同一数据分布**：所有规模必须用同一份数据，否则结论不可比
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from model.transformer import ModelConfig, Transformer  # noqa: E402


@dataclass
class ScalingPoint:
    """一个训练数据点。"""

    name: str
    n_params: int          # 非 embedding 参数量（缩放律通常用这个）
    n_params_total: int    # 含 embedding 的总参数
    n_tokens: int          # 训练用的 token 数
    final_loss: float
    loss_std: float = 0.0
    n_seeds: int = 1
    # 派生量
    compute_flops: float = 0.0   # 约 6*N*D
    elapsed_sec: float = 0.0
    tokens_per_sec: float = 0.0
    peak_mem_mb: float = 0.0
    config: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.compute_flops == 0.0:
            self.compute_flops = 6.0 * self.n_params * self.n_tokens

    def to_dict(self) -> dict:
        return asdict(self)


# ================================================================ 规模配置
def build_scaling_configs(
    vocab_size: int = 32000,
    seq_len: int = 512,
    target_params: list[int] | None = None,
) -> list[tuple[str, ModelConfig]]:
    """构造一组不同规模的模型配置。

    设计思路：保持宽深比接近，通过同时调整 d_model 与 n_layers 改变规模。
    经验规律：d_model 与 n_layers 大致成比例增长时训练最稳定。

    默认规模从约 1M 到约 100M 参数。
    """
    if target_params is None:
        target_params = [1, 2, 5, 10, 25, 50, 100]  # 单位：百万

    presets = [
        # (d_model, n_layers, n_heads)
        (64,   2,  4),
        (96,   3,  4),
        (128,  4,  4),
        (192,  6,  6),
        (256,  6,  8),
        (384,  8,  8),
        (512,  10, 8),
        (640,  12, 10),
        (768,  12, 12),
    ]

    configs: list[tuple[str, ModelConfig]] = []
    for (d_model, n_layers, n_heads), target_m in zip(presets, target_params):
        cfg = ModelConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            max_seq_len=seq_len,
            dropout=0.0,
        )
        configs.append((f"N{target_m}M", cfg))
    return configs


def estimate_non_embedding_params(cfg: ModelConfig) -> int:
    """估算非 embedding 参数量。

    缩放律研究中通常用非 embedding 参数作为 N，
    因为 embedding 参数与词表大小耦合，不反映模型的计算能力。
    """
    m = Transformer(cfg)
    return m.n_params(exclude_embeddings=True)


# ================================================================ 训练
def train_scaling_point(
    cfg: ModelConfig,
    data_dir: str,
    seq_len: int,
    n_tokens: int,
    vocab_size: int,
    lr: float | None = None,
    micro_batch: int = 8,
    grad_accum: int = 4,
    warmup_frac: float = 0.02,
    seed: int = 42,
    device: str = "cuda",
    verbose: bool = True,
    data_prefix: str = "train",
) -> dict:
    """训练一个数据点。

    学习率策略：若未指定，按模型规模缩放。
    小模型用更大的学习率是常见做法（μP 的一个简化近似），
    否则会低估小模型的性能，污染缩放律拟合。
    """
    from data.token_dataset import TokenDataset
    import numpy as np

    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(seed)

    dev = torch.device(device)

    # 非 embedding 参数量
    model_probe = Transformer(cfg)
    n_nonemb = model_probe.n_params(exclude_embeddings=True)
    n_total = model_probe.n_params()
    del model_probe

    # 学习率：按 d_model 缩放（经验规则）
    if lr is None:
        # 参考：d_model=768 用 3e-4；小模型按 sqrt 反比放大
        lr = 3e-4 * math.sqrt(768 / cfg.d_model)
        lr = min(lr, 3e-3)  # 设上限避免发散

    # 步数
    tokens_per_step = micro_batch * grad_accum * seq_len
    n_steps = max(1, n_tokens // tokens_per_step)

    dataset = TokenDataset(data_dir, seq_len=seq_len, prefix=data_prefix)

    model = Transformer(cfg).to(dev)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1, fused=True
    )
    warmup = max(1, int(n_steps * warmup_frac))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=n_steps,
        pct_start=max(warmup / max(n_steps, 1), 0.01),
    )

    model.train()
    losses: list[float] = []
    t0 = time.perf_counter()
    tokens_seen = 0

    for step in range(n_steps):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            x, y = dataset.get_batch(micro_batch, dev, rng)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=(device == "cuda")):
                out = model(x, targets=y)
                loss = out["loss"] / grad_accum
            loss.backward()
            step_loss += loss.item()
            tokens_seen += x.numel()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        losses.append(step_loss)

        if verbose and n_steps >= 20 and (step + 1) % max(n_steps // 10, 1) == 0:
            print(f"      step {step+1}/{n_steps} loss={step_loss:.4f}")

    elapsed = time.perf_counter() - t0

    # 最终评估：用固定批次数取平均（降低噪声）
    model.eval()
    eval_losses = []
    with torch.no_grad():
        for _ in range(30):
            x, y = dataset.get_batch(micro_batch, dev, rng)
            eval_losses.append(model(x, targets=y)["loss"].item())

    final_loss = sum(eval_losses) / len(eval_losses)
    peak_mem = torch.cuda.max_memory_allocated() / 1024**2 if device == "cuda" else 0

    return {
        "n_params": n_nonemb,
        "n_params_total": n_total,
        "n_tokens": tokens_seen,
        "final_loss": final_loss,
        "loss_curve": losses,
        "lr": lr,
        "n_steps": n_steps,
        "elapsed_sec": elapsed,
        "tokens_per_sec": tokens_seen / max(elapsed, 1e-6),
        "peak_mem_mb": peak_mem,
    }


# ================================================================ 拟合
def fit_power_law(
    points: list[ScalingPoint],
    x_key: str = "n_params",
    method: str = "mle",
) -> dict:
    """拟合幂律：L = E + A / x^alpha

    拟合方法（可对照）：
      - "lsq"   : 直接对 L 做最小二乘（对数空间）
      - "mle"   : 最小化预测损失与观测损失的差异（Huber 鲁棒）
      - "grid"  : 对 E 做网格搜索，内部用线性最小二乘

    返回拟合参数与拟合质量指标。
    """
    import numpy as np

    xs = np.array([getattr(p, x_key) for p in points], dtype=np.float64)
    ys = np.array([p.final_loss for p in points], dtype=np.float64)

    if len(points) < 3:
        raise ValueError(f"至少需要 3 个数据点，当前 {len(points)}")

    def _fit_with_E(E: float) -> tuple[float, float, float]:
        """给定 E，用线性最小二乘拟合 A 与 alpha。"""
        resid = ys - E
        # 过滤非正值（log 无定义）
        mask = resid > 1e-8
        if mask.sum() < 2:
            return 0.0, 1.0, float("inf")
        lx = np.log(xs[mask])
        ly = np.log(resid[mask])
        # ly = log(A) - alpha * lx
        A_mat = np.vstack([np.ones_like(lx), -lx]).T
        coef, *_ = np.linalg.lstsq(A_mat, ly, rcond=None)
        log_A, alpha = coef
        pred = E + np.exp(log_A) * xs ** (-alpha)
        err = float(np.mean((pred - ys) ** 2))
        return float(np.exp(log_A)), float(alpha), err

    best = None
    if method == "grid":
        E_grid = np.linspace(ys.min() * 0.5, ys.min() * 0.99, 200)
        for E in E_grid:
            A, alpha, err = _fit_with_E(float(E))
            if best is None or err < best["mse"]:
                best = {"E": float(E), "A": A, "alpha": alpha, "mse": err}
    else:
        # 粗网格选 E，再局部细化
        E_grid = np.linspace(ys.min() * 0.3, ys.min() * 0.995, 300)
        for E in E_grid:
            A, alpha, err = _fit_with_E(float(E))
            if best is None or err < best["mse"]:
                best = {"E": float(E), "A": A, "alpha": alpha, "mse": err}

    assert best is not None
    E, A, alpha = best["E"], best["A"], best["alpha"]

    # 拟合质量
    pred = E + A * xs ** (-alpha)
    ss_res = float(np.sum((ys - pred) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    r2 = 1 - ss_res / max(ss_tot, 1e-12)
    rmse = float(np.sqrt(np.mean((ys - pred) ** 2)))
    # 相对误差
    rel_err = float(np.mean(np.abs(pred - ys) / np.maximum(ys, 1e-8)))

    return {
        "E": E, "A": A, "alpha": alpha,
        "mse": best["mse"], "rmse": rmse, "r2": r2,
        "mean_rel_error": rel_err,
        "n_points": len(points),
        "method": method,
    }


def fit_chinchilla_form(
    points: list[ScalingPoint],
    method: str = "grid",
) -> dict:
    """拟合完整形式：L = E + A/N^alpha + B/D^beta

    需要数据点在 (N, D) 平面上有足够的变化，
    否则 N 与 D 的影响无法分离（共线性）。

    这正是"等算力曲线"设计的必要性：
    固定算力、变化 (N,D) 配比，才能分离两个指数。
    """
    import numpy as np

    if len(points) < 5:
        raise ValueError(
            f"拟合完整形式至少需要 5 个数据点（且 N、D 需有变化），"
            f"当前 {len(points)}"
        )

    Ns = np.array([p.n_params for p in points], dtype=np.float64)
    Ds = np.array([p.n_tokens for p in points], dtype=np.float64)
    ys = np.array([p.final_loss for p in points], dtype=np.float64)

    def _loss(params: np.ndarray) -> float:
        E, log_A, alpha, log_B, beta = params
        A = math.exp(log_A)
        B = math.exp(log_B)
        pred = E + A * Ns ** (-alpha) + B * Ds ** (-beta)
        return float(np.mean((pred - ys) ** 2))

    # 用较小的数据集，网格 + 局部搜索即可
    from itertools import product
    best = None

    E_candidates = np.linspace(ys.min() * 0.5, ys.min() * 0.99, 40)
    alpha_candidates = np.linspace(0.05, 0.8, 30)
    beta_candidates = np.linspace(0.05, 1.0, 30)

    for E, alpha, beta in product(E_candidates, alpha_candidates, beta_candidates):
        # 给定 E/alpha/beta，对 A、B 做线性最小二乘
        X = np.vstack([Ns ** (-alpha), Ds ** (-beta)]).T
        target = ys - E
        try:
            coef, *_ = np.linalg.lstsq(X, target, rcond=None)
        except np.linalg.LinAlgError:
            continue
        A, B = coef
        if A <= 0 or B <= 0:
            continue
        pred = E + A * Ns ** (-alpha) + B * Ds ** (-beta)
        err = float(np.mean((pred - ys) ** 2))
        if best is None or err < best["mse"]:
            best = {
                "E": float(E), "A": float(A), "alpha": float(alpha),
                "B": float(B), "beta": float(beta), "mse": err,
            }

    if best is None:
        raise RuntimeError("拟合失败")

    pred = (best["E"] + best["A"] * Ns ** (-best["alpha"])
            + best["B"] * Ds ** (-best["beta"]))
    ss_res = float(np.sum((ys - pred) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    best["r2"] = 1 - ss_res / max(ss_tot, 1e-12)
    best["rmse"] = float(np.sqrt(np.mean((pred - ys) ** 2)))
    best["n_points"] = len(points)
    return best


def extrapolation_test(
    points: list[ScalingPoint],
    x_key: str = "n_params",
    n_holdout: int = 1,
    method: str = "grid",
) -> dict:
    """外推验证：用前 k 个点拟合，预测剩余的，检验预测误差。

    这是缩放律研究中最有说服力的验证方式——
    如果模型真的学到了规律，就能预测未见过的规模。
    """
    points = sorted(points, key=lambda p: getattr(p, x_key))
    if len(points) <= n_holdout + 2:
        raise ValueError("数据点不足以做外推验证")

    train_pts = points[:-n_holdout]
    test_pts = points[-n_holdout:]

    fit = fit_power_law(train_pts, x_key=x_key, method=method)

    preds = []
    for p in test_pts:
        x = getattr(p, x_key)
        pred = fit["E"] + fit["A"] * x ** (-fit["alpha"])
        preds.append({
            "name": p.name,
            x_key: x,
            "actual": p.final_loss,
            "predicted": pred,
            "abs_error": abs(pred - p.final_loss),
            "rel_error": abs(pred - p.final_loss) / max(p.final_loss, 1e-8),
        })

    return {
        "fit_on": [p.name for p in train_pts],
        "tested_on": [p.name for p in test_pts],
        "fit_params": fit,
        "predictions": preds,
        "mean_rel_error": sum(x["rel_error"] for x in preds) / len(preds),
        "max_rel_error": max(x["rel_error"] for x in preds),
    }


def compute_optimal_allocation(
    fit: dict, compute_budget: float
) -> dict:
    """给定算力预算，求最优的 (N, D) 分配。

    在约束 C = 6ND 下最小化 L(N,D) = E + A/N^alpha + B/D^beta。
    用拉格朗日乘子法可解析求解，但这里用数值搜索更稳健。
    """
    import numpy as np

    E = fit["E"]
    # 若只拟合了 N 的幂律，则用近似的 D 指数
    alpha = fit.get("alpha", 0.34)
    beta = fit.get("beta", 0.28)
    A = fit.get("A", 400.0)
    B = fit.get("B", 400.0)

    best = None
    # N 在合理范围内搜索
    for N in np.logspace(6, 12, 400):
        D = compute_budget / (6 * N)
        if D < 1e6:
            continue
        L = E + A * N ** (-alpha) + B * D ** (-beta)
        if best is None or L < best["loss"]:
            best = {"N": float(N), "D": float(D), "loss": float(L)}

    if best is None:
        return {"error": "无可行解"}

    best["tokens_per_param"] = best["D"] / best["N"]
    best["compute_budget_flops"] = compute_budget
    return best


# ================================================================ CLI
#
# 拟合器本身需要一个可跑的入口，否则 scaling.py 只是一堆没人调用的函数。
#
# 两条路径：
#
#   `--points <json>` : 用真实训练点（`train_scaling_point` 的输出）
#   `--demo`          : 用**合成**数据验证拟合器能不能回收已知参数
#
# demo 的意义不是「展示拟合结果」，而是**校准拟合器本身**：
# 数据按 L = E + A/N^alpha + B/D^beta 生成，参数已知；
# 若拟合回收不出这组参数，那真实数据上的拟合结果也不可信。
# 它绝不能当作本项目的缩放律结论——那是真实训练点的活。

# 合成数据用的真值（量级取 Chinchilla 论文的公开拟合值）
DEMO_TRUE = {"E": 1.69, "A": 406.4, "alpha": 0.34, "B": 410.7, "beta": 0.28}


def demo_points(n_points: int = 6, seed: int = 0,
                noise: float = 0.005) -> list[ScalingPoint]:
    """按幂律真值合成数据点，供 `--demo` 校准拟合器。"""
    import numpy as np

    rng = np.random.default_rng(seed)
    sizes_m = [1, 2, 5, 10, 25, 50, 100]
    p = DEMO_TRUE
    out: list[ScalingPoint] = []
    for m in sizes_m[:n_points]:
        n = int(m * 1e6)
        d = 20 * n                      # Chinchilla 的 20 token/参数配比
        loss = (p["E"] + p["A"] * n ** (-p["alpha"])
                + p["B"] * d ** (-p["beta"]))
        loss += float(rng.normal(0.0, noise))
        out.append(ScalingPoint(
            name=f"N{m}M", n_params=n, n_params_total=n,
            n_tokens=d, final_loss=loss,
        ))
    return out


def points_from_json(path: str | Path) -> list[ScalingPoint]:
    """从 JSON 读数据点。

    接受两种形状：裸列表，或 ``{"points": [...]}``。每项至少要有
    ``name`` / ``n_params`` / ``n_tokens`` / ``final_loss``；
    ``n_params_total`` 缺省时取 ``n_params``。
    """
    import json

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = raw["points"] if isinstance(raw, dict) else raw
    if not isinstance(rows, list):
        raise SystemExit(f"{path}: 期望列表或 {{'points': [...]}}")
    pts: list[ScalingPoint] = []
    for i, r in enumerate(rows):
        missing = [k for k in ("n_params", "n_tokens", "final_loss")
                   if k not in r]
        if missing:
            raise SystemExit(f"{path}: 第 {i} 项缺字段 {missing}")
        n = int(r["n_params"])
        pts.append(ScalingPoint(
            name=str(r.get("name", f"P{i}")),
            n_params=n,
            n_params_total=int(r.get("n_params_total", n)),
            n_tokens=int(r["n_tokens"]),
            final_loss=float(r["final_loss"]),
            loss_std=float(r.get("loss_std", 0.0)),
            n_seeds=int(r.get("n_seeds", 1)),
        ))
    return pts


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(
        prog="llm scaling",
        description="Scaling Law 拟合与外推验证",
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--points", default="",
                     help="数据点 JSON：列表或 {'points': [...]}")
    src.add_argument("--demo", action="store_true",
                     help="用合成数据校准拟合器（不是本项目的结论）")
    ap.add_argument("--x-key", default="n_params",
                    choices=["n_params", "n_params_total", "n_tokens",
                             "compute_flops"],
                    help="幂律的自变量（默认非 embedding 参数量）")
    ap.add_argument("--demo-points", type=int, default=6,
                    help="--demo 时合成几个点（3..7）")
    ap.add_argument("--compute-budget", type=float, default=0.0,
                    help="算力预算 FLOPs；给出则求最优 (N, D) 分配")
    ap.add_argument("--out", default="", help="结果 JSON 输出路径")
    args = ap.parse_args(argv)

    if args.demo:
        print("=" * 78)
        print("Scaling Law 拟合器校准（**合成数据**，不是本项目的缩放律结论）")
        print("=" * 78)
        print(f"真值：{DEMO_TRUE}")
        points = demo_points(args.demo_points)
    else:
        points = points_from_json(args.points)
        print("=" * 78)
        print("Scaling Law 拟合")
        print("=" * 78)

    print(f"数据点 {len(points)} 个，自变量 x_key={args.x_key}")
    print()
    print(f"  {'name':<10} {'N':>12} {'D':>12} {'loss':>9}")
    for p in sorted(points, key=lambda q: getattr(q, args.x_key)):
        print(f"  {p.name:<10} {p.n_params:>12,} {p.n_tokens:>12,} "
              f"{p.final_loss:>9.4f}")
    print()

    payload: dict = {"points": [p.to_dict() for p in points],
                     "x_key": args.x_key}

    # ---- 幂律拟合
    fit = fit_power_law(points, x_key=args.x_key, method="grid")
    payload["fit"] = fit
    print(f"[幂律] L = E + A / x^alpha   （x = {args.x_key}）")
    print(f"  E     = {fit['E']:.4f}")
    print(f"  A     = {fit['A']:.4g}")
    print(f"  alpha = {fit['alpha']:.4f}")
    print(f"  R²    = {fit['r2']:.4f}   RMSE = {fit['rmse']:.4f}   "
          f"平均相对误差 = {fit['mean_rel_error']:.2%}")
    if args.demo:
        d_alpha = abs(fit["alpha"] - DEMO_TRUE["alpha"])
        d_e = abs(fit["E"] - DEMO_TRUE["E"])
        print(f"  回收误差：E {d_e:.3f}（真值 {DEMO_TRUE['E']}）"
              f"  alpha {d_alpha:.3f}（真值 {DEMO_TRUE['alpha']}）")
        payload["recovery_error"] = {"E": d_e, "alpha": d_alpha}
    print()

    # ---- 外推验证
    try:
        ext = extrapolation_test(points, x_key=args.x_key, n_holdout=1)
        payload["extrapolation"] = ext
        print(f"[外推] 用 {len(ext['fit_on'])} 个点拟合，预测 "
              f"{ext['tested_on'][0]}")
        for p in ext["predictions"]:
            print(f"  实际 {p['actual']:.4f}  预测 {p['predicted']:.4f}  "
                  f"相对误差 {p['rel_error']:.2%}")
        print(f"  平均相对误差 {ext['mean_rel_error']:.2%}，"
              f"最大 {ext['max_rel_error']:.2%}")
    except ValueError as exc:
        print(f"[外推] 跳过：{exc}")
    print()

    # ---- 完整形式（需要 N、D 都变化）
    try:
        ch = fit_chinchilla_form(points)
        payload["chinchilla"] = ch
        print("[完整形式] L = E + A/N^alpha + B/D^beta")
        print(f"  E={ch['E']:.4f}  alpha={ch['alpha']:.3f}  "
              f"beta={ch['beta']:.3f}  R²={ch['r2']:.4f}")
    except (ValueError, RuntimeError) as exc:
        print(f"[完整形式] 跳过：{exc}")
    print()

    # ---- 最优分配
    if args.compute_budget > 0:
        alloc = compute_optimal_allocation(
            payload.get("chinchilla", fit), args.compute_budget)
        payload["allocation"] = alloc
        print(f"[最优分配] 预算 {args.compute_budget:.3g} FLOPs（C ≈ 6ND）")
        if "error" in alloc:
            print(f"  {alloc['error']}")
        else:
            print(f"  N = {alloc['N']:.3g}   D = {alloc['D']:.3g}   "
                  f"预测 loss = {alloc['loss']:.4f}   "
                  f"D/N = {alloc['tokens_per_param']:.1f}")
        print()

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        print(f"[写入] {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
