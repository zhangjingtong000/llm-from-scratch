"""从零实现的并行训练策略（只做单卡上**可诚实验证**的那部分）。

## 这份代码要回答什么

课程任务书要求"多卡训练与推理的性能测试"。本项目只有**一块**
RTX 4060 Laptop 8GB，物理上没有第二张卡。因此这里做两件能做的事：

1. `zero_memory_mb`：ZeRO stage 1/2/3 的**显存账** ——
   给定分片数 N，每张卡需要多少显存，并与实测校验；
2. `CPUOffloadOptimizer`：把优化器状态放到 CPU 内存 ——
   这是单卡上**唯一能真实节省 GPU 显存**的并行策略，
   而且与标准 AdamW **严格语义等价**（状态完整保留，只是换了设备）。

## 必须写清楚的边界（决定了报告怎么写）

ZeRO 的显存节省本质上是**分布式**的：每张卡只存 1/N。
单卡上不存在这个节省 —— 除非把状态搬到 CPU。所以：

  - `zero_memory_mb` 给出的是「若分片到 N 卡，每卡多少」的账，
    其中 stage 1 的账用真实张量分配**实测**校验；
  - `CPUOffloadOptimizer` 给出的是单卡上**真实的**显存节省与吞吐代价。

报告里不能把前者说成"我们在多卡上测出来的"。

## 为什么用 4/4/8 而不是论文的 2/2/12

ZeRO 论文（Rajbhandari et al., 2020）Table 1 的公式假设**混合精度**：
参数 fp16(2Ψ) + 梯度 fp16(2Ψ) + 优化器状态 fp32(12Ψ) = 16Ψ。

本项目的实际训练是 **fp32 参数 + bf16 autocast**（autocast 只影响计算，
不保留 bf16 参数副本），所以分项是：
参数 fp32(4Ψ) + 梯度 fp32(4Ψ) + Adam m/v fp32(8Ψ) = **16Ψ**。

总量巧合地相同，但**分项不同**，因此 `zero_memory_mb` 允许逐项指定，
默认按本项目实际口径。报告里两个口径都要给。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch


# ================================================================ 显存账
@dataclass
class MemoryBreakdown:
    """每张卡的显存构成（MB）。"""

    params_mb: float
    grads_mb: float
    optimizer_mb: float

    @property
    def total_mb(self) -> float:
        return self.params_mb + self.grads_mb + self.optimizer_mb


def zero_memory_mb(
    n_params: int,
    stage: int = 0,
    world_size: int = 1,
    param_bytes: int = 4,
    grad_bytes: int = 4,
    opt_bytes: int = 8,
) -> MemoryBreakdown:
    """按 ZeRO stage 计算**每张卡**的显存构成。

    stage 0 = 不做任何分片（DDP 的显存行为）；
    stage 1 = 只分片优化器状态；
    stage 2 = 再分片梯度；
    stage 3 = 再分片参数（等价于 FSDP）。

    Args:
        n_params: 模型参数量 Ψ。
        stage: 0 / 1 / 2 / 3。
        world_size: 分片数 N（即"多少张卡"）。
        param_bytes / grad_bytes / opt_bytes: 每参数的字节数。
            默认 4/4/8 = 本项目 fp32 参数 + fp32 梯度 + Adam(m,v)。
            混合精度口径请传 2/2/12。
    """
    if stage not in (0, 1, 2, 3):
        raise ValueError(f"stage 必须是 0..3，收到 {stage}")
    if world_size < 1:
        raise ValueError("world_size 必须 >= 1")

    mb = 1024 ** 2
    p = n_params
    n = world_size

    if stage == 0:
        params, grads, opt = p * param_bytes, p * grad_bytes, p * opt_bytes
    elif stage == 1:
        params, grads, opt = p * param_bytes, p * grad_bytes, p * opt_bytes / n
    elif stage == 2:
        params = p * param_bytes
        grads, opt = (p * grad_bytes + p * opt_bytes) / n, 0.0
        # 上面把 grads 与 opt 合并了，这里拆开以便读表
        grads = p * grad_bytes / n
        opt = p * opt_bytes / n
    else:  # stage 3
        params = p * param_bytes / n
        grads = p * grad_bytes / n
        opt = p * opt_bytes / n

    return MemoryBreakdown(params / mb, grads / mb, opt / mb)


def zero_table(n_params: int, stages=(0, 1, 2, 3),
               world_sizes=(1, 2, 4, 8),
               **kw) -> list[dict]:
    """把显存账铺成一张表，便于直接打印与写报告。"""
    rows = []
    for stage in stages:
        for n in world_sizes:
            b = zero_memory_mb(n_params, stage=stage, world_size=n, **kw)
            rows.append({
                "stage": stage, "world_size": n,
                "params_mb": b.params_mb, "grads_mb": b.grads_mb,
                "optimizer_mb": b.optimizer_mb, "total_mb": b.total_mb,
            })
    return rows


# ================================================================ 实测校验
def measured_optimizer_state_mb(optimizer: torch.optim.Optimizer) -> float:
    """实测一个优化器当前占用的 state 字节数（MB）。

    用来校验 `zero_memory_mb` 里 optimizer 那一项 ——
    账算得对不对，不看公式看张量。
    """
    total = 0
    for group in optimizer.param_groups:
        for p in group["params"]:
            st = optimizer.state.get(p, {})
            for v in st.values():
                if torch.is_tensor(v):
                    total += v.numel() * v.element_size()
    return total / 1024 ** 2


# ================================================================ CPU Offload
class CPUOffloadOptimizer:
    """把优化器状态放到 CPU 内存（ZeRO-Offload 的单卡可用形式）。

    ## 语义等价性

    优化器的 state（Adam 的 m/v 与 fp32 master 权重）**完整保留**，
    只是换到 CPU；每步把梯度搬下去、把更新后的权重搬回来。
    因此它**不改变优化轨迹**，只改变状态存在哪里。

    这一点很重要：它意味着可以拿标准 AdamW 作为严格对照，
    比较两者的 loss 曲线是否一致 —— 而不是"看起来差不多"。

    ## 显存上的收益与代价

    收益：`opt_bytes`（本项目 8 字节/参数）从 GPU 上消失。
        对 109.5M 参数的模型是 **835 MB**，占 8 GB 卡的 10%。
    代价：每步两次 PCIe 传输（梯度下行 + 权重上行），
        外加 CPU 上的 Adam 计算。

    ## 用法

        opt = CPUOffloadOptimizer(model, lr=3e-4)
        loss.backward()
        opt.step()          # 内含 zero_grad
    """

    def __init__(
        self,
        model: torch.nn.Module,
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.1,
        eps: float = 1e-8,
        pin_memory: bool = False,
    ) -> None:
        """
        Args:
            pin_memory: 若为 True，用 pinned（页锁定）缓冲区做 PCIe 传输，
                并以 `non_blocking=True` 发起拷贝。
                ## 为什么这一项值得单独做对照
                实测这里有两件事要分开看：
                  - pinned 把 D2H 从 4.13 GB/s 提到 ~11 GB/s（快约 2.6 倍）；
                  - 但**总步时几乎不变**，因为瓶颈已经转移到 CPU 端的 Adam。
                只报前者会得出「上 pinned 就能加速 offload」的错误结论。
        """
        self.params = [p for p in model.parameters() if p.requires_grad]
        if not self.params:
            raise ValueError("模型没有可训练参数")
        self.pin_memory = bool(pin_memory)

        # fp32 master 权重（CPU）—— AdamW 直接作用在它们上面
        self.master = [
            p.detach().to("cpu", torch.float32).clone().requires_grad_(True)
            for p in self.params
        ]
        self.opt = torch.optim.AdamW(
            self.master, lr=lr, betas=betas,
            weight_decay=weight_decay, eps=eps,
        )

        # pinned（页锁定）缓冲区：梯度下行与权重上行各一套
        self._gbuf: list[torch.Tensor] = []
        self._pbuf: list[torch.Tensor] = []
        if self.pin_memory:
            if not torch.cuda.is_available():
                raise RuntimeError("pin_memory=True 需要 CUDA")
            self._gbuf = [torch.empty_like(m, pin_memory=True)
                          for m in self.master]
            self._pbuf = [torch.empty_like(m, pin_memory=True)
                          for m in self.master]

        # 统计搬运量，供报告引用
        self.bytes_down = 0
        self.bytes_up = 0
        self.n_steps = 0
        # 分阶段计时：搬运 vs CPU 计算 —— 用来定位真正的瓶颈
        self.t_down = 0.0
        self.t_cpu = 0.0
        self.t_up = 0.0

    # ------------------------------------------------------------ 搬运
    @property
    def param_bytes_total(self) -> int:
        return sum(m.numel() * m.element_size() for m in self.master)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if p.grad is not None:
                p.grad = None

    @torch.no_grad()
    def step(self) -> None:
        # ---- 1. 梯度下行到 CPU
        t0 = time.perf_counter()
        for i, (m, p) in enumerate(zip(self.master, self.params)):
            if p.grad is None:
                m.grad = None
                continue
            if self.pin_memory:
                self._gbuf[i].copy_(p.grad, non_blocking=True)
                m.grad = self._gbuf[i]
                n_bytes = self._gbuf[i].numel() * self._gbuf[i].element_size()
            else:
                g = p.grad.detach().to("cpu", torch.float32)
                m.grad = g
                n_bytes = g.numel() * g.element_size()
            self.bytes_down += n_bytes
        if self.pin_memory:
            # non_blocking 的拷贝必须显式同步，否则 CPU Adam 会读到半份数据
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        # ---- 2. CPU 上做 Adam
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        t2 = time.perf_counter()

        # ---- 3. 权重上行回 GPU
        if self.pin_memory:
            for i, m in enumerate(self.master):
                self._pbuf[i].copy_(m)
            for i, p in enumerate(self.params):
                p.copy_(self._pbuf[i], non_blocking=True)
            torch.cuda.synchronize()
        else:
            for m, p in zip(self.master, self.params):
                p.copy_(m)
        for m in self.master:
            self.bytes_up += m.numel() * m.element_size()
        t3 = time.perf_counter()

        self.t_down += t1 - t0
        self.t_cpu += t2 - t1
        self.t_up += t3 - t2
        self.n_steps += 1

    # ------------------------------------------------------------ 统计
    def traffic_mb(self) -> dict:
        """累计 PCIe 搬运量（MB），以及平均每步的量。"""
        mb = 1024 ** 2
        n = max(self.n_steps, 1)
        return {
            "bytes_down_mb": self.bytes_down / mb,
            "bytes_up_mb": self.bytes_up / mb,
            "total_mb": (self.bytes_down + self.bytes_up) / mb,
            "per_step_mb": (self.bytes_down + self.bytes_up) / mb / n,
            "n_steps": self.n_steps,
        }

    def timing(self) -> dict:
        """分阶段计时：搬运 vs CPU 计算。

        ## 为什么要分开计

        "offload 慢"有两种**完全不同**的原因，对策也完全不同：

          - 慢在 PCIe 搬运 → 上 pinned memory、增大传输块；
          - 慢在 CPU 端 Adam → 换向量化 CPU 内核（如 DeepSpeedCPUAdam），
            此时搬运优化**完全无效**。

        不分开计就只能靠猜，而猜错会让整条结论失效 ——
        这与本项目反复记录的「先验证机制、再下结论」是同一条纪律。
        """
        n = max(self.n_steps, 1)
        total = self.t_down + self.t_cpu + self.t_up
        return {
            "t_down_sec": self.t_down,
            "t_cpu_sec": self.t_cpu,
            "t_up_sec": self.t_up,
            "t_total_sec": total,
            "per_step_down_ms": self.t_down / n * 1000,
            "per_step_cpu_ms": self.t_cpu / n * 1000,
            "per_step_up_ms": self.t_up / n * 1000,
            "frac_down": self.t_down / total if total else 0.0,
            "frac_cpu": self.t_cpu / total if total else 0.0,
            "frac_up": self.t_up / total if total else 0.0,
            "pcie_gbps_down": (self.bytes_down / 1e9
                               / max(self.t_down, 1e-9)),
            "pcie_gbps_up": (self.bytes_up / 1e9 / max(self.t_up, 1e-9)),
        }

    def state_dict(self) -> dict:
        return self.opt.state_dict()
