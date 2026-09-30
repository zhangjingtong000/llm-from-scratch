"""推测解码（speculative decoding）—— 从零实现。

## 它解决的问题

自回归解码每生成 1 个 token 就要跑一次完整的前向，而且这一步的
瓶颈**不是算力而是显存带宽**：要把全部权重读一遍，却只算了一个 token
的活。GPU 的算力大部分时间是空闲的。

推测解码的思路：用一个**便宜的小模型**先连续猜 k 个 token，
再用大模型**一次性验证这 k 个**。验证是一次前向、k 个位置并行算的，
因此那 k 步的权重读取被摊薄成一次。只要猜中的比例够高，就真的更快。

## 关键性质：输出分布**完全不变**

这不是近似方法。它的正确性来自拒绝采样（Leviathan et al. 2023）：

  草稿模型 q、目标模型 p，草稿采出 token ``x ~ q``，
  以概率 ``min(1, p(x)/q(x))`` 接受；被拒绝时从

      normalize( max(0, p − q) )

  重新采样。可以证明输出严格服从 p。推导：

    接受分支贡献  ``min(q_i, p_i)``
    拒绝分支贡献  ``(1 − Σ min(p,q)) · (p_i − min(p_i,q_i))₊ / Σ(p − min(p,q))₊``
                 且 ``Σ(p − min(p,q))₊ = 1 − Σ min(p,q)``
    两者相加 = ``min(p_i,q_i) + p_i − min(p_i,q_i) = p_i``

所以推测解码是**无损加速**：不改变模型行为，只改变生成速度。
这一点让它可以被严格验证（见下）。

## 本实现的两个模式

| 模式 | 采样规则 | 可验证的强断言 |
| --- | --- | --- |
| 贪心（temperature=0） | 草稿 token 与目标 argmax 相同则接受 | 输出必须与**目标模型单独贪心**逐位相同 |
| 采样（temperature>0） | 上述拒绝采样 | 草稿==目标 时输出逐位相同；核函数可枚举验证 |

## 一个特别有用的退化情形：drafter == target

此时 ``p ≡ q``，接受概率 ``min(1, p/q) = 1``，**必然全部接受**，
输出必须与不用推测解码时**逐位相同**。这条性质让"实现有没有错"
变成一个有确定答案的问题，而不需要统计检验。

## 参数必须两边完全一致

``temperature / top_k / top_p`` 会改变实际采样的分布。拒绝采样的正确性
建立在「p 与 q 是**同一个** token 空间上的、并且都经过同样的截断」之上。
若草稿用 top_k=10 而目标用 top_k=50，被接受的那部分实际来自截断后的 q
而拒绝分支补的是截断后的 p —— 输出分布会偏离 p，**但代码不报错、
生成文本看起来也完全正常**。所以本实现统一在一处做截断，并把
"两边参数必须一致"写进接口（同一个参数同时作用于两个模型）。
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from model.transformer import Transformer  # noqa: E402


@dataclass
class SpecStats:
    """推测解码的运行统计 —— 报告的原始数据。"""

    n_rounds: int = 0
    n_draft_tokens: int = 0          # 草稿模型一共猜了多少个
    n_accepted: int = 0              # 其中被目标接受了多少个
    n_target_forwards: int = 0       # 目标模型跑了几次前向
    n_draft_forwards: int = 0        # 草稿模型跑了几次前向
    n_output_tokens: int = 0         # 最终产出的 token 数
    elapsed_sec: float = 0.0
    accepted_per_round: list[int] = field(default_factory=list)

    @property
    def acceptance_rate(self) -> float:
        """接受率 α = 被接受的草稿 token / 草稿 token 总数。"""
        return self.n_accepted / self.n_draft_tokens if self.n_draft_tokens else 0.0

    @property
    def mean_accepted_per_round(self) -> float:
        """平均每轮接受多少个草稿 token（"块效率"，不含奖励 token）。"""
        return (sum(self.accepted_per_round) / len(self.accepted_per_round)
                if self.accepted_per_round else 0.0)

    @property
    def tokens_per_target_forward(self) -> float:
        """每次目标前向平均产出多少 token。

        朴素解码恒为 1。这是推测解码加速比的**理论上界**
        （实际还要扣掉草稿模型的开销）。
        """
        return (self.n_output_tokens / self.n_target_forwards
                if self.n_target_forwards else 0.0)

    @property
    def draft_cost_ratio(self) -> float:
        """草稿前向次数 / 目标前向次数 —— 用于解释为什么加速比低于上界。"""
        return (self.n_draft_forwards / self.n_target_forwards
                if self.n_target_forwards else 0.0)

    def summary(self) -> dict:
        return {
            "n_rounds": self.n_rounds,
            "n_draft_tokens": self.n_draft_tokens,
            "n_accepted": self.n_accepted,
            "acceptance_rate": self.acceptance_rate,
            "mean_accepted_per_round": self.mean_accepted_per_round,
            "n_output_tokens": self.n_output_tokens,
            "n_target_forwards": self.n_target_forwards,
            "n_draft_forwards": self.n_draft_forwards,
            "tokens_per_target_forward": self.tokens_per_target_forward,
            "draft_cost_ratio": self.draft_cost_ratio,
            "elapsed_sec": self.elapsed_sec,
        }


# ================================================================ 采样核
def sampling_distribution(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """把 logits 变成归一化概率分布，顺序与 ``Transformer.generate`` 一致：
    先 temperature，再 top_k，再 top_p。

    截断顺序写错不会报错，只会让分布与预期不符（原 generate 的文档里
    记录了这一点）。这里**复用同一套语义**，否则草稿与目标会截断得不一样，
    而拒绝采样的正确性依赖两边分布出自同一个 token 空间。
    """
    logits = logits.float() / max(temperature, 1e-6)

    if top_k is not None and top_k > 0:
        k = min(int(top_k), logits.size(-1))
        v, _ = torch.topk(logits, k, dim=-1)
        logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))

    if top_p is not None and 0.0 < float(top_p) < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative = probs.cumsum(dim=-1)
        remove = (cumulative - probs) > float(top_p)
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(
            1, sorted_idx, sorted_logits)

    return F.softmax(logits, dim=-1)


def rejection_sample_step(
    p: torch.Tensor,
    q: torch.Tensor,
    draft_id: int,
    u: float,
    residual_id: int,
) -> int:
    """单步拒绝采样核（纯函数，便于枚举验证）。

    Args:
        p: 目标分布，形状 (V,)，和为 1
        q: 草稿分布，形状 (V,)，和为 1
        draft_id: 草稿模型采出的 token
        u: 接受判定用的均匀随机数 ∈ [0, 1)
        residual_id: 若被拒绝，从 ``normalize(max(0, p − q))`` 采出的 token

    Returns:
        最终输出的 token id

    ## 为什么把"重采样"也作为参数传入

    若在这个函数内部用随机数采样残差分布，它就不可枚举、无法精确验证。
    把残差采样的结果作为**输入**，这个核就变成了确定性函数 ——
    于是可以在测试里对所有 ``(draft_id, u)`` 组合枚举，
    把诱导出的分布算出来与 p 逐位比较。正确性因此是可证明的，
    而不是"统计上看起来没问题"。
    """
    if float(q[draft_id]) <= 0.0:
        # 草稿在某个 token 上概率为 0 时采不出它，出现即说明调用方有 bug；
        # 此时直接接受会破坏正确性，因此保守地走拒绝分支。
        return residual_id
    ratio = float(p[draft_id]) / float(q[draft_id])
    return draft_id if u < min(1.0, ratio) else residual_id


def residual_distribution(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """``normalize(max(0, p − q))`` —— 拒绝后重采样用的分布。"""
    r = (p - q).clamp_min(0.0)
    s = r.sum()
    if float(s) <= 0.0:
        # p 与 q 完全相同时不会有拒绝，理论上到不了这里。
        # 真到了说明数值上有微小残差，退回 p 比返回 0 分布安全。
        return p
    return r / s


# ================================================================ MTP 自草稿
class MTPDrafter:
    """把 MTP 深度包装成「草稿模型」，供推测解码使用。

    ## 为什么要单独写一个适配器

    ``SpeculativeDecoder`` 要求草稿模型有两个东西：``cfg.vocab_size``
    与 ``__call__(ids, kv_caches=..., use_cache=..., offset=...)``
    加一个 ``cache_len``。MTP 深度两者都不直接满足：

      - 它不是一个 ``Transformer``，没有自己的 ``cfg``、``lm_head``、
        KV cache —— 它**共享**主干的全部权重与输出头
      - 它的输入不是 token，而是「主干在位置 i 的隐藏状态」+
        「位置 i+1 的 token embedding」

    所以这里把它包一层，对外表现得像一个模型，对内走 MTP 的真实路径。

    ## 实测前提（见 架构升级_QKNorm与推测解码.md §4.2）

    同一配置、同一预算下训练两个模型，测量「深度 1 的预测」与
    「目标 next-token 分布」的接近程度：

        深度1 一致率 0.6549   对照（主干直接预测 t_{i+2}）0.2089
        深度1 KL     0.1174   对照 KL                          1.4865

    而独立训练的小 checkpoint 做草稿时 α 只有 0.10–0.42。
    MTP 深度的一致率是那个上限的 1.56 倍 —— 前提成立。

    ## 但加速比仍未确定

    深度模块含**一层完整的 transformer block**（含独立注意力），
    前向成本不低：

        净加速 = tok/前向 ÷ (1 + 深度前向比 × 深度成本)

    α 从 0.42 提到 0.65 把 ``tok/前向`` 从约 1.4 提到约 2.2，
    但深度成本必须实测。**本适配器只负责把路走通，不预设它一定更快。**

    ## 一个必须注意的语义差别

    MTP 深度 k 预测的是 ``t_{i+k+1}``，而 ``SpeculativeDecoder`` 期望
    草稿模型给出「下一个 token」的分布。这里只包装**深度 0**（即
    ``mtp[0]``），它预测 ``t_{i+2}`` —— 也就是「给定 h_i 与 t_{i+1}」
    时再往后一个 token。

    要让它在推测解码里连猜 k 个，必须自回归地把它自己的输出接回去：
    第一次用真实的主干隐状态，之后用深度模块自己算出的隐状态。
    这会逐级累积误差 —— 也正是为什么本实现**只做深度 0 的草稿**，
    把它当作"比独立小模型更准的单步草稿"，而不是当作 k 步的全权草稿。
    """

    def __init__(self, model: Transformer) -> None:
        if not model.mtp:
            raise ValueError(
                "该模型的 n_mtp_depths == 0，没有 MTP 深度可作草稿。"
                "构造时请传 n_mtp_depths >= 1。"
            )
        self.model = model
        self.module = model.mtp[0]
        self.cfg = model.cfg           # 共享词表与配置
        self.device = next(model.parameters()).device

    # ---- SpeculativeDecoder 需要的两个接口
    def __call__(self, input_ids, kv_caches=None, use_cache=False, offset=0):
        raise NotImplementedError(
            "MTPDrafter 不能按 token 直接前向 —— 它的输入是主干的隐藏状态。"
            "推测解码走 draft_step() 这条专用路径（见 generate_with_mtp）。"
        )

    def cache_len(self, caches) -> int:
        return 0

    @torch.no_grad()
    def draft_step(
        self,
        hidden: torch.Tensor,
        next_token: int,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """转发到 ``MTPModule.draft_step``（真正的实现放在模型侧）。

        推理侧只做转发：草稿能力需要 ``norm_h`` / ``norm_e`` / ``proj``
        与主干的 ``lm_head``，这些只有模型自己知道。放在这里复刻一遍，
        主干一改草稿路径就会悄悄跟不上。
        """
        return self.module.draft_step(hidden, next_token,
                                      self.model.embed_tokens,
                                      self.model.lm_head, cos, sin)

    def q_distribution(self, logits: torch.Tensor, temperature: float,
                       top_k: int | None, top_p: float | None
                       ) -> torch.Tensor:
        return sampling_distribution(logits, temperature, top_k, top_p)[0]


# ================================================================ 解码器
class SpeculativeDecoder:
    """用一个小模型做草稿、大模型做验证的推测解码器。

    两个模型必须共享词表（``vocab_size`` 一致）—— 否则草稿产出的
    token id 在目标模型里是另一个意思。这一点无法在运行时"修好"，
    所以在 ``__init__`` 里直接拒绝。
    """

    def __init__(
        self,
        target: Transformer,
        drafter: Transformer,
        device: str | torch.device | None = None,
        eos_id: int | None = None,
    ) -> None:
        if target.cfg.vocab_size != drafter.cfg.vocab_size:
            raise ValueError(
                f"草稿与目标必须共享词表，实际 {drafter.cfg.vocab_size} "
                f"vs {target.cfg.vocab_size}。词表不同的两个模型之间"
                f"无法做推测解码：草稿采出的 token id 在目标模型里"
                f"是另一个意思，接受/拒绝的比值 p(x)/q(x) 没有意义。"
            )
        self.target = target
        self.drafter = drafter
        # device 默认从目标模型推断（理由同 target_only_generate）：
        # 写死 "cpu" 会让"忘了传 device"变成一个发生在 embedding 处的
        # 设备不匹配错误，排查时很难联想到是构造函数的默认值。
        if device is None:
            device = next(target.parameters()).device
        self.device = torch.device(device)
        self.eos_id = eos_id
        self.target.eval()
        self.drafter.eval()

    # ------------------------------------------------------------ 内部
    def _draft(
        self,
        committed: int,
        caches: list[tuple] | None,
        offset: int,
        k: int,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
        generator: torch.Generator | None,
        stats: SpecStats,
    ) -> tuple[list[int], list[torch.Tensor], list[tuple]]:
        """从 ``committed`` 出发自回归草拟 k 个 token。

        返回 ``(token 列表, 每步的 q 分布, 新 cache)``。

        必须保留每步的 q —— 拒绝采样的接受概率是 ``min(1, p/q)``，
        ``q`` 是那个**具体数值**，光有采样出的 token 是不够的。
        另外拒绝时要用的残差分布 ``normalize(max(0, p − q))`` 同样需要 q。

        进来时 cache 覆盖 ``0..offset-1``，出去时覆盖 ``0..offset+k-1``
        （第一个草稿 token 自己也占一个位置 ``offset``）。
        """
        ids: list[int] = []
        qs: list[torch.Tensor] = []
        step = torch.tensor([[committed]], dtype=torch.long, device=self.device)
        for _ in range(k):
            out = self.drafter(step, kv_caches=caches, use_cache=True,
                               offset=offset)
            caches = out["kv_caches"]
            offset = self.drafter.cache_len(caches)
            stats.n_draft_forwards += 1
            stats.n_draft_tokens += 1

            logits = out["logits"][:, -1, :]
            q = sampling_distribution(logits, temperature, top_k, top_p)[0]
            nxt = (int(torch.argmax(q)) if float(temperature) <= 0.0
                   else int(torch.multinomial(q, 1, generator=generator)))
            ids.append(nxt)
            qs.append(q)
            step = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
        return ids, qs, caches

    def _prefill_drafter(self, ids: torch.Tensor) -> tuple[list[tuple], int]:
        """让草稿模型的 cache 追上已确认的前缀。"""
        out = self.drafter(ids, use_cache=True, offset=0)
        return out["kv_caches"], self.drafter.cache_len(out["kv_caches"])

    # ------------------------------------------------------------ 主入口
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        k: int = 4,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, SpecStats]:
        """生成 ``max_new_tokens`` 个 token。

        ``temperature <= 0`` 走贪心模式（结果确定）；否则走拒绝采样，
        输出分布严格等于目标模型自己的分布。

        ``k`` 是每轮草拟的 token 数：太小则每次目标前向产出的 token 少
        （加速有限），太大则草稿越往后越容易错、白算。它的取值本身
        是实测要扫的超参。

        ## cache 记账不变量（本函数最容易写错的地方）

        维护两个量：

          - ``L`` = cache 覆盖的位置数。两个模型的 cache **始终覆盖同样的内容**。
          - ``committed`` = 一个已经由**目标模型自己**采出、但还没进 cache
            的 token。它在位置 ``L`` 上。

        每轮的动作与记账：

        | 步骤 | 内容 | cache 长度变化 |
        | --- | --- | --- |
        | 起点 | cache 覆盖 ``0..L-1``，``committed`` 在位置 ``L`` | — |
        | 提交 | ``seq += [committed]`` | 不变（还没喂进模型） |
        | 草拟 | 从 ``committed`` 猜 k 个 ``d_0..d_{k-1}`` | 两个 cache 都到 ``L+k`` |
        | 验证 | 目标一次吃进 ``[committed] + d``（k+1 个位置） | 目标 cache 到 ``L+k`` |
        | 判定 | 接受 m 个，另加 1 个边界/奖励 token | — |
        | 截断 | 两个 cache 截到 ``L+1+m`` | 丢掉被拒的草稿位置 |
        | 新状态 | ``committed`` = 边界/奖励 token，位置 ``L+1+m`` | 不变量恢复 |

        截断长度是 ``L+1+m`` 而不是 ``L+m``：``committed`` 自己也占一个位置
        （位置 ``L``），被接受的是 ``d_0..d_{m-1}``（位置 ``L+1..L+m``）。
        差一位的后果不是报错，而是**所有后续位置整体错位** ——
        位置编码、因果掩码全对不上，输出变成流畅但语无伦次的文本。
        """
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens 必须为正，实际 {max_new_tokens}")
        if k < 1:
            raise ValueError(f"草稿长度 k 必须为正，实际 {k}")

        greedy = temperature is None or float(temperature) <= 0.0
        stats = SpecStats()
        t0 = time.perf_counter()

        tokens = input_ids.to(self.device)
        n_prompt = tokens.shape[1]

        # ---- 预填充：两个模型各吃一次 prompt
        out = self.target(tokens, use_cache=True, offset=0)
        target_caches = out["kv_caches"]
        stats.n_target_forwards += 1
        target_len = self.target.cache_len(target_caches)

        drafter_caches, drafter_len = self._prefill_drafter(tokens)
        stats.n_draft_forwards += 1

        # 目标模型在 prompt 末尾的分布给出第一个 token —— 它是目标的**合法采样**，
        # 因此可以无条件接受，不需要任何验证。这也是贪心模式下与基线逐位相同的起点。
        committed = self._pick(out["logits"][:, -1, :], greedy, temperature,
                               top_k, top_p, generator)

        seq = tokens
        n_out = 0
        while n_out < max_new_tokens:
            # ---- 1) 提交已确认的 token（它在位置 L = target_len 上）
            seq = torch.cat([seq, torch.tensor([[committed]], dtype=torch.long,
                                               device=self.device)], dim=1)
            n_out += 1
            if n_out >= max_new_tokens:
                break

            # ---- 2) 草拟 k 个
            draft_ids, qs, drafter_caches = self._draft(
                committed, drafter_caches, drafter_len, k,
                temperature, top_k, top_p, generator, stats)

            # ---- 3) 验证：目标一次吃进 [committed] + 草稿（k+1 个位置）
            #
            # 位置 i 的输出是「在它之前的内容下，下一个 token 的分布」，
            # 正是草稿 token i 应当服从的 p。
            verify_in = torch.tensor([[committed] + draft_ids],
                                     dtype=torch.long, device=self.device)
            out = self.target(verify_in, kv_caches=target_caches,
                              use_cache=True, offset=target_len)
            target_caches = out["kv_caches"]
            stats.n_target_forwards += 1
            logits = out["logits"][0]                 # (k+1, V)

            # ---- 4) 逐个判定
            committed_ids: list[int] = []
            n_accept = 0
            for i in range(k):
                p = sampling_distribution(logits[i:i + 1], temperature,
                                          top_k, top_p)[0]
                q = qs[i]
                if greedy:
                    target_pick = int(torch.argmax(p))
                    if target_pick == draft_ids[i]:
                        committed_ids.append(draft_ids[i])
                        n_accept += 1
                        continue
                    committed_ids.append(target_pick)   # 边界 token
                    break
                u = float(torch.rand((), generator=generator))
                res = self._pick(residual_distribution(p, q).unsqueeze(0),
                                 False, 1.0, None, None, generator)
                chosen = rejection_sample_step(p, q, draft_ids[i], u, res)
                committed_ids.append(chosen)
                if chosen != draft_ids[i]:
                    break
                n_accept += 1
            else:
                # 全部接受：额外奖励一个 token（来自最后一个位置的 p）
                committed_ids.append(self._pick(
                    logits[k:k + 1], greedy, temperature, top_k, top_p,
                    generator))

            stats.n_accepted += n_accept
            stats.accepted_per_round.append(n_accept)
            stats.n_rounds += 1

            # ---- 5) 追加（最后一个 token 留作下一轮的 committed）
            to_append = committed_ids[:-1]
            if to_append:
                seq = torch.cat(
                    [seq, torch.tensor([to_append], dtype=torch.long,
                                       device=self.device)], dim=1)
                n_out += len(to_append)

            # ---- 6) 截断：两个 cache 都到 L+1+m
            #
            # 目标模型：验证时一口气吃进 k+1 个位置，cache 到 L+k；
            # 只接受 m 个时多出的 k−m 条必须丢掉。
            committed_len = target_len + 1 + n_accept
            target_caches = self.target.truncate_caches(
                target_caches, committed_len)

            # 草稿模型：它每轮只前向 k 次，喂进去的是
            # ``committed, d_0, ..., d_{k-2}`` —— **最后一个草稿 token
            # d_{k-1} 是刚生成出来、还没回喂的那一个**。所以草稿 cache
            # 天然比目标 cache 短一位：
            #
            #     m < k  →  L+1+m ≤ L+k，直接截断即可
            #     m = k  →  L+1+k = (L+k)+1，缺的正是 d_{k-1}，要补喂一次
            #
            # 少了这一步不会报错（对更长的张量做切片只是原样返回），
            # 但草稿 cache 会比调用方记的 offset 短一位，下一轮的位置编码
            # 全部错位 → 草稿退化成乱猜 → 接受率掉到 0，**加速消失但输出
            # 仍然正确**。这类 bug 只有看 α 才会发现，看输出永远正常。
            drafter_cur = self.drafter.cache_len(drafter_caches)
            if committed_len <= drafter_cur:
                drafter_caches = self.drafter.truncate_caches(
                    drafter_caches, committed_len)
            else:
                if committed_len != drafter_cur + 1:
                    raise RuntimeError(
                        f"草稿 cache 记账不一致：目标需要 {committed_len}，"
                        f"草稿只有 {drafter_cur}。"
                    )
                last = torch.tensor([[draft_ids[-1]]], dtype=torch.long,
                                    device=self.device)
                o = self.drafter(last, kv_caches=drafter_caches,
                                 use_cache=True, offset=drafter_cur)
                drafter_caches = o["kv_caches"]
                stats.n_draft_forwards += 1

            target_len = committed_len
            drafter_len = committed_len

            committed = committed_ids[-1]
            if self.eos_id is not None and self.eos_id in committed_ids:
                break

        # 一轮可能一次追加多个 token，因此可能**越过** max_new_tokens
        # （最后一轮多吐出来的那几个是白算的，但必须切掉，
        # 否则返回的序列比请求的长，也无法与基线逐位对照）。
        if seq.shape[1] > n_prompt + max_new_tokens:
            seq = seq[:, :n_prompt + max_new_tokens]

        stats.n_output_tokens = seq.shape[1] - n_prompt
        stats.elapsed_sec = time.perf_counter() - t0
        return seq, stats

    @staticmethod
    def _pick(
        logits: torch.Tensor,
        greedy: bool,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
        generator: torch.Generator | None,
    ) -> int:
        """从形状 ``(b, V)`` 的 logits 里取一个 token。"""
        if greedy:
            return int(torch.argmax(logits, dim=-1))
        probs = sampling_distribution(logits, temperature, top_k, top_p)
        return int(torch.multinomial(probs[0], 1, generator=generator))


# ================================================================ 基线
@torch.no_grad()
def target_only_generate(
    model: Transformer,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
    eos_id: int | None = None,
    device: str | torch.device | None = None,
) -> tuple[torch.Tensor, dict]:
    """不使用推测解码的基线（带 KV cache），用于逐位对照与计时。

    刻意不复用 ``Transformer.generate``：后者的接口（含重复惩罚、
    eos 处理）与本模块不同，用它当基线会把"两个函数的差异"混进
    "推测解码的差异"里。这里保持与 ``SpeculativeDecoder.generate``
    **逐行对应**，只去掉草稿与验证。

    ## ``device`` 默认从模型推断，而不是写死 "cpu"

    初版默认 ``"cpu"``，于是调用方必须记得显式传 —— 忘了就会
    ``input_ids.to("cpu")``，而模型在 cuda 上，最终在 embedding 的
    index_select 处抛 "Expected all tensors to be on the same device"。
    **报错指向 embedding，而根因在函数签名**。

    对 GRPO/DPO 那类"只在单卡上跑"的脚本，写死 cpu 的默认值还能凑合；
    但一个用于**对照测量**的基线函数，默认值必须与真实使用场景一致。
    这里改成从模型参数推断设备，``device`` 仅在需要强制指定时才传。
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    tokens = input_ids.to(device)
    greedy = temperature is None or float(temperature) <= 0.0

    t0 = time.perf_counter()
    out = model(tokens, use_cache=True, offset=0)
    caches = out["kv_caches"]
    n_forwards = 1
    seq = tokens
    if greedy:
        nxt = int(torch.argmax(out["logits"][:, -1, :], dim=-1))
    else:
        probs = sampling_distribution(out["logits"][:, -1, :], temperature,
                                      top_k, top_p)
        nxt = int(torch.multinomial(probs[0], 1, generator=generator))
    seq = torch.cat([seq, torch.tensor([[nxt]], dtype=torch.long,
                                       device=device)], dim=1)

    for _ in range(max_new_tokens - 1):
        cur = torch.tensor([[nxt]], dtype=torch.long, device=device)
        out = model(cur, kv_caches=caches, use_cache=True,
                    offset=model.cache_len(caches))
        caches = out["kv_caches"]
        n_forwards += 1
        if greedy:
            nxt = int(torch.argmax(out["logits"][:, -1, :], dim=-1))
        else:
            probs = sampling_distribution(out["logits"][:, -1, :], temperature,
                                          top_k, top_p)
            nxt = int(torch.multinomial(probs[0], 1, generator=generator))
        seq = torch.cat([seq, torch.tensor([[nxt]], dtype=torch.long,
                                           device=device)], dim=1)
        if eos_id is not None and nxt == eos_id:
            break

    elapsed = time.perf_counter() - t0
    stats = {
        "n_output_tokens": seq.shape[1] - tokens.shape[1],
        "n_target_forwards": n_forwards,
        "elapsed_sec": elapsed,
        "tok_per_sec": (seq.shape[1] - tokens.shape[1]) / max(elapsed, 1e-9),
        "tokens_per_target_forward": 1.0,
    }
    return seq, stats
