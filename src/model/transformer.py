"""Transformer 架构：从零实现。

## 设计原则

本项目要求"从零写 Tokenizer + Transformer"，因此不使用
`transformers` 库的模型实现。本模块的每个组件都自行实现，
但预留与现代实现对照的接口（用于消融实验）。

## 架构选择：以 LLaMA 风格为基线

选择理由：
  1. 现代小模型的主流架构（Llama / Qwen / Mistral 均为该风格）
  2. 组件少、易理解，适合作为消融实验的基线
  3. RMSNorm + RoPE + SwiGLU + Pre-Norm 的组合已被广泛验证

**但本项目不盲从这个选择**——每个组件都是消融实验的对象：

| 组件 | 基线选择 | 对照变体 |
| --- | --- | --- |
| 归一化 | RMSNorm | LayerNorm |
| 归一化位置 | Pre-Norm | Post-Norm |
| 位置编码 | RoPE | 学习式绝对位置 / ALiBi / 无 |
| 激活函数 | SwiGLU | GELU / ReLU |
| 注意力 | MHA | GQA / MQA |
| 偏置项 | 无 bias | 有 bias |

这些变体通过配置切换，使得"逐项消融实验"成为可能——
这是本项目"决策点显式化"范式在架构模块的体现。

## 参数效率的考虑（0.1B 规模）

在 0.1B 参数规模下，某些"标准做法"可能不划算，原因：
  - 小模型的瓶颈往往不是表达力，而是数据量与优化
  - embedding 层在小模型中占比可观（词表 32k、d_model 768 时约 25M 参数）
  - 因此词表大小、层数/宽度的分配需要实验验证而非照搬大模型配置

具体配置见 configs/ 下的模型配置。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


# ================================================================ 配置
@dataclass
class ModelConfig:
    """模型配置。

    默认值对应一个约 0.1B 参数的配置（见 estimate_params）。
    """

    vocab_size: int = 32000
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    # 前馈网络隐藏维度。None 表示按 SwiGLU 惯例取 8/3 * d_model 并对齐
    d_ff: int | None = None
    # 最大序列长度（影响 RoPE 的预计算表大小）
    max_seq_len: int = 2048
    # dropout（预训练用 0.0，SFT 可调）
    dropout: float = 0.0

    # ---- 架构变体开关（消融实验用）
    norm_type: str = "rmsnorm"        # rmsnorm | layernorm
    norm_position: str = "pre"        # pre | post
    pos_encoding: str = "rope"        # rope | learned | alibi | none
    activation: str = "swiglu"        # swiglu | gelu | relu
    attention_type: str = "mha"       # mha | gqa | mqa | mla
    n_kv_heads: int | None = None     # GQA 用；None 表示等于 n_heads
    use_bias: bool = False
    tie_embeddings: bool = True       # 输入 embedding 与输出投影共享权重
    rope_theta: float = 10000.0

    # ---- MLA（Multi-head Latent Attention）专用字段
    #
    # MLA 与 MHA/GQA 的根本差别在 **KV cache 里存什么**：
    #
    #   MHA     每层每 token 存 2 * n_kv_heads * head_dim 个元素（k 与 v 全量）
    #   GQA     同上，但 n_kv_heads 更小
    #   MLA     只存 kv_lora_rank + qk_rope_head_dim 个元素
    #
    # 为什么 MLA 能只存这么点：k_nope 与 v **不是**独立参数化出来的，
    # 而是同一个低秩潜向量 c_kv = x @ W_dkv 的两个上投影。推理时缓存 c_kv，
    # 要用的时候再投影出 k_nope / v。于是 cache 大小由 kv_lora_rank 决定，
    # 与 head 数解耦 —— 这正是它比 GQA 高明的地方：GQA 靠**减少 KV 头数**
    # 省 cache（表达力随之下降），MLA 靠**压缩表示**省 cache，
    # 每头仍然有自己的 k/v。
    #
    # 「解耦 RoPE」是 MLA 的第二个部件。位置信息**不放进 c_kv**，
    # 而是单独走一路小维度 k_rope = x @ W_kr 携带。这一路所有 head 共享，
    # 所以 cache 里只占 qk_rope_head_dim 个元素，而不是 n_heads 倍。
    # （把 RoPE 放进 c_kv 是不行的：RoPE 是位置相关的旋转，
    #   一旦压进低秩潜空间，上投影矩阵就与位置纠缠，无法在推理时复用。）
    kv_lora_rank: int | None = None   # None → 按 d_model // 6 推导
    qk_rope_head_dim: int = 32        # 解耦 RoPE 的维度（须为偶数）
    v_head_dim: int | None = None     # None → 等于 head_dim
    q_lora_rank: int | None = None    # query 低秩压缩；None 表示不压缩

    # ---- 内部标记：记录用户是否显式指定了这些派生字段。
    # 用于在修改配置后重新调用 __post_init__ 时正确重算默认值
    # （消融实验需要这个能力，见 __post_init__ 中的说明）。
    _n_kv_heads_explicit: bool = field(default=False, repr=False, compare=False)
    _d_ff_explicit: bool = field(default=False, repr=False, compare=False)
    _kv_lora_rank_explicit: bool = field(default=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # 记录"用户是否显式提供了派生字段"。
        # dataclass 无法直接知道字段是否由调用方传入，
        # 因此用"值是否为 None"来判断：非 None 即视为显式指定。
        if self.d_ff is not None:
            object.__setattr__(self, "_d_ff_explicit", True)
        if self.n_kv_heads is not None:
            object.__setattr__(self, "_n_kv_heads_explicit", True)
        if self.kv_lora_rank is not None:
            object.__setattr__(self, "_kv_lora_rank_explicit", True)

        self._resolve_derived()

    def _resolve_derived(self) -> None:
        """根据主字段推导派生字段（d_ff、n_kv_heads）并校验一致性。

        ## 一个隐蔽的设计缺陷及其修复

        初版实现把推导逻辑写在 __post_init__ 里，且用
        `if self.n_kv_heads is None` 判断是否需要推导。
        这在**首次构造**时没问题，但在**修改配置后重新推导**时失效：

            cfg = ModelConfig(...)        # n_kv_heads 被设为 n_heads
            cfg.attention_type = "gqa"
            cfg.__post_init__()           # n_kv_heads 已非 None
                                          # -> 不会更新为 GQA 的值

        **症状**：架构消融实验中 attn-gqa / attn-mqa 的参数量与
        baseline 逐位相同（4,262,144），损失也完全相同——
        变体根本没生效，实验会得出"GQA/MQA 无影响"的**假结论**。

        修复：把推导逻辑独立成方法，并用 _*_explicit 标记区分
        "用户显式指定"与"自动推导"。后者每次重新计算。
        消融实验改用 `cfg.recompute()` 而非直接调用 __post_init__。
        """
        if not self._n_kv_heads_explicit:
            if self.attention_type == "mqa":
                self.n_kv_heads = 1
            elif self.attention_type == "gqa":
                # ## 一个真实的静默失效（SF-31）
                #
                # 原实现是 `max(1, self.n_heads // 4)`，它在 **n_heads < 8**
                # 时退化为 1 —— 于是 **GQA 与 MQA 完全相同**。
                #
                # 实测（d_model=192, n_layers=2）：
                #
                # | n_heads | GQA n_kv | MQA n_kv | 状态 |
                # | 4  | 1 | 1 | **退化：两者逐位相同的参数量** |
                # | 6  | 1 | 1 | **退化** |
                # | 8  | 2 | 1 | 正常 |
                # | 12 | 3 | 1 | 正常 |
                #
                # 而项目的 `architecture` 消融正是在 **n_heads=4** 下做的，
                # 于是「attn-gqa 与 attn-mqa 参数量逐位相同（3,868,928）、
                # loss 也相同（1.1317）」——那份「GQA 与 MQA 无差异」的
                # 结论**测的根本不是 GQA**。
                #
                # 这与 SF-07（派生字段不随源更新）是**同一族但不同机制**：
                # SF-07 是「更新没发生」，这里是「更新发生了，但结果与
                # 另一个变体撞车」。两者都因为**变体没有真正区分开**
                # 而产出假结论。
                #
                # 修法：保证 GQA 至少比 MQA 多一个 KV 头，即取
                # `max(2, n_heads // 4)`；但必须能整除 n_heads，
                # 因此对小 n_heads 退化为 n_heads // 2。
                gqa = max(1, self.n_heads // 4)
                if gqa < 2 and self.n_heads >= 4:
                    gqa = max(2, self.n_heads // 2)
                self.n_kv_heads = gqa
            else:
                self.n_kv_heads = self.n_heads

        if not self._d_ff_explicit:
            if self.activation == "swiglu":
                # SwiGLU 有三个矩阵，惯例是把隐藏维度缩小到 2/3 附近
                hidden = int(8 * self.d_model / 3)
                self.d_ff = 64 * ((hidden + 63) // 64)
            else:
                self.d_ff = 4 * self.d_model

        # ---- MLA 派生字段
        if not self._kv_lora_rank_explicit:
            # 比例参考 DeepSeek-V2：kv_lora_rank / d_model = 512 / 5120 = 1/10。
            # 但我们的 d_model 小得多，照搬 1/10 会压得过狠（768/10 ≈ 77），
            # 因此放宽到 1/6（=128）。这个取值本身是要扫的超参。
            self.kv_lora_rank = max(32, self.d_model // 6)
        if self.v_head_dim is None:
            self.v_head_dim = self.head_dim

        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) 必须能被 n_heads ({self.n_heads}) 整除"
            )
        n_kv = self.n_kv_heads or self.n_heads
        if self.n_heads % n_kv != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) 必须能被 n_kv_heads ({n_kv}) 整除"
            )

        if self.attention_type == "mla":
            # MLA 的位置信息**只**由解耦 RoPE 那一路携带。
            # 换成 alibi/learned/none 时 k_rope 不旋转，那一整路就退化成
            # 一个无位置意义的投影，模型结构上仍然「跑得起来」，
            # 但注意力看不到顺序 —— 属于静默失效，所以这里直接拒绝。
            if self.pos_encoding != "rope":
                raise ValueError(
                    f"MLA 依赖解耦 RoPE 携带位置信息，要求 pos_encoding='rope'，"
                    f"实际 '{self.pos_encoding}'"
                )
            # rotate_half 把最后一维对半切，因此维度必须是偶数
            if self.qk_rope_head_dim <= 0 or self.qk_rope_head_dim % 2 != 0:
                raise ValueError(
                    f"qk_rope_head_dim 必须是正偶数（RoPE 成对旋转），"
                    f"实际 {self.qk_rope_head_dim}"
                )
            if self.qk_rope_head_dim >= self.head_dim:
                # 用 >= 而非 >：rope 段与 head_dim 相等时 nope 段剩 0 维，
                # k_nope 变成空张量，注意力退化成「纯位置、无内容」，
                # 结构上仍能前向。这类「维度刚好卡在边界上」的配置
                # 必须在推导阶段拒绝，不能留到运行时。
                raise ValueError(
                    f"qk_rope_head_dim ({self.qk_rope_head_dim}) 必须**小于** "
                    f"head_dim ({self.head_dim})：它是 head_dim 的一部分，"
                    f"剩下的 {self.head_dim - self.qk_rope_head_dim} 维要留给 "
                    f"nope 段承载内容。当前规模下建议 {max(2, self.head_dim // 2)}"
                )
            if not self.kv_lora_rank or self.kv_lora_rank < 1:
                raise ValueError(
                    f"kv_lora_rank 必须为正，实际 {self.kv_lora_rank}"
                )

    def recompute(self) -> "ModelConfig":
        """修改主字段后重新推导派生字段（消融实验专用）。

        用法::

            cfg = ModelConfig(...)
            cfg.attention_type = "gqa"
            cfg.recompute()          # 正确更新 n_kv_heads

        不要直接调用 `cfg.__post_init__()`——那会重复执行
        "是否显式指定"的判断，导致派生字段不被更新。
        """
        self._resolve_derived()
        return self

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


# ================================================================ 归一化
class RMSNorm(nn.Module):
    """RMS Normalization。

    与 LayerNorm 的差异：
      - 不减均值（LayerNorm 减均值并除以标准差）
      - 无偏置
      - 只做缩放归一化，计算量更小

    消融实验对照：`norm_type=layernorm`。
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 在 float32 下计算归一化，避免 bf16 的数值不稳定
        dtype = x.dtype
        x = x.float()
        # rms = sqrt(mean(x^2))
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * rms).to(dtype) * self.weight


class LayerNorm(nn.Module):
    """标准 LayerNorm（带偏置），用于消融对照。"""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        out = (x - mean) / torch.sqrt(var + self.eps)
        return (out.to(dtype) * self.weight + self.bias)


def build_norm(cfg: ModelConfig) -> nn.Module:
    if cfg.norm_type == "rmsnorm":
        return RMSNorm(cfg.d_model)
    if cfg.norm_type == "layernorm":
        return LayerNorm(cfg.d_model)
    raise ValueError(f"未知 norm_type: {cfg.norm_type}")


# ================================================================ 位置编码
class RotaryEmbedding(nn.Module):
    """RoPE（旋转位置编码）。

    原理：把 query/key 向量按维度对分成二元组，每对旋转一个角度，
    角度与位置成正比。这样注意力分数只依赖相对位置。

    实现要点：
      - 预计算 cos/sin 表（避免每次 forward 重复计算）
      - 支持非连续位置索引（推理时的 KV cache 场景）

    消融实验对照：`pos_encoding=learned|alibi|none`。
    """

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        # 频率：theta^(-2i/d)，i 从 0 到 head_dim/2
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # 预计算位置 0..max_seq_len-1 的 cos/sin
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)          # (max_seq_len, head_dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)   # (max_seq_len, head_dim)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int, offset: int = 0
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """取前 seq_len 个位置的 cos/sin。

        Args:
            offset: 起始位置偏移（KV cache 推理时使用）
        """
        end = offset + seq_len
        if end > self.max_seq_len:
            # 超出预计算范围时动态扩展（用于长序列推理）
            t = torch.arange(end, device=self.inv_freq.device, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq)
            emb = torch.cat([freqs, freqs], dim=-1)
            return emb.cos()[offset:end], emb.sin()[offset:end]
        return self.cos_cached[offset:end], self.sin_cached[offset:end]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """把向量后半部分取负后移到前半，用于 RoPE 旋转。"""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对 q、k 应用旋转位置编码。

    Args:
        q, k: (batch, n_heads, seq_len, head_dim)
        cos, sin: (seq_len, head_dim)  —— 必须是 2 维，
                  本函数内部会补出 batch/head 维度。
                  若传入更高维张量，广播会产生多余的维度，
                  因此这里显式校验以防误用。
    """
    seq_len = q.shape[-2]
    if cos.dim() != 2:
        raise ValueError(
            f"cos 应为 2 维 (seq_len, head_dim)，实际 {tuple(cos.shape)}。"
            f"请勿手动添加 batch/head 维度。"
        )
    if cos.shape[0] != seq_len:
        raise ValueError(
            f"cos 的序列长度 {cos.shape[0]} 与 q 的 {seq_len} 不匹配"
        )
    if cos.shape[-1] != q.shape[-1]:
        raise ValueError(
            f"cos 的 head_dim {cos.shape[-1]} 与 q 的 {q.shape[-1]} 不匹配"
        )

    # 广播到 (1, 1, seq_len, head_dim)
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_out = q * cos + rotate_half(q) * sin
    k_out = k * cos + rotate_half(k) * sin
    return q_out, k_out


class ALiBi(nn.Module):
    """ALiBi（Attention with Linear Biases）。

    不修改 q/k，而是在注意力分数上加一个与距离成正比的偏置。
    消融对照用。
    """

    def __init__(self, n_heads: int, max_seq_len: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len
        # 每个 head 的斜率，按几何级数递减
        slopes = self._get_slopes(n_heads)
        self.register_buffer("slopes", slopes, persistent=False)

    @staticmethod
    def _get_slopes(n_heads: int) -> torch.Tensor:
        def slopes_pow2(n: int) -> list[float]:
            start = 2 ** (-(2 ** -(math.log2(n) - 3)))
            return [start * (start ** i) for i in range(n)]

        if math.log2(n_heads).is_integer():
            return torch.tensor(slopes_pow2(n_heads))
        # 非 2 的幂：合并两组的斜率
        closest = 2 ** math.floor(math.log2(n_heads))
        base = slopes_pow2(closest)
        extra = slopes_pow2(2 * closest)[0::2]
        return torch.tensor((base + extra)[:n_heads])

    def bias(self, seq_len: int, device: torch.device,
             total_len: int | None = None, offset: int = 0) -> torch.Tensor:
        """生成 (n_heads, seq_len, total_len) 的注意力偏置。

        Args:
            seq_len: 当前 query 的数量
            total_len: key 的总数（含 KV cache 中的历史），None 表示等于 seq_len
            offset: 当前 query 在完整序列中的起始位置

        偏置值是 query 与 key 的位置距离（因果场景下非正），
        乘以每个 head 的斜率。距离越远惩罚越强，实现"近处更关注"的归纳偏置。
        """
        if total_len is None:
            total_len = seq_len

        # query 的绝对位置
        q_pos = torch.arange(offset, offset + seq_len, device=device)
        # key 的绝对位置
        k_pos = torch.arange(0, total_len, device=device)

        # 距离 = key 位置 - query 位置，即过去为负、未来为正。
        # clamp(max=0) 把未来位置记为 0——虽然这些位置最终会被 causal mask
        # 屏蔽为 -inf，但先行归零可使偏置矩阵在无 mask 场景下也不产生正偏置。
        #
        # 注意方向：这里必须是 k_pos - q_pos 而不是 q_pos - k_pos。
        # 初版写成 q_pos - k_pos，导致过去位置（应为负）被 clamp 成 0，
        # 距离惩罚完全失效（实测整个偏置矩阵退化为全 0）。
        dist = k_pos[None, :] - q_pos[:, None]        # (seq_len, total_len)
        dist = dist.clamp(max=0)
        return self.slopes[:, None, None] * dist[None, :, :]


# ================================================================ 注意力
class Attention(nn.Module):
    """多头自注意力（支持 MHA / GQA / MQA）。

    实现方式：手写注意力计算，不调用 `F.scaled_dot_product_attention`。
    原因：本项目要求从零实现，且后续需要与自研 Triton kernel 对照。
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads or cfg.n_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads

        self.q_proj = nn.Linear(
            cfg.d_model, self.n_heads * self.head_dim, bias=cfg.use_bias
        )
        self.k_proj = nn.Linear(
            cfg.d_model, self.n_kv_heads * self.head_dim, bias=cfg.use_bias
        )
        self.v_proj = nn.Linear(
            cfg.d_model, self.n_kv_heads * self.head_dim, bias=cfg.use_bias
        )
        self.o_proj = nn.Linear(
            self.n_heads * self.head_dim, cfg.d_model, bias=cfg.use_bias
        )
        self.dropout = cfg.dropout

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        alibi_bias: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple | None]:
        """前向传播。

        Args:
            x: (batch, seq_len, d_model)
            cos, sin: RoPE 的 cos/sin 表
            alibi_bias: ALiBi 的偏置 (n_heads, seq_len, seq_len)
            kv_cache: 已有的 (k, v) 缓存，形状 (batch, n_kv_heads, past_len, head_dim)
            use_cache: 是否返回新的 KV 缓存
        """
        b, seq_len, _ = x.shape

        q = self.q_proj(x).view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # 应用 RoPE（在 KV 拼接之前，位置索引需考虑 cache 偏移）
        if cos is not None and sin is not None:
            q, k = apply_rope(q, k, cos, sin)

        # KV cache 拼接（推理时用）
        new_cache = None
        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        if use_cache:
            new_cache = (k, v)

        total_len = k.shape[2]

        # GQA/MQA：把 kv 头重复到与 q 头数一致
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # 缩放点积注意力
        scale = 1.0 / math.sqrt(self.head_dim)
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale

        # ALiBi 偏置
        if alibi_bias is not None:
            # alibi_bias 形状 (n_heads, seq_len, total_len)
            # 广播到 (batch, n_heads, seq_len, total_len)
            attn = attn + alibi_bias.unsqueeze(0)

        # 因果掩码
        if seq_len > 1 or kv_cache is None:
            causal = torch.ones(seq_len, total_len, device=x.device, dtype=torch.bool)
            causal = torch.tril(causal, diagonal=total_len - seq_len)
            attn = attn.masked_fill(~causal, float("-inf"))

        attn = F.softmax(attn, dim=-1, dtype=torch.float32).to(q.dtype)
        if self.dropout > 0 and self.training:
            attn = F.dropout(attn, p=self.dropout)

        out = torch.matmul(attn, v)                       # (b, n_heads, seq, hd)
        out = out.transpose(1, 2).contiguous().view(b, seq_len, -1)
        return self.o_proj(out), new_cache

    @staticmethod
    def cache_seq_len(cache: tuple) -> int:
        """从 cache 里读出已缓存的位置数（各注意力实现布局不同，故由实现自己回答）。"""
        return cache[0].shape[2]


# ================================================================ MLA
class MLAttention(nn.Module):
    """Multi-head Latent Attention（DeepSeek-V2，2024）。

    ## 它要解决的问题

    自回归推理时 KV cache 随上下文线性增长，长上下文下会吃光显存。
    已有的解法是 GQA：**减少 KV 头数** —— 用表达力换显存。
    MLA 走的是另一条路：**换一种参数化**。

    不让 k、v 各自独立参数化，而是让两者都由一个共享的低秩潜向量
    `c_kv = x @ W_dkv` 上投影得到。推理时**缓存 c_kv**，需要时再投影。
    于是 cache 大小由 `kv_lora_rank` 决定，**与 head 数解耦**，
    而每个 head 依然有自己的 k/v。

    ## 前向（本实现）

        c_kv   = x @ W_dkv                       (b, s, rank)
        k_nope = c_kv @ W_uk                     (b, s, n_heads, nope_dim)
        v      = c_kv @ W_uv                     (b, s, n_heads, v_head_dim)
        k_rope = x @ W_kr                        (b, s, 1, rope_dim)   ← 所有头共享

        q      = x @ W_q                         (b, s, n_heads, nope+rope)
        q_nope, q_rope = split(q, [nope_dim, rope_dim])

        q_rope, k_rope = RoPE(q_rope, k_rope)     ← 只旋转 rope 那一段
        k = concat([k_nope, k_rope 广播到 n_heads], dim=-1)

        out = softmax(q @ k^T / sqrt(nope+rope)) @ v
        y   = out.reshape(所有头) @ W_o

    ## cache 里存什么（这是全部要点）

        (c_kv, k_rope)   形状 (b, past, rank) 与 (b, 1, past, rope_dim)

    per-token 元素数 = `rank + rope_dim`，**不含 n_heads 因子**。
    对比 d_model=768 / n_heads=12 / head_dim=64（即本项目 0.1B 配置）：

        | 方案 | 每 token 每层 cache 元素 | 参数量/层（含 o_proj） |
        | --- | --- | --- |
        | MHA       | 2*12*64 = 1536 | 2,359,296 |
        | GQA(n_kv=3) | 2*3*64 = 384 | 1,474,560 |
        | MLA(rank=128, rope=32) | 128+32 = **160** | 1,449,984 |

    注意最后一列：MLA 用**与 GQA 几乎相同的参数量**，把 cache 再压 2.4 倍，
    而且每头保有独立的 k/v。这就是它相对 GQA 的实质优势。

    ## 两个容易搞错的地方

    **一、RoPE 不能压进 c_kv。** 位置是旋转操作，一旦把带位置的表示压进
    低秩潜空间，上投影矩阵就与位置纠缠，推理时无法复用同一组权重。
    所以位置必须走独立的 `k_rope` 那一路 —— 这就是「解耦 RoPE」的由来。

    **二、k_rope 是所有头共享的**（形状里 head 维为 1）。
    如果给它 n_heads 份，cache 里就会多出 n_heads × rope_dim 个元素，
    解耦 RoPE 省显存的意义随之消失。

    ## 已知代价（留给后续优化）

    增量解码时本实现会对**全部历史** c_kv 重新做上投影，这是 O(past) 的额外计算。
    DeepSeek 的推理实现用「权重吸收」消除它：把 W_uk 吸收进 W_q、
    W_uv 吸收进 W_o，于是根本不需要显式算出 k_nope/v。本项目先保证正确性，
    吸收优化留作独立的一轮（可测出它到底省多少）。
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.rope_dim = cfg.qk_rope_head_dim
        self.nope_dim = self.head_dim - self.rope_dim
        self.v_head_dim = cfg.v_head_dim or self.head_dim
        self.rank = cfg.kv_lora_rank or max(32, cfg.d_model // 6)
        assert self.rank is not None      # 由 ModelConfig._resolve_derived 保证
        self.q_lora_rank = cfg.q_lora_rank
        bias = cfg.use_bias
        d = cfg.d_model

        if self.nope_dim < 1:
            raise ValueError(
                f"qk_rope_head_dim ({self.rope_dim}) 必须小于 head_dim "
                f"({self.head_dim})，否则没有留给 nope 的维度"
            )

        # ---- KV 低秩压缩那一路
        self.w_dkv = nn.Linear(d, self.rank, bias=bias)
        # c_kv 之后、上投影之前有一层 RMSNorm（DeepSeek-V2 的 kv_a_layernorm）。
        #
        # 它不是可有可无的装饰。低秩潜向量的尺度直接决定两个上投影的
        # 输入分布；实测这一层使 c_kv 的 std 恒为 1.0，**与 W_dkv 的
        # 初始化无关**（RMSNorm 兜底）。少了它，c_kv 的尺度会随初始化
        # 与训练漂移，而上投影又把它放大到 h 份。
        #
        # 注意：cache 里存的是 **norm 之后**的 c_kv，因此历史位置不需要
        # 重新归一化 —— 这也是它能省显存的前提之一。
        self.kv_a_layernorm = RMSNorm(self.rank)
        self.w_uk = nn.Linear(self.rank, self.n_heads * self.nope_dim, bias=bias)
        self.w_uv = nn.Linear(self.rank, self.n_heads * self.v_head_dim, bias=bias)
        # 解耦 RoPE：单头输出，且**不过**上面那层 norm
        self.w_kr = nn.Linear(d, self.rope_dim, bias=bias)

        # ---- Query 那一路（低秩压缩是可选的）
        if self.q_lora_rank:
            self.w_dq: nn.Linear | None = nn.Linear(d, self.q_lora_rank, bias=bias)
            # 与 kv_a_layernorm 对称；DeepSeek-V2 在 q 侧同样有这一层
            self.q_a_layernorm: nn.Module | None = RMSNorm(self.q_lora_rank)
            self.w_q = nn.Linear(self.q_lora_rank,
                                 self.n_heads * self.head_dim, bias=bias)
        else:
            self.w_dq = None
            self.q_a_layernorm = None
            self.w_q = nn.Linear(d, self.n_heads * self.head_dim, bias=bias)

        self.o_proj = nn.Linear(self.n_heads * self.v_head_dim, d, bias=bias)
        self.dropout = cfg.dropout

        # 权重吸收后的推理权重（None = 未启用）。
        # 用 register_buffer 而不是普通属性：这样 .to(device) / .to(dtype)
        # 会自动把它们带上，不会出现「模型搬到 GPU 了但吸收权重还在 CPU」。
        # persistent=False —— 它们是纯推理期的派生量，不该进 state_dict。
        self.register_buffer("_abs_a", None, persistent=False)
        self.register_buffer("_abs_b", None, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        alibi_bias: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple | None]:
        """前向传播。

        Args:
            x: (batch, seq_len, d_model)
            cos, sin: RoPE 表，只作用于 rope 那一段
            alibi_bias: 与 MLA 组合时不使用（MLA 自带 RoPE 位置信息）
            kv_cache: (c_kv, k_rope) —— 形状 (b, past, rank) 与 (b, 1, past, rope_dim)
            use_cache: 是否返回新的 cache
        """
        b, seq_len, _ = x.shape

        # 权重吸收模式（推理优化）：数学等价，走独立实现
        if self._abs_a is not None:
            return self._forward_absorbed(x, cos, sin, alibi_bias,
                                          kv_cache, use_cache)

        # ---- Query：拆成 nope / rope 两段，只有 rope 段参与旋转
        if self.w_dq is not None:
            q_in = self.q_a_layernorm(self.w_dq(x))
        else:
            q_in = x
        q = self.w_q(q_in).view(b, seq_len, self.n_heads, self.head_dim)
        q = q.transpose(1, 2)                                  # (b, h, s, hd)
        q_nope, q_rope = q.split([self.nope_dim, self.rope_dim], dim=-1)

        # ---- 解耦 RoPE 那一路（单头）
        #
        # 形状必须与 q 对齐成 (b, head, seq, dim) —— head 维在第 1 位。
        # 初版漏了 transpose，写成 (b, seq, 1, dim)；apply_rope 内部的
        # cos 形状是 (1, 1, seq, dim)，于是第 2 维（seq）与第 3 维的 1
        # 相互广播，k_rope 被撑成 (b, seq, seq, dim) —— 后续 concat 直接崩。
        # 这类形状错误不会算错数值而是**报错**，属于幸运的一类；
        # 真正危险的是广播成功但语义错位的情形。
        k_rope = self.w_kr(x).view(b, seq_len, 1, self.rope_dim).transpose(1, 2)

        # 先对**新位置**施加旋转，再与历史拼接。
        # 顺序不能反：历史 k_rope 在写入 cache 时已经旋转过，
        # 若拼接后统一旋转就会把历史位置转两次。
        if cos is not None and sin is not None:
            q_rope, k_rope = apply_rope(q_rope, k_rope, cos, sin)
        q = torch.cat([q_nope, q_rope], dim=-1)

        # ---- 与 cache 拼接
        c_new = self.kv_a_layernorm(self.w_dkv(x))             # (b, s, rank)
        if kv_cache is not None:
            past_c, past_kr = kv_cache
            c_kv = torch.cat([past_c, c_new], dim=1)           # (b, total, rank)
            k_rope = torch.cat([past_kr, k_rope], dim=2)       # (b, 1, total, rope)
        else:
            c_kv = c_new
        total_len = c_kv.shape[1]

        new_cache = (c_kv, k_rope) if use_cache else None

        # ---- 从潜向量上投影出 k_nope 与 v（每头独立）
        k_nope = self.w_uk(c_kv).view(
            b, total_len, self.n_heads, self.nope_dim).transpose(1, 2)
        v = self.w_uv(c_kv).view(
            b, total_len, self.n_heads, self.v_head_dim).transpose(1, 2)

        # k_rope 广播到所有头后与 k_nope 拼接
        k = torch.cat(
            [k_nope, k_rope.expand(b, self.n_heads, total_len, self.rope_dim)],
            dim=-1,
        )                                                      # (b, h, total, nope+rope)

        # ---- 缩放点积注意力
        scale = 1.0 / math.sqrt(self.nope_dim + self.rope_dim)
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale

        if alibi_bias is not None:
            attn = attn + alibi_bias.unsqueeze(0)

        if seq_len > 1 or kv_cache is None:
            causal = torch.ones(seq_len, total_len, device=x.device, dtype=torch.bool)
            causal = torch.tril(causal, diagonal=total_len - seq_len)
            attn = attn.masked_fill(~causal, float("-inf"))

        attn = F.softmax(attn, dim=-1, dtype=torch.float32).to(q.dtype)
        if self.dropout > 0 and self.training:
            attn = F.dropout(attn, p=self.dropout)

        out = torch.matmul(attn, v)                            # (b, h, s, v_head_dim)
        out = out.transpose(1, 2).contiguous().view(b, seq_len, -1)
        return self.o_proj(out), new_cache

    # ------------------------------------------------------------ 权重吸收
    #
    # 下面三个方法实现 DeepSeek-V2 论文里的 inference 优化。它们**不改变
    # 模型表达力**，只改变矩阵乘法的结合顺序 —— 因此判据很硬：
    # 吸收路径与朴素路径的输出必须逐元素一致（见 tests/test_mla.py）。
    def prepare_absorbed(self) -> None:
        """预计算「权重吸收」后的推理权重。

        ## 要消掉的是哪一步

        朴素 MLA 在增量解码时会对**全部历史位置**做上投影：

            k_nope = c_kv @ W_ukᵀ    O(past × rank × h × nope)
            v      = c_kv @ W_uvᵀ    O(past × rank × h × v_dim)

        而这一步的注意力本身只有 O(past × h × head_dim)。
        两者比值约 `(rank × nope) / head_dim` —— 在本项目配置下是 16 倍，
        也就是说**上投影比注意力本身贵一个量级**，而它纯粹是重复计算：
        历史位置的 c_kv 每个解码步都要被重新投影一次。

        ## 怎么消掉

        k_nope 与 v 都只是 c_kv 的线性函数，而 c_kv 出现在
        `q @ kᵀ` 与 `attn @ v` 里。把线性映射换个结合顺序即可：

            q_nope @ k_nopeᵀ = (x @ W_q_nopeᵀ) @ (c @ W_ukᵀ)ᵀ
                             = x @ (W_q_nopeᵀ @ W_uk) @ cᵀ
                             = (x @ A) @ cᵀ,        A = W_q_nopeᵀ @ W_uk

            attn @ v = attn @ (c @ W_uvᵀ)
                     = (attn @ c) @ W_uvᵀ

        于是 k_nope 与 v **根本不必显式算出来**：A 吸收进 query 侧，
        `B = W_o @ W_uv` 吸收进输出侧（于是连 o_proj 也一起省了）。

        ## 前提与代价

        - 训练仍走朴素路径：梯度流与参数化保持不变，吸收只服务推理。
        - query 侧由 (h, nope) 变成 (h, rank) 的中间张量。本项目
          rank > nope，所以 query 侧略增；换来的是消掉 O(past) 那一项。
        - **带 query 低秩压缩（q_lora_rank）时不支持**：此时 x 不直接
          进 w_q，A 需要作用在 w_dq 之后，推导不同，本实现直接报错
          而不是静默退化。
        """
        if self._abs_a is not None:
            return
        if self.w_dq is not None:
            raise NotImplementedError(
                "带 query 低秩压缩（q_lora_rank）时权重吸收需要额外推导"
                "（A 必须作用在 w_dq 之后），本实现暂不支持。"
                "请把 q_lora_rank 置 None，或改用朴素前向。"
            )
        h, d = self.n_heads, self.cfg.d_model
        with torch.no_grad():
            # Linear 层权重是 (out_features, in_features)，前向为 y = x @ Wᵀ。
            # ---- A_h = W_q_nope_hᵀ @ W_uk_h      → (h, d, rank)
            w_q = self.w_q.weight.detach().view(h, self.head_dim, d)
            w_q_nope = w_q[:, :self.nope_dim, :]                 # (h, nope, d)
            w_uk = self.w_uk.weight.detach().view(h, self.nope_dim, self.rank)
            a = torch.einsum("hnd,hnr->hdr", w_q_nope, w_uk)

            # ---- B_h = W_o_h @ W_uv_h            → (h, d, rank)
            #
            # 拆分顺序是个坑：o_proj.weight 形状是 (d, h*v_head_dim)，
            # 第 0 维是输出维，head 维在**第 1 维内部**。因此必须
            # view(d, h, v) 再 permute 成 (h, d, v)。
            # 直接 view(h, d, v) 会按错误顺序切内存 —— 实测输出差异 0.24，
            # 而且不会报任何错（形状全都对得上）。
            w_o = (self.o_proj.weight.detach()
                   .view(d, h, self.v_head_dim).permute(1, 0, 2))
            w_uv = self.w_uv.weight.detach().view(h, self.v_head_dim, self.rank)
            b = torch.einsum("hdv,hvr->hdr", w_o, w_uv)

        self._abs_a = a.contiguous()
        self._abs_b = b.contiguous()

    def release_absorbed(self) -> None:
        """丢弃吸收权重，回到朴素前向。"""
        self._abs_a = None
        self._abs_b = None

    @property
    def absorbed(self) -> bool:
        """是否处于权重吸收模式。"""
        return self._abs_a is not None

    def _forward_absorbed(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        alibi_bias: torch.Tensor | None,
        kv_cache: tuple | None,
        use_cache: bool,
    ) -> tuple[torch.Tensor, tuple | None]:
        """权重吸收路径的前向（与 `forward` 数学等价）。

        注意这里**不再调用 o_proj** —— 它已经被吸收进 `_abs_b`。
        """
        assert self._abs_a is not None and self._abs_b is not None
        a_mat, b_mat = self._abs_a, self._abs_b
        b, seq_len, _ = x.shape

        # ---- 只有 rope 那一段需要真实算（它要参与旋转）
        q = self.w_q(x).view(b, seq_len, self.n_heads, self.head_dim)
        q = q.transpose(1, 2)
        _q_nope, q_rope = q.split([self.nope_dim, self.rope_dim], dim=-1)
        k_rope = self.w_kr(x).view(b, seq_len, 1, self.rope_dim).transpose(1, 2)
        if cos is not None and sin is not None:
            q_rope, k_rope = apply_rope(q_rope, k_rope, cos, sin)

        # ---- 潜向量（与朴素路径完全相同的 cache 逻辑）
        c_new = self.kv_a_layernorm(self.w_dkv(x))
        if kv_cache is not None:
            past_c, past_kr = kv_cache
            c_kv = torch.cat([past_c, c_new], dim=1)
            k_rope = torch.cat([past_kr, k_rope], dim=2)
        else:
            c_kv = c_new
        total_len = c_kv.shape[1]
        new_cache = (c_kv, k_rope) if use_cache else None

        # ---- 吸收后的 query：(b, h, s, rank)，**不经过 past 维**
        q_abs = torch.einsum("bsd,hdr->bhsr", x, a_mat)
        # nope 部分分数：直接拿 q_abs 与共享潜向量 c_kv 作用
        scores = torch.einsum("bhsr,btr->bhst", q_abs, c_kv)
        # rope 部分分数：k_rope 是单头，去掉那一维
        scores = scores + torch.einsum("bhsr,btr->bhst", q_rope, k_rope[:, 0])

        scale = 1.0 / math.sqrt(self.nope_dim + self.rope_dim)
        scores = scores * scale
        if alibi_bias is not None:
            scores = scores + alibi_bias.unsqueeze(0)
        if seq_len > 1 or kv_cache is None:
            causal = torch.ones(seq_len, total_len, device=x.device,
                                dtype=torch.bool)
            causal = torch.tril(causal, diagonal=total_len - seq_len)
            scores = scores.masked_fill(~causal, float("-inf"))

        attn = F.softmax(scores, dim=-1, dtype=torch.float32).to(x.dtype)
        if self.dropout > 0 and self.training:
            attn = F.dropout(attn, p=self.dropout)

        # ---- attn 先与 c_kv 作用（rank 维），再由 B 回到 d_model
        out_abs = torch.einsum("bhst,btr->bhsr", attn, c_kv)
        y = torch.einsum("bhsr,hdr->bsd", out_abs, b_mat)
        return y, new_cache

    @staticmethod
    def cache_seq_len(cache: tuple) -> int:
        """c_kv 的形状是 (b, seq, rank) —— 序列维在第 1 维，不是第 2 维。"""
        return cache[0].shape[1]


# ================================================================ 前馈网络
class FeedForward(nn.Module):
    """前馈网络（支持 SwiGLU / GELU / ReLU）。

    消融的意义：
      - SwiGLU 用三个矩阵（gate/up/down），表达力更强但参数更多
      - 在小模型上，多出的参数是否值得需要用实验验证
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.activation = cfg.activation

        if cfg.activation == "swiglu":
            self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.use_bias)
            self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.use_bias)
            self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=cfg.use_bias)
        else:
            self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.use_bias)
            self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=cfg.use_bias)

        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation == "swiglu":
            # SwiGLU: swish(gate(x)) * up(x)
            h = F.silu(self.gate_proj(x)) * self.up_proj(x)
        elif self.activation == "gelu":
            h = F.gelu(self.up_proj(x))
        elif self.activation == "relu":
            h = F.relu(self.up_proj(x))
        else:
            raise ValueError(f"未知 activation: {self.activation}")
        return self.dropout(self.down_proj(h))


# ================================================================ Transformer 层
class TransformerBlock(nn.Module):
    """单个 Transformer 层。

    支持 Pre-Norm 与 Post-Norm 两种结构（消融对照）。

    Pre-Norm:  x = x + Attn(Norm(x));  x = x + FFN(Norm(x))
    Post-Norm: x = Norm(x + Attn(x));  x = Norm(x + FFN(x))
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        # MLA 是与 MHA/GQA 完全不同的**参数化**（不是改个超参），
        # 所以用独立实现；其余 mha/gqa/mqa 共用 Attention，靠 n_kv_heads 区分。
        if cfg.attention_type == "mla":
            self.attn: nn.Module = MLAttention(cfg)
        else:
            self.attn = Attention(cfg)
        self.ffn = FeedForward(cfg)
        self.norm1 = build_norm(cfg)
        self.norm2 = build_norm(cfg)
        self.post_norm = cfg.norm_position == "post"

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        alibi_bias: torch.Tensor | None = None,
        kv_cache: tuple | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple | None]:
        if not self.post_norm:
            # Pre-Norm：残差路径保持干净，训练更稳定
            attn_out, new_cache = self.attn(
                self.norm1(x), cos, sin, alibi_bias, kv_cache, use_cache
            )
            x = x + attn_out
            x = x + self.ffn(self.norm2(x))
        else:
            # Post-Norm：原始 Transformer 论文的做法
            attn_out, new_cache = self.attn(x, cos, sin, alibi_bias, kv_cache, use_cache)
            x = self.norm1(x + attn_out)
            x = self.norm2(x + self.ffn(x))
        return x, new_cache


# ================================================================ 完整模型
class Transformer(nn.Module):
    """完整的 Transformer 语言模型（从零实现）。"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()

        self.layers = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.norm_f = build_norm(cfg)

        # ---- 位置编码
        self.rope: RotaryEmbedding | None = None
        self.alibi: ALiBi | None = None
        self.pos_embed: nn.Embedding | None = None

        if cfg.pos_encoding == "rope":
            # 旋转维度按注意力类型区分：
            #   MHA/GQA/MQA —— 整个 head_dim 都旋转
            #   MLA         —— **只有**解耦 RoPE 那一小段旋转，
            #                  q_nope / k_nope 完全不旋转。
            # 若这里仍用 head_dim，apply_rope 会因维度不符直接报错；
            # 而 k_rope 恰好等于 head_dim 时不会报错，却会静默地把
            # nope 段也转上 —— 那才是难查的情形。
            rope_dim = (cfg.qk_rope_head_dim if cfg.attention_type == "mla"
                        else cfg.head_dim)
            self.rope = RotaryEmbedding(rope_dim, cfg.max_seq_len, cfg.rope_theta)
        elif cfg.pos_encoding == "alibi":
            self.alibi = ALiBi(cfg.n_heads, cfg.max_seq_len)
        elif cfg.pos_encoding == "learned":
            self.pos_embed = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        elif cfg.pos_encoding != "none":
            raise ValueError(f"未知 pos_encoding: {cfg.pos_encoding}")

        # ---- 输出头
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.apply(self._init_weights)
        # 残差路径的缩放初始化：按层数缩放输出投影，稳定深层训练
        self._scale_residual_init()

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _scale_residual_init(self) -> None:
        """按 1/sqrt(2*n_layers) 缩放残差分支的输出投影。

        这是 GPT-2 的做法，用于缓解深层网络的方差累积。
        """
        scale = 1.0 / math.sqrt(2 * self.cfg.n_layers)
        for layer in self.layers:
            nn.init.normal_(layer.attn.o_proj.weight, mean=0.0, std=0.02 * scale)
            nn.init.normal_(layer.ffn.down_proj.weight, mean=0.0, std=0.02 * scale)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_caches: list[tuple] | None = None,
        use_cache: bool = False,
        offset: int = 0,
    ) -> dict[str, torch.Tensor | list | None]:
        """前向传播。

        Args:
            input_ids: (batch, seq_len)
            targets: (batch, seq_len)，提供时计算交叉熵损失
            kv_caches: 每层的 KV 缓存列表（推理用）
            use_cache: 是否返回新的缓存
            offset: 位置偏移（KV cache 推理时的起始位置）

        Returns:
            {"logits": ..., "loss": ..., "kv_caches": ...}

        ## ⚠️ 关键约定：targets 必须已经右移一位

        损失按 ``cross_entropy(logits[i], targets[i])`` 逐位对齐计算，
        而 ``logits[j]`` 的含义是「给定 ``input_ids[0..j]``，预测下一个 token」。
        因此 **``targets[j]`` 必须等于 ``input_ids[j+1]``**，
        右移这一步由**调用方**完成。

        这个约定**必须遵守**，否则会得到一种极隐蔽的错误：

          - 若直接传 ``targets = input_ids``（或与输入同值的 labels），
            因果 mask 下 ``logits[j]`` 能看到 ``input_ids[j]`` 本身，
            于是「复制当前输入 token」成为平凡最优解，
            交叉熵会迅速降到接近 0 —— 但模型**没有学到任何生成能力**；
          - 且不会有任何断言失败，训练曲线看起来完美。

        历史上的实例：``SFTDataset.get_batch`` 与 ``train_rlvr`` 都漏掉了移位，
        使 ``sft-decladd.pt`` 的未右移损失降到 0.000001、
        「复制输入」比例达 100%，而推理时输出退化为同一 token 的无限重复。
        诊断脚本见 ``scripts/verify_target_shift_bug.py``，
        回归测试见 ``tests/test_target_shift.py``。

        正确做法参见 ``TokenDataset.get_batch``：
        ``ys[i] = buf[1:seq_len + 1]``。
        """
        b, seq_len = input_ids.shape
        x = self.embed_tokens(input_ids)
        x = self.dropout(x)

        # 位置嵌入（仅 learned 模式需要加到输入上）
        if self.pos_embed is not None:
            pos = torch.arange(offset, offset + seq_len, device=input_ids.device)
            x = x + self.pos_embed(pos)

        # RoPE 的 cos/sin
        cos = sin = None
        if self.rope is not None:
            cos, sin = self.rope(seq_len, offset=offset)
            cos = cos.to(x.device)
            sin = sin.to(x.device)

        # ALiBi 偏置
        alibi_bias = None
        if self.alibi is not None:
            # total_len 需考虑 KV cache 中已有的长度。
            # 各注意力实现的 cache 布局不同（MLA 的序列维在第 1 维），
            # 所以由实现自己回答「已缓存多少位置」，不在这里假设形状。
            past_len = (self.layers[0].attn.cache_seq_len(kv_caches[0])
                        if kv_caches else 0)
            alibi_bias = self.alibi.bias(
                seq_len, x.device, total_len=past_len + seq_len, offset=past_len
            )

        new_caches = [] if use_cache else None
        for i, layer in enumerate(self.layers):
            cache = kv_caches[i] if kv_caches is not None else None
            x, new_cache = layer(x, cos, sin, alibi_bias, cache, use_cache)
            if use_cache:
                new_caches.append(new_cache)

        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            # 交叉熵：展平后计算，ignore_index=-100 用于 mask padding
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )

        return {"logits": logits, "loss": loss, "kv_caches": new_caches}

    # ------------------------------------------------------------ 工具
    def n_params(self, exclude_embeddings: bool = False) -> int:
        """统计参数量。"""
        total = sum(p.numel() for p in self.parameters())
        if exclude_embeddings:
            total -= self.embed_tokens.weight.numel()
            if not self.cfg.tie_embeddings:
                total -= self.lm_head.weight.numel()
        return total

    def param_breakdown(self) -> dict[str, int]:
        """参数分布明细——用于分析"参数量花在哪"。"""
        def count(m: nn.Module) -> int:
            return sum(p.numel() for p in m.parameters())

        embed = self.embed_tokens.weight.numel()
        attn = sum(count(l.attn) for l in self.layers)
        ffn = sum(count(l.ffn) for l in self.layers)
        norms = sum(count(l.norm1) + count(l.norm2) for l in self.layers) + count(self.norm_f)
        head = 0 if self.cfg.tie_embeddings else self.lm_head.weight.numel()

        total = embed + attn + ffn + norms + head
        return {
            "embedding": embed,
            "attention": attn,
            "ffn": ffn,
            "norms": norms,
            "lm_head": head,
            "total": total,
            "embedding_ratio": embed / total if total else 0.0,
            "ffn_ratio": ffn / total if total else 0.0,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        eos_id: int | None = None,
    ) -> torch.Tensor:
        """自回归生成（使用 KV cache）。

        ## 采样策略

        | 参数 | 作用 |
        | --- | --- |
        | ``temperature`` | 缩放 logits；<1 更确定，>1 更随机 |
        | ``top_k`` | 截断到概率最高的 k 个 |
        | ``top_p`` | 核采样：保留累积概率达到 p 的最小 token 集合 |
        | ``repetition_penalty`` | 对已出现的 token 施加惩罚；1.0 表示不惩罚 |

        **截断顺序很重要**：先 ``top_k``、再 ``top_p``、最后采样。
        反过来做会让 ``top_k`` 把 ``top_p`` 已经排掉的长尾重新引入。
        这个顺序错误不会报错，只会让采样分布与预期不符——
        因此在此显式记录。

        返回完整序列（prompt + 新生成部分），与调用前形状的第一维一致。
        """
        self.eval()
        caches: list[tuple] | None = None
        offset = 0

        for _ in range(max_new_tokens):
            if caches is None:
                cur_ids = input_ids
            else:
                cur_ids = input_ids[:, -1:]

            out = self.forward(cur_ids, kv_caches=caches, use_cache=True,
                               offset=offset)
            caches = out["kv_caches"]
            offset = self.layers[0].attn.cache_seq_len(caches[0]) if caches else 0

            # clone：下面要做原地改写，不能污染 forward 的返回值
            logits = out["logits"][:, -1, :].float().clone()

            # ---- 重复惩罚
            # 对已出现过的 token：正值除以惩罚、负值乘以惩罚
            # （负 logit 乘以 penalty 会变得更负，方向一致）
            if repetition_penalty and repetition_penalty != 1.0:
                seen = torch.unique(input_ids)
                sel = logits[:, seen]
                logits[:, seen] = torch.where(
                    sel > 0, sel / repetition_penalty, sel * repetition_penalty
                )

            logits = logits / max(temperature, 1e-6)

            # ---- top_k
            if top_k is not None and top_k > 0:
                k = min(int(top_k), logits.size(-1))
                v, _ = torch.topk(logits, k)
                logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))

            # ---- top_p（核采样）
            if top_p is not None and 0.0 < float(top_p) < 1.0:
                sorted_logits, sorted_idx = torch.sort(
                    logits, descending=True, dim=-1
                )
                probs = F.softmax(sorted_logits, dim=-1)
                cumulative = probs.cumsum(dim=-1)
                # 去掉「拿掉它之后累积概率仍 >= top_p」的那些 token，
                # 从而保留累积概率首次达到 top_p 的最小集合
                remove = (cumulative - probs) > float(top_p)
                sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                logits = torch.full_like(logits, float("-inf")).scatter(
                    1, sorted_idx, sorted_logits
                )

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_id], dim=1)

            if eos_id is not None and (next_id == eos_id).all():
                break

        return input_ids


# ================================================================ 预设配置
def config_0_1b(vocab_size: int = 32000) -> ModelConfig:
    """约 0.1B 参数的配置。

    参数量估算（tie_embeddings=True, use_bias=False, swiglu）：
      embedding:  32000 × 768            = 24.6M
      每层 attention: 4 × 768 × 768      = 2.36M
      每层 ffn: 3 × 768 × 2048           = 4.72M
      每层 norm: 2 × 768                 = 0.0015M
      每层小计: 约 7.08M
      12 层: 约 85.0M
      总计: 24.6 + 85.0 = 约 109.6M

    实际参数量可用 param_breakdown() 验证。
    """
    return ModelConfig(
        vocab_size=vocab_size,
        d_model=768,
        n_layers=12,
        n_heads=12,
        max_seq_len=1024,
        dropout=0.0,
    )


def config_small(vocab_size: int = 32000) -> ModelConfig:
    """小模型配置，用于消融实验与快速验证（约 15M 参数）。"""
    return ModelConfig(
        vocab_size=vocab_size,
        d_model=256,
        n_layers=4,
        n_heads=4,
        max_seq_len=512,
        dropout=0.0,
    )


def config_tiny(vocab_size: int = 32000) -> ModelConfig:
    """极小配置，用于单元测试与 Scaling Law 的最小数据点。"""
    return ModelConfig(
        vocab_size=vocab_size,
        d_model=128,
        n_layers=2,
        n_heads=4,
        max_seq_len=256,
        dropout=0.0,
    )


CONFIG_PRESETS = {
    "tiny": config_tiny,
    "small": config_small,
    "0.1b": config_0_1b,
}
