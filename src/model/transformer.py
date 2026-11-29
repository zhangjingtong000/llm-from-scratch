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
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


def dist_is_initialized() -> bool:
    """当前是否处在已初始化的分布式进程组中。

    MoE 的负载统计必须在 rank 间同步（见 ``MoEFFN.update_bias``），
    但在单卡与单元测试里 ``dist`` 从未初始化，直接调用 ``all_reduce``
    会报错。因此统一走这个判断。
    """
    return dist.is_available() and dist.is_initialized()


def autocast_compute_dtype(device: torch.device | str) -> torch.dtype | None:
    """若当前处于 autocast 上下文，返回其计算 dtype；否则返回 None。

    用于需要**主动**跟上半精度的地方（例如新建一个累加张量）。
    不依赖 autocast 也能工作：不在 autocast 下时返回 None，
    调用方退回输入自身的 dtype。

    PyTorch 2.4 前后 ``is_autocast_enabled`` 的签名变了
    （从无参的 CUDA 专用版改成接受 device_type），
    因此这里做兼容处理，避免在老版本上直接抛异常。
    """
    dev_type = torch.device(device).type
    try:
        enabled = torch.is_autocast_enabled(dev_type)
    except TypeError:
        enabled = dev_type == "cuda" and torch.is_autocast_enabled()
    if not enabled:
        return None
    try:
        return torch.get_autocast_dtype(dev_type)
    except (AttributeError, TypeError):
        if dev_type == "cuda":
            return torch.get_autocast_gpu_dtype()
        return torch.bfloat16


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

    # ---- 多 token 预测（MTP，DeepSeek-V3 的做法）
    #
    # 主干只预测下一个 token。MTP 在主干之上再挂 D 个「深度」模块，
    # 深度 k 拿**上一深度的隐状态**与**第 i+k 个 token 的 embedding**
    # 拼接后再过一层 transformer block，去预测第 i+k+1 个 token：
    #
    #     h'_i = M_k[ RMSNorm(h_i^{k-1}) ; RMSNorm(Emb(t_{i+k})) ]
    #     h_i^k = TRM_k(h'_i)
    #     p_{i+k+1} = OutHead(h_i^k)          ← 与主干**共享**输出头
    #
    # 训练损失 = 主干 CE + λ · mean_k(第 k 深度的 CE)。
    #
    # 为什么有用：它逼着隐状态 h_i 携带**不止一步**的未来信息，
    # 相当于给表示加了一个更长的预测视野。推理时这些深度还能当
    # 自草稿用（见推理侧的推测解码），不需要再单独训一个小模型。
    n_mtp_depths: int = 0
    mtp_loss_weight: float = 0.1

    # 多个 MTP 深度是否**共享同一个模块的权重**。
    #
    # ## 为什么会有这个选项（2026-10-02，按要求检索近期资料后加入）
    #
    # 本项目实测：MTP 的接受率 α **随草稿长度 k 下降**
    # （k=1 → 0.607，k=2 → 0.441，k=4 → 0.250）。原因是每个深度
    # 只在自己那个**固定 offset** 上训练过，却在推理时要连续自回归。
    #
    # NVIDIA 的 Nemotron 3 Super（2026）用**共享权重 + 递归应用**
    # 来处理这个不匹配：训练两层 MTP 但共享参数，推理时把同一个
    # 模块反复套用，于是"训练见过的"与"推理要做的"更接近。
    #
    # 来源：Raschka, *LLM Architecture Gallery — MTP*（2026），
    #
    # **默认 False** = 本项目此前的行为（每个深度独立），
    # 这样开关一开一关就能做对照，不改变已有结果。
    mtp_share_weights: bool = False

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

    # ---- MoE（Mixture-of-Experts）专用字段
    #
    # ## 为什么 MoE 是「同算力下更多参数」的唯一办法
    #
    # 稠密 Transformer 的参数量与每个 token 的浮点运算量是**绑定**的：
    # 想让模型更聪明就得加参数，加参数就等比例变慢。MoE 把前馈层拆成
    # N 个专家、每个 token 只走其中 k 个，于是
    #
    #     总参数量 ∝ N          每 token 算力 ∝ k
    #
    # 两者**解耦**了。这是 2024—2025 年所有前沿模型（DeepSeek-V3、
    # Qwen3-MoE、Llama-4、Mixtral）的共识结构。
    #
    # ## 三个必须一起做对的设计点
    #
    # 1. **细粒度专家**（DeepSeekMoE）。若 N=8 而每个专家与稠密 FFN 一样大，
    #    那么激活 2 个就相当于 2 倍算力 —— 对比不公平。做法是把专家做小：
    #    `expert_d_ff = d_ff / top_k`，于是激活 k 个专家的算力 ≈ 稠密一层。
    #    组合空间还从 C(8,1) 涨到 C(8,2)=28，表达力更强。
    #
    # 2. **共享专家**（DeepSeekMoE）。所有 token 都额外走一个不参与路由的
    #    专家，用来承载「无论什么 token 都需要」的通用特征。没有它，
    #    每个专家都要重复学一遍通用知识，参数利用率下降。
    #
    # 3. **负载均衡**。路由是学出来的，很容易塌缩成「只用少数几个专家」——
    #    此时 MoE 退化成稠密模型却仍然占着 N 倍的显存，且塌缩过程**不报错**。
    #    这属于静默失效，必须有显式的均衡机制 + 可观测的失衡指标。
    ffn_type: str = "dense"           # dense | moe
    n_experts: int = 8                # 路由专家数
    top_k: int = 2                    # 每 token 激活的专家数
    n_shared_experts: int = 1         # 共享专家个数（不参与路由）；0 表示关掉
    # 均衡机制：
    #   aux_loss  经典做法（Switch Transformer / GShard），把负载方差做成
    #             可微的辅助损失加进总损失。缺点：辅助损失与语言建模目标
    #             存在梯度冲突，系数需要调，且必然略微损害主任务。
    #   bias      DeepSeek-V3 的「无辅助损失均衡」：给每个专家一个只用于
    #             **选择**、不参与**加权**的偏置 b_i，按负载误差做符号更新。
    #             不产生任何梯度，因此与主任务零冲突。
    #   none      不均衡（阴性对照，用于验证失衡指标确实能发现问题）。
    moe_balance: str = "bias"
    moe_aux_coef: float = 0.01        # aux_loss 的系数
    moe_bias_gamma: float = 1e-3      # bias 机制的更新步长 γ
    # 专家的隐藏维度。None → 按 d_ff / top_k 推导（细粒度）
    expert_d_ff: int | None = None
    # 共享专家的隐藏维度。None → 等于 expert_d_ff；0 表示不要共享专家
    shared_d_ff: int | None = None
    # 路由加权前的缩放系数。DeepSeek-V3 用到，用于控制路由权重的量级
    route_scale: float = 1.0

    # ---- QK-Norm（Qwen3 / Gemma2 等 2025 年模型的标配）
    #
    # ## 它解决什么
    #
    # 注意力 logits 是 ``q·k / sqrt(d)``。q 与 k 的范数会随训练增长，
    # 于是 logits 的幅度也增长，softmax 越来越尖锐 —— 极端情况下
    # 注意力分布塌缩成一个 one-hot，梯度几乎消失（"attention entropy
    # collapse"）。层数越多、学习率越大、训练越久，这个倾向越明显。
    #
    # QK-Norm 的做法很直接：**在 RoPE 之前**对每个 head 的 q 和 k
    # 各做一次 RMSNorm，把它们的尺度钉死。这样 logits 的幅度主要由
    # 方向（余弦相似度）决定，而不是被范数增长带飞。
    #
    # ## 几个实现细节
    #
    #   - 归一化是 **per-head、在 head_dim 上**做的，不是在整个 d_model 上
    #   - 顺序是 **norm → RoPE**（RoPE 是旋转，不改变范数，先做 norm 更自然；
    #     Qwen3 也是这个顺序）
    #   - v **不**做归一化
    #   - GQA 下 k_norm 作用在**每个 KV 头**上，且在 repeat_interleave 之前
    #   - Norm 的参数初始化为 1，因此开启 QK-Norm 会**改变**训练初期的
    #     注意力尺度（它不是"等价变换"），loss 曲线会有可见差异
    #
    # ## 为什么不支持 MLA
    #
    # MLA 的 q/k 各自是「nope 段 + rope 段」的拼接，两段语义不同：
    # 对整条拼接向量做一次 RMSNorm 并不是 QK-Norm 的原意，
    # 分段各做一次则是没有依据的自创。DeepSeek 全系也确实不用 QK-Norm
    # （它用 ``kv_a_layernorm`` 压潜向量，是另一个位置的归一化）。
    #
    # 与其实现一个说不清语义的组合，不如**显式拒绝**：
    # 否则配置写了 ``qk_norm=True``、行为上却什么都不做，
    # 实验会得出"QK-Norm 无影响"的假结论 —— 这正是 SF-31 那一类失效。
    qk_norm: bool = False

    # ---- 残差流的精度模式（用于半精度训练的显存/速度对照）
    #   "fp32"    保持既有行为：``nn.Embedding`` 的输出不被 autocast 降精度，
    #             于是残差流从头到尾都是 fp32，autocast 只覆盖 Linear/attention
    #             等算子**内部**。fp32 残差流更稳，但激活显存翻倍、
    #             每个 Linear 的输入都要先转一次 dtype。
    #   "compute" embedding 输出转到 autocast 的计算 dtype，残差流走 bf16，
    #             这是主流大模型 bf16 训练的常规做法。
    #
    # 默认保持 "fp32" 是为了让新实验与项目已发表的数字**可比**——
    # 改默认值本身不会报错，但会让跨实验的 loss 对照悄悄失去意义。
    # 两种模式的实测差异由开发期的基准脚本测得（未随仓库发布，见 docs/design-notes.md §7）。
    residual_dtype: str = "fp32"

    # ---- Triton FlashAttention 的接入开关与阈值
    #
    # ## 这不是「留个接口」，是训练时真的会走 kernel
    #
    # `src/kernels/attention.py` 里的 tiled kernel（含完整的 dQ/dK/dV 反向）
    # 通过 `triton_attention` 这个 autograd.Function 暴露，`Attention.forward`
    # 在满足条件时调用它；否则走下面手写的 PyTorch 路径。两条路径**语义相同**
    # （都是 causal 多头注意力，GQA 由 kernel 内按 `q_head // G` 索引实现），
    # 因此消融实验只改「走哪条实现」这一个变量。
    #
    # 阈值默认 1024：短序列上 kernel 启动 / autotune 的固定开销反而更大，
    # 这是「短序列走 PyTorch、长序列走 Triton」的实测依据，不是随手取的数。
    # 关掉 `use_triton_attention` 或把阈值调到很大，就退回纯 PyTorch 路径，
    # 可用于两条路径的数值/性能对照（见 tests/test_triton_attention_wiring.py）。
    use_triton_attention: bool = True
    triton_min_seq_len: int = 1024

    # ---- 内部标记：记录用户是否显式指定了这些派生字段。
    # 用于在修改配置后重新调用 __post_init__ 时正确重算默认值
    # （消融实验需要这个能力，见 __post_init__ 中的说明）。
    _n_kv_heads_explicit: bool = field(default=False, repr=False, compare=False)
    _d_ff_explicit: bool = field(default=False, repr=False, compare=False)
    _kv_lora_rank_explicit: bool = field(default=False, repr=False, compare=False)
    _expert_d_ff_explicit: bool = field(default=False, repr=False, compare=False)
    _shared_d_ff_explicit: bool = field(default=False, repr=False, compare=False)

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
        if self.expert_d_ff is not None:
            object.__setattr__(self, "_expert_d_ff_explicit", True)
        if self.shared_d_ff is not None:
            object.__setattr__(self, "_shared_d_ff_explicit", True)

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

        # ---- MoE 派生字段与校验
        if self.ffn_type == "moe":
            if self.n_experts < 2:
                raise ValueError(
                    f"MoE 至少需要 2 个专家，实际 n_experts={self.n_experts}。"
                    f"n_experts=1 会退化成稠密模型（且白占一份显存）"
                )
            if not 1 <= self.top_k <= self.n_experts:
                raise ValueError(
                    f"top_k 必须落在 [1, n_experts] 内，实际 top_k={self.top_k}, "
                    f"n_experts={self.n_experts}"
                )
            if self.n_shared_experts < 0:
                raise ValueError(
                    f"n_shared_experts 不能为负，实际 {self.n_shared_experts}"
                )
            if self.moe_balance not in ("aux_loss", "bias", "none"):
                raise ValueError(
                    f"未知 moe_balance: '{self.moe_balance}'，"
                    f"可选 aux_loss | bias | none"
                )
            if self.moe_balance == "bias" and self.moe_bias_gamma <= 0:
                raise ValueError(
                    f"bias 均衡要求 moe_bias_gamma > 0，实际 {self.moe_bias_gamma}"
                )
            if self.moe_balance == "aux_loss" and self.moe_aux_coef <= 0:
                raise ValueError(
                    f"aux_loss 均衡要求 moe_aux_coef > 0，实际 {self.moe_aux_coef}"
                )

            # 细粒度：专家做小，使 top_k 个专家的算力 ≈ 稠密一层。
            # 若用户显式给了 expert_d_ff 就尊重之（用于扫「专家多大」这一超参）。
            if not self._expert_d_ff_explicit:
                self.expert_d_ff = max(1, int(round(self.d_ff / self.top_k)))
            if not self.expert_d_ff or self.expert_d_ff < 1:
                raise ValueError(
                    f"expert_d_ff 必须为正，实际 {self.expert_d_ff}"
                )

            if not self._shared_d_ff_explicit:
                self.shared_d_ff = self.expert_d_ff
            # shared_d_ff=0 与 n_shared_experts=0 都表示「不要共享专家」。
            # 归一化成单一内部真相，避免两个开关各说各话 ——
            # 否则会出现「n_shared_experts=1 但 shared_d_ff=0」这种
            # 构造出一个 0 维专家、前向仍能跑但形状诡异的状态。
            if not self.shared_d_ff:
                self.n_shared_experts = 0
            if self.n_shared_experts == 0:
                self.shared_d_ff = 0
            if self.route_scale <= 0:
                raise ValueError(f"route_scale 必须为正，实际 {self.route_scale}")
            if self.shared_d_ff and self.n_shared_experts > 1:
                # 多个共享专家等价于一个更宽的共享专家（它们是并联相加的），
                # 因此直接拒绝，避免把「宽度」和「个数」两个语义混在一起。
                raise ValueError(
                    f"共享专家最多 1 个（多个并联等价于一个更宽的前馈层），"
                    f"实际 n_shared_experts={self.n_shared_experts}"
                )

        if self.residual_dtype not in ("fp32", "compute"):
            raise ValueError(
                f"未知 residual_dtype: '{self.residual_dtype}'，"
                f"可选 fp32 | compute"
            )

        if self.qk_norm and self.attention_type == "mla":
            raise ValueError(
                "QK-Norm 暂不支持 MLA：MLA 的 q/k 是「nope 段 + rope 段」"
                "的拼接，两段语义不同，对整条向量做一次 RMSNorm 并非 "
                "QK-Norm 的原意。DeepSeek 全系也不用 QK-Norm"
                "（它在 kv_a_layernorm 处归一化潜向量）。"
                "若确实需要，请显式实现分段归一化并补测试，"
                "而不是让这个开关静默失效。"
            )

        if self.n_mtp_depths < 0:
            raise ValueError(
                f"n_mtp_depths 不能为负，实际 {self.n_mtp_depths}"
            )
        if self.n_mtp_depths > 0 and self.mtp_loss_weight <= 0:
            raise ValueError(
                f"开了 {self.n_mtp_depths} 个 MTP 深度但 mtp_loss_weight="
                f"{self.mtp_loss_weight} ≤ 0：MTP 模块的参数**拿不到任何"
                f"梯度**，等于白挂一层参数。要么关掉 n_mtp_depths，"
                f"要么给一个正的权重。"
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
        # ## 权重必须显式转成输入 dtype，否则这里会**无条件**把精度提升回 fp32
        #
        # ``self.weight`` 是 fp32 参数，而 ``(x * rms).to(dtype)`` 是 bf16。
        # ``bf16 ⊗ fp32`` 的类型提升规则会让结果变成 **fp32**——
        # 于是不管输入是什么，RMSNorm 的输出永远是 fp32。
        #
        # 实测（CPU autocast bf16，d_model=128）：
        #
        #   RMSNorm(bf16 输入)  -> float32
        #   a * weight(fp32)    -> float32     ← 提升发生在这里
        #   a * weight(bf16)    -> bfloat16
        #
        # 后果是**串联性**的：残差流只要有一处被提升成 fp32，
        # 后面 ``bf16 分支 + fp32 残差 = fp32``，整条残差流再也回不到 bf16，
        # 之后再怎么改别的模块都没用。
        #
        # 写成 ``self.weight.to(dtype)`` 对**既有路径是恒等变换**：
        # 输入是 fp32 时 dtype 就是 fp32，转换是空操作，逐位不变。
        # 因此它只影响「输入本来就是低精度」的情形 —— 正是我们要修的那种。
        return (x * rms).to(dtype) * self.weight.to(dtype)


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
        # 同 RMSNorm：权重不转 dtype 的话，bf16 输入会被提升回 fp32
        return (out.to(dtype) * self.weight.to(dtype) + self.bias.to(dtype))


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

# Triton kernel 的惰性导入。
#
# 为什么不在模块顶层 import：`src/kernels/attention.py` 顶层就 import triton，
# 而 triton 在 Windows 上要单独装（见 README「前置要求」）。若这里硬 import，
# 没有 triton 的机器连 `import model.transformer` 都会失败 —— 模型本身
# （短序列路径、CPU 前向、所有纯 PyTorch 测试）本来完全不需要它。
# 因此这里按需加载，并把「不可用」缓存下来，避免每次 forward 重复尝试。
_TRITON_ATTENTION = None
_TRITON_ATTENTION_UNAVAILABLE = False


def _triton_attention_fn():
    """返回 `triton_attention`（BSHD 布局、带反向），不可用时返回 None。"""
    global _TRITON_ATTENTION, _TRITON_ATTENTION_UNAVAILABLE
    if _TRITON_ATTENTION is not None:
        return _TRITON_ATTENTION
    if _TRITON_ATTENTION_UNAVAILABLE:
        return None
    try:
        # 仓库内有两种导入风格：`python -m src.cli` 与测试通过 sys.path
        # 把 src/ 放进路径后 import `kernels.attention`；安装成包后
        # 则是 `src.kernels.attention`。两种都试，都不行就回退。
        from kernels.attention import triton_attention as _impl
    except ImportError:
        try:
            from src.kernels.attention import triton_attention as _impl
        except Exception:  # noqa: BLE001
            _TRITON_ATTENTION_UNAVAILABLE = True
            return None
    except Exception:  # noqa: BLE001
        _TRITON_ATTENTION_UNAVAILABLE = True
        return None
    _TRITON_ATTENTION = _impl
    return _impl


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

        # ---- QK-Norm（见 ModelConfig.qk_norm）
        self.qk_norm = cfg.qk_norm
        if cfg.qk_norm:
            # per-head 归一化：维度是 head_dim，不是 d_model
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

        # ---- 注意力诊断（默认关闭，开启后每步多两次规约）
        self.collect_stats = False
        self.last_logit_absmax: float = 0.0
        self.last_entropy_norm: float = 1.0
        # 上一次 forward 走的是哪条实现。测试用它来断言「分支确实被走到」，
        # 人也可以直接读 —— 否则「长序列走 Triton」无法自证。
        self.last_used_triton: bool = False

    def _should_use_triton(
        self,
        seq_len: int,
        total_len: int,
        q: torch.Tensor,
        alibi_bias: torch.Tensor | None,
        kv_cache: tuple | None,
    ) -> bool:
        """是否应该走 Triton kernel（见 ModelConfig.use_triton_attention）。

        条件刻意收窄：kernel 不支持的东西一律回退，而不是硬塞进去。
        回退是**静默但正确**的（数值路径本来就等价），且可用
        `last_used_triton` 观测到。
        """
        if not self.cfg.use_triton_attention:
            return False
        if seq_len < self.cfg.triton_min_seq_len:
            return False
        # kernel 的 causal 掩码按 q/k 等长实现；有历史缓存时 total_len > seq_len，
        # 这条路径（增量解码 / 带缓存的整段重算）交给 PyTorch。
        if kv_cache is not None or total_len != seq_len:
            return False
        # kernel 没有 dropout、ALiBi，也不产出注意力统计。
        if self.collect_stats or alibi_bias is not None:
            return False
        if self.training and self.dropout > 0:
            return False
        # kernel 只支持 CUDA 上的 fp16/bf16/fp32。
        if not q.is_cuda or q.dtype not in (
            torch.float16, torch.bfloat16, torch.float32
        ):
            return False
        return _triton_attention_fn() is not None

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

        # QK-Norm：在 RoPE **之前**把每个 head 的 q/k 尺度钉死。
        # 顺序不能颠倒 —— RoPE 是旋转，保持范数不变，所以先 norm 后旋转
        # 与 Qwen3 一致；反过来则 norm 会把旋转后的模长也一起改掉。
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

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

        # ---- 长序列：走 Triton FlashAttention（同一算子的另一种实现）
        #
        # kernel 吃 BSHD 布局、自己处理 GQA，因此这里**不做** repeat_interleave
        # （省掉一份 G 倍的头复制）；输出转回 (b, s, h*d) 交给 o_proj。
        # 反向由 `TritonAttentionFunction` 接管，梯度天然进 autograd 图。
        # 走哪条路径记在 `last_used_triton` 上，供测试与诊断读取。
        self.last_used_triton = self._should_use_triton(
            seq_len, total_len, q, alibi_bias, kv_cache
        )
        if self.last_used_triton:
            fn = _triton_attention_fn()
            assert fn is not None      # _should_use_triton 已保证可用
            out = fn(
                q.transpose(1, 2).contiguous(),
                k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
                causal=True,
            )
            # kernel 的输出已经是 BSHD；**不能**再 transpose 一次——
            # 那会把 (b, h, s, d) 展平成 (b, s, h*d)，形状照样合法、
            # 不报错，但 token 与 head 的对应关系全错（实测输出差异 0.75，
            # 而这正是「不报错的语义 bug」的典型形态）。
            out = out.contiguous().view(b, seq_len, -1)
            return self.o_proj(out), new_cache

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

        # 诊断必须在**加因果掩码之前**取绝对值最大值：
        # 掩码写入的是 -inf，之后 ``.abs().max()`` 恒为 inf，指标就废了。
        # 这类"指标永远是 inf、但没人注意"的写法属于典型的静默失效。
        logit_absmax = None
        if self.collect_stats:
            with torch.no_grad():
                logit_absmax = attn.detach().abs().max()

        # 因果掩码
        if seq_len > 1 or kv_cache is None:
            causal = torch.ones(seq_len, total_len, device=x.device, dtype=torch.bool)
            causal = torch.tril(causal, diagonal=total_len - seq_len)
            attn = attn.masked_fill(~causal, float("-inf"))

        attn = F.softmax(attn, dim=-1, dtype=torch.float32).to(q.dtype)
        if self.dropout > 0 and self.training:
            attn = F.dropout(attn, p=self.dropout)

        # ---- 注意力诊断：logits 幅度与注意力分布的尖锐程度
        #
        # 这是 QK-Norm 的**效果指标**，也是在没有 QK-Norm 时发现
        # 「注意力正在塌缩」的手段。默认关闭：开启后每步多一次
        # ``.max()`` 与一次熵计算，都会引起 GPU→CPU 同步，拖慢训练。
        #
        # 归一化熵 = H(p) / log(total_len)，1 = 均匀分布，0 = one-hot。
        # 塌缩表现为「熵持续下降、logits 幅度持续上升」，二者互为因果。
        if self.collect_stats:
            with torch.no_grad():
                if logit_absmax is not None:
                    self.last_logit_absmax = float(logit_absmax)
                p = attn.float().clamp_min(1e-12)
                ent = -(p * p.log()).sum(dim=-1)          # (b, h, s)
                denom = math.log(max(total_len, 2))
                self.last_entropy_norm = float((ent / denom).mean())

        out = torch.matmul(attn, v)                       # (b, n_heads, seq, hd)
        out = out.transpose(1, 2).contiguous().view(b, seq_len, -1)
        return self.o_proj(out), new_cache

    @staticmethod
    def cache_seq_len(cache: tuple) -> int:
        """从 cache 里读出已缓存的位置数（各注意力实现布局不同，故由实现自己回答）。"""
        return cache[0].shape[2]

    @staticmethod
    def truncate_cache(cache: tuple, length: int) -> tuple:
        """把 cache 截断到前 ``length`` 个位置。

        推测解码必需：验证阶段一次性把 k 个草稿 token 喂进 target，
        target 的 cache 里因此多出 k 条记录；若只有前 m 个被接受，
        必须把多余的 ``k - m`` 条丢掉。**不丢的后果不是报错，而是
        后面所有位置都错位** —— 位置编码、因果掩码全对不上，
        输出会变成看似流畅但完全不相关的文本。

        MHA/GQA/MQA 的 cache 是 ``(k, v)``，序列维在第 2 维。

        要求 ``length <= 当前长度``：**截断到更长的长度是编程错误，不是
        合法操作**。这里显式报错而不是让它退化成"什么都不做" ——
        后者会让"算错了要截到多长"这类 bug 完全静默：cache 长度对不上
        调用方记的 offset，位置编码从此错位，而输出依然是一段通顺的文字。
        """
        if length < 0:
            raise ValueError(f"截断长度不能为负: {length}")
        cur = cache[0].shape[2]
        if length > cur:
            raise ValueError(
                f"截断长度 {length} 超过了 cache 当前长度 {cur}。"
                f"截断只能变短；要变长必须先喂进缺失的 token。"
            )
        if length == cur:
            return cache
        return tuple(t[:, :, :length] for t in cache)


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

    @staticmethod
    def truncate_cache(cache: tuple, length: int) -> tuple:
        """把 MLA cache 截断到前 ``length`` 个位置（推测解码用）。

        两个分量的序列维都在第 1 维：``c_kv`` 是 ``(b, seq, rank)``、
        ``k_rope`` 是 ``(b, 1, seq, rope)``。用第 2 维去截会在
        ``c_kv`` 上截到 rank 维 —— 形状照样合法（只要 rank ≥ length），
        于是不报错，但缓存的内容全错。因此这里与 ``cache_seq_len``
        成对实现，避免调用方自己猜维度。
        """
        if length < 0:
            raise ValueError(f"截断长度不能为负: {length}")
        c_kv, k_rope = cache
        cur = c_kv.shape[1]
        if length > cur:
            raise ValueError(
                f"截断长度 {length} 超过了 MLA cache 当前长度 {cur}。"
                f"截断只能变短；要变长必须先喂进缺失的 token。"
            )
        if length == cur:
            return cache
        return (c_kv[:, :length], k_rope[:, :, :length])


# ================================================================ 前馈网络
class FeedForward(nn.Module):
    """前馈网络（支持 SwiGLU / GELU / ReLU）。

    消融的意义：
      - SwiGLU 用三个矩阵（gate/up/down），表达力更强但参数更多
      - 在小模型上，多出的参数是否值得需要用实验验证

    ``d_ff`` 参数用于覆盖 ``cfg.d_ff``：MoE 的每个专家都是这个类的实例，
    但隐藏维度远小于稠密层（见 ``ModelConfig.expert_d_ff``）。
    """

    def __init__(self, cfg: ModelConfig, d_ff: int | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.activation = cfg.activation
        hidden = cfg.d_ff if d_ff is None else d_ff
        if hidden < 1:
            raise ValueError(f"前馈隐藏维度必须为正，实际 {hidden}")
        self.d_ff = hidden

        if cfg.activation == "swiglu":
            self.gate_proj = nn.Linear(cfg.d_model, hidden, bias=cfg.use_bias)
            self.up_proj = nn.Linear(cfg.d_model, hidden, bias=cfg.use_bias)
            self.down_proj = nn.Linear(hidden, cfg.d_model, bias=cfg.use_bias)
        else:
            self.up_proj = nn.Linear(cfg.d_model, hidden, bias=cfg.use_bias)
            self.down_proj = nn.Linear(hidden, cfg.d_model, bias=cfg.use_bias)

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


# ================================================================ MoE 前馈层
class MoEFFN(nn.Module):
    """细粒度专家混合前馈层（DeepSeekMoE 风格）。

    ## 结构

    ::

        x ──┬─► Router(gate) ─► sigmoid ─► s_i
            │                              │
            │                    top-k (s_i + b_i)   ← b_i 只影响「选谁」
            │                              │
            │                    g_i = s_i / Σ s_j   ← 权重用原始 s_i，不含 b_i
            │                              │
            ├─► Expert_{i1} ─┐             │
            ├─► Expert_{i2} ─┼─► Σ g_i·E_i(x) ──┐
            │                              │     │
            └─► SharedExpert ──────────────┴────►+──► y
                                              （始终激活，不参与路由）

    ## 为什么 b_i（负载偏置）绝对不能进加权

    这是无辅助损失均衡（DeepSeek-V3 §5.2）最容易被写错的地方。
    路由分数 ``s_i`` 与偏置 ``b_i`` 的职责必须**严格分开**：

    * ``b_i`` 只参与 **top-k 选择**，是一个靠「负载误差」驱动的控制信号，
      不接收任何梯度。
    * 加权用的 ``g_i`` 必须来自 **原始** ``s_i``。

    如果图省事直接把 ``s_i + b_i`` 拿去加权：

    1. 偏置会随负载失衡不断单向漂移，等价于给专家输出乘上一个
       与内容无关、且在持续变化的系数 —— 训练目标被污染；
    2. 更隐蔽的是，这**不会报错**，甚至前期 loss 看着正常，
       只在长训后表现为「路由分布持续偏移、专家输出尺度失衡」。
    因此单元测试里专门有一条：改动 ``expert_bias`` 后，
    **加权系数必须逐位不变**，只有被选中的专家集合允许变化。

    ## 不做 token dropping

    部分实现（Switch Transformer 时代）给每个专家设容量上限、超出就丢弃。
    这里**不丢**：DeepSeek-V3 明确指出不依赖 dropping 也能均衡。
    丢弃的坏处是「某些 token 的梯度凭空消失」，模型仍然跑得通、
    loss 也看不出异常，属于典型静默失效。宁可贵一点，也不要静默丢梯度。
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k
        self.use_sigmoid = cfg.moe_balance == "bias"
        # DeepSeek-V3 用 sigmoid 打分（各专家独立，互不竞争），
        # 经典 aux_loss 路线用 softmax（形成概率单纯形，便于算 P_i）。
        # 两种打分函数对应的均衡机制不同，因此绑定在一起。

        d = cfg.d_model
        self.gate = nn.Linear(d, self.n_experts, bias=False)

        assert cfg.expert_d_ff is not None  # _resolve_derived 已保证
        self.experts = nn.ModuleList(
            FeedForward(cfg, d_ff=cfg.expert_d_ff) for _ in range(self.n_experts)
        )
        self.shared_expert: FeedForward | None = (
            FeedForward(cfg, d_ff=cfg.shared_d_ff) if cfg.n_shared_experts else None
        )

        # ---- 专家权重的批量化视图（见 forward 的性能说明）
        #
        # 逐专家 Python 循环在 E 大时极慢（实测 E=8→128 是 21×）。
        # 根因是每次 `x[idx]` 的高级索引把 token 收集成碎片化的
        # 小张量，再各自发起一次 matmul。
        #
        # 解法是 `torch.bmm`：把所有专家的权重堆成 (E, out, in) 的
        # 3D 张量，token 按专家分组后 padding 成 (E, max_c, d)，
        # 一次 bmm 算完所有专家。实测比循环快 7–60×，
        # 且 E 扩大 16 倍只涨 2.4×。
        #
        # `_stacked` 是**惰性构建的缓存**：不能在 __init__ 里堆，
        # 因为那时权重还会被 `_init_weights` 与 `_scale_residual_init`
        # 改写（堆出来的副本不会跟着变，训练会静默地用错权重）。
        # 因此第一次 forward 时才构建，并在检测到参数版本变化时重建。
        self._stacked: dict[str, torch.Tensor] | None = None
        self._stacked_versions: tuple | None = None

        # ---- 负载偏置 b_i
        # 用 buffer 而非 Parameter：它由「负载误差」而非梯度更新。
        # 若写成 Parameter，优化器会把它当成可学参数处理（且 DDP 会尝试
        # 同步它的梯度），语义完全错位。
        self.register_buffer("expert_bias", torch.zeros(self.n_experts))
        # 统计量：累加当前这一步内各专家收到的 token 数，
        # 供 update_bias() 在优化器步末使用。
        self.register_buffer("_load_accum", torch.zeros(self.n_experts))
        self.register_buffer("_token_accum", torch.zeros(1))
        # 最近一次前向的负载分布（已归一化），用于训练日志与报告
        self.register_buffer("last_load", torch.zeros(self.n_experts))

        self.last_aux_loss: torch.Tensor | None = None
        self.last_aux_value: float = 0.0

    # ------------------------------------------------------------ 路由
    def _route(self, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """算出 (选中专家 id, 加权系数, 全专家打分)。"""
        logits = self.gate(flat)                                  # (N, E)
        if self.use_sigmoid:
            scores = torch.sigmoid(logits)
        else:
            scores = torch.softmax(logits, dim=-1)

        if self.cfg.moe_balance == "bias":
            # b_i 只在这里出现，且必须 detach —— 它是控制信号，不是参数
            select_score = scores + self.expert_bias.detach()
        else:
            select_score = scores

        _, top_idx = select_score.topk(self.top_k, dim=-1)         # (N, k)
        weights = scores.gather(1, top_idx)                        # 用原始 scores
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-9)
        weights = weights * self.cfg.route_scale
        return top_idx, weights, scores

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        flat = x.reshape(-1, d)
        n_tok = flat.shape[0]

        top_idx, weights, scores = self._route(flat)               # (N,k) (N,k) (N,E)

        # ---- 按专家分组做矩阵乘（等价于 N×k 次小 matmul 的批量写法）
        #
        # 打平后按专家 id 稳定排序，于是同一专家的 token 在内存里连续，
        # 每个专家只做**一次**大 matmul。这是 MoE 实现的标准做法：
        # 直接 for e in experts 逐个 mask 也能算对，但访存碎片化、
        # 且 Python 层循环次数是 E 倍。
        flat_experts = top_idx.reshape(-1)                          # (N*k,)
        flat_weights = weights.reshape(-1)                          # (N*k,)
        order = torch.argsort(flat_experts, stable=True)
        sorted_experts = flat_experts[order]
        sorted_weights = flat_weights[order]
        # order 里的第 j 个元素对应 (token = j // k)，于是 token 索引是 j // k
        sorted_tokens = torch.div(order, self.top_k, rounding_mode="floor")

        counts = torch.bincount(sorted_experts, minlength=self.n_experts)
        offsets = counts.cumsum(0) - counts

        # 累加张量的 dtype 必须跟上半精度。
        #
        # ## 这里踩过一个真实的崩溃
        #
        # 初版写成 ``torch.zeros(..., dtype=flat.dtype)``。在 bf16 autocast 下
        # 会直接抛
        #
        #     RuntimeError: index_add_(): self (Float) and source (BFloat16)
        #                   must have the same scalar type
        #
        # 原因是**残差流是 fp32 而 Linear 的输出是 bf16**：
        # ``flat`` 来自 ``norm2(x)``，而 RMSNorm 保持输入 dtype、
        # 输入又是 fp32 的残差流（见 ``Transformer.forward`` 的说明）；
        # 但 ``self.experts[e](...)`` 里的 ``nn.Linear`` 会被 autocast
        # 降到 bf16。两边 dtype 不一致，累加就崩了。
        #
        # 取 autocast 的计算 dtype（而非 flat.dtype）还有一个好处：
        # 分支输出的 dtype 与 attention 分支一致（都是 bf16），
        # 在残差相加处统一提升 —— 而不是让 MoE 分支单独变成 fp32。
        compute_dtype = autocast_compute_dtype(flat.device) or flat.dtype
        out = torch.zeros(n_tok, d, dtype=compute_dtype, device=flat.device)

        # ---- 专家计算：批量化为一次 bmm
        #
        # ## 初版写成 `for e in range(n_experts)` 是一个真实的性能缺陷
        #
        # 那个写法数值完全正确（`counts[e]==0` 时 continue，跳空手专家），
        # 但极慢。逐段计时（N_tok=2048、d=192、expert_d_ff=512、top_k=2，ms）：
        #
        #     E      gate  sigmoid   topk  argsort  bincount  专家matmul   总计
        #     8      0.13   0.06    0.11   0.27     1.17      14.66     19.95
        #     16     0.12   0.06    0.13   0.37     0.73      30.65     37.56
        #     32     0.23   0.05    0.12   0.27     0.94      58.31     71.27
        #     64     0.16   0.06    0.10   0.24     1.22     110.32    140.37
        #     128    0.23   0.07    0.14   0.26     0.74     222.36    261.64
        #
        # 路由部分（gate/sigmoid/topk/argsort/bincount）**合计约 1.2ms
        # 且与 E 无关**；而「专家 matmul」从 14.66 → 222.36 是 **15.2×**。
        #
        # 这个缺陷让 `--scaling-only` 判据正确地报了「未通过」
        # （E 扩大 8 倍时单步耗时增长 5.1–6.1×，远高于 3× 阈值）。
        # 我先后猜过三处原因（`_touch_unused_experts`、gate 的输出宽度、
        # 主机端同步），**全部被实测排除**：空手专家恒为 0；
        # gate 从 E=8 到 256 只涨 1.13×；seq 缩到 1/16 耗时几乎不变。
        # 只有逐段计时才把根因定位到专家循环。
        #
        # ## 归因：碎片化的 gather，不是 kernel 启动
        #
        # 我先试过「只遍历非空专家」（`torch.nonzero(counts>0)`）——
        # **几乎没用**（5.10× → 5.58×），因为 E 大时非空专家本来就接近 E。
        # 又测了单次 matmul 的固定开销：拟合出约 217 微秒/次，
        # E=128 时 128 次只解释 222ms 里的 12.5%。
        #
        # 真正的原因是每次 `flat[idx]` 的**高级索引**：它把 token 收集成
        # 一个碎片化的小张量（E=128 时每个只有 32 行），
        # 再各自发起一次 matmul，访存完全无法合并。
        #
        # ## 修法：权重堆成 3D，token 分组 padding，一次 bmm
        #
        # 实测三种实现（同配置，ms）：
        #
        #     E     token/专家   A 循环    B bmm    C 掩码稠密   A/C
        #     8         512      12.57     1.76      6.91      1.82
        #     16        256      26.22     2.02     16.06      1.63
        #     32        128      54.88     2.61     39.03      1.41
        #     64         64     103.47     2.45     88.86      1.16
        #     128        32     266.38     4.26    136.14      1.96
        #
        # B 比 A 快 **7–60×**，且 E 扩大 16 倍只涨 **2.4×**；
        # 同时 B 在 E=128 时比「每个专家都算全量」（C，即掩码式稠密）
        # 还快 **32×** —— 这才是「稀疏性兑现了」的证据。
        #
        # 注意 padding：每个专家的 token 数不等，用 `max_c = counts.max()`
        # 对齐后一起算。padding 出的行参与计算但结果被丢弃（权重填 0），
        # 浪费比例上界是 `1 - 平均/最大`，实际很小（负载均衡时接近 0）。
        # 若某个专家一个 token 都没有，`max_c` 仍取自其他专家，
        # 此时该专家的整块都是 padding，算出来全是 0 —— 它因此**进入
        # 计算图但没有真实贡献**，DDP 的参数集合问题也随之消失。
        stacked = self._stacked_weights()
        h = self._expert_forward_padded(flat, stacked, sorted_experts,
                                        sorted_weights, sorted_tokens,
                                        counts, offsets, n_tok)
        out = out + h.to(out.dtype)

        if self.shared_expert is not None:
            out = out + self.shared_expert(flat).to(out.dtype)

# ---- 让「本轮没接到 token 的专家」也进入计算图        #
        # ## 为什么需要这个看似多余的加法
        #
        # 小 batch 下（实测 N=64 个 token、8 专家、top_k=2）经常有专家
        # **一个 token 都分不到**。此时它的参数不参与前向，也就没有梯度。
        # 单卡训练下这只是「这一步没更新」，无害；
        # 但 ``nn.parallel.DistributedDataParallel`` 默认
        # ``find_unused_parameters=False``，要求每轮参与归约的参数集合**完全相同**，
        # 否则直接抛 "Expected to have finished reduction in the prior iteration"。
        # 更麻烦的是这个集合**每轮都不一样**（哪几个专家空手是随机的），
        # 于是报错位置随数据而变，很难复现。
        #
        # 解法：把没接到 token 的专家的参数和乘 0 加到输出上。
        # ``0.0 * s`` 恒为 0，数值上**逐位不变**；但 autograd 会因此
        # 给这些参数算出全零梯度 —— 参数集合固定了，DDP 不再报错，
        # 项目里现成的 ``run_ddp_smoke.py`` 无需改动即可跑 MoE。
        #
        # 实测：空手专家在本项目的配置下恒为 0（N=2048、top_k=2、
        # E ≤ 128 时每个专家都能分到 token），所以这一段基本不执行；
        # 关掉它对耗时没有可测影响（见 `_touch_unused_experts` 的实测表）。
        # 保留它是为了 DDP 的**正确性**，不是性能。
        out = out + self._touch_unused_experts(counts, out.dtype)

        # ---- 统计与辅助损失
        with torch.no_grad():
            load = torch.bincount(sorted_experts, minlength=self.n_experts).float()
            self._load_accum += load
            self._token_accum += n_tok
            self.last_load = load / load.sum().clamp(min=1.0)

        if self.cfg.moe_balance == "aux_loss":
            self.last_aux_loss = self._aux_loss(scores, top_idx, n_tok)
            self.last_aux_value = float(self.last_aux_loss.detach())
        else:
            self.last_aux_loss = None
            self.last_aux_value = 0.0

        return out.reshape(b, s, d)

    # ------------------------------------------------------------ 批量专家计算
    def _stacked_weights(self) -> dict[str, torch.Tensor]:
        """把所有专家的权重堆成 ``(E, out, in)``，供 ``bmm`` 使用。

        ## 惰性构建 + 版本号校验

        不能在 ``__init__`` 里构建：那时 ``Transformer`` 还会依次调用
        ``_init_weights`` 与 ``_scale_residual_init`` 改写权重，
        而堆出来的 3D 副本**不会跟着变** —— 训练会静默地用错权重，
        且 loss 照样下降（只是下降得莫名其妙）。这类失效极难查。

        因此这里在每次用时检查各参数的 ``_version``（原地修改会使其 +1）。
        版本变了就重建。检查是 O(E) 的整数比较，可忽略。

        返回的 3D 张量是 ``torch.stack`` 的结果，**不是**视图，
        因此不能用它做参数更新（优化器只更新 ``ModuleList`` 里的原参数）。
        它只用于前向的 bmm，梯度会经 ``stack`` 的反向传播回各个原参数。
        """
        params = []
        for expert in self.experts:
            for name in ("gate_proj", "up_proj", "down_proj"):
                mod = getattr(expert, name, None)
                if mod is not None:
                    params.append(mod.weight)
        versions = tuple(p._version for p in params)
        if self._stacked is not None and self._stacked_versions == versions:
            return self._stacked

        stacked: dict[str, torch.Tensor] = {}
        for name in ("gate_proj", "up_proj", "down_proj"):
            if not hasattr(self.experts[0], name):
                continue
            stacked[name] = torch.stack(
                [getattr(e, name).weight for e in self.experts], dim=0)
        self._stacked = stacked
        self._stacked_versions = versions
        return stacked

    def _expert_forward_padded(
        self,
        flat: torch.Tensor,
        stacked: dict[str, torch.Tensor],
        sorted_experts: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_tokens: torch.Tensor,
        counts: torch.Tensor,
        offsets: torch.Tensor,
        n_tok: int,
    ) -> torch.Tensor:
        """一次 ``bmm`` 算完所有专家（见 ``forward`` 的性能说明）。

        步骤：

          1. 每个专家的 token 数不等 → padding 到 ``max_c`` 对齐
          2. 一次性 gather 出 ``(E, max_c, d)`` 的输入张量
          3. 三次 ``bmm``（SwiGLU 的 gate / up / down）
          4. 乘上路由权重，scatter 回原位置

        ## padding 的代价是上界可控的

        浪费比例上界 = ``1 − 平均token数 / 最大token数``。负载均衡时
        各专家 token 数接近，浪费接近 0；只有严重失衡时才变差。
        对比之下，未 padding 的循环版本在 E 大时慢 7–60×，
        这点浪费完全值得。

        ## 空专家

        某个专家一个 token 都没分到时，它的整块都是 padding（索引 0），
        算出来的贡献被权重 0 消掉。它因此**进入了计算图**，
        DDP 需要的"参数集合固定"自动满足 —— 这比依赖
        ``_touch_unused_experts`` 更稳健。
        """
        e_count = self.n_experts
        max_c = int(counts.max().item())
        device = flat.device

        if max_c == 0:
            # 一个 token 都没有（退化情形）：返回零，但保持与参数的图连接
            return flat.new_zeros(n_tok, flat.shape[-1])

        # 每个专家在排序后数组里的起始位置
        lo = offsets.unsqueeze(1)                       # (E, 1)
        ar = torch.arange(max_c, device=device).unsqueeze(0)   # (1, max_c)
        pos = lo + ar                                   # (E, max_c)
        valid = ar < counts.unsqueeze(1)                # (E, max_c) bool
        pos_clamped = pos.clamp(max=max(0, sorted_tokens.numel() - 1))

        # 收集 token 的下标与路由权重；padding 位置权重置 0
        tok_idx = sorted_tokens[pos_clamped]            # (E, max_c)
        w = sorted_weights[pos_clamped] * valid.to(sorted_weights.dtype)
        tok_idx = torch.where(valid, tok_idx, torch.zeros_like(tok_idx))

        xt = flat[tok_idx.reshape(-1)].reshape(e_count, max_c, -1)

        if "gate_proj" in stacked:
            h = F.silu(torch.bmm(xt, stacked["gate_proj"].transpose(1, 2)))
            h = h * torch.bmm(xt, stacked["up_proj"].transpose(1, 2))
        else:
            h = torch.bmm(xt, stacked["up_proj"].transpose(1, 2))
            h = F.gelu(h)
        h = torch.bmm(h, stacked["down_proj"].transpose(1, 2))
        h = h * w.unsqueeze(-1)

        out = torch.zeros(n_tok, h.shape[-1], dtype=h.dtype, device=device)
        return out.index_add(0, tok_idx.reshape(-1), h.reshape(-1, h.shape[-1]))

    def _touch_unused_experts(
        self, counts: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        """把本轮空手专家的参数和乘 0 返回，使其进入计算图（见 forward 注释）。

        返回标量 0（数值上），但带着这些参数的反向路径。
        ``dtype`` 必须显式传入并转换：bf16 autocast 下前向的激活是 bf16，
        而参数仍是 fp32，``out + fp32 的 0`` 会触发类型提升把整条残差
        路径悄悄变成 fp32 —— 数值没坏，但显存和速度都悄悄退化。

        ## 性能：这里**不是**稀疏性没兑现的原因（实测排除）

        我一度推断「把空手专家的全部参数拉进计算图」是「专家数越多越慢」
        的根因，并据此改成只取第一个参数的一个元素。**实测推翻了这个推断**：

            E      有 touch ms   无 touch ms   空手专家数
            8         106.3         98.3           0
            16        263.5        240.8           0
            32        354.9        468.5           0
            64        578.9        630.0           0
            128      1247.1       1175.0           0

        **空手专家恒为 0**（该循环根本没执行过），关掉它对耗时没有可测影响。
        真正的根因在 ``forward`` 的专家循环（循环次数是 E 而非非空专家数），
        已在那里修复。

        同时这个"优化"是**错的**：只碰第一个参数会让其余参数（up/down 投影）
        拿不到梯度，DDP 照样报错 —— ``test_moe_all_experts_receive_gradient``
        直接把它抓了出来。所以这里必须遍历**全部参数**。
        """
        zero: torch.Tensor | None = None
        for e in range(self.n_experts):
            if int(counts[e]) > 0:
                continue
            for p in self.experts[e].parameters():
                term = p.sum() * 0.0
                zero = term if zero is None else zero + term
        if zero is None:
            # 没有空手专家：返回一个不参与梯度的 0，避免无谓的图节点
            return torch.zeros((), dtype=dtype, device=counts.device)
        return zero.to(dtype=dtype)

    def _aux_loss(
        self, scores: torch.Tensor, top_idx: torch.Tensor, n_tok: int
    ) -> torch.Tensor:
        """Switch Transformer 式辅助损失：``E · Σ_i f_i · P_i``。

        * ``f_i``：被路由到专家 i 的 token 占比（这里按 top-k 命中数归一）
        * ``P_i``：专家 i 的平均打分

        含义：让「实际负载 f」与「路由偏好 P」尽量一致。
        取最小值当且仅当两者都是均匀分布（由柯西不等式），
        所以它确实在惩罚失衡。

        ## 两个必须知道的限制

        1. **P 均匀时它对负载完全不敏感**。因为此时
           ``Σ f_i P_i = (1/E) Σ f_i = 1/E`` 与 f 无关。
           所以「辅助损失压住了失衡」这种说法要有负载指标佐证，
           不能只看辅助损失在下降。
        2. ``one_hot`` 用 ``scatter_`` 写入，**重复索引是覆盖而非累加**。
           这里依赖 ``topk`` 产出的下标两两不同（真实路由天然满足）；
           若手工构造 ``top_idx`` 时给了重复值，``Σ f_i`` 会变成
           ``1/top_k`` 而不是 1，辅助损失会被算小 —— 测试里踩过这个坑。
        """
        one_hot = torch.zeros(
            n_tok, self.n_experts, dtype=scores.dtype, device=scores.device
        )
        one_hot.scatter_(1, top_idx, 1.0)
        f = one_hot.mean(dim=0) / self.top_k
        p = scores.mean(dim=0)
        return self.n_experts * (f * p).sum() * self.cfg.moe_aux_coef

    # ------------------------------------------------------------ 均衡
    @torch.no_grad()
    def update_bias(self, sync_dist: bool = True) -> dict[str, float]:
        """按负载误差做符号更新（每个优化器步调用一次）。

        DeepSeek-V3 的规则：**过载的专家下调 b_i，欠载的上调 b_i**，

            b_i ← b_i + γ · sign(mean_load − load_i)

        直觉：b_i 加在选择分数上，调高它 = 让这个专家更容易被选中。
        所以「没人选」的专家要抬价，「被抢爆」的专家要降价。
        用 ``sign`` 而非比例，是为了让调整速度与失衡幅度无关 ——
        否则一次极端失衡就会把偏置推到很远，路由来回震荡。

        ## 为什么必须 all-reduce 负载

        ``_load_accum`` 是 **buffer 而非参数**。DDP 只在构造时把
        rank0 的 buffer 广播一次，之后**不再同步**。而每个 rank 看到的是
        不同数据，负载自然不同；若不 all-reduce，各 rank 的 b_i 会各自漂移，
        于是**同一个 token 在不同 rank 上路由到不同专家**，梯度不再是
        同一个模型的梯度。这类错误不会崩，只会让训练悄悄变差。

        返回本步的负载指标，供日志记录。
        """
        load = self._load_accum.clone()
        if sync_dist and dist_is_initialized():
            dist.all_reduce(load, op=dist.ReduceOp.SUM)

        n_tok = float(self._token_accum.item())
        if n_tok <= 0:
            self._load_accum.zero_()
            self._token_accum.zero_()
            return {"max_vio": 1.0, "load_cv": 0.0, "entropy_norm": 1.0}

        if sync_dist and dist_is_initialized():
            world = dist.get_world_size()
            n_tok *= world
        frac = load / max(n_tok, 1e-9)
        mean = frac.mean()
        metrics = self._imbalance_metrics(frac, mean)

        if self.cfg.moe_balance == "bias":
            self.expert_bias += self.cfg.moe_bias_gamma * torch.sign(mean - frac)

        self._load_accum.zero_()
        self._token_accum.zero_()
        return metrics

    @staticmethod
    def _imbalance_metrics(frac: torch.Tensor, mean: torch.Tensor) -> dict[str, float]:
        """失衡指标。

        * ``max_vio``：``max_i(load_i) / mean``（MaxVio，DeepSeek 的指标）。
          完全均匀时为 1.0；全部压在一个专家上时为 E。
        * ``load_cv``：负载的变异系数（标准差/均值），与规模无关。
        * ``entropy_norm``：把负载分布当概率分布算归一化熵，1 = 完全均匀。

        ## 归一化熵必须在函数内部重新归一化

        ``frac`` 来自「每个专家收到的 token 数」，而每个 token 会**选中 k 个**
        专家，所以 ``frac.sum() == top_k`` 而不是 1。``max_vio`` 与 ``load_cv``
        都是比值，对整体缩放不变，所以不受影响；但**熵不是尺度不变的**：

            实测（E=8）：top_k=2 时 entropy_norm=1.15，top_k=4 时高达 1.83

        而归一化熵的定义域是 [0, 1]，出现 >1 就说明分母用错了。
        这类错误很隐蔽——指标照常打印、看着「挺健康」，只是数字无意义。
        因此在这里统一除以 ``sum``，让三个指标都建立在同一个真正的
        概率分布上。
        """
        frac = frac / frac.sum().clamp(min=1e-12)
        mean = frac.mean()
        e = frac.numel()
        safe = frac.clamp(min=1e-12)
        ent = -(safe * safe.log()).sum() / math.log(e)
        cv = float((frac.std(unbiased=False) / mean.clamp(min=1e-12)).item())
        return {
            "max_vio": float((frac.max() / mean.clamp(min=1e-12)).item()),
            "load_cv": cv,
            "entropy_norm": float(ent.clamp(0.0, 1.0).item()),
        }

    def moe_metrics(self) -> dict[str, float]:
        """当前累积统计的失衡指标（只读，不清零）。仅供即时观测。"""
        load = self._load_accum
        total = float(load.sum().item())
        if total <= 0:
            return {"max_vio": 1.0, "load_cv": 0.0, "entropy_norm": 1.0}
        frac = load / total
        return self._imbalance_metrics(frac, frac.mean())

    def expert_usage(self) -> list[float]:
        """各专家的累计被选中占比，用于报告里的负载直方图。"""
        load = self._load_accum
        total = float(load.sum().item())
        if total <= 0:
            return [0.0] * self.n_experts
        return (load / total).tolist()

    def zero_stats(self) -> None:
        self._load_accum.zero_()
        self._token_accum.zero_()

    def extra_repr(self) -> str:
        return (f"n_experts={self.n_experts}, top_k={self.top_k}, "
                f"expert_d_ff={self.cfg.expert_d_ff}, "
                f"shared_d_ff={self.cfg.shared_d_ff}, "
                f"balance={self.cfg.moe_balance}")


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
        self.ffn: nn.Module = MoEFFN(cfg) if cfg.ffn_type == "moe" else FeedForward(cfg)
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


# ================================================================ 多 token 预测
class MTPModule(nn.Module):
    """多 token 预测的一个「深度」（DeepSeek-V3，2024）。

    ## 它预测的是哪个 token

    主干在位置 ``i`` 的隐状态 ``h_i^0`` 只被要求预测 ``t_{i+1}``。
    深度 1 额外吃进 ``t_{i+1}`` 的 embedding，去预测 ``t_{i+2}``；
    深度 2 吃进 ``t_{i+2}``，去预测 ``t_{i+3}`` —— 每加一个深度，
    预测视野就往后推一个 token。

        h'_i = M_k[ RMSNorm(h_i^{k-1}) ; RMSNorm(Emb(t_{i+k})) ]
        h_i^k = TRM_k(h'_i)
        p_{i+k+1} = OutHead(h_i^k)

    ## 三个容易忽略的设计点

    1. **拼接前两边都要归一化**。隐状态的尺度与 embedding 的尺度不同，
       直接 ``cat`` 会让投影层的输入分布随深度漂移。
    2. **输出头与主干共享**（``lm_head``）。DeepSeek-V3 明确共享，
       既省参数又让 MTP 的梯度直接作用在输出头上。
    3. 深度 k 的模块**自己带一层 transformer block**（含独立注意力），
       不是复用一个线性层 —— 这正是「参数比主干小得多但又不平凡」的原因。
       本实现直接复用 ``TransformerBlock``，于是 MoE / QK-Norm / MLA
       等开关会自动跟着主干走，不会出现「主干改了、MTP 没改」的分叉。
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        # 两路各自归一化后再拼接（见上文第 1 点）
        self.norm_h = build_norm(cfg)
        self.norm_e = build_norm(cfg)
        # 2d → d：把「上一深度的隐状态」与「下一个 token 的 embedding」融合
        self.proj = nn.Linear(2 * d, d, bias=cfg.use_bias)
        self.block = TransformerBlock(cfg)
        # 输出前的归一化。与主干共享 lm_head，所以这里必须与主干的
        # norm_f 做同样的事，否则两个头看到的输入分布不一致。
        self.norm_out = build_norm(cfg)

    def forward(
        self,
        hidden: torch.Tensor,
        token_emb: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        alibi_bias: torch.Tensor | None = None,
        kv_cache: tuple | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple | None]:
        x = self.proj(torch.cat([self.norm_h(hidden), self.norm_e(token_emb)],
                                dim=-1))
        h, new_cache = self.block(x, cos, sin, alibi_bias, kv_cache, use_cache)
        return h, new_cache

    def logits(self, h: torch.Tensor, lm_head: nn.Module) -> torch.Tensor:
        return lm_head(self.norm_out(h))

    @torch.no_grad()
    def draft_step(
        self,
        hidden: torch.Tensor,
        next_token: int,
        embed_tokens: nn.Module,
        lm_head: nn.Module,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """单步自草稿：给定主干在位置 i 的隐藏状态与位置 i+1 的 token，
        返回位置 i+2 的 logits。

        ## 为什么草稿能力要放在 MTPModule 上而不是推理模块里

        它需要三个别人拿不到的东西：``norm_h`` / ``norm_e`` / ``proj``
        这套融合投影、自己的 ``block``、以及主干的 ``lm_head``。
        放在这里，推理侧只需调一个方法；放在推理侧就要把内部结构
        复刻一遍 —— 那样主干一改、草稿路径就悄悄跟不上了。

        ## 这里只做**单步**

        深度 0 预测 ``t_{i+2}``。要连猜 k 个必须自回归地把自己的输出
        接回去，误差逐级累积。本项目先只做单步草稿，把它当作
        「比独立小模型更准的一步预测」，而不是 k 步的全权草稿 ——
        多步的 α 衰减需要单独验证，不能假定。
        """
        x = torch.tensor([[next_token]], dtype=torch.long,
                         device=hidden.device)
        emb = embed_tokens(x)
        h, _ = self.forward(hidden, emb, cos, sin, None, None, False)
        return self.logits(h, lm_head)[:, -1, :]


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

        # 多 token 预测的额外深度。共享 lm_head（不额外增加输出头参数），
        # 因此参数量增量只有「投影 + 每深度一层 block」。
        #
        # `mtp_share_weights=True` 时只建**一个** MTPModule，
        # 但把它在 ModuleList 里重复 n_mtp_depths 次 ——
        # ModuleList 允许同一个模块出现多次，于是前向会自动复用
        # 同一份参数（不是复制），且 `state_dict` 只存一份。
        #
        # **为什么用重复而不是改前向**：这样 `self.mtp` 的结构
        # （长度、索引方式）与不共享时完全一致，
        # `_mtp_losses` / `draft_step` / 参数统计都不用改。
        if cfg.n_mtp_depths > 0 and cfg.mtp_share_weights:
            shared = MTPModule(cfg)
            self.mtp = nn.ModuleList(
                [shared for _ in range(cfg.n_mtp_depths)]
            )
        else:
            self.mtp = nn.ModuleList(
                [MTPModule(cfg) for _ in range(cfg.n_mtp_depths)]
            )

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

        ## MoE 分支必须逐个专家缩放

        初版只处理 ``layer.ffn.down_proj``。MoE 层没有这个属性
        （它的前馈是一个 ``MoEFFN``），于是**要么 AttributeError、
        要么被写成"有属性才缩"从而静默跳过**。
        后者更危险：MoE 的残差分支尺度变成稠密层的 sqrt(2*n_layers) 倍，
        深层训练直接发散，而代码里看不出任何异常。
        因此这里穷举三种情形：稠密、MoE 的路由专家、MoE 的共享专家。
        """
        scale = 1.0 / math.sqrt(2 * self.cfg.n_layers)
        for layer in self.layers:
            nn.init.normal_(layer.attn.o_proj.weight, mean=0.0, std=0.02 * scale)
            ffn = layer.ffn
            if isinstance(ffn, MoEFFN):
                for expert in ffn.experts:
                    nn.init.normal_(
                        expert.down_proj.weight, mean=0.0, std=0.02 * scale
                    )
                if ffn.shared_expert is not None:
                    nn.init.normal_(
                        ffn.shared_expert.down_proj.weight, mean=0.0, std=0.02 * scale
                    )
            else:
                nn.init.normal_(ffn.down_proj.weight, mean=0.0, std=0.02 * scale)

        # MTP 的每个深度也是一层完整的 block，残差分支同样要缩放。
        # 不缩的话，MTP 深度的残差尺度是主干的 sqrt(2*n_layers) 倍 ——
        # 而 MTP 的 loss 权重只有 0.1，于是它会安静地发散，
        # 表现为「主干 loss 正常、MTP loss 是 nan」，很容易被忽略。
        for module in self.mtp:
            self._scale_block(module.block, scale)

    @staticmethod
    def _scale_block(block: "TransformerBlock", scale: float) -> None:
        nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=0.02 * scale)
        ffn = block.ffn
        if isinstance(ffn, MoEFFN):
            for expert in ffn.experts:
                nn.init.normal_(expert.down_proj.weight, mean=0.0,
                                std=0.02 * scale)
            if ffn.shared_expert is not None:
                nn.init.normal_(ffn.shared_expert.down_proj.weight, mean=0.0,
                                std=0.02 * scale)
        else:
            nn.init.normal_(ffn.down_proj.weight, mean=0.0, std=0.02 * scale)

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
        诊断用开发期的一次性脚本（未随仓库发布，见 docs/design-notes.md §7），
        回归测试见 ``tests/test_target_shift.py``。

        正确做法参见 ``TokenDataset.get_batch``：
        ``ys[i] = buf[1:seq_len + 1]``。
        """
        b, seq_len = input_ids.shape
        x = self.embed_tokens(input_ids)
        x = self.dropout(x)

        # ---- 残差流的起始 dtype
        #
        # ## 半精度训练下残差流一直在 fp32（实测）
        #
        # ``nn.Embedding`` 不在 autocast 的降精度算子列表里，输出是 fp32。
        # 而残差相加 ``fp32 + bf16 = fp32``，RMSNorm 又保持输入 dtype
        # （修好权重提升之后）—— 于是**整条残差流从头到尾都是 fp32**，
        # autocast 只作用于 Linear/matmul 内部。
        #
        # 实测（d_model=128、3 层、CPU autocast bf16）：
        #
        #   embed_tokens  float32      L0.attn  bfloat16
        #   L0.norm1      float32      L0.ffn   bfloat16
        #   L0.block_out  float32  ← 残差流没被 autocast 覆盖
        #   L1.block_out  float32      L2.block_out  float32
        #
        # 这不是"错"，但**是一处没有写下来的行为**，而且代价不小：
        # 残差流的激活显存翻倍，每个 Linear 前都要做一次 fp32→bf16 转换。
        # ``residual_dtype="compute"`` 在这里把起点转成计算 dtype，
        # 让残差流真正走半精度。默认保持 fp32 以维持与既有实验数字的可比性。
        #
        # 注意：只改这里**不够**。若 RMSNorm 仍把 fp32 权重乘回输入端，
        # 残差流会在第一层就被提升回 fp32 —— 那种"改了却没生效"的情形
        # 用 ``tests/test_precision.py`` 的钩子断言拦住。
        if self.cfg.residual_dtype == "compute":
            compute_dtype = autocast_compute_dtype(x.device)
            if compute_dtype is not None and x.dtype != compute_dtype:
                x = x.to(compute_dtype)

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
        mtp_loss = None
        mtp_losses: list[torch.Tensor] = []
        if targets is not None:
            # 交叉熵：展平后计算，ignore_index=-100 用于 mask padding
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
            if self.mtp and not (kv_caches or use_cache):
                mtp_losses = self._mtp_losses(x, input_ids, targets, cos, sin,
                                              alibi_bias)
                if mtp_losses:
                    mtp_loss = torch.stack(mtp_losses).mean()
                    loss = loss + self.cfg.mtp_loss_weight * mtp_loss

        return {"logits": logits, "loss": loss, "kv_caches": new_caches,
                "mtp_loss": mtp_loss, "mtp_losses": mtp_losses}

    def _mtp_losses(
        self,
        hidden: torch.Tensor,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        alibi_bias: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        """逐深度的 MTP 交叉熵。

        ## 每个深度的有效位置数少一个

        深度 ``k`` 在位置 ``i`` 上需要 ``t_{i+k}``，因此有效范围是
        ``i ∈ [0, s−k)``。而深度 ``k`` 的隐状态又只在更短的范围内算过，
        于是循环里每加一个深度就把长度减一：

            深度 1：L = s−1，吃 input_ids[:, 1:s]，目标 targets[:, 1:s]
            深度 2：L = s−2，吃 input_ids[:, 2:s]，目标 targets[:, 2:s]

        注意 ``targets`` 已经是右移一位的标签（``targets[j] = input[j+1]``），
        所以深度 1 的 ``targets[:, 1:s][i] = y[i+1] = t_{i+2}``，
        正好是它该预测的那个 token。

        ## 为什么用 input_ids 而不是 targets 取下一 token 的 embedding

        ``t_{i+k}`` 是**输入侧**的 token。用 ``targets`` 去取会错位一位，
        而且错得"看起来能跑"：loss 照样下降，只是 MTP 学的是另一个任务。
        这里显式从 ``input_ids`` 切片，并在测试里用手工复算对齐。
        """
        losses: list[torch.Tensor] = []
        s = input_ids.size(1)
        prev = hidden
        L = s
        for k, module in enumerate(self.mtp, start=1):
            L -= 1
            if L <= 0:
                # 序列太短，这一深度没有有效位置。必须 break 而不是硬算：
                # 零长度切片会让 cross_entropy 得到 nan（除以 0），
                # 而 nan 会污染整个 loss、把之前所有正常的梯度变成 nan。
                break
            prev = prev[:, :L]
            tok = self.embed_tokens(input_ids[:, k:k + L])
            # RoPE 的 cos/sin 形状是 **(seq_len, head_dim)** —— 由 rope 直接返回，
            # 没有 batch 维。所以切片是第一维，不能写 cos[:, :L]（那会切到
            # head_dim 上去，得到的仍是 (seq_len, L)，报错信息却指向序列长度，
            # 极易误判）。每个深度的有效长度比上一深度少 1，必须切；
            # apply_rope 刻意校验长度，因此这里切错会显式失败而不是静默错位。
            # 切掉的是**末尾**那一位，位置语义仍从 0 开始，与 prev 对齐。
            c_k = cos[:L] if cos is not None else None
            s_k = sin[:L] if sin is not None else None
            a_k = (alibi_bias[..., :L, :L] if alibi_bias is not None else None)
            h_k, _ = module(prev, tok, c_k, s_k, a_k)
            lg = module.logits(h_k, self.lm_head)
            losses.append(F.cross_entropy(
                lg.reshape(-1, lg.size(-1)),
                targets[:, k:k + L].reshape(-1),
                ignore_index=-100,
            ))
            prev = h_k
        return losses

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
        mtp = sum(count(m) for m in self.mtp)

        total = embed + attn + ffn + norms + head + mtp
        out = {
            "embedding": embed,
            "attention": attn,
            "ffn": ffn,
            "norms": norms,
            "lm_head": head,
            "mtp": mtp,
            "total": total,
            "embedding_ratio": embed / total if total else 0.0,
            "ffn_ratio": ffn / total if total else 0.0,
        }
        if mtp:
            # MTP 是**额外**参数，不参与主干的单 token 前向，
            # 所以它的开销只出现在训练与自草稿推理上。
            out["mtp_ratio"] = mtp / total if total else 0.0
            out["trunk_total"] = total - mtp

        if self.cfg.ffn_type == "moe":
            # MoE 最有意义的三个量：总参数、**每 token 实际激活**的参数、
            # 以及两者的比值。稠密模型这两者相等；
            # MoE 的「稀疏度」就是 total / active。
            routed = sum(
                count(e) for l in self.layers for e in l.ffn.experts
            )
            router = sum(count(l.ffn.gate) for l in self.layers)
            shared = sum(
                count(l.ffn.shared_expert) for l in self.layers
                if l.ffn.shared_expert is not None
            )
            per_layer_expert = routed / max(self.cfg.n_layers, 1)
            active_routed = per_layer_expert * self.cfg.top_k / self.cfg.n_experts
            active_ffn = active_routed * self.cfg.n_layers + shared
            out.update({
                "moe_routed_experts": routed,
                "moe_router": router,
                "moe_shared_expert": shared,
                # 每 token 激活的前馈参数（不含 attention / embedding）
                "ffn_active": int(round(active_ffn)),
                "total_active": int(round(total - ffn + active_ffn)),
                "sparsity": (total / (total - ffn + active_ffn)
                             if (total - ffn + active_ffn) else 1.0),
            })
        return out

    # ------------------------------------------------------------ MoE 工具
    def moe_layers(self) -> list[MoEFFN]:
        return [l.ffn for l in self.layers if isinstance(l.ffn, MoEFFN)]

    def aux_loss(self) -> torch.Tensor:
        """所有 MoE 层辅助损失之和（可微）。非 MoE 模型返回 0。

        训练循环的用法::

            out = model(x, targets=y)
            loss = out["loss"] + model.aux_loss()      # 系数已在层内乘过
            loss.backward()
        """
        terms = [m.last_aux_loss for m in self.moe_layers()
                 if m.last_aux_loss is not None]
        if not terms:
            return torch.zeros((), device=self.embed_tokens.weight.device)
        return torch.stack(terms).sum()

    @torch.no_grad()
    def update_moe_biases(self, sync_dist: bool = True) -> dict[str, float]:
        """在**每个优化器步**末尾调用一次，更新负载偏置并汇总失衡指标。

        为什么是「每个优化器步」而不是「每个 micro-batch」：
        梯度累积下前向会跑 N 次，若每次都更新偏置，等效步长就是
        ``N · γ``，与 ``grad_accum`` 这个与模型无关的设置纠缠在一起。
        放在步末调用，偏置的更新频率就与「数据被消费的速度」解耦。

        返回值是所有 MoE 层指标的均值。
        """
        metrics = [m.update_bias(sync_dist=sync_dist) for m in self.moe_layers()]
        if not metrics:
            return {}
        keys = metrics[0].keys()
        return {k: sum(m[k] for m in metrics) / len(metrics) for k in keys}

    @torch.no_grad()
    def expert_usage(self, layer: int | None = None) -> list[list[float]]:
        """各 MoE 层、各专家的累计被选中占比。"""
        layers = self.moe_layers()
        if layer is not None:
            layers = [layers[layer]]
        return [m.expert_usage() for m in layers]

    def reset_moe_stats(self) -> None:
        for m in self.moe_layers():
            m.zero_stats()

    # ------------------------------------------------------------ 缓存操作
    def truncate_caches(self, caches: list[tuple], length: int) -> list[tuple]:
        """把所有层的 KV cache 截断到 ``length`` 个位置。

        由各注意力实现自己回答"序列维在第几维"（MHA/GQA/MQA 是第 2 维、
        MLA 是第 1 维），这里只负责逐层转发 —— 调用方不需要知道布局。
        推测解码的验证阶段必须用它把 target 多算的草稿位置丢掉。
        """
        return [layer.attn.truncate_cache(c, length) for layer, c in
                zip(self.layers, caches)]

    def cache_len(self, caches: list[tuple]) -> int:
        """当前 cache 里已缓存的位置数（各层一致）。"""
        return self.layers[0].attn.cache_seq_len(caches[0]) if caches else 0

    # ------------------------------------------------------------ 注意力诊断
    def collect_attention_stats(self, enabled: bool = True) -> None:
        """开关注意力诊断（logits 幅度 / 归一化熵）。

        默认关闭。开启后每步多一次 ``.abs().max()`` 与一次熵计算，
        都会引起 GPU→CPU 同步 —— 诊断本身会改变被测对象的性能，
        所以必须显式打开、并在报告里注明测量时是否开启。
        """
        for layer in self.layers:
            if isinstance(layer.attn, Attention):
                layer.attn.collect_stats = enabled

    def attention_stats(self) -> dict[str, list[float]]:
        """各层的注意力诊断值（按层顺序）。

        ``entropy_norm`` 越接近 0 说明注意力分布越尖锐（one-hot 化）；
        持续下降即为「注意力塌缩」的信号，QK-Norm 正是针对它。
        """
        absmax, ent = [], []
        for layer in self.layers:
            attn = layer.attn
            if isinstance(attn, Attention):
                absmax.append(attn.last_logit_absmax)
                ent.append(attn.last_entropy_norm)
        return {"logit_absmax": absmax, "entropy_norm": ent}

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
