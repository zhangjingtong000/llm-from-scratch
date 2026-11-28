"""真实语料的 token 级数据加载。

## 设计目标

提供两种数据源：

  1. **真实语料**（推荐）：从 tokenized 的 .bin 分片读取
  2. **合成数据**（备选）：用于快速验证链路，但**有已知缺陷**

## 关于合成数据的重要说明（一次实验设计教训）

架构消融实验最初使用拉普拉斯马尔可夫链式的合成数据，
结果得出 **"不用位置编码反而更好"** 这一反直觉结论。

经分析，这是**合成数据的假象**而非真实发现：
  合成数据的下一个 token 只依赖前一个 token（一阶马尔可夫），
  **不存在长程位置依赖**，因此位置编码提供的归纳偏置
  在这个任务上是纯噪声。

这暴露了实验设计的根本要求：
**验证架构组件的价值，必须使用具有该组件所建模结构的数据。**

具体到位置编码：必须用有长程依赖、有词序语义的真实语言数据。

因此本模块以真实语料为默认数据源，合成数据仅用于
"跑通链路"的冒烟测试，其结果不用于任何结论。
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import torch


def write_token_shards(
    token_ids: np.ndarray,
    out_dir: Path,
    prefix: str = "train",
    shard_size: int = 50_000_000,
    dtype: str = "uint16",
) -> list[Path]:
    """把 token id 序列写成二进制分片。

    存储格式：每个分片是纯 uint16 数组（无头信息），
    文件名形如 train_00000.bin。

    为什么用 uint16：词表上限 65535，16 位足够；
    相比 int32 节省一半磁盘与 IO。

    Args:
        token_ids: 一维 token id 数组
        out_dir: 输出目录
        prefix: 分片文件名前缀
        shard_size: 每个分片的 token 数
        dtype: 存储类型

    Returns:
        生成的分片路径列表
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    assert token_ids.ndim == 1, "token_ids 必须是一维数组"

    arr = token_ids.astype(dtype)
    paths: list[Path] = []
    n_shards = (len(arr) + shard_size - 1) // shard_size

    for i in range(n_shards):
        chunk = arr[i * shard_size: (i + 1) * shard_size]
        p = out_dir / f"{prefix}_{i:05d}.bin"
        chunk.tofile(p)
        paths.append(p)

    return paths


def read_token_shards(shard_dir: Path, prefix: str = "train") -> np.ndarray:
    """读回所有分片并拼接。"""
    files = sorted(shard_dir.glob(f"{prefix}_*.bin"))
    if not files:
        raise FileNotFoundError(f"在 {shard_dir} 未找到 {prefix}_*.bin")
    arrays = [np.fromfile(f, dtype=np.uint16) for f in files]
    return np.concatenate(arrays)


class TokenDataset:
    """从 .bin 分片读取 token 的随机采样数据集。

    实现方式：把整个数据集 memory-map 到内存，
    避免一次性载入（17 亿 token 的 uint16 约 3.4 GB）。

    **重要：采样策略**

    初版实现用"随机起点 + 固定长度"采样，这会产生一个微妙的问题：
    相邻样本高度重叠（起点只差几个 token），导致同一批数据被反复看到。

    当前实现把数据切成**互不重叠的等长块**作为块池，然后每步从块池里
    **有放回地**随机抽样（`rng.integers`）。

    **注意措辞**：块本身不重叠，但抽样是**有放回**的——同一个 epoch 内
    同一块可能被取到多次，跨 epoch 更不用说。这不是「每个 epoch 只过一次」
    的严格遍历，与小数据集搭配时会放大重复：`configs/pretrain_0.1b_300m.json`
    记的实际后果是「每块被看 7.39 遍」，那时 CE 下降主要来自记忆而非泛化。
    要严格遍历一遍，需要另外实现不带放回的 epoch 迭代器（当前没有）。
    """

    def __init__(
        self,
        shard_dir: str | Path,
        seq_len: int = 512,
        prefix: str = "train",
        dtype: str = "uint16",
    ) -> None:
        self.shard_dir = Path(shard_dir)
        self.seq_len = seq_len

        files = sorted(self.shard_dir.glob(f"{prefix}_*.bin"))
        if not files:
            raise FileNotFoundError(f"在 {self.shard_dir} 未找到 {prefix}_*.bin")
        self.files = files

        # memory-map 所有分片
        self.arrays = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]

        # 构造块索引：每个块是一个 (start_file, start_offset) 对
        # 为简化，这里把所有分片拼成逻辑上的连续序列，
        # 用累计长度定位
        self.cum_lengths = np.cumsum([len(a) for a in self.arrays])
        self.total_tokens = int(self.cum_lengths[-1])
        self.n_chunks = self.total_tokens // (seq_len + 1)

        if self.n_chunks == 0:
            raise ValueError(
                f"数据量 {self.total_tokens} 不足以构成一个 seq_len={seq_len} 的样本"
            )

    def _read_at(self, pos: int, length: int) -> np.ndarray:
        """从逻辑位置 pos 读取 length 个 token（跨分片）。"""
        out = np.empty(length, dtype=np.uint16)
        filled = 0

        while filled < length:
            cur_pos = pos + filled
            # 定位所在分片
            file_idx = int(np.searchsorted(self.cum_lengths, cur_pos, side="right"))
            prev_cum = self.cum_lengths[file_idx - 1] if file_idx > 0 else 0
            offset = cur_pos - prev_cum
            arr = self.arrays[file_idx]

            take = min(length - filled, len(arr) - offset)
            if take <= 0:
                break
            out[filled:filled + take] = arr[offset:offset + take]
            filled += take

        return out[:filled]

    def get_batch(
        self,
        batch_size: int,
        device: str | torch.device = "cpu",
        rng: np.random.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """取一个 batch。

        Returns:
            (x, y)，形状均为 (batch_size, seq_len)，
            y 是 x 右移一位的目标
        """
        if rng is None:
            rng = np.random.default_rng()

        # 从块池里**有放回**随机抽样：同一个 batch 内可能重复，
        # 跨 step 也会重复。块边界不重叠，不代表抽样不重复。
        chunk_ids = rng.integers(0, self.n_chunks, size=batch_size)

        xs = np.empty((batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((batch_size, self.seq_len), dtype=np.int64)

        for i, cid in enumerate(chunk_ids):
            start = int(cid) * (self.seq_len + 1)
            buf = self._read_at(start, self.seq_len + 1)
            if len(buf) < self.seq_len + 1:
                # 边界情况：截断的末尾块，用前一块代替
                start = max(0, start - (self.seq_len + 1))
                buf = self._read_at(start, self.seq_len + 1)
            xs[i] = buf[:self.seq_len]
            ys[i] = buf[1:self.seq_len + 1]

        return (
            torch.from_numpy(xs).to(device),
            torch.from_numpy(ys).to(device),
        )

    def __len__(self) -> int:
        return self.n_chunks


def make_structured_synthetic_data(
    vocab_size: int,
    n_tokens: int,
    seq_len: int,
    seed: int = 42,
) -> np.ndarray:
    """生成**带长程位置结构**的合成数据。

    ## 为什么需要这个函数

    最初的合成数据是一阶马尔可夫链（下一 token 只依赖前一个），
    导致架构消融得出"位置编码无用"的错误结论——
    因为该任务本身不含位置依赖，位置编码成了纯噪声。

    本函数构造的数据**显式包含长程依赖**：
      1. 每个序列有一个"主题"（随机选定的 token）
      2. 该主题 token 以固定间隔出现（模拟周期性结构）
      3. 序列中段包含一段与开头呼应的内容（模拟长程指代）

    这样位置编码才**有可建模的结构**，消融实验才有意义。

    但仍需强调：合成数据只能验证"组件是否能工作"，
    **绝对性能结论必须来自真实语料。**
    """
    rng = np.random.default_rng(seed)
    n_seqs = n_tokens // seq_len
    data = np.empty((n_seqs, seq_len), dtype=np.uint16)

    for i in range(n_seqs):
        # 每个序列的主题 token
        topic = rng.integers(0, vocab_size)
        # 背景 token（高频、低信息）
        bg = rng.integers(0, max(1, vocab_size // 10), size=seq_len)
        data[i] = bg

        # 长程结构 1：主题以周期性间隔出现
        period = int(rng.integers(4, 12))
        data[i, ::period] = topic

        # 长程结构 2：序列后半段与前半段有对应关系
        # （模拟指代/呼应，需要位置信息才能建模）
        half = seq_len // 2
        data[i, half:] = (data[i, :seq_len - half] + topic) % vocab_size

    return data.reshape(-1)


def make_markov_synthetic_data(
    vocab_size: int,
    n_tokens: int,
    seq_len: int,
    seed: int = 42,
) -> np.ndarray:
    """生成一阶马尔可夫合成数据。

    **已知缺陷**：该数据不含长程位置依赖，
    因此不适合用于验证位置编码等组件的价值。
    保留此函数是为了对比说明"数据结构与实验结论的关系"。
    """
    g = torch.Generator().manual_seed(seed)
    n_seqs = n_tokens // seq_len
    trans = torch.randint(0, vocab_size, (vocab_size,), generator=g)

    data = torch.zeros(n_seqs, seq_len, dtype=torch.long)
    cur = torch.randint(0, vocab_size, (n_seqs,), generator=g)
    for t in range(seq_len):
        nxt = (trans[cur] + torch.randint(0, 3, (n_seqs,), generator=g)) % vocab_size
        data[:, t] = nxt
        cur = nxt
    return data.numpy().reshape(-1).astype(np.uint16)
