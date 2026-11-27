# llm-from-scratch

从零实现一个 Transformer 语言模型：byte-level BPE 分词器、LLaMA 风格架构、手写 Triton
FlashAttention（含完整反向 kernel）、预训练与后训练循环。不依赖 `transformers`，也不依赖
`tokenizers`——运行期 import 只有 `torch` / `numpy` / `regex` / `datasets` / `triton`。
`src/` 19,416 行 / 38 个 Python 文件，`tests/` 7,989 行 / 25 个文件。

---

## 三个技术判断

### 1. 为什么拒绝 `F.scaled_dot_product_attention`

模型前向是手写矩阵乘 + 手写 softmax，不走 SDPA。SDPA 把「表示怎么算」和「反向怎么算」
打包成黑盒，而这个项目要的正是黑盒挡住的部分——反向里每个梯度张量的形状、来源与数值
都要能被单独验证，否则「我实现了 FlashAttention 反向」无法举证。SDPA 在这里只有一个
身份：**数值对照基准**（`sdpa_reference`，测试里用来比对 ULP），前向永不调用它。

### 2. FlashAttention 反向：dk/dv/dq 的推导与封装

tiled kernel 前向用 online softmax 维护 running max `m` 与 running sum `l`，只输出 `O`
与 `LSE`，不落地 `T×T` 的注意力矩阵。反向按论文 Algorithm 4 在块内**重算** `P`：

- `dV = Pᵀ·dO`；`dP = dO·Vᵀ`，`D = rowsum(dO ∘ O)`
- `dS = P ∘ (dP − D)`，再乘 `1/√d` 缩放
- `dQ = dS·K`，`dK = dSᵀ·Q`

`D` 只依赖 `O` 与 `dO`，`P` 只依赖 `LSE` 与 `QKᵀ`，所以显存是 `O(T)` 而非 `O(T²)`。
封装用 `torch.autograd.Function`：`forward` 存 `LSE` 供 `backward` 重算 `P`，`backward`
返回 `(dq, dk, dv)`。梯度因此天然接进 autograd 图，模型代码里没有 kernel 分支——短序列
走 PyTorch、长序列走 Triton 是同一算子的两种实现，消融实验才能只改一个变量。

### 3. BPE 为什么不引 `tokenizers`

574 行纯 Python 实现完整 train / encode / decode：UTF-8 bytes → 0..255 初始字母表 →
反复合并最高频相邻 pair → 编码按学到的 merge 表贪心合并。预切分用 GPT-2 正则，靠
`regex` 库支持 `\p{L}`（标准库 `re` 会抛 bad escape）——这是 `regex` 成为硬依赖的唯一
原因。拒绝 Rust 实现是为了三件只有自己写才拿得到的东西：训练可复现（同种子同语料同
merge 序列）、过程可观测（每轮 merge 频次与压缩率）、特殊 token 可控（固定占 id 0..6）。

---

## 支持的变体

| 维度 | 可选 |
| --- | --- |
| 注意力 | MHA / GQA / MQA / MLA（低秩 KV 压缩） |
| 前馈 | 标准 FFN / MoE（带负载均衡偏置） |
| 多 token 预测 | MTP 预测头（深度可配） |
| 归一化 | RMSNorm / LayerNorm；Pre-Norm / Post-Norm |
| 位置编码 | RoPE（`rope_theta` 可调）/ ALiBi / 学习式绝对位置 / 无 |
| 激活 | SwiGLU / GELU / ReLU |
| 其他 | bias 开关、embedding tying、梯度检查点、BF16/FP16/FP32 |

## 预训练实测（0.1B，单卡 RTX 4060 Laptop 8GB）

| 项 | 值 |
| --- | --- |
| 参数量 | **109,529,856** |
| 训练步数 | **4,961** |
| 训练 token 数 | **81,281,024** |
| 耗时 | **277.4 分钟** |
| 评估 loss | **5.9321 → 3.6304** |
| 峰值显存 | 2,674 MB |

## 快速开始

```bash
pip install -r requirements.txt                        # torch 2.6.0+cu124 / numpy / regex
pip install triton-windows==3.2.0.post21 --no-deps     # Windows：官方无发行版
```

跑测试：`python -m pytest -q`

最小训练（不需要真实语料，先造一个 uint16 token 分片）：

```bash
python - <<'PY'
import numpy as np, pathlib
p = pathlib.Path("data/demo"); p.mkdir(parents=True, exist_ok=True)
np.random.randint(0, 32000, size=2_000_000, dtype=np.uint16).tofile(p / "train_00000.bin")
PY
python src/train/pretrain.py --data-dir data/demo --preset tiny \
    --max-steps 50 --seq-len 256 --micro-batch 4 --grad-accum 1 --dtype bf16
```

分片格式为 `{prefix}_{i:05d}.bin`（uint16，`TokenDataset` 用 `np.memmap` 读）。训练入口
就是 `src/train/pretrain.py`；本公开版**不含 `scripts/` 下的训练/生成/评测脚本**。

## 测试

原始完整仓库（含 `scripts/` 与训练产物）实测：**363 collected / 361 passed / 2 failed**。
两条红的如实说明：

1. `tests/test_chain_connectivity.py`——扫描「写死的 tokenizer/checkpoint 路径」时把展示
   素材目录里的**示例路径**当成失效常量，属误判。
2. `tests/test_mtp_cost_scaling.py::test_depth_cost_ratio_matches_one_over_l`——把 GPU
   计时比值硬断言在 `1/L ± 60%`，而 kernel 启动开销随配置漂移，部分配置下必然越界。

本公开精简版**实测 286 tests / 0 failed / 0 error / 0 skipped**（Python 3.13 + pytest，
153 秒）。为了让测试真正跑起来而不是跳过，`src/` 里额外收录了三个被测试依赖的模块
（`artifact_guard.py`、`run_capability_curve.py`、`run_injection_experiment.py`）——
它们都是自包含的有效入口，不依赖未公开的数据或训练产物。

> 之所以和原始仓库的 363 项对不上：`reports/`、`experiments/`、`scripts/` 里的那部分
> 实验脚本与产物没有公开，对应测试也不在本仓库。

## 已知限制

- **不含数据处理管线**：`src/data/` 的抓取/清洗/去重代码在，但语料与 `data/` 不在仓库。
- **不含评测脚本与实验记录**：`reports/`、`experiments/` 未公开；`scripts/` 只收了三个
  被测试依赖的自包含模块（已放进 `src/`），其余实验脚本不在仓库。
- **不含预训练 checkpoint**：208 MB 的 `model.safetensors` 不入库，需自行训练；
  生成用的 tokenizer 同理。
- 部分文档字符串会引用内部报告路径，这些报告不在本仓库中。

## 许可

MIT，见 [LICENSE](LICENSE)。
