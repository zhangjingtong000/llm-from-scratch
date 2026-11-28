# llm-from-scratch

从零实现一个 Transformer 语言模型：byte-level BPE 分词器、LLaMA 风格架构、手写 Triton
FlashAttention（`src/kernels/attention.py` 里 5 个 `@triton.jit` kernel：naive / tiled /
FA2 三种前向，加两个反向 kernel）、预训练与后训练循环。不依赖 `transformers`，也不依赖
`tokenizers`——运行期 import 只有 `torch` / `numpy` / `regex` / `datasets` / `triton` /
`scipy`。
`src/` 20,963 行 / 41 个 Python 文件，`tests/` 8,198 行 / 27 个文件（`wc -l` 口径，
2026-11-27 实测）。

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
merge 序列）、过程可观测（每轮 merge 频次与压缩率）、特殊 token 可控。

「特殊 token 可控」的具体含义：`tools/prepare_corpus.py` 默认写入 **4 个**——
`<|pad|>`、`<|bos|>`、`<|eos|>`、`<|unk|>`，占 id 0..3；`BPETokenizer` 自身默认
不带任何特殊 token（`special_tokens=[]`），由调用方决定。特殊 token 从 id 0 开始编号、
字节值整体后移 `len(special_tokens)`，所以词表大小下限是 `len(special_tokens) + 257`。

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

## 前置要求

跑完整功能需要 NVIDIA GPU、自备语料与自训权重。只想验证链路通不通，一块消费级显卡就够了：
`pytest` 与「三分钟复现」都不需要外部语料，后者只要一个纯文本文件。

- **运行环境**：Python 3.13，`torch 2.6.0+cu124`、`numpy`、`regex`；跑能力曲线脚本
  （`src/run_capability_curve.py`）还需要 `scipy`。Windows 上 Triton 官方
  不发轮子，另装 `triton-windows==3.2.0.post21 --no-deps`（命令见「快速开始」）。
- **GPU**：FlashAttention 的 Triton kernel 与训练循环需要 NVIDIA GPU，直接编译 kernel 的
  用例在没有 CUDA 的机器上跑不了。本文所有实测数字都来自单卡 RTX 4060 Laptop 8GB。
- **语料**：仓库自带 `tools/prepare_corpus.py`，把纯文本 / jsonl 转成 uint16 分片，并训练
  或加载 BPE tokenizer，这是「最小可运行」的入口。
  各环节的实现与编排都在：`src/data/` 下 `fetch.py`、`clean.py`、`dedup.py`、`quality.py`、
  `contamination.py`、`pipeline_stats.py`（`tests/test_clean.py`、`test_dedup.py` 覆盖规则），
  **`tools/build_corpus.py` 把它们串成一条命令**：

  ```bash
  python tools/build_corpus.py --input raw.jsonl --out-dir data/clean \
      --dedup minhash --contamination-eval evals/test.jsonl
  ```

  跑完得到 `corpus.jsonl` 与 `pipeline-stats.json`（每个阶段的留存率、丢弃原因、耗时）。
  两个需要注意的地方：**`--quality heuristic` 是 Gopher 英文规则**（按空格分词），
  中文语料会被整批判负——脚本检测到中日韩字符占比 > 50% 会直接警告，中文语料请加
  `--skip-quality` 或改用 `--quality nsfw`；**污染检测只报告不删**，删不删是人的决定。
  `data/` 与原始语料不入库。
- **权重**：不含预训练 checkpoint（208 MB 的 `model.safetensors` 不入库），需自行训练。
  最快的路径是「三分钟复现」：`bash tools/train_min.sh` 约 24 秒产出可评测 checkpoint；
  要更大规模，按「快速开始」把 `--preset` 与 `--target-tokens` 调大。

## 快速开始

```bash
pip install -r requirements.txt                        # torch 2.6.0+cu124 / numpy / regex
pip install triton-windows==3.2.0.post21 --no-deps     # Windows：官方无发行版
```

跑测试：`python -m pytest -q`

三步从零跑通「造数据 → 训几十步 → 评测」：

```bash
# 1) 造数据：一个纯文本 / jsonl 文件 -> uint16 分片 + BPE tokenizer
#    --target-tokens 会重复语料补齐到 200 万 token（够跑冒烟训练）
python tools/prepare_corpus.py --input corpus.txt --out-dir data/demo \
    --prefix train --tokenizer data/demo/tokenizer.json --vocab-size 2048 \
    --target-tokens 2000000 --val-ratio 0.05 --val-prefix val

# 2) 训几十步（--vocab-size 需 >= tokenizer 实际词表，小语料通常学不满）
python src/train/pretrain.py --data-dir data/demo --preset tiny \
    --vocab-size 2048 --max-steps 20 --seq-len 256 --micro-batch 8 \
    --grad-accum 1 --dtype bf16 --out-dir runs/demo --run-name tiny_min

# 3) 在 val 分片上算 eval loss 与 perplexity
python tools/eval.py --checkpoint runs/demo/tiny_min.pt --data-dir data/demo \
    --prefix val --seq-len 256 --batch-size 8 --batches 10 \
    --out runs/demo/eval.json
```

同样的三步可以用一条命令跑完：`bash tools/train_min.sh`（Git Bash / WSL / Linux / macOS）。
脚本会自动把模型词表对齐到 tokenizer 的实际词表。

分片格式为 `{prefix}_{i:05d}.bin`（uint16，`TokenDataset` 用 `np.memmap` 读）。训练入口
是 `src/train/pretrain.py`；数据准备与评测由 `tools/prepare_corpus.py`、`tools/eval.py`
提供；`scripts/` 下的一次性实验脚本不在仓库。

## 三分钟复现（实测）

`bash tools/train_min.sh` 一次跑完「造 200 万 token → 训 20 步 → eval」。实测环境：
RTX 4060 Laptop 8GB / Python 3.13 / torch 2.6.0+cu124 / bf16 / 单卡。

| 项 | 值 |
| --- | --- |
| 参数量 | **556,032**（`preset=tiny`，d_model 128，2 层，词表 1,011） |
| 数据 | **2,000,000 token**（1.9M train / 0.1M val，词表 1,011 的 BPE） |
| 训练步数 | **20** 步 × 2,048 token = 40,960 token |
| 训练耗时 | **2.5 s**（16,462 token/s） |
| 峰值显存 | **67 MB**（reserved 104 MB） |
| loss | **6.9425 → 6.2853**（step 0→10），eval@10 = 6.2024，最终 eval 5.0225 |
| val 评测 | **loss 5.0240 / ppl 152.0**（20,480 token） |
| 端到端 | **24 s**（含训练 tokenizer 与写 200 万分片） |

这组数字证明的是**链路可用**，不是模型质量：20 步、0.56M 参数、几百字语料重复出的
200 万 token，只够看 loss 往下走。0.1B 那一组见上表。

## 评测

公开版的评测工具只做自回归评测：`tools/eval.py` 加载 checkpoint，在给定分片上算 eval loss
与 perplexity，输出 `{"loss": ..., "ppl": ..., "tokens": ...}`。

```bash
python tools/eval.py --checkpoint runs/demo/tiny_min.pt --data-dir data/demo \
    --prefix val --seq-len 256 --batch-size 8 --batches 10 --out runs/demo/eval.json
```

开发期还做过 LAMBADA 下游评测，回答的是「这个模型除了 loss 还会什么」：取 LAMBADA 测试集
5,153 条，用与本项目相同的分词器，在原生 checkpoint 上算目标词最后位置的 log-likelihood
并与其他候选比。结果对照 GPT-2（124M）为 **7.33% vs 27.00%**（McNemar p=1.1e-14，63 对 4）。
该评测脚本、`reports/` 与 `experiments/` 不随仓库公开：它们绑在一次性实验编排与 0.1B 权重
产物上，脱离内部目录无法复现，公开一个跑不出同样数字的脚本没有意义。

## 仓库里还有什么（未在快速开始里覆盖）

上面的链路只用到 `src/model`、`src/train`、`src/tokenizer` 与 `tools/`。除此之外还有
约 9,300 行（占 `src/` 的 44%）已经实现、可以直接用的能力，它们不在快速开始里：

| 模块 | 行数 | 做什么 | 入口 |
| --- | --- | --- | --- |
| `src/cli.py` | 593 | 统一命令行入口，49 个子命令 | `llm <子命令>` |
| `src/serve.py` | 295 | 纯标准库 `http.server` 的推理服务，不依赖 flask/fastapi | `llm serve` |
| `src/inference/spec_decode.py` | 672 | 推测解码：MTP 深度当自草稿，不需要单独训小模型 | `tests/test_spec_decode.py` |
| `src/posttrain/sft.py` | 1,252 | 监督微调 | `llm sft` |
| `src/posttrain/dpo.py` | 709 | 直接偏好优化 | `llm dpo` |
| `src/posttrain/rlvr.py` | 817 | 可验证奖励的拒绝采样微调 | `llm rlvr` |
| `src/posttrain/grpo.py` | 741 | 组相对策略优化 | `llm grpo` |
| `src/audit/gates.py` | 1,778 | 静默失效检测 gate 库：断言针对规格而非数值 | `tests/test_metric_gates.py` |
| `src/audit/injections.py` | 1,328 | 静默失效注入 / 变异测试，把「验证有效吗」变成检出率 | 依赖 `scripts/` |
| `src/agent/env.py` | 667 | 可验证环境 + Agent harness（工具调用、轨迹、self-judge 循环） | 依赖 `scripts/` |
| `src/train/scaling.py` | 477 | Scaling Law 拟合与外推验证 | 依赖 `scripts/` |

### `llm` 子命令的公开版可用性

49 个子命令里，`info`、`train`、`sft`、`dpo`、`rlvr`、`grpo`、`serve`、`fetch` 直接调用
本仓库的 `src/` 实现，装好依赖即可用（`fetch` 另需 `datasets` 与网络）。

其余子命令（`health`、`assets`、`clean`、`tokenize`、`generate`、`evaluate`、`gates`、
`audit` 等）**转调 `scripts/` 下的一次性实验脚本**。`scripts/` 与 `experiments/` 不随
仓库公开（原因见上文「评测」与下文「测试」），所以这些子命令在公开版会报「脚本不存在」。
这是有意裁剪的结果，不是缺陷：`src/` 侧的实现是完整的，把内部目录放回去就恢复。

`audit/` 的 gate 库有单元测试直接覆盖（`tests/test_metric_gates.py`、
`tests/test_aggregate_consistency.py`）；依赖 `scripts/` 的注入实验测试
（`tests/test_gates_round2_backfill.py`、`tests/test_injection_round2.py`）会被
`tests/conftest.py` 跳过。`agent/` 与 `train/scaling.py` 同理。

## 测试

原始完整仓库（含 `scripts/` 与训练产物）实测：**363 collected / 361 passed / 2 failed**。
两条红的如实说明：

1. `tests/test_chain_connectivity.py`——扫描「写死的 tokenizer/checkpoint 路径」时把展示
   素材目录里的**示例路径**当成失效常量，属误判。
2. `tests/test_mtp_cost_scaling.py::test_depth_cost_ratio_matches_one_over_l`——把 GPU
   计时比值硬断言在 `1/L ± 60%`，而 kernel 启动开销随配置漂移，部分配置下必然越界。

本公开精简版**实测 286 tests / 0 failed / 0 error**（Python 3.13 + pytest，约 150 秒）。

陌生人 clone 后能直接跑完，靠的是 `tests/conftest.py`：当 `scripts/` 或 `experiments/`
目录不存在时，它会在 collection 阶段忽略依赖它们的 7 个测试文件，并在 pytest 头部打印
被忽略的清单。这样不会被导入错误卡死；等你把内部目录放回来，忽略会自动失效。

## 许可

MIT，见 [LICENSE](LICENSE)。
