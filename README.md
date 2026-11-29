# llm-from-scratch

[![CI](https://github.com/zhangjingtong000/llm-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/zhangjingtong000/llm-from-scratch/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue.svg)](pyproject.toml)

从零实现一个大语言模型的全栈工程：字节级 BPE、LLaMA 风格 Transformer、手写 Triton
FlashAttention 前后向、预训练与后训练、纯标准库推理服务。面向想读懂每一层实现、并亲手把
loss 训下来的人。运行期只依赖 `torch` / `numpy` / `regex`，不引 `transformers` 与 `tokenizers`。

![架构图：数据层 → 模型层 → 训练层，Triton 内核与推理服务在侧，审计层贯穿全链](docs/architecture.png)

*图由 `tools/plot_architecture.py` 生成，改结构就改脚本。*

## 这是什么

一份能跑、能改、能验的 LLM 全栈实现：从一份纯文本语料开始，到可以对话的模型，每一环都能单独运行、单独验证。

- **覆盖全链**：分词 → 数据管线 → 模型与内核 → 预训练 → SFT / DPO / RLVR / GRPO →
  推理服务 → 推测解码，每一环都有可执行入口。
- **统一入口**：`llm` 提供 12 个子命令（`info` / `fetch` / `train` / `serve` / `sft` /
  `dpo` / `rlvr` / `grpo` / `audit` / `agent` / `scaling` / `records`）。
- **可验证**：370 条 `pytest` 用例；`llm audit` 用 22 个注入算子报出 gate 的检出率与假警报率。
- **真跑过**：单张 8GB RTX 4060 Laptop 上训完 0.1B（81.3M token），eval loss 5.93 → 3.63。
- **规模**：`src/` 21,271 行 / 40 个 Python 文件，`tests/` 8,165 行 / 29 个文件（`wc -l` 口径）。

## 快速开始

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
pip install -e .
llm                                   # 列出 12 个子命令
# data/ 不入库，仓库里没有 data/demo：先用自己的语料把它造出来
python tools/prepare_corpus.py --input corpus.txt --out-dir data/demo --prefix train \
    --tokenizer data/demo/tokenizer.json --vocab-size 2048 --target-tokens 2000000 \
    --val-ratio 0.05 --val-prefix val

# 训练侧的词表必须覆盖 tokenizer.json 的**实际**词表：
# --vocab-size 2048 只是 BPE 的目标上限，短语料达不到它（具体值取决于语料，
# 下面 tiny 实测列是 1,011）。写死 512 会让 embedding 小于数据里的最大
# token id，第一步就 IndexError。
VOCAB=$(python -c "import json; print(json.load(open('data/demo/tokenizer.json', encoding='utf-8'))['vocab_size'])")
echo "tokenizer 实际词表 = $VOCAB"
llm train --data-dir data/demo --preset tiny \
    --vocab-size "$VOCAB" --seq-len 64 --max-steps 2 --device cpu   # 两步 CPU 冒烟

bash tools/train_min.sh               # 或者一条命令：造 200 万 token → 训 20 步 → eval
```

核心依赖用上界区间（`torch>=2.6,<3`、`numpy>=2.2,<3`、`regex>=2026.5,<2027`），
不写死版本；`requirements-lock.txt` 是发布时实测通过的精确组合，需要逐位复现环境时用它。
上面的 `corpus.txt` 指你自己的语料文件（仓库不带语料），换成任意纯文本 / jsonl 即可。

`data/demo` 不在仓库里：`data/` 整体被 `.gitignore` 忽略，`git ls-files` 里没有任何 `data/` 文件，
所以凡是用到 `data/demo` 的示例都**先跑一次 `tools/prepare_corpus.py`**（`--input` 换成自己的纯文本 / jsonl）。

`train_min.sh` 一次跑完「造数据 → 训练 → 评测」，产物在 `data/tiny_min/` 与 `runs/tiny_min/`。
Windows 上 `python3` 若指向 Microsoft Store 占位符，改用 `PYTHON=python bash tools/train_min.sh`。

训练自己的语料：把上面 `prepare_corpus.py` 的 `--input` 指向自己的语料，
`--out-dir` / `--prefix` 换成想放的目录与分片前缀即可。

Triton 是可选依赖：Linux / macOS 用 `pip install triton==3.2.0`，Windows 用
`pip install "triton-windows==3.2.0.post21" --no-deps`（必须带 `--no-deps`）。不装时
`Attention.forward` 自动退回手写 PyTorch 路径，数值等价，只是没有 kernel 的显存与速度优势。

## 功能

| 能力 | 说明 | 状态 |
| --- | --- | --- |
| 分词器 | 574 行纯 Python 字节级 BPE，train / encode / decode，merge 序列可复现 | 已实现 |
| 模型架构 | MHA / GQA / MQA / MLA，FFN / MoE，MTP 预测头，RMSNorm / LayerNorm，RoPE / ALiBi / SwiGLU | 已实现 |
| Triton 内核 | 5 个 `@triton.jit`：naive / tiled / FA2 前向 + 两个反向，显存 `O(T)` | 已实现，需 triton |
| 预训练 | AdamW、warmup + cosine、梯度累积与裁剪、梯度检查点、断点续训 | 已实现 |
| 后训练 | SFT / DPO / RLVR / GRPO，共用同一套 checkpoint | 已实现 |
| 推理与服务 | 标准库 `http.server`，健康检查与延迟统计；MTP 当自草稿的推测解码 | 已实现 |
| 数据管线 | fetch → clean → dedup(minhash) → quality → contamination，产物为 uint16 分片 | 已实现 |
| 静默失效审计 | 25 条 gate（G0–G5 六层）+ 22 个注入算子，报检出率 / 假警报率 / 唯一捕获数 | 已实现 |
| 可验证 Agent | 多步算术、状态追踪、字符串操作等可自动判定的任务，含轨迹与 self-judge | 已实现 |
| Scaling Law | 拟合、外推验证与最优算力分配 | 已实现 |
| LAMBADA 评测 | 一次性实验编排，绑在未公开的权重与 tokenizer 上 | 未提供 |
| 预训练权重 | 0.1B 的 208 MB checkpoint | 未提供 |

## 实测（单卡 RTX 4060 Laptop 8GB）

| 项 | 0.1B 预训练 | tiny 冒烟 |
| --- | --- | --- |
| 参数量 | **109,529,856** | **556,032**（d_model 128，2 层，词表 1,011） |
| 训练 token | 81,281,024 | 40,960 |
| 步数 | 4,961 | 20 |
| 耗时 | 277.4 分钟 | 约 2 秒 |
| 峰值显存 | 2,674 MB | 67 MB |
| eval loss | 5.9321 → 3.6304 | 5.0240（ppl 152.02） |

tiny 那一列的词表 **1,011** 是示例语料跑出的**实际**大小：`--vocab-size 2048`
是 BPE 的目标上限，几百字的演示语料达不到它。训练时必须读 `tokenizer.json`
里的实际值（上面的 `VOCAB=` 与 `tools/train_min.sh` 就是这么做的），
把模型词表写死成 512 会小于数据里的 token id，直接崩。

![loss 曲线：tiny 模型跑 300 步的 train / eval loss](docs/loss_curve.png)

这张图要配着读：语料只有几百字，被 `--target-tokens` 重复补齐到 200 万 token，val 分片
也来自同一份语料，所以 train 与 eval 一起趋近 0。它证明的是链路能跑、记忆在发生，不是
泛化；泛化看上面 0.1B 那一列。

## 设计要点

**前向不走 SDPA，为了反向可举证。** SDPA 把「表示怎么算」与「反向怎么算」打包成黑盒，
而项目要验的正是黑盒挡住的部分：反向里每个梯度张量的形状、来源与数值。tiled kernel 用
online softmax 只输出 `O` 与 `LSE`，反向按论文 Algorithm 4 在块内重算 `P`，SDPA 仅作
数值对照基准。推导见 [docs/design-notes.md](docs/design-notes.md#1-前向不走-fscaled_dot_product_attention)。

**特殊 token 只有一个真相源。** 7 个特殊 token 全部定义在 `src/paths.py` 的
`SPECIAL_TOKENS`，预训练数据只取前 4 个，避免在词表里留下永远用不到的 ID、与 SFT 侧编号
错位。这类错位不会让训练崩，只会让模型学到错的边界，所以必须靠结构而不是纪律来保证。

**两条注意力路径必须证明「真的走到」。** `tests/test_triton_attention_wiring.py` 除了比对
输出与梯度，还断言 `Attention.last_used_triton` 被置位。只断言「两边数值相等」会漏掉
分支没走、两边其实是同一条路径的情况。

**审计层贯穿全链。** 25 条 gate 断言针对规格而非数值，22 个注入算子把「验证有效吗」变成
检出率与假警报率。两者必须成对读：一个对所有输入都报警的 gate 检出率 100%，价值是 0。

## 已知边界

- 不含预训练权重：208 MB checkpoint 不入库，需自行训练（冒烟脚本十几秒）。
- 评测只有自回归口径（loss / perplexity）；LAMBADA 上对 GPT-2 的 7.33% 对 27.00% 来自
  未公开的一次性编排，复现不出。
- 22 个注入多数在数据层 / 对象层，不是端到端训练级，验证的是 gate 判别力而非系统鲁棒性。
- 0.1B 数字来自单卡 8GB，换硬件后吞吐类指标不可直接比较，loss 类可比。
- Triton 需自行安装，Windows 没有官方发行版，须按上面的命令带 `--no-deps`。

## 目录结构

```
.
├── src/
│   ├── model/transformer.py    模型主体：注意力变体、MoE、MTP、RMSNorm / RoPE
│   ├── kernels/attention.py    5 个 Triton kernel 与 autograd 封装
│   ├── tokenizer/bpe.py        字节级 BPE（train / encode / decode）
│   ├── data/                   清洗、去重、质量过滤、污染检测、memmap 数据集
│   ├── train/                  预训练循环、checkpoint、并行、Scaling Law
│   ├── posttrain/              SFT / DPO / RLVR / GRPO
│   ├── audit/                  25 条 gate 与 22 个注入算子
│   ├── agent/                  可验证环境与 Agent harness
│   ├── inference/              推测解码
│   ├── cli.py                  `llm` 入口，12 个子命令
│   ├── serve.py                标准库 HTTP 推理服务
│   └── paths.py                路径与特殊 token 的单一真相源
├── tools/                      prepare_corpus / eval / 画图脚本 / train_min.sh
├── configs/                    实际跑过的预训练配置（0.1B、MTP）
├── tests/                      370 条用例
├── docs/                       架构图、loss 曲线、设计说明
└── .github/workflows/ci.yml    CI：Python 3.11 与 3.13 各跑一遍
```

`runs/`、`data/`、`experiments/`、`checkpoints/` 是本地运行时产物，不入库。

设计取舍、安装细节、测试跳过机制与数字口径都在
[docs/design-notes.md](docs/design-notes.md)。

MIT，见 [LICENSE](LICENSE)。
