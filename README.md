# llm-from-scratch

[![CI](https://github.com/zhangjingtong000/llm-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/zhangjingtong000/llm-from-scratch/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue.svg)](pyproject.toml)

## TL;DR

- **是什么**：从零实现 LLM 全栈——byte-level BPE、LLaMA 风格 Transformer（MHA/GQA/MQA/MLA、MoE、MTP）、**手写的 Triton FlashAttention 前后向**、预训练 + SFT/DPO/RLVR/GRPO、纯标准库推理服务。
- **不依赖什么**：不用 `transformers`，不用 `tokenizers`；核心运行期 import 只有 `torch` / `numpy` / `regex`。
- **怎么跑**：`pip install -r requirements.txt && pip install -e .`，然后 `llm` 列出全部命令；三步冒烟（造数据 → 训 20 步 → 评测）见[快速开始](#快速开始)。
- **验证过什么**：0.1B / 81.3M token 在单张 8GB RTX 4060 上训完，eval loss 5.93 → 3.63；公开版 **365 个测试全过**。
- **注意**：仓库**不含预训练权重**；`configs/` 里是开发期**真实跑过**的配置，指向的语料/tokenizer 未随仓库发布，需自备。

## 目录

- [三个技术判断](#三个技术判断)
- [支持的变体](#支持的变体)
- [预训练实测](#预训练实测01b单卡-rtx-4060-laptop-8gb)
- [安装](#安装)
- [快速开始](#快速开始)
- [仓库里还有什么](#仓库里还有什么)
- [测试](#测试)（跑全量需要 triton）
- [已知限制](#已知限制)

从零实现一个 Transformer 语言模型：byte-level BPE 分词器、LLaMA 风格架构、手写 Triton
FlashAttention（`src/kernels/attention.py` 里 5 个 `@triton.jit` kernel：naive / tiled /
FA2 三种前向，加两个反向 kernel；模型侧在 `Attention.forward` 里按序列长度切分支，
`seq_len >= triton_min_seq_len`（默认 1024）时走 tiled kernel，否则走手写的 PyTorch
路径）、预训练与后训练循环、一个纯标准库的推理服务，以及一套把「验证有效吗」变成
数字的注入实验。不依赖 `transformers`，也不依赖 `tokenizers`——核心运行期 import
只有 `torch` / `numpy` / `regex`。`datasets`（数据下载）、`triton`（kernel）、
`scipy`（配对检验的 p 值）都是**可选**依赖，不装也能跑，只是对应能力降级。

`src/` 21,172 行 / 40 个 Python 文件，`tests/` 9,380 行 / 36 个文件（`wc -l` 口径）。

![架构图](docs/architecture.png)

---

## 三个技术判断

### 1. 为什么拒绝 `F.scaled_dot_product_attention`

前向不走 SDPA。SDPA 把「表示怎么算」和「反向怎么算」打包成黑盒，而这个项目要的正是
黑盒挡住的部分——反向里每个梯度张量的形状、来源与数值都要能被单独验证，否则
「我实现了 FlashAttention 反向」无法举证。SDPA 在这里只有一个身份：**数值对照基准**
（`sdpa_reference`，测试里用来比对 ULP），前向永不调用它。

**一处必须说清的措辞**：Triton 路径的 softmax 是 kernel 内手写的 online softmax
（running max `m` + running sum `l`）；但 PyTorch 回退路径只对手写矩阵乘，
softmax 用的是 `F.softmax`（`transformer.py:983`、`:1254`、`:1401`）。
所以准确说法是「**不走 SDPA**」，而不是「每个 softmax 都手写」。

### 2. FlashAttention 反向：dk/dv/dq 的推导与封装

tiled kernel 前向用 online softmax 维护 running max `m` 与 running sum `l`，只输出 `O`
与 `LSE`，不落地 `T×T` 的注意力矩阵。反向按论文 Algorithm 4 在块内**重算** `P`：

- `dV = Pᵀ·dO`；`dP = dO·Vᵀ`，`D = rowsum(dO ∘ O)`
- `dS = P ∘ (dP − D)`，再乘 `1/√d` 缩放
- `dQ = dS·K`，`dK = dSᵀ·Q`

`D` 只依赖 `O` 与 `dO`，`P` 只依赖 `LSE` 与 `QKᵀ`，所以显存是 `O(T)` 而非 `O(T²)`。
封装用 `torch.autograd.Function`：`forward` 存 `LSE` 供 `backward` 重算 `P`，`backward`
返回 `(dq, dk, dv)`。梯度因此天然接进 autograd 图。两条路径的输出与梯度一致性由
`tests/test_triton_attention_wiring.py` 守着——它同时断言分支**真的**被走到
（`Attention.last_used_triton`），而不只是「两边输出碰巧相等」。

### 3. BPE 为什么不引 `tokenizers`

574 行纯 Python 实现完整 train / encode / decode：UTF-8 bytes → 0..255 初始字母表 →
反复合并最高频相邻 pair → 编码按学到的 merge 表贪心合并。预切分用 GPT-2 正则，靠
`regex` 库支持 `\p{L}`（标准库 `re` 会抛 bad escape）——这是 `regex` 成为硬依赖的唯一
原因。拒绝 Rust 实现是为了三件只有自己写才拿得到的东西：训练可复现（同种子同语料同
merge 序列）、过程可观测（每轮 merge 频次与压缩率）、特殊 token 可控。

「特殊 token 可控」的具体含义：特殊 token 只有一个真相源——`src/paths.py` 的
`SPECIAL_TOKENS`，共 **7 个**：`<|pad|>`、`<|bos|>`、`<|eos|>`、`<|unk|>`（id 0..3）
加上 SFT 用的 `<|user|>`、`<|assistant|>`、`<|system|>`（id 4..6）。
`tools/prepare_corpus.py` 只取**前 4 个**（预训练语料里没有对话角色标记；多写 3 个
会在词表里留下永远用不到的 id，还会与 SFT 侧的编号错位）。`BPETokenizer` 自身默认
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

## 安装

```bash
# 1) 装依赖。torch 走 PyTorch 官方索引——`2.6.0+cu124` 在默认 PyPI 上不存在，
#    直接 `pip install -r requirements.txt` 会报
#    "No matching distribution found for torch==2.6.0+cu124"。
pip install -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu124

# 2) 装本仓库（editable，之后可以直接用 `llm` 命令）
pip install -e .

# 3) Triton kernel（可选）。Windows 官方没有发行版，必须用第三方轮子且加 --no-deps：
pip install "triton-windows==3.2.0.post21" --no-deps
#    Linux/macOS：pip install triton==3.2.0
```

**为什么 `triton-windows` 没写进 `requirements.txt`**：它必须带 `--no-deps` 安装
（依赖声明会拉官方 triton 或降级 torch），而 `pip install -r` 没法对单行加参数。
写进去就会把好不容易配好的环境弄坏，所以只在文档里单独给命令。

不装 Triton 也能跑：`Attention.forward` 会自动退回手写 PyTorch 路径（数值等价，
只是没有 kernel 的显存/速度优势），模型本身在 CPU 上也能前向。

### 可选依赖（extras）

`pyproject.toml` 里除了核心依赖，其余能力都做成了 extra，按需安装：

| extra | 内容 | 不装时 |
| --- | --- | --- |
| `kernel` | `triton-windows`（仅 Windows；Linux/macOS 用 `pip install triton==3.2.0`） | Triton kernel 路径不可用，退回 PyTorch |
| `data` | `datasets` | `llm fetch`（下载原始语料）不可用 |
| `stats` | `scipy` | `run_capability_curve.py` 的配对检验只报 delta 与 CI，p 值报 `nan` |
| `viz` | `matplotlib` | `tools/plot_runs.py` / `plot_architecture.py` 不可用 |
| `dev` | `pytest` / `ruff` / `mypy` | 跑不了测试与静态检查 |

```bash
pip install -e ".[stats]"        # 例如只想补上配对检验的 p 值
```

`requests` **不在**任何依赖清单里：全仓没有 `import requests`（HTTP 服务用标准库
`http.server`，数据下载走 `datasets`）。声明了却不用会让读者多装一个包。

### Windows 上中文输出乱码

PowerShell 管道的默认编码是系统代码页（简体中文为 cp936），而 Python 3.13 的
stdout 是 UTF-8，两者不一致时中文会变成乱码或直接抛 `UnicodeDecodeError`。
在命令前设一次环境变量即可：

```powershell
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
```

或者在「设置 → 时间和语言 → 语言和区域 → 管理语言设置 → 更改系统区域设置」里
勾选「Beta：使用 Unicode UTF-8 提供全球语言支持」。

## 快速开始

```bash
llm                                  # 列出全部子命令
llm info                             # 环境 / 数据 / 模型 / 实验记录体检
llm fetch --help                     # 数据下载（需要 datasets 与网络）
llm train --help                     # 预训练
llm serve --help                     # HTTP 推理服务
llm audit                            # 静默失效注入实验
llm agent --tasks 2                  # 可验证任务套件（dry-run，不碰模型）
llm scaling --demo                   # Scaling Law 拟合器校准（合成数据）
```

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
    --grad-accum 1 --lr 3e-3 --dtype bf16 --out-dir runs/demo --run-name tiny_min

# 3) 在 val 分片上算 eval loss 与 perplexity
python tools/eval.py --checkpoint runs/demo/tiny_min.pt --data-dir data/demo \
    --prefix val --seq-len 256 --batch-size 8 --batches 10 --out runs/demo/eval.json
```

同样的三步可以用一条命令跑完：`bash tools/train_min.sh`（Git Bash / WSL / Linux / macOS）。
脚本会自己探测 `python3` / `python`（WSL 上通常只有前者），并把模型词表对齐到
tokenizer 的实际词表。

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

## loss 曲线

![loss 曲线](docs/loss_curve.png)

同一套脚本跑 300 步（`STEPS=300`，13.6 s）。**这张图要配着读**：语料只有几百字，
被 `--target-tokens` 重复补齐到 200 万 token，val 分片也从同一份语料切出，
所以 train 与 eval 一起趋近 0——那证明的是**链路能跑、记忆在发生**，不是泛化。
真正的泛化数字是上面 0.1B 那张表（81.3M token、独立验证集）。

图由 `python tools/plot_runs.py --run runs/tiny300/tiny300_result.json` 生成；
架构图由 `python tools/plot_architecture.py` 生成。两张图都是代码画的，
改结构就改脚本，图跟着变。

## 评测

`tools/eval.py` 加载 checkpoint，在给定分片上算 eval loss 与 perplexity，输出
`{"loss": ..., "ppl": ..., "tokens": ...}`。token 数是**实际参与 loss 的 token 数**
（batches × batch_size × seq_len），因此不同 batch/seq 配置下的 loss 可直接比较。

```bash
python tools/eval.py --checkpoint runs/demo/tiny_min.pt --data-dir data/demo \
    --prefix val --seq-len 256 --batch-size 8 --batches 10 --out runs/demo/eval.json
```

开发期还做过 LAMBADA 下游评测：取测试集 5,153 条，用同一分词器算目标词最后位置的
log-likelihood 并与其他候选比，结果对照 GPT-2（124M）为 **7.33% vs 27.00%**
（McNemar p=1.1e-14，63 对 4）。该评测脚本绑在一次性实验编排与 0.1B 权重产物上，
不随仓库公开——公开一个跑不出同样数字的脚本没有意义。

## 仓库里还有什么

上面快速开始只用到 `src/model`、`src/train`、`src/tokenizer` 与 `tools/`。其余能力
全部有入口，可以按下面的命令直接跑：

| 模块 | 行数 | 做什么 | 入口 |
| --- | --- | --- | --- |
| `src/cli.py` | 323 | 统一命令行入口，12 个子命令 | `llm` |
| `src/serve.py` | 295 | 纯标准库 `http.server` 的推理服务，不依赖 flask/fastapi | `llm serve` |
| `src/inference/spec_decode.py` | 672 | 推测解码：MTP 深度当自草稿，不需要单独训小模型 | `tests/test_spec_decode.py` |
| `src/posttrain/sft.py` | 1,252 | 监督微调 | `llm sft` |
| `src/posttrain/dpo.py` | 709 | 直接偏好优化 | `llm dpo` |
| `src/posttrain/rlvr.py` | 817 | 可验证奖励的拒绝采样微调 | `llm rlvr` |
| `src/posttrain/grpo.py` | 741 | 组相对策略优化 | `llm grpo` |
| `src/audit/gates.py` | 1,778 | 静默失效检测 gate 库：断言针对规格而非数值 | `tests/test_metric_gates.py` |
| `src/audit/injections.py` | 1,328 | 静默失效注入 / 变异测试，把「验证有效吗」变成检出率 | `llm audit` |
| `src/agent/env.py` | 667 | 可验证环境 + Agent harness（工具调用、轨迹、self-judge 循环） | `llm agent` |
| `src/train/scaling.py` | 477 | Scaling Law 拟合与外推验证 | `llm scaling` |

### `llm audit`：把「验证有效吗」变成数字

`src/audit/gates.py` 是 25 条可执行断言（分 G0–G5 六层），`src/audit/injections.py`
是 22 个注入算子。`llm audit` 对每个注入跑两遍——一遍在正确实现上（假警报率），
一遍在注入后的实现上（检出率），并报「唯一捕获数」：哪条 gate 去掉就会漏检。

```bash
llm audit                              # 全部注入，结果写 runs/audit.json
llm audit --only I1,I4,I5,I9           # 只跑指定注入
llm audit --report runs/audit_report.md
```

检出率与假警报率必须**成对**读：一个对所有输入都报警的 gate 检出率是 100%，价值是 0。

### `llm agent`：可验证环境 + harness

任务是可自动判定的（多步算术、状态追踪、字符串操作），所以成功率不依赖人工或
judge 模型。不给 `--checkpoint` 时是 dry-run，只打印任务套件：

```bash
llm agent --tasks 2
llm agent --checkpoint runs/tiny_min/tiny_min.pt \
          --tokenizer data/tiny_min/tokenizer.json --limit 5 --judge
```

`--judge` 打开 self-judge：模型每步自评是否该提交答案，然后与环境的客观判定对照，
量化「judge 说完成时是否真的完成了」。注意预训练 tokenizer 只有 4 个特殊 token，
没有 `<|system|>` 等角色标记——harness 会检测到这一点并退化为纯文本拼接，
输出会变差，但接线仍跑得通（角色标记属于 SFT 阶段）。

### `llm scaling`：拟合器本身的校准

`--demo` 用已知参数的合成数据跑一遍拟合，看能不能把参数回收出来：

```bash
llm scaling --demo                    # 真值 E=1.69 alpha=0.34，回收 0.331
llm scaling --points runs/scaling_points.json --compute-budget 1e19
```

真实数据点由 `train_scaling_point` 产出，格式是
`{"points": [{"name", "n_params", "n_tokens", "final_loss"}, ...]}`。

## 测试

```bash
python -m pytest -q
```

**跑全量测试需要 triton**（见上面「安装」第 3 步）。不装 triton 时
`tests/test_attention_kernels.py`（9 条）与 `tests/test_triton_env.py`（3 条）
会被 **skipped**——两个文件都在**导入 `kernels.attention` 之前**用
`pytest.importorskip("triton")` 跳过，所以不会在收集阶段崩掉整个套件；
同样这两个文件在没有 CUDA 时也会 skip（有 triton 但只有 CPU 版 torch 的情况）。

> 这条以前是错的：最初两个文件在模块顶层直接 `import triton`，缺 triton 的机器
> 在 **collection 阶段**直接 `ModuleNotFoundError`，CI 两个 job 全红。现在的跳过
> 显式且可见（`pytest -q` 报 `2 skipped`，`-rs` 给出原因）。

本公开版在本机（Python 3.13 + triton 3.2.0 + RTX 4060）实测
**365 tests / 0 failed / 0 error**。CI 在 Python 3.11 与 3.13 上各跑一遍
（`.github/workflows/ci.yml`）——CI runner 上没有 triton，那两个文件在 CI 上是
skip，其余用例必须全过。

### 被跳过的测试会明确打印出来

`tests/conftest.py` 在 `scripts/`（一次性实验脚本）或
`experiments/tokenizers/vocab-32k.json`（开发期 tokenizer）不存在时，会忽略 7 个
依赖它们的测试文件。**跳过不是静默的**：清单在测试结束后打印（`pytest_terminal_summary`），
因为 `-q` 会压掉头部输出，只有末尾这段是靠得住的：

```
------------------- 跳过的测试文件（可选目录缺失） -------------------
公开版裁剪：已跳过依赖可选目录的 7 个测试文件（test_chain_connectivity.py, ...）
```

判定条件是**具体产物文件**是否存在，不是 `experiments/` 目录：`ExperimentStore`
会 `mkdir` 建出该目录，若按目录判断，「跑过一次 `llm info`」就会让跳过静默失效。

被忽略的 7 个文件各自依赖什么：

| 测试文件 | 依赖 | 为什么必须跳过 |
| --- | --- | --- |
| `test_chain_connectivity.py` | `scripts/` + 训练产物 | 端到端跑「checkpoint → 生成」，并扫描脚本里的路径常量 |
| `test_mutation_harness.py` | `scripts/` | 测的是变异测试脚本自身的失效模式（`git checkout` 恢复会抹掉未提交改动） |
| `test_orphan_check_wiring.py` | `scripts/` | 验证孤立检查是否被接进验收链，检查对象是 `scripts/` 里的脚本 |
| `test_injection_round2.py` | `scripts/` | 盲测第二轮（I15–I22）的注入执行与报告读取走内部脚本 |
| `test_paired_test.py` | `scripts/` | 配对检验的实现在内部脚本，`src/` 侧没有对应模块 |
| `test_scripts_utils.py` | `scripts/` | 被它测的共享工具（`live_output`、`artifact_guard`）只存在于 `scripts/` |
| `test_target_shift.py` | `experiments/tokenizers/vocab-32k.json` | 用开发期 tokenizer 复现「targets 未右移」的失效 |

把目录放回来，忽略会自动失效——不需要改任何配置。

### 覆盖范围

模型/内核/数据/审计是大头：`test_moe.py`（36）、`test_transformer.py`（16）、
`test_attention_kernels.py`（9）、`test_mla.py`（14）、`test_qk_norm.py`、
`test_mtp*.py`、`test_dedup.py`（11）、`test_clean.py`（15）、
`test_gates_round2_backfill.py`（54）。

公开版补齐了此前没有直接单测的**八个**模块：`test_config.py`（14，覆盖覆盖项拒绝、
配置指纹、语义校验）、`test_pretrain.py`（11，学习率三种调度 + 优化器参数分组 +
`--config` 回填映射）、`test_checkpoint.py`（8，保存/加载往返、RNG 状态、词表不一致必须报错）、
`test_parallel.py`（9，ZeRO 四个 stage 的分片账）、`test_experiment.py`（10，
实验库读写与 tag 过滤）、`test_serve.py`（7，真实 HTTP 端口上的路由与状态码）、
`test_posttrain_objectives.py`（6，DPO 的 log-prob 错位对齐 / 空 mask，GRPO 的组内
优势与 clipped 损失 + k3 KL 在 π_θ=π_ref 时为 0）。

后训练那两个模块此前是**零直接测试**：README 把它们列为核心能力，但损失函数写错
（错位一格、mask 对不齐、优势没标准化）不会让训练崩，只会让偏好学错——典型的
静默失效。新测试只断言不变量（形状、有限性、与手算对照），不启动训练。

写这些测试时抓到两个真 bug，已一并修掉：

1. `ExperimentStore._update_index` 没把 `tags` 写进索引，而 `list(tag=...)` 只读索引
   ⇒ `--tag` 过滤**永远返回空**（不报错，只是查不到）。旧索引现在回退读文件。
2. `run_injection_experiment.py` 在 `--no-record` 且不给 `--report` 时引用未绑定的
   `md_path`，默认路径必然 `NameError`。

## 已知限制

- **不含预训练权重**：208 MB 的 checkpoint 不入库，需自行训练（最快 24 秒）。
- **`src/run_capability_curve.py` 仍无公开入口**：它依赖开发期 tokenizer
  `experiments/tokenizers/vocab-32k.json` 与真实语料探针，脱离那次实验无法复现，
  因此只保留实现与说明，不作为 `llm` 子命令列出。
- **22 个注入多数是数据层/对象层的**，不是端到端训练级（成本原因）。它们验证 gate 的
  判别力，不能替代训练级注入；`I6` 更是构造的计数变化量，而非端到端跑坏 BPE。
- **评测只有自回归口径**（loss / perplexity）。LAMBADA 那组数字来自未公开的一次性编排。
- **0.1B 的数字来自单卡 8GB**，换硬件后吞吐类指标不可直接比较，loss 类可比。

## 许可

MIT，见 [LICENSE](LICENSE)。
