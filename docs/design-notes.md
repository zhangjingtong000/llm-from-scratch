# 设计说明

README 只保留结论，推导与取舍记录在这里。

## 1. 前向不走 `F.scaled_dot_product_attention`

SDPA 把「表示怎么算」和「反向怎么算」打包成一个黑盒，而这个项目要的正是黑盒挡住的部分：
反向里每个梯度张量的形状、来源与数值都要能被单独验证，否则「实现了 FlashAttention 反向」
无法举证。SDPA 在本仓库只有一个身份——数值对照基准（`sdpa_reference`，测试里用来比对
ULP），前向永不调用它。

一处必须说清的措辞：Triton 路径的 softmax 是 kernel 内手写的 online softmax（running max
`m` + running sum `l`）；PyTorch 回退路径只对手写矩阵乘，softmax 用 `F.softmax`。所以准确
说法是「不走 SDPA」，而不是「每个 softmax 都手写」。

## 2. FlashAttention 反向的推导

tiled kernel 前向用 online softmax 维护 running max `m` 与 running sum `l`，只输出 `O` 与
`LSE`，不落地 `T×T` 的注意力矩阵。反向按论文 Algorithm 4 在块内重算 `P`：

- `dV = Pᵀ·dO`；`dP = dO·Vᵀ`，`D = rowsum(dO ∘ O)`
- `dS = P ∘ (dP − D)`，再乘 `1/√d` 缩放
- `dQ = dS·K`，`dK = dSᵀ·Q`

`D` 只依赖 `O` 与 `dO`，`P` 只依赖 `LSE` 与 `QKᵀ`，因此显存是 `O(T)` 而非 `O(T²)`。
封装用 `torch.autograd.Function`：`forward` 存 `LSE` 供 `backward` 重算 `P`，`backward`
返回 `(dq, dk, dv)`，梯度天然接进 autograd 图。

两条路径的输出与梯度一致性由 `tests/test_triton_attention_wiring.py` 守着。它同时断言分支
真的被走到（`Attention.last_used_triton`），而不只是「两边输出碰巧相等」。

模型侧在 `Attention.forward` 里按序列长度切分支：`seq_len >= triton_min_seq_len`
（默认 1024）走 tiled kernel，否则走手写 PyTorch 路径。

## 3. BPE 不引 `tokenizers`

574 行纯 Python 实现完整 train / encode / decode：UTF-8 bytes → 0..255 初始字母表 → 反复
合并最高频相邻 pair → 编码按学到的 merge 表贪心合并。预切分用 GPT-2 正则，靠 `regex` 库
支持 `\p{L}`（标准库 `re` 会抛 bad escape）——这是 `regex` 成为硬依赖的唯一原因。

不用 Rust 实现的理由只有三个，且都只有自己写才拿得到：训练可复现（同种子同语料得到同
merge 序列）、过程可观测（每轮 merge 频次与压缩率）、特殊 token 可控。

特殊 token 只有一个真相源：`src/paths.py` 的 `SPECIAL_TOKENS`，共 7 个——`<|pad|>`、
`<|bos|>`、`<|eos|>`、`<|unk|>`（ID 0..3）加 SFT 用的 `<|user|>`、`<|assistant|>`、
`<|system|>`（ID 4..6）。`tools/prepare_corpus.py` 只取前 4 个：预训练语料里没有对话角色
标记，多写 3 个会在词表里留下永远用不到的 ID，并与 SFT 侧的编号错位。`BPETokenizer` 自身
默认不带任何特殊 token（`special_tokens=[]`），由调用方决定。特殊 token 从 ID 0 开始编号、
字节值整体后移 `len(special_tokens)`，所以词表大小下限是 `len(special_tokens) + 257`。

## 4. 安装细节

torch 走 PyTorch 官方索引：`2.6.0+cu124` 在默认 PyPI 上不存在，直接
`pip install -r requirements.txt` 会报 `No matching distribution found`。所以安装命令要带：

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
```

`triton-windows` 没有写进 `requirements.txt`：它必须带 `--no-deps` 安装（依赖声明会拉官方
triton 或降级 torch），而 `pip install -r` 没法对单行加参数。写进去会把配好的环境弄坏，
所以只在文档里单独给命令。Linux / macOS 直接用 `pip install triton==3.2.0`。

不装 Triton 也能跑：`Attention.forward` 自动退回手写 PyTorch 路径（数值等价，只是没有
kernel 的显存与速度优势），模型在 CPU 上也能前向。

### 可选依赖

`pyproject.toml` 里除核心依赖外，其余能力都做成 extra：

| extra | 内容 | 不装时 |
| --- | --- | --- |
| `kernel` | `triton-windows`（仅 Windows；Linux/macOS 用 `pip install triton==3.2.0`） | Triton kernel 路径不可用，退回 PyTorch |
| `data` | `datasets` | `llm fetch`（下载原始语料）不可用 |
| `stats` | `scipy` | `run_capability_curve.py` 的配对检验只报 delta 与 CI，p 值报 `nan` |
| `viz` | `matplotlib` | `tools/plot_runs.py`、`tools/plot_architecture.py` 不可用 |
| `dev` | `pytest` / `ruff` / `mypy` | 跑不了测试与静态检查 |

`requests` 不在任何依赖清单里：全仓没有 `import requests`（HTTP 服务用标准库
`http.server`，数据下载走 `datasets`）。

### Windows 上中文输出乱码

PowerShell 管道的默认编码是系统代码页（简体中文为 cp936），而 Python 3.13 的 stdout 是
UTF-8，两者不一致时中文会变成乱码或直接抛 `UnicodeDecodeError`。在命令前设一次即可：

```powershell
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
```

### Windows 上 `bash tools/train_min.sh` 找不到 python

脚本按 `python3` → `python` 顺序探测解释器。Windows 的 `python3` 常是 Microsoft Store 的
占位符，命中后只会打印一行提示。此时显式指定：

```bash
PYTHON=python bash tools/train_min.sh
```

## 5. 测试的跳过机制

跑全量测试需要 triton。不装 triton 时 `tests/test_attention_kernels.py`（9 条）与
`tests/test_triton_env.py`（3 条）会被 skipped——两个文件都在导入 `kernels.attention`
之前用 `pytest.importorskip("triton")` 跳过，不会在收集阶段崩掉整个套件；没有 CUDA 时
同样跳过。

除此之外 `tests/` 下的文件都随仓库发布、都参与默认收集。仓库里**不存在**
「提交了测试文件、但依赖的开发期目录没发布」这类死代码：早期有 7 个测试文件
依赖未发布的 `scripts/` 与 `experiments/tokenizers/vocab-32k.json`，已随该目录
一起删除，不再用 `conftest.py` 做条件忽略。

## 6. 数字口径

- 源码行数用 `wc -l` 口径（按换行符计），`src/` 21,271 行 / 40 个 Python 文件，
  `tests/` 8,165 行 / 29 个文件。
- 参数量由 `Transformer(...)` 的 `sum(p.numel() for p in m.parameters())` 实测：
  0.1B preset（vocab 32000）109,529,856；tiny preset（vocab 1011）556,032。
- 0.1B 训练数据（步数、token 数、耗时、峰值显存）记录在
  `configs/pretrain_0.1b.json` 的 `_measured` 字段。

## 7. 未随仓库发布的开发期一次性脚本

项目里有一些数字、诊断与对照来自**开发期的一次性脚本**：它们不随仓库发布，
所以不能当作可复现的实验证据。这里集中登记它们的出处与性质，代码注释里统一
指向本节，不再出现「未随仓库提供」这种无指向的悬空引用。

| 位置 | 结论（历史测量） | 脚本 | 性质 |
| --- | --- | --- | --- |
| `src/serve.py` | 7.9M 模型推理：no_grad 32.0 ms / inference_mode 27.7 ms / `torch.compile` 2.66 ms（12.0×），首次编译约 17 s，盈亏平衡约 579 次调用 | 推理基准脚本 | 单机单次测量，未发布 |
| `src/model/transformer.py` | bf16 下 `residual_dtype="fp32"` 与 `"compute"` 的差异 | 基准脚本 | 未发布 |
| `src/model/transformer.py` | 目标未右移时损失降到 0.000001、复制率 100% 的诊断 | 一次性诊断脚本 | 未发布 |
| `src/posttrain/sft.py` | Agent 格式 zero-shot/one-shot/two-shot 任务成功率 0/5，平均步数 6.4~8.0/8 | 格式诊断脚本 | 未发布 |
| `src/posttrain/sft.py`、`src/agent/env.py` | 只用 2 步数据训练：3 步任务成功率 13.3%、4 步 0% | 难度扫描脚本 | 未发布 |
| `src/audit/gates.py` | 评估集与训练集交集的 n-gram / hash 级复核（7.10% 逐字重复的索引级证据可复现） | overlap 检查脚本 | 未发布 |
| `src/audit/gates.py` | 一致率恒为 1 时 α 跨度 0.8557；「错过众数但分布接近」α 反超 12 倍（0.9764 vs 0.0790） | 检出率假说探针脚本 | 未发布 |
| `src/inference/spec_decode.py` | 深度 1 一致率 0.6549 / KL 0.1174，对照 0.2089 / 1.4865 | 训练与评测脚本 | 未发布 |

引用这些数字时请带上「未随仓库发布、单机单次」的限定；它们用于解释设计取舍，
不构成可复现的证据。可复现的结论一律由 `tests/` 与 `tools/` 下的代码守。

