# 从零实现 LLM：单卡 8GB 的完整预训练管线

> 在单张笔记本 RTX 4060（8GB）上，从零实现 Tokenizer、Transformer、Triton Attention kernel、
> 预训练数据管线、Scaling Law 拟合、后训练与 Agent Harness，
> 并对每一处设计决策做受控对照实验。

---

## 快速开始

```bash
# 0. 一条命令跑完全部自动检查（环境 / 配置 / 测试 / 一致性 / gate / 验收）
python scripts/ci_local.py
python scripts/ci_local.py --fast    # 跳过慢层

# 1. 验证环境
python tests/test_bpe.py
python tests/test_clean.py
python tests/test_dedup.py
python tests/test_transformer.py
python tests/test_triton_env.py

# 2. 查看实验库
python src/experiment.py --report summary
python src/experiment.py --report negative    # 负结果
python src/experiment.py --report cost        # 成本账
python src/experiment.py --report decisions   # 决策日志

# 3. 规模计数（唯一权威来源，报告一律引用它）
python scripts/count_project_assets.py

# 4. 静默失效：重建登记册 + 重跑注入实验
python scripts/build_silent_failure_register.py
python scripts/run_injection_experiment.py

# 5. 重新生成图表
python scripts/plot_capability_evolution.py
python scripts/plot_capability_matrix.py
python scripts/plot_arch_posttrain.py

# 6. 验证可复现性（逐条执行文档中的命令）
python scripts/verify_reproducibility.py
```

## 项目规模

| 指标 | 数值 |
| --- | --- |
| 实验记录 | **420 个** |
| **负结果** | **102 条** |
| **被推翻的假设** | **73 条** |
| 报告文档 | 10 份 + 91 份归档原件 |
| 图表 | 16 张 |
| 代码 | 370 个文件，**99,000 行** |
| 单元测试 | 363 项，全部通过 |
| CI | 11 层，全部通过 |

> 规模数字以 `scripts/count_project_assets.py` 为准；
> 计数器与手动统计的口径差异见 `reports/archive/计数口径说明.md`。

## 模块与实验分布

| 模块 | 实验数 |
| --- | --- |
| `pipeline` | 127 |
| `contamination` | 36 |
| `findings` | 36 |
| `architecture` | 34 |
| `memory-sweep` | 24 |
| `clean` | 17 |
| `silent-failure` | 17 |
| `posttrain` | 16 |
| `posttrain-rlvr` | 13 |
| `arch-ablation` | 12 |
| `pretrain` | 12 |
| `tokenize` | 11 |
| `scaling` | 8 |
| `engineering` | 8 |
| `dedup` | 7 |
| `kernel` | 7 |
| `posttrain-sft` | 6 |
| `posttrain-sft` | 6 |
| `engineering` | 6 |
| `findings-agent` | 4 |
| `findings-posttrain` | 4 |
| `pipeline` | 4 |
| `pretrain-eval` | 4 |
| `quality` | 4 |
| `agent` | 3 |
| `posttrain-dpo` | 3 |
| `bpb` | 3 |
| `acceptance` | 2 |
| `parallel` | 2 |

## 核心发现

### 1. Scaling Law 在本规模成立

| 参数 | 值 |
| --- | --- |
| E | 5.7104 |
| **α** | **0.2076** |
| **R²** | **0.998198** |
| **外推误差** | **0.71%** |

用 6 个数据点预测第 7 个，误差仅 0.71%。

### 2. 架构消融（12 变体，真实数据）

基线损失 **6.7228**（σ=0.0037）

| 变体 | Δloss | 效应量 |
| --- | --- | --- |
| norm-post | +1.4860 | 494.3 |
| pos-learned | +0.1930 | 6.3 |
| act-gelu | +0.0907 | 4.3 |
| pos-none | +0.0858 | 11.2 |
| act-relu | +0.0626 | 14.2 |
| attn-mqa | +0.0224 | 3.6 |
| bias-on | -0.0192 | 1.7 |
| norm-layernorm | +0.0154 | 1.0 |

效应量 = |Δ| / 合并标准差。>2 视为显著。

### 3. 三次结论反转

| 场景 | 原结论 | 修正后 |
| --- | --- | --- |
| 合成数据 vs 真实数据（架构） | pos-learned 最优 | **反而更差**（+0.1930） |
| 计时方法（kernel） | 交叉点 seq=128 | **seq=1024** |
| 基准路径（kernel） | GQA 加速 9.87× | **0.37×** |

### 4. 静默失效：登记册 + 注入实验（最重要）

**静默失效** = 形式合法、不抛异常、**指标反而更好看**的错误。
本项目共登记 23 例，全部在修复前处于「未检出」或「归因错误」。

| 项 | 数值 |
| --- | --- |
| 登记案例（静默失效） | **31** |
| 注入实验规模 | **10** 个注入 × 16 次 gate 检查 |
| 检出率 / 假警报率 | **100%** / **0%** |

几条代表性案例（完整表见登记册）：

| 症状 | 量化后果 |
| --- | --- |
| SFT 目标未右移一位 | loss 降到 1e-6，但模型完全不能生成 |
| judge 恒不报完成 | accuracy 100%，而 precision 的分母为 0 |
| 宽松 verifier | 包含匹配把 sort 从 0% 虚高到 67% |
| Scaling law 设计矩阵秩亏 | 返回不可辨识的点估计，**R² 反而更好看** |
| 评估集来源被训练集包含 | 7.10% 逐字重复；13-gram 覆盖 93.67%，同分布基线仅 30.03% |

**从十例清单到可测量的检测器**：把十个最严重的缺陷重新注入管线，用 17 条 gate 断言检查，**10/10 检出、0/16 假警报**，且每个 gate 都有非零判别力（用阴性对照验证过）。

详见 `reports/静默失效登记册.md`、`reports/静默失效注入实验.md`。

### 4b. bits-per-byte：唯一可跨 tokenizer 比较的指标

词表大小（`vocab=32000`）此前只由**压缩率 + embedding 参数量**选定，从未验证输出侧。原因是 `nats/token` 与 `ppl` 都随词表大小系统性漂移，**跨 tokenizer 不可比**。

改用 bpb（分母是 UTF-8 原始字节数，与分词无关）：

| 模型 | 词表 | bpb | ppl | bytes/token |
| --- | ---: | ---: | ---: | ---: |
| 0.1b | 32,000.0 | **1.5542** | 39.48 | 3.4122 |
| vb8k | 8,000.0 | **2.3652** | 101.95 | 2.8207 |
| vb16k | 16,000.0 | **2.3536** | 164.44 | 3.1278 |
| vb32k | 32,000.0 | **2.3251** | 244.50 | 3.4122 |
| vb50k | 50,000.0 | **2.3014** | 296.27 | 3.5678 |

一个被实验推翻的假设：bpb 对**分词粒度**并不不变（8k 与 32k 粒度下相差 39.1%）。正确表述是「跨**模型**可比」，前提是每个 checkpoint 配自己的 tokenizer——错配会造成 bpb 虚高 39.1%、ppl 虚高 69.5%，且不报任何错。

详见 `reports/bpb指标与词表对照.md`。

### 5. 能力边界的量化

在 109.5M 参数、1.22 亿 token 下：

| 任务难度 | exact_only | first_match（最优） |
| --- | --- | --- |
| L1 单字符复制 `Repeat: a` | **0.0%** | **0.0%** |
| L2 加零 `What is 3 + 0?` | **0.0%** | **14.6%** |
| L3 个位数加法 | **0.0%** | 8.3% |
| L4 两位数加法 | **0.0%** | 0.0% |

**结论**：模型不具备「精确输出指定内容」的能力。

反直觉发现：**复制任务比加法更难**——任务难度由该模式在预训练语料中的频率决定
（`Repeat:` 出现 0.009%，数字出现在 99.58% 的文档中）。

## 验收状态

| 状态 | 数量 |
| --- | --- |
| ✓ PASS | **41** |
| ~ PARTIAL | 0 |
| … PENDING | 0 |
| ✗ FAIL | **0** |

**加权完成度 100.0%**（共 41 项检查）

全部验收项通过。`0.1B` 训练已完整跑完：4,961 步 / 81,281,024 tokens / 最终评估损失 3.6304 / 峰值显存 2,674 MB / 耗时 277.4 分钟。

一键自查：

```bash
python scripts/acceptance_check.py
```

## 文档阅读顺序

### 入门（30 分钟）

1. **`reports/经验教训总纲.md`** —— **跨模块的可迁移经验（最推荐先读）**
2. `reports/项目进度.md` —— 全局总览
3. `reports/M6_ScalingLaw实验报告.md` —— 最硬的定量结果
4. `reports/度量陷阱系统分析.md` —— 9 个指标失效案例

### 完整阅读（按模块）

**M1 数据管线**

- `reports/M1_数据管线完整总结.md`
- `reports/M1_清洗对照实验报告.md`
- `reports/M1_去重对照实验报告.md`
- `reports/M1_污染检测报告.md`

**M4 预训练**

- `reports/M4_预训练报告.md`
- `reports/M4_训练吞吐衰减.md`
- `reports/M4_中间检查点能力演进.md`
- `reports/M4_训练有效性验证.md`

**M5 Kernel**

- `reports/M5_Triton_Kernel报告.md`

**M6 Scaling**

- `reports/M6_ScalingLaw实验报告.md`

**M7 后训练**

- `reports/M7_总报告.md`
- `reports/M7_RLVR完整实验报告.md`
- `reports/小模型能力边界完整量化.md`

**M8 Agent**

- `reports/M8_AgentHarness报告.md`

**静默失效方法**

- `reports/静默失效登记册.md`
- `reports/静默失效注入实验.md`
- `reports/bpb指标与词表对照.md`
- `reports/计数口径说明.md`

**缺口排查与论文素材**

- `reports/缺口与风险清单.md`
- `reports/文档覆盖排查.md`
- `reports/论文素材_方法论与过程.md`
- `reports/决策日志汇总.md`
- `reports/实验记录总索引.md`
- `reports/规模与能力.md`
- `reports/连续指标与一次混淆暴露.md`
- `reports/三条通用检查规则.md`
- `reports/夜间工作记录_0929.md`
- `reports/夜间工作总结_0929.md`
- `reports/收尾工作清单.md`

**方法论**

- `reports/经验教训总纲.md`
- `reports/度量陷阱系统分析.md`
- `reports/指标可靠性问题.md`
- `reports/能力矩阵完整分析.md`
- `reports/任务难度由语料频率决定.md`
- `reports/小模型能力边界完整量化.md`
- `reports/正样本率非单调的机理.md`
- `reports/多级verifier对照.md`
- `reports/scaling_law_置信度补充.md`

**工程规范**

- `reports/Bug记录.md`
- `reports/性能优化记录.md`
- `reports/验收标准.md`
- `reports/环境配置.md`
- `reports/并行性能实验报告.md`
- `reports/Demo脚本与讲解稿.md`

## 环境

| 项 | 值 |
| --- | --- |
| GPU | RTX 4060 Laptop **8GB**（SM 8.9） |
| CPU | i9-12900HX 16C/24T |
| 内存 | 32 GB |
| Python | 3.13.0 |
| PyTorch | 2.6.0+cu124 |
| Triton | `triton-windows==3.2.0.post21` |

**注意**：官方 `triton` 无 Windows 发行版，必须用 `triton-windows`。

## 图表

| 文件 | 内容 |
| --- | --- |
| `arch_ablation_effects.png` | 架构消融效应量 |
| `arch_synthetic_vs_real.png` | 合成 vs 真实数据 |
| `capability_boundary.png` | 能力边界（精确正确率全 0） |
| `capability_evolution.png` | 能力演进（困惑度/多样性） |
| `capability_matrix.png` | 8×4 能力矩阵热力图 |
| `capability_trends.png` | 能力趋势 |
| `checkpoint_trends_full.png` | **四联趋势图（困惑度/首匹配/格式/精确）** |
| `difficulty_sweep.png` | 难度扫描 |
| `memory_throughput_tradeoff.png` | 显存-吞吐权衡 |
| `metric_failure_quantified.png` | 指标失效量化 |
| `posttrain_results.png` | 后训练对照 |
| `rlvr_feasibility.png` | RLVR 可启动性边界 |
| `scaling_diagnostics.png` | 拟合诊断 |
| `scaling_extrapolation.png` | 外推验证（误差 0.71%） |
| `scaling_size_scan.png` | Scaling 损失-规模曲线 |
| `training_final_summary.png` | — |

---

*本文档由 `scripts/generate_readme.py` 自动生成，数字来自实验库实时统计。*
