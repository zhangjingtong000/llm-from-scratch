# 从零实现 LLM：单卡 8GB 的完整预训练管线

> 在单张笔记本 RTX 4060（8GB）上，从零实现 Tokenizer、Transformer、Triton Attention kernel、
> 预训练数据管线、Scaling Law 拟合、后训练与 Agent Harness，
> 并对每一处设计决策做受控对照实验。

---

## 快速开始

```bash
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

# 3. 重新生成图表
python scripts/plot_capability_evolution.py
python scripts/plot_capability_matrix.py
python scripts/plot_arch_posttrain.py

# 4. 验证可复现性（逐条执行文档中的命令）
python scripts/verify_reproducibility.py
```

## 项目规模

| 指标 | 数值 |
| --- | --- |
| 实验记录 | **232 个** |
| **负结果** | **102 条** |
| **被推翻的假设** | **73 条** |
| 报告文档 | 50 份 |
| 图表 | 16 张 |
| 代码 | 171 个文件，**45,908 行** |

## 模块与实验分布

| 模块 | 实验数 |
| --- | --- |
| `contamination` | 36 |
| `architecture` | 27 |
| `findings` | 27 |
| `memory-sweep` | 24 |
| `clean` | 17 |
| `posttrain` | 16 |
| `posttrain-rlvr` | 13 |
| `arch-ablation` | 12 |
| `dedup` | 7 |
| `scaling` | 7 |
| `posttrain-sft` | 6 |
| `kernel` | 5 |
| `pretrain` | 5 |
| `findings-agent` | 4 |
| `findings-posttrain` | 4 |
| `pretrain-eval` | 4 |
| `quality` | 4 |
| `agent` | 3 |
| `pipeline` | 3 |
| `posttrain-dpo` | 3 |
| `acceptance` | 2 |
| `parallel` | 2 |
| `tokenize` | 1 |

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

### 4. 9 个指标失效案例（最重要）

| 类型 | 案例 |
| --- | --- |
| 指标对策略不敏感 | 保留率衡量 Unicode 规范化（区分度 0） |
| 单一指标掩盖真相 | 验证损失 0.0006（纯记忆） |
| 指标与目标错配 | judge 准确率 100% 但精确率 0% |
| 样本量不足 | 同一 checkpoint 两次测量差 5.5% |
| 指标与现象耦合 | 相关系数 +0.997 |
| **宽松判定高估 5×** | **包含匹配 5.21% vs 精确 1.04%** |
| 短期测量不可外推 | dry-run 高估 1.8× |

详见 `reports/度量陷阱系统分析.md`。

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

唯一待完成项：0.1B 完整训练（进行中）。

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

**方法论**

- `reports/经验教训总纲.md`
- `reports/度量陷阱系统分析.md`
- `reports/指标可靠性问题.md`
- `reports/能力矩阵完整分析.md`
- `reports/任务难度由语料频率决定.md`
- `reports/小模型能力边界完整量化.md`
- `reports/正样本率非单调的机理.md`
- `reports/多级verifier对照.md`

**工程规范**

- `reports/Bug记录.md`
- `reports/性能优化记录.md`
- `reports/验收标准.md`
- `reports/环境配置.md`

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
