# 实验配置

这个目录里的 JSON 是各实验**实际跑过的**配置，不是设想值。

## 为什么用 JSON 而不是 YAML

`PyYAML` 不在依赖清单里（`requirements.txt` 只列源码中真正 import 的包）。
为一个配置文件引入新依赖，代价大于收益——JSON 足够表达嵌套结构，
而且 Python 标准库直接支持，不需要额外安装步骤。

## 文件清单

| 文件 | 对应实验 | 结果出处 |
| --- | --- | --- |
| `pretrain_0.1b.json` | 0.1B 正式预训练 | `experiments/checkpoints/` 下的运行产物 |
| `vocab_bpb_scan.json` | 跨词表 bpb 受控对照 | `experiments/` 下的运行产物 |

`experiments/` 是运行产物目录，不随仓库发布（见 README「前置要求」）：
配置文件本身可以独立复跑，但复跑结果不会与开发期的产物逐位相同。

## 用法

```powershell
python -m src.train.pretrain --config configs/pretrain_0.1b.json
```

命令行参数会**覆盖**配置文件中的同名项（显式优于隐式）。

## 配置指纹

`src/config.py` 的 `config_fingerprint()` 对规范化后的配置算短哈希。
用途是回答「这两次实验用的是不是同一组配置」——
比逐字段比对可靠，也比"翻命令历史"可审计。

## 启动前的语义校验

`validate_pretrain_config()` 检查的都是**不检查就会静默出错**的项：

| 检查 | 不检查的后果 |
| --- | --- |
| `vocab_size` 与 `tokenizer_vocab_size` 一致 | 所有 id 仍合法，但指标系统性变差且不报错（SF-21：bpb +39.1%） |
| `seq_len ≤ max_seq_len` | 位置编码外推，指标变差但无异常（SF-04 的同类） |
| token 预算与批配置相符 | 各变体实际训练量不同，破坏「等算力」这一受控条件 |

这三条都不是"防手滑"，而是**防静默失效**——它们各自对应开发期登记过的一类
真实案例（登记册未随仓库公开，触发条件与后果都写在对应代码的注释里）。
