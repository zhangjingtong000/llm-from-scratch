# 实验配置

这个目录里的 JSON 是各实验**实际跑过的**配置，不是设想值。

## 为什么用 JSON 而不是 YAML

`PyYAML` 不在依赖清单里（`requirements.txt` 只列源码中真正 import 的包）。
为一个配置文件引入新依赖，代价大于收益——JSON 足够表达嵌套结构，
而且 Python 标准库直接支持，不需要额外安装步骤。

## 文件清单

| 文件 | 对应实验 | 结果出处 |
| --- | --- | --- |
| `pretrain_0.1b.json` | 0.1B 正式预训练（81.3M token） | `experiments/checkpoints/` 下的运行产物 |
| `pretrain_0.1b_300m.json` | 同架构训到 300M token | 同上 |
| `pretrain_0.1b_mtp.json` | 0.1B + MTP（与 0.1b 逐字段配对） | 同上 |
| `vocab_bpb_scan.json` | 跨词表 bpb 受控对照 | `experiments/` 下的运行产物 |

`experiments/` 是运行产物目录，不随仓库发布（见 README「目录结构」）：
配置文件本身可以独立复跑，但复跑结果不会与开发期的产物逐位相同。

**三个 pretrain 配置里的路径也都不存在**——`tokenizer`
（`experiments/tokenizers/vocab-32k.json`）、`data_dir`（`data/tokenized`）、
`data_prefix`（`cc-v1-32k` / `cc-v2-32k`）都是开发期产物。这一点在每份 JSON 的
`_paths_note` 里也写了一遍，因为**配置文件会先被读，再才轮到 README**。

## 用法

```powershell
# 配置文件里的训练超参（data_dir / data_prefix / seq_len / max_steps / lr …）
# 会作为 argparse 默认值生效；命令行显式给出的同名参数覆盖它（显式优于隐式）。
python -m src.train.pretrain --config configs/pretrain_0.1b.json

# 路径不存在时，用命令行把数据位置指过去即可，其余超参仍来自配置：
python -m src.train.pretrain --config configs/pretrain_0.1b.json `
    --data-dir <你自备的 tokenized 目录> --data-prefix <分片前缀>

# 先造 data/demo（仓库不自带：data/ 整目录在 .gitignore 里，git ls-files 无 data/ 文件）：
python tools/prepare_corpus.py --input <语料.txt> --out-dir data/demo --prefix train `
    --tokenizer data/demo/tokenizer.json --vocab-size 2048 --target-tokens 2000000 `
    --val-ratio 0.05 --val-prefix val

# 完全自包含的冒烟（用上一步造出的 data/demo，不读任何配置）：
python -m src.train.pretrain --data-dir data/demo --preset tiny `
    --vocab-size 512 --seq-len 64 --max-steps 2 --device cpu
```

> 为什么以前这两条跑不起来：`--data-dir` 是 `required=True`，配置文件里的
> `data_dir` **只被读不生效**（`main()` 只取了 `cfg_file["model"]`），
> 于是 `--config` 要么退出码 2，要么补上 `--data-dir` 后按 argparse 默认值训练
> ——配置与实跑不是一回事，且不报错。现已改为「配置回填默认值 + 命令行覆盖」。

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
