#!/usr/bin/env bash
#
# 三分钟复现：造 200 万 token -> 训 20 步 -> 看 loss 下降 -> 跑 eval
#
# 目的：本仓库不含预训练 checkpoint（208 MB 不入库）。这条脚本给出**从零到
# 有 checkpoint、再到有评测数字**的最短路径，全程在一个小模型上跑完，消费级
# 显卡甚至 CPU 都能执行；它证明的是链路可用，不代表模型质量。
#
# 用法（仓库根目录，Git Bash / WSL / Linux / macOS）：
#
#     bash tools/train_min.sh
#     STEPS=50 MICRO_BATCH=12 bash tools/train_min.sh
#
# 环境变量：
#     STEPS=20        训练步数
#     TOKENS=2000000  目标 token 数（语料不足时由 prepare_corpus 重复补齐）
#     SEQ_LEN=256     序列长度
#     MICRO_BATCH=8   每步 batch
#     DTYPE=bf16      bf16 | fp16 | fp32
#     DATA_DIR=data/tiny_min   分片与 tokenizer 位置
#     OUT_DIR=runs/tiny_min    checkpoint 与 result json 位置
#     VOCAB_SIZE=2048 tokenizer 目标词表（实际词表可能更小，脚本会自动读取）
#
# 产物：
#     $DATA_DIR/train_00000.bin   训练分片（uint16）
#     $DATA_DIR/val_00000.bin     验证分片
#     $DATA_DIR/tokenizer.json    BPE merge 表
#     $OUT_DIR/tiny_min.pt        最终 checkpoint
#     $OUT_DIR/tiny_min_result.json / eval.json
#
set -euo pipefail

cd "$(dirname "$0")/.."

# 解释器探测：WSL / Debian / Ubuntu 上通常只有 `python3`，没有 `python`。
# 直接写 `python` 会得到 "command not found"，而脚本开头就 set -e 退出。
# 优先 python3，回退 python；PYTHON 环境变量可显式覆盖。
if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif command -v python3 >/dev/null 2>&1; then
  PY=python3
elif command -v python >/dev/null 2>&1; then
  PY=python
else
  echo "错误：找不到 python3 或 python。请先安装 Python 3.11+。" >&2
  exit 1
fi
echo "[信息] 使用解释器：$PY ($("$PY" --version 2>&1))"

STEPS="${STEPS:-20}"
TOKENS="${TOKENS:-2000000}"
SEQ_LEN="${SEQ_LEN:-256}"
MICRO_BATCH="${MICRO_BATCH:-8}"
DTYPE="${DTYPE:-bf16}"
DATA_DIR="${DATA_DIR:-data/tiny_min}"
OUT_DIR="${OUT_DIR:-runs/tiny_min}"
VOCAB_SIZE="${VOCAB_SIZE:-2048}"
PRESET="${PRESET:-tiny}"

echo "=== 1/3 造数据：$TOKENS token -> $DATA_DIR ==="
mkdir -p "$DATA_DIR"

# 几百字的演示语料：足够稳定地训练一个小词表 BPE，也足够讲清「下一步预测」
# 这件事；真正训练请换成自己的语料（脚本支持 .txt / .jsonl / .json）。
if [ ! -f "$DATA_DIR/corpus.txt" ]; then
  "$PY" - "$DATA_DIR/corpus.txt" <<'PY'
import sys, pathlib

corpus = """从零实现一个大语言模型，需要先解决三件事：分词、数据、训练循环。
Tokenizer 采用 byte-level BPE，把 UTF-8 字节当作初始字母表，反复合并最高频的相邻 pair。
这样任何字符串都能编码，不会出现未登录词；解码时把 token 展开回字节，再按 UTF-8 还原。
训练数据被切成固定长度的块，每块右移一位作为目标，模型学习预测下一个 token。
Transformer 由多头注意力、前馈网络、残差连接与归一化组成，位置信息通过 RoPE 注入。
注意力实现了 tiled 版本，用 online softmax 维护 running max 与 running sum，显存随序列长度线性增长。
反向传播时重算注意力矩阵，避免保存 T×T 的中间结果，再用 autograd.Function 把 kernel 接进自动求导。
预训练使用交叉熵损失，配合 AdamW、学习率 warmup 与余弦衰减、梯度裁剪与混合精度。
小模型在单张消费级显卡上就能跑通全流程：造数据、训练几十步、观察 loss 下降、再输出评测指标。
把这条链路跑通之后，剩下的工作才是规模问题：更多数据、更大模型、更长训练。
The quick brown fox jumps over the lazy dog.
Attention is all you need: scaled dot-product attention, multi-head projection, residual add.
A language model predicts the next token given all previous tokens.
"""

pathlib.Path(sys.argv[1]).write_text(corpus, encoding="utf-8")
print(f"[语料] 写入 {sys.argv[1]}")
PY
fi

"$PY" tools/prepare_corpus.py \
  --input "$DATA_DIR/corpus.txt" \
  --out-dir "$DATA_DIR" \
  --prefix train \
  --tokenizer "$DATA_DIR/tokenizer.json" \
  --vocab-size "$VOCAB_SIZE" \
  --target-tokens "$TOKENS" \
  --val-ratio 0.05 \
  --val-prefix val \
  --seq-len "$SEQ_LEN"

# 模型词表必须与 tokenizer 实际词表一致（否则 embedding 里有永远用不到的 id）
ACTUAL_VOCAB="$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1], encoding='utf-8'))['vocab_size'])" "$DATA_DIR/tokenizer.json")"
echo "[信息] tokenizer 实际词表 = $ACTUAL_VOCAB"

echo
echo "=== 2/3 训练 $STEPS 步：preset=$PRESET ==="
"$PY" src/train/pretrain.py \
  --data-dir "$DATA_DIR" \
  --data-prefix train \
  --preset "$PRESET" \
  --vocab-size "$ACTUAL_VOCAB" \
  --max-steps "$STEPS" \
  --seq-len "$SEQ_LEN" \
  --micro-batch "$MICRO_BATCH" \
  --grad-accum 1 \
  --lr 3e-3 \
  --dtype "$DTYPE" \
  --eval-interval 10 \
  --out-dir "$OUT_DIR" \
  --run-name tiny_min

echo
echo "=== 3/3 评测：$OUT_DIR/tiny_min.pt on $DATA_DIR (prefix=val) ==="
"$PY" tools/eval.py \
  --checkpoint "$OUT_DIR/tiny_min.pt" \
  --data-dir "$DATA_DIR" \
  --prefix val \
  --seq-len "$SEQ_LEN" \
  --batch-size "$MICRO_BATCH" \
  --batches 10 \
  --device auto \
  --out "$OUT_DIR/eval.json"

echo
echo "完成。后续命令："
echo "  续训： $PY src/train/pretrain.py --data-dir $DATA_DIR --resume-from $OUT_DIR/tiny_min.pt ..."
echo "  换语料：$PY tools/prepare_corpus.py --input your.txt --out-dir $DATA_DIR ..."
echo "  再评测：$PY tools/eval.py --checkpoint $OUT_DIR/tiny_min.pt --data-dir $DATA_DIR --prefix val"
