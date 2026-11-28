# -*- coding: utf-8 -*-
"""`tools/build_corpus.py`：数据管线编排的回归测试。

只测阶段函数本身（不跑 CLI），因为 CLI 只是把函数串起来 + 打印。
重点盯三件事：
1. 清洗会把过短文档丢弃（`LengthFilter` 真的生效）
2. `CleanPipeline.process` 返回的是**列表**，多段要被展开成多条
3. 中文语料 + 英文启发式过滤会被整批判负 —— 这是已知行为，脚本必须给出警告
"""
import importlib.util
import os
import sys

import pytest

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(BASE, "tools", "build_corpus.py")


def load_tool():
    spec = importlib.util.spec_from_file_location("build_corpus", TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_corpus"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bc():
    return load_tool()


def test_load_docs_jsonl_and_txt(bc, tmp_path):
    j = tmp_path / "a.jsonl"
    j.write_text('{"text": "hello", "src": "x"}\n{"text": "world"}\n',
                 encoding="utf-8")
    docs = bc.load_docs(str(j))
    assert [d["text"] for d in docs] == ["hello", "world"]
    assert docs[0]["src"] == "x"

    t = tmp_path / "b.txt"
    t.write_text("line one\n\nline two\n", encoding="utf-8")
    docs2 = bc.load_docs(str(t))
    assert [d["text"] for d in docs2] == ["line one", "line two"]


def test_load_docs_tolerates_bom(bc, tmp_path):
    """Windows 编辑器写出来的文件常带 BOM，不能因此解析失败。"""
    j = tmp_path / "bom.jsonl"
    j.write_bytes(b'\xef\xbb\xbf{"text": "with bom"}\n')
    docs = bc.load_docs(str(j))
    assert docs[0]["text"] == "with bom"


def test_clean_drops_short_docs(bc):
    """`min_len` 真的生效：过短文档必须被丢弃，而不是原样留下。"""
    docs = [{"text": "短"}, {"text": "正常内容。" * 40}]
    out, stats = bc.stage_clean(docs, normalize="NFKC", template="none",
                                min_len=100, max_len=100_000)
    assert len(out) == 1
    assert stats["dropped"].get("too_short") == 1
    assert stats["retention"] == 0.5


def test_clean_expands_split_chunks(bc):
    """`CleanPipeline.process` 返回列表；多段必须变成多条输出，不能丢段。"""
    docs = [{"text": "第一段内容。" * 30}, {"text": "第二段内容。" * 30}]
    out, stats = bc.stage_clean(docs, normalize="NFKC", template="none",
                                min_len=50, max_len=100_000)
    # 至少不丢：输出条数 >= 输入条数
    assert len(out) >= len(docs)
    assert stats["output"] == len(out)
    assert all(isinstance(d["text"], str) for d in out)


def test_dedup_removes_exact_duplicates(bc):
    same = "完全相同的文档内容。" * 30
    docs = [{"text": same}, {"text": same}, {"text": "另一篇完全不同的内容。" * 30}]
    kept, stats = bc.stage_dedup(docs, "exact")
    assert len(kept) == 2, f"exact 去重后应为 2 条，实际 {len(kept)}"
    assert stats["retention"] < 1.0


def test_cjk_ratio_detects_chinese(bc):
    assert bc.cjk_ratio(["这是中文文本内容"]) > 0.8
    assert bc.cjk_ratio(["this is english text"]) == 0.0


def test_english_heuristic_rejects_chinese_corpus(bc):
    """已知边界：Gopher 启发式按空格分词，中文语料会被整批判负。

    这不是 bug —— 是英文规则用在中文上的必然结果。测试把它钉住，
    这样以后有人「顺手放宽阈值」时会先看到这条。
    """
    docs = [{"text": "这是一段很长的中文语料内容，用来验证质量过滤器对中文的行为。" * 10}]
    out, stats = bc.stage_quality(docs, "heuristic")
    assert len(out) == 0
    assert stats["retention"] == 0.0
