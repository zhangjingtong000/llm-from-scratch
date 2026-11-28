"""`src/experiment.py` 的实验库测试。

实验记录是「结论可溯源」的载体：记错了、写不进、读不出，
事后就无法回答「这个数字是哪次跑出来的」。这里只测存储往返与
字段契约，不碰 GPU。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from experiment import ExperimentStore  # noqa: E402


@pytest.fixture()
def store(tmp_path) -> ExperimentStore:
    return ExperimentStore(root=tmp_path)


def test_start_creates_running_experiment(store):
    exp = store.start(module="unit-test", name="smoke",
                      hypothesis="记录能写进去")
    assert exp.module == "unit-test"
    assert exp.status == "running"
    assert len(exp.exp_id) == 12


def test_record_accumulates_metrics(store):
    exp = store.start(module="unit-test", name="metrics")
    exp.record(loss=1.5, ppl=4.48)
    exp.record(loss=1.2)
    assert exp.metrics["loss"] == pytest.approx(1.2)
    assert exp.metrics["ppl"] == pytest.approx(4.48)
    # record 返回自身，支持链式调用
    assert isinstance(exp.record(acc=0.5), type(exp))


def test_finish_sets_status_and_timestamp(store):
    exp = store.start(module="unit-test", name="finish")
    exp.conclude("结论：链路可用")
    exp.finish()
    assert exp.status != "running"
    assert exp.finished_at != ""
    assert "链路可用" in exp.conclusion


def test_save_then_list_roundtrip(store):
    exp = store.start(module="unit-test", name="roundtrip",
                      config={"lr": 1e-3}, tags=["unit"])
    exp.record(loss=2.0)
    exp.artifact("json", "runs/x.json")
    exp.finish()
    store.save(exp)

    rows = store.list()
    assert len(rows) == 1
    assert rows[0]["name"] == "roundtrip"
    assert rows[0]["n_metrics"] == 1
    assert rows[0]["tags"] == ["unit"]

    # 索引只存摘要，完整字段要从文件读
    full = store.load(exp.exp_id)
    assert full is not None
    assert full.metrics["loss"] == pytest.approx(2.0)
    assert full.artifacts["json"] == "runs/x.json"
    assert full.tags == ["unit"]


def test_list_filters_by_module(store):
    for name in ("a", "b"):
        e = store.start(module="m1", name=name)
        e.finish()
        store.save(e)
    e = store.start(module="m2", name="c")
    e.finish()
    store.save(e)

    assert len(store.list(module="m1")) == 2
    assert len(store.list(module="m2")) == 1
    assert len(store.list()) == 3


def test_list_filters_by_tag(store):
    e = store.start(module="m", name="tagged", tags=["silent-failure"])
    e.finish()
    store.save(e)
    f = store.start(module="m", name="plain")
    f.finish()
    store.save(f)

    tagged = store.list(tag="silent-failure")
    assert [r["name"] for r in tagged] == ["tagged"]


def test_load_returns_saved_experiment(store):
    exp = store.start(module="unit-test", name="loadme")
    exp.record(x=3.0)
    exp.finish()
    store.save(exp)

    again = store.load(exp.exp_id)
    assert again is not None
    assert again.exp_id == exp.exp_id
    assert again.metrics["x"] == pytest.approx(3.0)


def test_load_unknown_id_returns_none(store):
    assert store.load("does-not-exist") is None


def test_negative_results_are_recorded(store):
    """负结果必须能记——它们比正结果更容易被悄悄丢掉。"""
    exp = store.start(module="unit-test", name="negative")
    exp.negative("加大 batch 反而更慢：显存换不到吞吐")
    exp.finish()
    store.save(exp)

    full = store.load(exp.exp_id)
    assert full is not None
    assert any("batch" in s for s in full.negative_results)


def test_tag_filter_reads_legacy_index_without_tags(store):
    """旧索引没有 tags 字段时，过滤要回退读文件，而不是默默返回空。"""
    import json

    exp = store.start(module="m", name="legacy", tags=["silent-failure"])
    exp.finish()
    store.save(exp)

    # 模拟旧索引：删掉 tags 字段
    index = json.loads(store.index_path.read_text(encoding="utf-8"))
    for row in index:
        row.pop("tags", None)
    store.index_path.write_text(json.dumps(index, ensure_ascii=False),
                                encoding="utf-8")

    assert [r["name"] for r in store.list(tag="silent-failure")] == ["legacy"]
