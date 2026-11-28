"""`src/serve.py` 的 HTTP 契约测试。

服务路径最容易「看起来在跑、其实答错」：路由拼错、状态码不对、
JSON 字段缺失，都不会让进程退出。这里用真实的 http.server 起一个
本地端口，用一个假 Engine 打请求——不加载模型，秒级完成。
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from serve import make_handler  # noqa: E402


class _FakeEngine:
    """只提供 handler 会用到的属性，避免加载真实 checkpoint。"""

    def __init__(self) -> None:
        self.n_params = 123_456
        self.n_requests = 7
        self.n_tokens_out = 42
        self.compile_sec = 0.0
        self.load_sec = 0.5
        self.cfg = {
            "d_model": 128, "n_layers": 2, "n_heads": 4,
            "n_kv_heads": 4, "vocab_size": 1024,
        }
        self.latencies = [0.1, 0.2]

    def stats(self) -> dict:
        return {"n_requests": self.n_requests,
                "n_tokens_out": self.n_tokens_out,
                "latency_p50": 0.1, "latency_p90": 0.2,
                "latency_p99": 0.2, "latency_mean": 0.15,
                "kv_cache_bytes_per_token": 4096,
                "kv_cache_mb_at_4096": 16.8,
                "model_load_sec": self.load_sec}

    def generate(self, prompt: str, **kw) -> dict:
        return {"text": f"echo:{prompt}", "n_tokens_out": 1,
                "params": kw}


@pytest.fixture()
def server():
    engine = _FakeEngine()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    host, port = srv.server_address[:2]
    yield f"http://{host}:{port}"
    srv.shutdown()
    srv.server_close()


def _get(url: str):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _post(url: str, payload: dict):
    body = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_health_returns_model_facts(server):
    code, body = _get(f"{server}/health")
    assert code == 200
    assert body["status"] == "ok"
    assert body["n_params"] == 123_456
    assert body["compiled"] is False


def test_stats_route(server):
    code, body = _get(f"{server}/stats")
    assert code == 200
    assert body["n_requests"] == 7
    assert "latency_p99" in body


def test_unknown_path_is_404(server):
    code, body = _get(f"{server}/nope")
    assert code == 404
    assert "/health" in body["available"]


def test_generate_without_prompt_is_400(server):
    code, body = _post(f"{server}/generate", {})
    assert code == 400
    assert "prompt" in body["error"]


def test_generate_with_bad_json_is_400(server):
    req = urllib.request.Request(
        f"{server}/generate", data=b"{not json", method="POST",
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            status = r.status
            payload = json.loads(r.read())
    except urllib.error.HTTPError as e:
        status = e.code
        payload = json.loads(e.read())
    assert status == 400
    assert "bad json" in payload["error"]


def test_generate_passes_params_through(server):
    code, body = _post(f"{server}/generate",
                       {"prompt": "hi", "max_new_tokens": 3,
                        "temperature": 0.0, "top_k": 5})
    assert code == 200
    assert body["text"] == "echo:hi"
    assert body["params"]["max_new_tokens"] == 3
    assert body["params"]["top_k"] == 5


def test_cli_help_exits_zero():
    """入口契约：`python src/serve.py --help` 必须能起来。

    注意 Windows：子进程的中文输出是 UTF-8，而 `subprocess.run(text=True)`
    会按系统 locale（cp936）解码，直接炸。所以显式传 PYTHONIOENCODING
    并自己解码——这也是 README 里那条「Windows 中文乱码」说明的由来。
    """
    import os

    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    r = subprocess.run(
        [sys.executable, str(ROOT / "src" / "serve.py"), "--help"],
        capture_output=True, timeout=60, env=env,
    )
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    assert "--checkpoint" in r.stdout.decode("utf-8", "replace")
