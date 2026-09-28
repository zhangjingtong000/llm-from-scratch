"""最小推理服务：把训练产物变成可调用的 HTTP 端点。

## 为什么这是「小而完整」的能力

项目的推理能力此前只存在于脚本里（`scripts/generate.py`），
要跑一次得敲一长串命令行参数。本模块把它包成一个服务，
于是：

  - 可以**并发压测**（测出真实的 P50/P99 延迟与吞吐上限）
  - 可以**被其它程序调用**（不需要知道 Python 环境）
  - 形成「训练产物 → HF 格式 → 批量评测 → 在线服务」的完整链路

## 设计上的几个取舍

**一、只依赖标准库的 `http.server`，不引入 FastAPI/uvicorn。**

理由：项目的 `requirements.txt` 只列源码中真正 import 的包，
引入一个 Web 框架会连带改变依赖图。而这个服务的定位是
**证明链路可通 + 可压测**，不是生产部署，标准库足够。

（如果后续要接 FastAPI，替换 `Handler` 即可，推理逻辑不用改。）

**二、模型常驻内存，一次加载多次服务。**

`load_pretrained` 在 0.1B 上要几秒，每次请求都重载会让延迟无法测量。

**三、显式暴露采样参数与 KV cache 状态。**

不隐藏任何默认值——项目已有教训：隐式默认会让"为什么输出是这样"
无法回答。

## 端点

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 健康检查，返回模型信息与已服务请求数 |
| POST | `/generate` | `{"prompt": str, "max_new_tokens": int, ...}` |
| GET | `/stats` | 延迟分位数、吞吐、KV cache 估算 |

用法::

    python -m src.serve --checkpoint 0.1b-official-final --port 8000
    curl -X POST http://127.0.0.1:8000/generate -d '{"prompt":"What is 3 + 0?"}'
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch  # noqa: E402

from paths import EXPERIMENTS_DIR  # noqa: E402
from train.checkpoint import load_pretrained  # noqa: E402

CKPT_DIR = EXPERIMENTS_DIR / "checkpoints"


class Engine:
    """常驻的推理引擎：一次加载，多次服务。"""

    def __init__(self, checkpoint: str, tokenizer: str, device: str) -> None:
        self.lock = threading.Lock()
        t0 = time.perf_counter()
        self.model, self.tok, meta = load_pretrained(
            checkpoint, tokenizer, device=device, verbose=False)
        self.load_sec = time.perf_counter() - t0
        self.cfg = meta["model_config"]
        self.n_params = meta["n_params"]
        self.device = device
        self.eos_id = self.tok.special_to_id.get("<|eos|>", 2)

        # 统计
        self.n_requests = 0
        self.n_tokens_out = 0
        self.latencies: list[float] = []

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 48,
                 temperature: float = 1.0, top_k: int = 0,
                 top_p: float = 1.0, seed: int | None = None) -> dict:
        if seed is not None:
            torch.manual_seed(seed)
        ids = self.tok.encode(prompt)
        if not ids:
            return {"error": "prompt 编码为空"}
        x = torch.tensor([ids], dtype=torch.long, device=self.device)

        t0 = time.perf_counter()
        # 串行化生成：单卡上并发跑多个前向不会更快，反而会让延迟抖动
        with self.lock:
            out = self.model.generate(
                x, max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=(top_k or None),
                top_p=(None if top_p >= 1.0 else top_p),
                eos_id=self.eos_id,
            )
        elapsed = time.perf_counter() - t0

        new_ids = out[0, len(ids):].tolist()
        self.n_requests += 1
        self.n_tokens_out += len(new_ids)
        self.latencies.append(elapsed)
        if len(self.latencies) > 1000:
            self.latencies = self.latencies[-1000:]

        return {
            "prompt": prompt,
            "completion": self.tok.decode(new_ids, skip_special=True),
            "n_prompt_tokens": len(ids),
            "n_new_tokens": len(new_ids),
            "stopped_on_eos": bool(new_ids and new_ids[-1] == self.eos_id),
            "latency_sec": round(elapsed, 4),
            "tokens_per_sec": round(len(new_ids) / max(elapsed, 1e-6), 1),
        }

    def stats(self) -> dict:
        lat = self.latencies[-500:]
        if not lat:
            return {"n_requests": 0}
        s = sorted(lat)
        def pct(p: float) -> float:
            return round(s[min(int(len(s) * p), len(s) - 1)], 4)
        # KV cache 估算（bf16，2 字节/token）
        cfg = self.cfg
        n_kv = cfg.get("n_kv_heads") or cfg["n_heads"]
        head_dim = cfg["d_model"] // cfg["n_heads"]
        kv_per_token = cfg["n_layers"] * 2 * n_kv * head_dim * 2
        return {
            "n_requests": self.n_requests,
            "n_tokens_out": self.n_tokens_out,
            "latency_p50": pct(0.50), "latency_p90": pct(0.90),
            "latency_p99": pct(0.99),
            "latency_mean": round(statistics.fmean(lat), 4),
            "kv_cache_bytes_per_token": kv_per_token,
            "kv_cache_mb_at_4096": round(kv_per_token * 4096 / 1e6, 1),
            "model_load_sec": round(self.load_sec, 2),
        }


def make_handler(engine: Engine):
    """构造请求处理器（闭包捕获 engine）。"""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *a):  # 静默：不让 http.server 刷屏
            pass

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/health"):
                self._send(200, {
                    "status": "ok",
                    "n_params": engine.n_params,
                    "model": engine.cfg,
                    "n_requests": engine.n_requests,
                })
            elif self.path.startswith("/stats"):
                self._send(200, engine.stats())
            else:
                self._send(404, {"error": "unknown path",
                                 "available": ["/health", "/generate", "/stats"]})

        def do_POST(self) -> None:  # noqa: N802
            if not self.path.startswith("/generate"):
                self._send(404, {"error": "unknown path"})
                return
            try:
                n = int(self.headers.get("Content-Length", 0))
                req = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, json.JSONDecodeError) as exc:
                self._send(400, {"error": f"bad json: {exc}"})
                return
            prompt = req.get("prompt")
            if not isinstance(prompt, str) or not prompt:
                self._send(400, {"error": "missing 'prompt'"})
                return
            try:
                res = engine.generate(
                    prompt,
                    max_new_tokens=int(req.get("max_new_tokens", 48)),
                    temperature=float(req.get("temperature", 1.0)),
                    top_k=int(req.get("top_k", 0)),
                    top_p=float(req.get("top_p", 1.0)),
                    seed=req.get("seed"),
                )
                self._send(200 if "error" not in res else 400, res)
            except Exception as exc:  # noqa: BLE001
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="最小推理服务")
    ap.add_argument("--checkpoint", default="0.1b-official-final")
    ap.add_argument("--tokenizer",
                    default=str(EXPERIMENTS_DIR / "tokenizers" / "vocab-32k.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    if not ckpt.is_absolute():
        ckpt = CKPT_DIR / f"{args.checkpoint}.pt"
    if not ckpt.exists():
        raise SystemExit(f"缺少 checkpoint: {ckpt}")

    print("=" * 78)
    print("推理服务")
    print("=" * 78)
    engine = Engine(str(ckpt), args.tokenizer, args.device)
    print(f"checkpoint : {ckpt.name}")
    print(f"参数量     : {engine.n_params:,}")
    print(f"加载耗时   : {engine.load_sec:.1f}s")
    print(f"监听       : http://{args.host}:{args.port}")
    print()
    print("端点：")
    print("  GET  /health")
    print("  POST /generate   {\"prompt\": \"...\", \"max_new_tokens\": 48}")
    print("  GET  /stats")
    print("=" * 78)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[停止]")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
