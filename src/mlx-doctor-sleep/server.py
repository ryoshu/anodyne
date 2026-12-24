"""Thin local HTTP server exposing UnifiedMLXRuntime to gia-core (zero external web dependencies)."""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from mlx_ds.runtime import UnifiedMLXRuntime

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]


def make_handler(rt: UnifiedMLXRuntime):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

        def do_GET(self):
            if self.path == "/health":
                return self._send(
                    200,
                    {
                        "status": "ok",
                        "model": rt.model_path,
                        "n_tiers": len(rt.router.tiers),
                        "active_traces": len(rt.trace_store),
                    },
                )
            return self._send(404, {"error": "not_found"})

        def do_POST(self):
            body = self._read_json()
            if self.path == "/plan":
                return self._send(200, rt.plan(body["query"], body["capability_set"], use_memory=body.get("use_memory", True)))
            if self.path == "/extract":
                return self._send(200, rt.extract(body["record"]))
            if self.path == "/synthesize":
                return self._send(200, rt.synthesize(body["verdict"], body.get("provenance", {})))
            if self.path == "/memory/wake":
                return self._send(
                    200,
                    rt.memory_wake(
                        body["prompt"],
                        body["subject"],
                        body["target"],
                        edit_id=body.get("edit_id"),
                        steps=body.get("steps", 6),
                        lr=body.get("lr", 1.5e-3),
                        max_norm=body.get("max_norm", 0.15),
                    ),
                )
            if self.path == "/memory/evict":
                return self._send(200, rt.memory_evict(body["edit_ids"], alpha=body.get("alpha", 1.0)))
            if self.path == "/memory/sleep":
                texts = body.get("texts", [])
                chunks = [rt.tok.encode(t)[:192] for t in texts if len(rt.tok.encode(t)) >= 8]
                if not chunks:
                    return self._send(400, {"error": "no_valid_chunks"})
                return self._send(
                    200,
                    rt.memory_sleep(chunks, steps=body.get("steps", 15), lr=body.get("lr", 1e-4)),
                )
            if self.path == "/memory/freeze":
                return self._send(200, rt.memory_freeze_tier(rank=body.get("rank", 128), save_dir=body.get("save_dir")))
            if self.path == "/memory/recall":
                from mlx_ds.eval_mlx import eval_fact_recall
                from mlx_ds.adapters import set_memory_mode
                set_memory_mode(rt.router, active_enabled=body.get("active", True), tiers_enabled=body.get("tiers", True))
                pairs = [(item["prompt"], item["target"]) for item in body["facts"]]
                return self._send(200, {"recall": eval_fact_recall(rt.model, rt.tok, pairs, rt.router), "n": len(pairs)})
            return self._send(404, {"error": "not_found"})

        def log_message(self, fmt, *args):
            return

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model", default=str(REPO / "src/platos-weight-space/cache/qwen3-30b-a3b-core-4bit"))
    parser.add_argument("--cov-cache", default=str(ROOT / "cache/cov_qwen3_core_wt2_chat"))
    parser.add_argument("--tiers-dir", default=str(ROOT / "cache/phase2_tiers"))
    args = parser.parse_args()

    rt = UnifiedMLXRuntime(args.model, args.cov_cache, tiers_dir=args.tiers_dir)
    srv = HTTPServer((args.host, args.port), make_handler(rt))
    print(f"UnifiedMLXRuntime listening on http://{args.host}:{args.port} (tiers={len(rt.router.tiers)})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
