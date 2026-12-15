"""Tiny HTTP inference server for the π0 LoRA policy.

Runs on the GPU machine (where the 7 GB bf16 weights + CUDA live) and exposes
``POST /act`` so the simulator, which runs on the CPU machine, can query the
policy over an SSH port-forward.  Request/response are JSON with base64-encoded
uint8 images, so no extra dependencies are needed (stdlib http.server only).

Usage:
    USE_TF=0 PYTHONPATH=. python3 scripts/pi0_remote_server.py <adapter_dir> 8765
"""

from __future__ import annotations

import base64
import json
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch

sys.path.insert(0, ".")
from eval.pi0_runner import Pi0Runner  # noqa: E402

ADAPTER = sys.argv[1]
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
IMG_SHAPE = (128, 128, 3)

_t0 = time.time()
runner = Pi0Runner(
    ADAPTER,
    "/home/featurize/ckpt/pi0_base_local",
    "/home/featurize/ckpt/paligemma_tokenizer",
    "/home/featurize/motrixsim-vla-stack/data/lerobot/stack_color_blocks_v2/meta/stats.json",
    device="cuda",
    dtype="bfloat16",
)
print(f"[pi0-server] loaded {ADAPTER} in {time.time() - _t0:.1f}s", flush=True)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, code: int, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, json.dumps({"ok": True, "adapter": ADAPTER}).encode())

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n))
            front = np.frombuffer(base64.b64decode(req["front"]), np.uint8).reshape(IMG_SHAPE)
            wrist = np.frombuffer(base64.b64decode(req["wrist"]), np.uint8).reshape(IMG_SHAPE)
            obs = {
                "proprio": np.asarray(req["proprio"], np.float32),
                "images": {"front_cam": front, "wrist_cam": wrist},
            }
            if req.get("seed") is not None:
                torch.manual_seed(int(req["seed"]))
            if self.path == "/act":
                chunk = runner.act(obs, req["instruction"], sampler=req.get("sampler"))
            elif self.path == "/act_batch":  # optional batched instructions for diagnostics
                chunks = [runner.act(obs, ins) for ins in req["instructions"]]
                chunk = np.stack(chunks)
            else:
                self._send(404, b'{"error":"not found"}')
                return
            body = json.dumps({"chunk": np.round(chunk.astype(float), 5).tolist()}).encode()
            self._send(200, body)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode())

    def log_message(self, *args):  # silence per-request logs
        return


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"[pi0-server] listening on 127.0.0.1:{PORT}", flush=True)
    srv.serve_forever()
