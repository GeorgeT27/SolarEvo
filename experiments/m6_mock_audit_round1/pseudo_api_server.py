"""Local OpenAI-compatible pseudo-API bridge server for SolarEvo.

Listens on http://127.0.0.1:<port>/v1/chat/completions.
On each incoming request:
1. Writes `<exchange_dir>/req_<seq:04d>.json` with the exact request body (messages, tools, model, etc.).
2. Blocks waiting for `<exchange_dir>/resp_<seq:04d>.json` (populated by the orchestrator after invoking
   the weakest Gemini model `flash_lite` with ONLY the exact messages and tools).
3. Logs the full request/response pair to `<exchange_dir>/api_transcript.jsonl` and returns a standard
   OpenAI Chat Completion JSON response.
"""

from __future__ import annotations

import argparse
import itertools
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict


def make_handler(exchange_dir: Path, timeout_s: float) -> type[BaseHTTPRequestHandler]:
    counter = itertools.count(1)
    lock = threading.Lock()
    transcript_path = exchange_dir / "api_transcript.jsonl"

    class PseudoAPIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[pseudo-api] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("/health", "/v1/models"):
                self._send_json(200, {"status": "ok", "object": "list", "data": [{"id": "gemini-flash-lite-pseudo"}]})
            else:
                self._send_json(404, {"error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:
            if not self.path.rstrip("/").endswith("/chat/completions"):
                self._send_json(404, {"error": f"Unsupported endpoint: {self.path}"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
                return

            with lock:
                seq = next(counter)

            req_file = exchange_dir / f"req_{seq:04d}.json"
            resp_file = exchange_dir / f"resp_{seq:04d}.json"
            tmp_req = exchange_dir / f".req_{seq:04d}.tmp"
            started = time.time()
            envelope = {
                "seq": seq,
                "received_at": started,
                "model": body.get("model"),
                "messages": body.get("messages", []),
                "tools": body.get("tools", []),
                "extra": {k: v for k, v in body.items() if k not in ("model", "messages", "tools")},
            }
            tmp_req.write_text(json.dumps(envelope, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp_req.replace(req_file)
            print(f"[pseudo-api] seq={seq:04d} wrote {req_file.name} (messages={len(envelope['messages'])}, tools={len(envelope['tools'])})", flush=True)

            deadline = time.monotonic() + timeout_s
            while not resp_file.is_file():
                if time.monotonic() >= deadline:
                    self._send_json(504, {"error": {"message": f"Pseudo-API timed out waiting for {resp_file.name}"}})
                    return
                time.sleep(0.1)

            try:
                reply = json.loads(resp_file.read_text(encoding="utf-8"))
            except Exception as exc:
                self._send_json(500, {"error": {"message": f"Failed reading {resp_file.name}: {exc}"}})
                return

            message: Dict[str, Any] = {"role": "assistant", "content": reply.get("content")}
            if reply.get("reasoning_content"):
                message["reasoning_content"] = reply["reasoning_content"]
            if reply.get("tool_calls"):
                message["tool_calls"] = reply["tool_calls"]

            completion = {
                "id": f"chatcmpl-pseudo-{seq:04d}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "gemini-flash-lite-pseudo"),
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                    }
                ],
                "usage": reply.get("usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}),
            }

            with lock:
                with transcript_path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(
                            {
                                "seq": seq,
                                "latency_s": round(time.time() - started, 2),
                                "request": envelope,
                                "response": completion,
                                "raw_subagent_meta": reply.get("meta"),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            print(f"[pseudo-api] seq={seq:04d} responded (tool_calls={len(message.get('tool_calls') or [])})", flush=True)
            self._send_json(200, completion)

    return PseudoAPIHandler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--exchange-dir", required=True)
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()

    exchange_dir = Path(args.exchange_dir).resolve()
    exchange_dir.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(exchange_dir, args.timeout))
    print(f"[pseudo-api] listening on http://{args.host}:{args.port}/v1 (exchange={exchange_dir})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
