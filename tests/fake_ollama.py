"""假的 Ollama HTTP 伺服器，讓測試不需要真的下載模型。

- /api/embed：用「字元 bigram 雜湊」產生向量（類似詞袋），字面相近的文字向量就相近。
- /api/chat：評審 prompt 回固定 JSON；一般問答回傳第一段參考資料。
"""

from __future__ import annotations

import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

DIM = 256


def bigram_vector(text: str) -> list[float]:
    vec = [0.0] * DIM
    for a, b in zip(text, text[1:]):
        h = int(hashlib.md5((a + b).encode()).hexdigest(), 16)
        vec[h % DIM] += 1.0
    return vec


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # 安靜
        pass

    def _send(self, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send({"models": [{"name": "fake-chat:latest"}, {"name": "fake-embed:latest"}]})
        else:
            self.send_error(404)

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/embed":
            texts = data["input"] if isinstance(data["input"], list) else [data["input"]]
            self._send({"embeddings": [bigram_vector(t) for t in texts]})
        elif self.path == "/api/chat":
            content = data["messages"][-1]["content"]
            if "拆成「可以各自單獨查詢」的子問題" in content:
                q = content.rsplit("問題：", 1)[-1].strip()
                reply = json.dumps([q[: len(q) // 2], q[len(q) // 2:]], ensure_ascii=False)
            elif "閱卷老師" in content:
                reply = '好的。{"correct": true, "reason": "fake"}'
            else:
                ctx = content.split("【參考資料】", 1)[-1].split("【問題】", 1)[0]
                reply = ctx.strip().split("\n\n")[0][:200]
            if data.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                for i in range(0, len(reply), 5):
                    line = {"message": {"role": "assistant", "content": reply[i:i + 5]}, "done": False}
                    self.wfile.write((json.dumps(line, ensure_ascii=False) + "\n").encode())
                self.wfile.write(b'{"message": {"role": "assistant", "content": ""}, "done": true}\n')
            else:
                self._send({"message": {"role": "assistant", "content": reply}})
        else:
            self.send_error(404)


def start() -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"
