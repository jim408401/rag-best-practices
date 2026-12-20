"""集中管理所有可調參數。

設定的優先順序（高 → 低）：
    1. CLI 參數 / UI 上的選擇
    2. 終端機的環境變數（例如 `OLLAMA_URL=... uv run python -m scripts.ask`）
    3. 專案根目錄的 `.env` 檔（範本見 `.env.example`）
    4. 這裡寫的預設值

每一個後續策略（語意切塊、混合檢索、Reranker…）都會在這裡新增參數，
讓「一次只改一個變因」變得容易追蹤：比較兩次實驗時，只要 diff 這個設定即可。
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """極簡 .env 載入器：`KEY=VALUE` 一行一個，支援 # 註解、引號與 export 前綴。

    不覆寫已存在的環境變數，所以在終端機臨時指定的值永遠優先。
    （正式專案可以改用 python-dotenv，這裡手刻是為了零依賴、看得懂。）
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.removeprefix("export ").strip()
        value = value.split(" #", 1)[0].strip().strip("'\"")
        os.environ.setdefault(key, value)


load_dotenv()


def _path(raw: str) -> Path:
    """相對路徑一律以專案根目錄為基準，不受執行時所在資料夾影響。"""
    p = Path(raw).expanduser()
    return p if p.is_absolute() else ROOT / p


def _env(name: str, default, cast=str):
    def factory():
        raw = os.getenv(name)
        return default if raw in (None, "") else cast(raw)

    return field(default_factory=factory)


@dataclass
class Config:
    # --- 資料位置 ---
    docs_dir: Path = _env("RAG_DOCS_DIR", ROOT / "data" / "docs", _path)
    index_dir: Path = _env("RAG_INDEX_DIR", ROOT / "index", _path)
    eval_file: Path = _env("RAG_EVAL_FILE", ROOT / "data" / "eval" / "qa_v2.jsonl", _path)
    results_dir: Path = _env("RAG_RESULTS_DIR", ROOT / "results", _path)

    # --- Ollama ---
    ollama_url: str = _env("OLLAMA_URL", "http://localhost:11434")
    embed_model: str = _env("RAG_EMBED_MODEL", "bge-m3")
    chat_model: str = _env("RAG_CHAT_MODEL", "gemma4:e4b")
    temperature: float = _env("RAG_TEMPERATURE", 0.0, float)  # 評估時固定為 0，讓結果可重現

    # --- 切塊 ---
    chunker: str = _env("RAG_CHUNKER", "fixed")  # fixed（baseline）| markdown（第 2.1 步）
    chunk_size: int = _env("RAG_CHUNK_SIZE", 300, int)  # markdown 策略下是「上限」
    # overlap 只對 fixed 有效
    chunk_overlap: int = _env("RAG_CHUNK_OVERLAP", 50, int)

    # --- 檢索 ---
    top_k: int = _env("RAG_TOP_K", 3, int)
    # 第 2.2 步：如何處理 status: deprecated（已廢止）的文件
    #   off      = 不處理（baseline）
    #   exclude  = 檢索時直接排除（metadata 過濾，檢索端解法）
    #   annotate = 照常檢索，但在 prompt 標示版本狀態並要求以現行版為準（生成端解法）
    version_filter: str = _env("RAG_VERSION_FILTER", "off")
    # 第 2.3 步：多跳檢索
    #   off       = 只用原問題檢索一次（baseline）
    #   decompose = 先請 LLM 把問題拆成子問題，每個子問題各檢索一次，再用 RRF 合併
    multi_hop: str = _env("RAG_MULTI_HOP", "off")
    multi_hop_k: int = _env("RAG_MULTI_HOP_K", 5, int)  # 合併後最多送幾段給模型

    def to_dict(self) -> dict:
        return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self).items()}
