"""StockBench+ : a point-in-time, cost-aware, statistically careful benchmark harness
for comparing LLM agent frameworks on daily stock trading."""
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")  # API keys live in the git-ignored .env (see .env.example)


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "benchmark.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for k, v in cfg["paths"].items():
        cfg["paths"][k] = str((ROOT / v).resolve())
    for w in cfg["windows"].values():
        w["start"], w["end"] = str(w["start"]), str(w["end"])
    return cfg
