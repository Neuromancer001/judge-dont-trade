"""Build a frozen, point-in-time data snapshot for a benchmark window.

    python -m sbplus.build --window orig
    FINNHUB_API_KEY=... python -m sbplus.build --window fresh
"""
import argparse
import json

from . import load_config
from .data import build_snapshot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", required=True)
    ap.add_argument("--skip-news", action="store_true")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = build_snapshot(cfg, a.window, skip_news=a.skip_news)
    m = json.loads((out / "manifest.json").read_text())
    print(f"snapshot -> {out}")
    print(json.dumps({k: m[k] for k in ("window", "start", "end", "n_trading_days")}, indent=1))
    print(json.dumps(m["coverage"], indent=1))


if __name__ == "__main__":
    main()
