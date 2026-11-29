"""Command line: `rpo download | study | report | simulate | app`."""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys

# One BLAS thread per process: the study runs rules in parallel processes instead.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from .config import ROOT, load_config  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="rpo", description=__doc__)
    ap.add_argument("command", choices=["download", "study", "report", "app"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reuse", action="store_true", help="reuse the cached stock-book race (development)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("yfinance", "urllib3", "peewee"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = load_config(a.config)
    if a.command == "download":
        from .data.sources import download_all
        download_all(cfg)
    elif a.command == "study":
        from .report import write_report
        from .study import run_study
        run_study(cfg, a.workers, a.reuse)
        write_report(cfg)
    elif a.command == "report":
        from .report import write_report
        write_report(cfg)
    elif a.command == "app":
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "streamlit_app.py")], check=False)
