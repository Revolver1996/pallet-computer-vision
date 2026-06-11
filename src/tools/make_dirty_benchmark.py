#!/usr/bin/env python3
"""
FILE: src/tools/make_dirty_benchmark.py

CLI: genera dirty benchmark da una cartella di immagini.
"""

from __future__ import annotations
import argparse
from pathlib import Path

from src.tools.dirty_benchmark import DirtyBenchmarkMaker, DirtyBenchmarkConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True, help="Cartella immagini base (pulite o reali)")
    ap.add_argument("--out-dir", required=True, help="Cartella output dirty benchmark")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)

    cfg = DirtyBenchmarkConfig(seed=args.seed)
    maker = DirtyBenchmarkMaker(cfg)
    maker.build(in_dir, out_dir)

    print(f"[OK] Dirty benchmark creato in: {out_dir}")


if __name__ == "__main__":
    main()
