"""CLI: ``python -m custseg [generate|run|all]``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import SEED

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(prog="custseg", description="Customer segmentation dashboard builder")
    ap.add_argument("command", nargs="?", default="all", choices=["generate", "run", "all"])
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs")
    ap.add_argument("--customers", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    from .data import load, write

    if args.command in ("generate", "all"):
        cp, tp = write(args.data_dir, args.customers, args.seed)
        print(f"wrote {cp} and {tp}")
    if args.command in ("run", "all"):
        from .pipeline import run
        from .report import write_all

        cust, tx = load(args.data_dir)
        res = run(cust, tx, seed=args.seed)
        paths = write_all(res, args.out_dir)
        print(json.dumps(res.metrics, indent=2))
        print(res.segments[["customers", "revenue_share", "avg_clv", "avg_churn_risk",
                            "observed_holdout_churn"]].round(3).to_string())
        for k, v in paths.items():
            print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
