#!/usr/bin/env python3
"""BreatheSafe — Master script. Runs everything end-to-end."""
from __future__ import annotations

import sys
import time
from pathlib import Path

# ensure package imports work
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _banner(msg: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}\n")


def main() -> None:
    t0 = time.time()

    # ── Step 1: Generate data ──
    _banner("Step 1/5 — Generating Synthetic Data")
    from data.generate_data import main as gen_main
    gen_main()

    # ── Step 2: Preprocess ──
    _banner("Step 2/5 — Preprocessing & Feature Engineering")
    from data.preprocess import main as prep_main
    prep_main()

    # ── Step 3: Train ──
    _banner("Step 3/5 — Training BiLSTM + Attention")
    from models.train import main as train_main
    train_main()

    # ── Step 4: Evaluate ──
    _banner("Step 4/5 — Full Evaluation Suite")
    from models.evaluate import main as eval_main
    eval_main()

    # ── Step 5: Summary ──
    _banner("Step 5/5 — Summary")
    elapsed = time.time() - t0
    print(f"Total runtime: {elapsed/60:.1f} minutes")

    import json
    from config import RESULTS_DIR
    try:
        with open(RESULTS_DIR / "per_horizon_metrics.csv") as f:
            import csv
            reader = csv.DictReader(f)
            print("\n  Final Metrics:")
            for row in reader:
                print(f"    {row['horizon']}  RMSE={float(row['RMSE']):.2f}  "
                      f"R²={float(row['R2']):.4f}  MAE={float(row['MAE']):.2f}")
    except Exception:
        pass

    print(f"\nAll results saved to: {RESULTS_DIR}")
    print("\nTo launch the dashboard:")
    print("  streamlit run breathesafe/dashboard/app.py")


if __name__ == "__main__":
    main()
