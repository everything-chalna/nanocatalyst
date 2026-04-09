"""Depth sweep: train multiple depths and compare."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from catalyst.config import CatalystConfig


def main():
    parser = argparse.ArgumentParser(description="Sweep over model depths")
    parser.add_argument("--depths", type=str, default="4,6,8,10,12")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--output-dir", type=str, default="runs")
    args = parser.parse_args()

    depths = [int(d) for d in args.depths.split(",")]
    results = []

    for depth in depths:
        print(f"\n{'='*60}")
        print(f"Training depth={depth}")
        print(f"{'='*60}")

        cmd = [
            sys.executable, "-m", "catalyst.train",
            "--depth", str(depth),
            "--data", args.data,
            "--tokenizer", args.tokenizer,
            "--epochs", str(args.epochs),
            "--run-name", f"sweep_depth{depth}",
            "--output-dir", args.output_dir,
        ]

        subprocess.run(cmd, capture_output=False)

        # Read metrics from the run
        metrics_path = Path(args.output_dir) / f"sweep_depth{depth}" / "metrics.jsonl"
        try:
            lines = metrics_path.read_text().strip().split("\n")
            if lines and lines[-1]:
                last = json.loads(lines[-1])
                results.append({
                    "depth": depth,
                    "val_loss": last.get("val_loss", "N/A"),
                    "final_loss": last.get("loss", "N/A"),
                })
            else:
                results.append({"depth": depth, "val_loss": "EMPTY", "final_loss": "EMPTY"})
        except FileNotFoundError:
            results.append({"depth": depth, "val_loss": "FAILED", "final_loss": "FAILED"})

    # Print comparison table
    print(f"\n{'='*60}")
    print("SWEEP RESULTS")
    print(f"{'='*60}")
    print(f"{'depth':>6} | {'params':>10} | {'val_loss':>10} | {'final_loss':>10}")
    print("-" * 50)
    for r in results:
        cfg = CatalystConfig(depth=r["depth"])
        params_str = f"{cfg.approx_params / 1e6:.1f}M"
        vl = r["val_loss"]
        fl = r["final_loss"]
        vl_str = f"{vl:.4f}" if isinstance(vl, float) else str(vl)
        fl_str = f"{fl:.4f}" if isinstance(fl, float) else str(fl)
        print(f"{r['depth']:>6} | {params_str:>10} | {vl_str:>10} | {fl_str:>10}")


if __name__ == "__main__":
    main()
