"""Command-line entry points; all paths are explicit and no private services needed."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Smart-energy battery control benchmark")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository directory")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="Download and audit UCI measurements")
    bench = sub.add_parser("benchmark", help="Run all seeded comparisons and held-out evaluation")
    bench.add_argument("--config", type=Path, default=Path("configs/benchmark.json"))
    bench.add_argument("--output", type=Path, default=Path("artifacts/benchmark"))
    sub.add_parser("plots", help="Regenerate figures from the saved benchmark")
    sub.add_parser("report", help="Regenerate the final PDF report")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "prepare":
        from rl_energy.data import download, prepare

        print(
            json.dumps(
                prepare(
                    download(root / "data/raw/household_power_consumption.zip"),
                    root / "data/processed",
                ),
                indent=2,
            )
        )
    elif args.command == "benchmark":
        from rl_energy.benchmark import run_benchmark

        run_benchmark(root, root / args.config, root / args.output)
    elif args.command == "plots":
        from rl_energy.plots import make_plots

        make_plots(root, root / "artifacts/benchmark")
    else:
        from rl_energy.reporting import build_report

        build_report(root)


if __name__ == "__main__":
    main()
