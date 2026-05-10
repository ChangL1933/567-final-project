from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from imbalance_study.experiment import run_experiments
from imbalance_study.visualization import save_summary_plots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run experiments for extreme class imbalance."
    )
    parser.add_argument(
        "--dataset",
        choices=["synthetic", "creditcard", "ieee", "stroke"],
        default="synthetic",
        help="Dataset to use.",
    )
    parser.add_argument(
        "--data-path",
        default=None,
        help="Optional custom CSV path. If omitted, built-in dataset defaults are used.",
    )
    parser.add_argument(
        "--output",
        default="results/summary.csv",
        help="Path to save the experiment summary CSV.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate plots from the experiment summary.",
    )
    parser.add_argument(
        "--plot-dir",
        default="results/plots",
        help="Directory to save generated plots.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_experiments(
        dataset_name=args.dataset,
        custom_data_path=args.data_path,
        output_path=args.output,
        seed=args.seed,
    )
    if args.plot:
        plot_paths = save_summary_plots(summary, args.plot_dir)
        print("\nSaved plots:")
        for plot_path in plot_paths:
            print(plot_path)
    print("\nFinal summary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
