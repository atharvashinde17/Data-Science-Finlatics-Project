import argparse
from pathlib import Path

from . import config
from .pipeline import run


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the term-deposit subscription model.")
    parser.add_argument("--data", type=Path, default=config.DATA_PATH, help="CSV file (UCI bank-full.csv format)")
    parser.add_argument("--quick", action="store_true", help="small sample and compute budget (for tests and CI)")
    args = parser.parse_args()
    run(args.data, quick=args.quick)


if __name__ == "__main__":
    main()
