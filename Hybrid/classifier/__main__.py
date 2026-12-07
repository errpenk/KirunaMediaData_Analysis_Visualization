"""Run with: python -m Hybrid.classifier --input data.xlsx --mode semantic."""
import argparse
from types import SimpleNamespace

from . import config
from .pipeline import run


def main():
    parser = argparse.ArgumentParser(description="Classify Kiruna replies from the CONTENT column.")
    parser.add_argument("--input", default=config.INPUT_FILE)
    parser.add_argument("--output", default=config.OUTPUT_FILE)
    parser.add_argument("--sheet", default=config.SHEET_NAME)
    parser.add_argument("--mode", choices=["semantic", "llm", "hybrid"], default=config.MODE)
    args = parser.parse_args()
    settings = {key: value for key, value in vars(config).items() if key.isupper()}
    settings.update(INPUT_FILE=args.input, OUTPUT_FILE=args.output, SHEET_NAME=args.sheet, MODE=args.mode)
    run(SimpleNamespace(**settings))


if __name__ == "__main__":
    main()
