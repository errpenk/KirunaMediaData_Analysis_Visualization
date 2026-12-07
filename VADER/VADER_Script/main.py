"""Configured local VADER workflow; no translation or external calls."""
from pathlib import Path

import config
from loader import load_input
from language import prepare_english_text
from sentiment import run_vader
from exporter import save_results


def main():
    if Path(config.INPUT_FILE).resolve() == Path(config.OUTPUT_FILE).resolve():
        raise ValueError("Input and output files must be different.")
    print("Local VADER sentiment analysis — English text only")
    df = load_input(config.INPUT_FILE)
    df = run_vader(prepare_english_text(df, config.TEXT_COLUMN))
    save_results(df, config.OUTPUT_FILE)
    print(df["sentiment_label"].value_counts().to_string())
    print(df["analysis_status"].value_counts().to_string())


if __name__ == "__main__":
    main()
