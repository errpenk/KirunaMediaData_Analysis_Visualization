"""Local VADER workflow with optional offline translation."""
from pathlib import Path

if __package__:
    from . import config
    from .loader import load_input
    from .language import prepare_english_text
    from .sentiment import run_vader
    from .exporter import save_results
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import config
    from loader import load_input
    from language import prepare_english_text
    from sentiment import run_vader
    from exporter import save_results


def main():
    if Path(config.INPUT_FILE).resolve() == Path(config.OUTPUT_FILE).resolve():
        raise ValueError("Input and output files must be different.")
    print("Local VADER sentiment analysis")
    df = load_input(config.INPUT_FILE)
    df = prepare_english_text(df, config.TEXT_COLUMN,
                              translation_column=config.TRANSLATION_COLUMN,
                              model_dir=config.MODEL_DIR)
    df = run_vader(df)
    save_results(df, config.OUTPUT_FILE)
    print(df["sentiment_label"].value_counts().to_string())
    print(df["analysis_status"].value_counts().to_string())


if __name__ == "__main__":
    main()
