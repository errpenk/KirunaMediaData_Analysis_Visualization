"""Score CSV/XLSX/XLS text with VADER and optional translation."""
import argparse
from pathlib import Path

import pandas as pd
from VADER.VADER_Script.exporter import write_xlsx
from VADER.VADER_Script.language import prepare_english_text
from VADER.VADER_Script.loader import load_input
from VADER.VADER_Script.sentiment import run_vader

INPUT_FILE = "KIRUNA_DATA.xlsx"
OUTPUT_FILE = "KIRUNA_VADER_RESULTS.xlsx"
TEXT_COLUMN = "CONTENT"


def analyze_file(input_file, output_file, text_column=TEXT_COLUMN, *, translation_column=None, model_dir=None, mymemory=False):
    source, target = Path(input_file), Path(output_file)
    if source.resolve() == target.resolve():
        raise ValueError("Input and output files must be different.")
    if target.suffix.lower() not in {".csv", ".xlsx"}:
        raise ValueError("Output must be CSV or XLSX.")
    df = load_input(source)
    if text_column not in df.columns:
        raise ValueError(f"Missing text column: {text_column}")
    if translation_column is not None or model_dir is not None or mymemory:
        prepared = prepare_english_text(df, text_column, translation_column=translation_column, model_dir=model_dir, mymemory=mymemory)
        result = run_vader(prepared).drop(columns=["sentiment"], errors="ignore")
    else:
        # Keep the original CLI contract for already-English files, including short texts.
        scored = run_vader(pd.DataFrame({"text_for_vader": df[text_column]}, index=df.index))
        columns = ["vader_neg", "vader_neu", "vader_pos", "vader_compound", "sentiment_label"]
        result = df.drop(columns=[c for c in columns + ["sentiment"] if c in df.columns]).join(scored[columns])
    result = result.rename(columns={"sentiment_label": "sentiment"})
    result["sentiment"] = result["sentiment"].replace("N/A", "Unknown")
    if target.suffix.lower() == ".csv":
        result.to_csv(target, index=False, encoding="utf-8-sig")
    else:
        write_xlsx(result, target)
    print(result["sentiment"].value_counts(dropna=False).to_string())
    print(f"Saved: {target}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=INPUT_FILE)
    parser.add_argument("--output", default=OUTPUT_FILE)
    parser.add_argument("--column", default=TEXT_COLUMN)
    parser.add_argument("--translation-column", help="Column containing reviewed English translations")
    provider = parser.add_mutually_exclusive_group()
    provider.add_argument("--mymemory", action="store_true",
                          help="Send non-English text to the external MyMemory API. Public inputs only.")
    provider.add_argument("--model-dir", help="Existing local M2M100 CTranslate2 model directory")
    args = parser.parse_args()
    analyze_file(args.input, args.output, args.column,
                 translation_column=args.translation_column, model_dir=args.model_dir, mymemory=args.mymemory)


if __name__ == "__main__":
    main()
