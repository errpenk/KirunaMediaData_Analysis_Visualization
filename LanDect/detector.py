"""Deterministic language detection for CSV/XLSX data."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from langdetect import detect, DetectorFactory, LangDetectException

DetectorFactory.seed = 0


def detect_language(text):
    if pd.isna(text) or not str(text).strip():
        return "unknown"
    try:
        return detect(str(text))
    except LangDetectException:
        return "unknown"


def detect_languages_in_file(file_path, text_column, batch_size=500, workers=1):
    if batch_size < 1 or workers < 1:
        raise ValueError("batch_size and workers must be positive.")
    path = Path(file_path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, dtype=str, keep_default_na=False, skip_blank_lines=False)
    elif path.suffix.lower() == ".xlsx":
        df = pd.read_excel(path, dtype=object, keep_default_na=False)
    else:
        raise ValueError("Use a CSV or XLSX input file.")
    if text_column not in df.columns:
        raise ValueError(f"Missing text column: {text_column}")
    # Load profiles before worker threads enter langdetect's lazy initialization.
    detect_language("This sentence initializes the language profiles.")
    if workers == 1:
        results = [detect_language(text) for text in df[text_column]]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(detect_language, df[text_column]))
    df["detected_lang"] = results
    output = path.with_name(path.stem + "_with_lang.xlsx")
    with pd.ExcelWriter(output, engine="xlsxwriter",
                        engine_kwargs={"options": {"strings_to_formulas": False, "strings_to_urls": False}}) as writer:
        df.to_excel(writer, index=False)
    print(df["detected_lang"].value_counts().to_string())
    print(f"Saved: {output}")
    return df


def main(default_workers=1):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="CSV or XLSX input")
    parser.add_argument("--column", default="content")
    parser.add_argument("--workers", type=int, default=default_workers)
    args = parser.parse_args()
    detect_languages_in_file(args.input, args.column, workers=args.workers)


if __name__ == "__main__":
    main()
