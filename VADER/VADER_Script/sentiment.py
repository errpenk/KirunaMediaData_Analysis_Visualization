"""Keep the historical spreadsheet column names and missing-value label."""
import pandas as pd
from text_analysis_toolkit import classify as classify_score, score_english


def classify(compound):
    return "N/A" if pd.isna(compound) else classify_score(compound)


def run_vader(df: pd.DataFrame) -> pd.DataFrame:
    rows = [score_english("" if pd.isna(value) else str(value)) for value in df["text_for_vader"]]
    for dest, key in (("neg", "negative"), ("neu", "neutral"), ("pos", "positive"), ("compound", "compound")):
        df["vader_" + dest] = [r[key] for r in rows]
    df["sentiment_label"] = [classify(r["compound"]) for r in rows]
    return df
