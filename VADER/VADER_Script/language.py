"""Prepare English input locally; keep other languages unscored."""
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


def prepare_english_text(df, text_col):
    if text_col not in df.columns:
        raise ValueError(f"Missing text column: {text_col}")
    df = df.copy()
    df["detected_lang"] = df[text_col].map(detect_language)
    texts, statuses = [], []
    for text, language in zip(df[text_col], df["detected_lang"]):
        if pd.isna(text) or not str(text).strip():
            value, status = "", "missing"
        elif language == "en":
            value, status = str(text), "ready"
        else:
            value, status = "", "english_required"
        texts.append(value)
        statuses.append(status)
    df["text_for_vader"] = texts
    df["analysis_status"] = statuses
    return df
