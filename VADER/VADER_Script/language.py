"""Prepare the exact English input and a status for each VADER score."""
from functools import lru_cache

import pandas as pd
from langdetect import detect, DetectorFactory, LangDetectException

if __package__:
    from .offline_translation import OfflineTranslator
else:  # Running VADER/VADER_Script/main.py directly.
    from offline_translation import OfflineTranslator

DetectorFactory.seed = 0


def detect_language(text):
    if pd.isna(text) or not str(text).strip():
        return "unknown"
    try:
        return detect(str(text))
    except LangDetectException:
        return "unknown"


def prepare_english_text(df, text_col, *, translation_column=None, model_dir=None):
    """Use a supplied translation first, then an optional offline model for gaps."""
    if text_col not in df.columns:
        raise ValueError(f"Missing text column: {text_col}")
    if translation_column is not None:
        if translation_column not in df.columns:
            raise ValueError(f"Missing translation column: {translation_column}")
        if translation_column == text_col:
            raise ValueError("Source and translation columns must be different.")

    translator = OfflineTranslator(model_dir) if model_dir is not None else None

    @lru_cache(maxsize=2048)
    def translate(text, language):
        try:
            english = translator.translate(text, language)
        except (RuntimeError, ValueError):
            return "", "translation_failed"
        if english is None:
            return "", "unsupported_language"
        if not english:
            return "", "translation_failed"
        if english.casefold() == text.strip().casefold() or detect_language(english) != "en":
            return "", "translation_unverified"
        return english, "translated"

    supplied = df[translation_column] if translation_column is not None else [None] * len(df)
    languages = df[text_col].map(detect_language)
    texts, statuses = [], []
    for text, language, provided in zip(df[text_col], languages, supplied):
        if pd.isna(text) or not str(text).strip():
            value, status = "", "missing"
        elif language == "en":
            value, status = str(text), "ready"
        elif pd.notna(provided) and str(provided).strip():
            # Treat the explicitly selected English column as reviewed input.
            value, status = str(provided).strip(), "provided"
        elif translator is None:
            value, status = "", "english_required"
        elif language == "unknown":
            value, status = "", "unknown_language"
        else:
            value, status = translate(str(text), language)
        texts.append(value)
        statuses.append(status)
    result = df.copy()
    result["detected_lang"] = languages
    result["text_for_vader"] = texts
    result["analysis_status"] = statuses
    return result
