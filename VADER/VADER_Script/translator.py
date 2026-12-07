"""Translate non-English rows and record failures without inventing sentiment input."""
import time

import pandas as pd
from langdetect import detect, LangDetectException, DetectorFactory
from deep_translator import GoogleTranslator
from tqdm import tqdm

try:
    from . import config
except ImportError:
    import config

DetectorFactory.seed = 0


def detect_language(text):
    if pd.isna(text) or not str(text).strip():
        return "unknown"
    try:
        return detect(str(text))
    except LangDetectException:
        return "unknown"


def translate_to_english(text, src_lang):
    if pd.isna(text) or not str(text).strip():
        return ""
    for attempt in range(config.MAX_RETRIES):
        try:
            result = GoogleTranslator(source=src_lang, target="en").translate(str(text))
            if not result:
                raise ValueError("Translator returned no text.")
            time.sleep(config.TRANSLATE_DELAY)
            return result
        except Exception as error:
            if attempt < config.MAX_RETRIES - 1:
                time.sleep(1.5 * (attempt + 1))
            else:
                print(f"Translation failed: {error}")
    return ""


def detect_and_translate(df, text_col):
    df = df.copy()
    df["detected_lang"] = df[text_col].map(detect_language)
    texts, statuses = [], []
    for text, language in tqdm(zip(df[text_col], df["detected_lang"]), total=len(df), desc="Translation"):
        if pd.isna(text) or not str(text).strip():
            translated, status = "", "missing"
        elif language == "en":
            translated, status = str(text), "original"
        elif language == "unknown":
            translated, status = "", "unknown_language"
        else:
            translated = translate_to_english(text, language)
            status = "translated" if translated else "failed"
        texts.append(translated)
        statuses.append(status)
    df["text_for_vader"] = texts
    df["translation_status"] = statuses
    return df
