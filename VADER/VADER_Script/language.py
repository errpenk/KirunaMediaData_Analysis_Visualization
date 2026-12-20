"""DataFrame adapter for the shared multilingual package."""
import pandas as pd
from text_analysis_toolkit import MyMemoryTranslator, OfflineTranslator, detect_language, prepare_batches


def prepare_english_text(df, text_col, *, translation_column=None, model_dir=None, mymemory=False):
    """Use a supplied translation first, then the explicitly chosen translator."""
    if text_col not in df.columns:
        raise ValueError(f"Missing text column: {text_col}")
    if translation_column is not None:
        if translation_column not in df.columns:
            raise ValueError(f"Missing translation column: {translation_column}")
        if translation_column == text_col:
            raise ValueError("Source and translation columns must be different.")
    if model_dir is not None and mymemory:
        raise ValueError("Choose only one translation provider.")

    def values(column):
        return ["" if pd.isna(value) else str(value) for value in df[column]]

    translator = OfflineTranslator(model_dir) if model_dir is not None else MyMemoryTranslator() if mymemory else None
    reviewed = values(translation_column) if translation_column is not None else None
    batches = prepare_batches(values(text_col), reviewed=reviewed, translator=translator, detector=detect_language)
    rows = next(batch for batch in batches if batch is not None)
    result = df.copy()
    for field in ("detected_lang", "text_for_vader", "analysis_status"):
        result[field] = [row[field] for row in rows]
    return result
