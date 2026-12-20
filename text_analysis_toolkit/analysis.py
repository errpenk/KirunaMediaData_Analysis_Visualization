"""Shared rules for the spreadsheet CLI and server integrations."""
from functools import lru_cache

from langdetect import DetectorFactory, LangDetectException, detect
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

DetectorFactory.seed = 0


def detect_language(text):
    if not text or not text.strip():
        return "unknown"
    try:
        return detect(text)
    except LangDetectException:
        return "unknown"


def classify(compound):
    if compound is None:
        return "Unscored"
    return "Positive" if compound >= .05 else "Negative" if compound <= -.05 else "Neutral"


@lru_cache(maxsize=1)
def _vader():
    return SentimentIntensityAnalyzer()


def score_english(text):
    """Score only the accepted English input. Missing text has no numerical score."""
    scores = _vader().polarity_scores(text) if text and text.strip() else {}
    return {"sentiment": classify(scores.get("compound")), "compound": scores.get("compound"),
            "positive": scores.get("pos"), "neutral": scores.get("neu"), "negative": scores.get("neg")}


def _translate(translator, targets):
    if hasattr(translator, "translate_many"):
        return (yield from translator.translate_many(targets))
    translations = {}
    for text, lang in targets.items():
        try:
            translations[text] = translator.translate(text, lang)
        except (RuntimeError, ValueError, OSError):
            translations[text] = ""
        yield
    return translations


def prepare_batches(texts, *, translator=None, reviewed=None, detector=detect_language):
    """Yield progress pulses followed by aligned rows. Cache only within this call."""
    texts = ["" if text is None else str(text) for text in texts]
    provided = [""] * len(texts) if reviewed is None else list(reviewed)
    if len(provided) != len(texts):
        raise ValueError("Provide one reviewed value per row.")
    detected, targets, rows = {}, {}, []
    for i, (text, supplied) in enumerate(zip(texts, provided), 1):
        if text not in detected:
            detected[text] = detector(text) if text.strip() else "unknown"
        lang = detected[text]
        supplied = str(supplied or "").strip()
        english = ""
        if not text.strip():
            status = "missing"
        elif lang == "en":
            status, english = "ready", text
        elif supplied:
            status, english = "provided", supplied
        elif translator is None:
            status = "english_required"
        elif lang == "unknown":
            status = "unknown_language"
        else:
            targets[text] = lang
            status = "pending"
        rows.append(dict(detected_lang=lang, analysis_status=status, text_for_vader=english,
                         translation=supplied if status == "provided" else ""))
        if i % 100 == 0:
            yield
    if targets:
        translated = yield from _translate(translator, targets)
        checked = {}
        for i, source in enumerate(targets, 1):
            value = translated.get(source, "")
            english = (value or "").strip()
            if value is None:
                status = "unsupported_language"
            elif not english:
                status = "translation_failed"
            elif english.casefold() == source.strip().casefold() or detector(english) != "en":
                status = "translation_unverified"
            else:
                status = "translated"
            checked[source] = (status, english)
            if i % 100 == 0:
                yield
        for text, row in zip(texts, rows):
            if row["analysis_status"] == "pending":
                status, english = checked[text]
                row.update(analysis_status=status, translation=english,
                           text_for_vader=english if status == "translated" else "")
    yield rows


def analyze_batches(texts, *, translator=None, reviewed=None):
    """Yield None between batches, then a single list of results in input order."""
    for rows in prepare_batches(texts, translator=translator, reviewed=reviewed):
        if rows is None:
            yield
            continue
        for i, row in enumerate(rows, 1):
            row.update(score_english(row["text_for_vader"]))
            if i % 100 == 0:
                yield
        yield rows


def analyze(texts, *, translator=None, reviewed=None):
    """Detect, translate if configured and score. The built-in translator works offline."""
    return next(rows for rows in analyze_batches(texts, translator=translator, reviewed=reviewed)
                if rows is not None)
